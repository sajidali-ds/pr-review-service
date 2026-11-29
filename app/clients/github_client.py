from urllib.parse import quote

import httpx

from app.clients.github_auth import GitHubAuth
from app.schemas.github import ChangedFile, InlineComment, PullRequestReview

PER_PAGE = 100  # GitHub's maximum
MAX_PAGES = 30  # the files endpoint stops at 3000 files; a sane cap for reviews too


def create_github_http(github_api_url: str, timeout_seconds: float) -> httpx.AsyncClient:
    """The one HTTP client used for GitHub. Every phase has a limit: connect and pool waits are
    short, and `timeout_seconds` bounds each read/write (a stalled response, not total time;
    whole operations are bounded by the callers: tool timeouts, the prepare and job deadlines)."""
    return httpx.AsyncClient(
        base_url=github_api_url,
        timeout=httpx.Timeout(timeout_seconds, connect=min(5.0, timeout_seconds)),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )


class DiffTooLargeError(Exception):
    """GitHub refuses to generate a diff for very large pull requests."""


class FileTooLargeError(Exception):
    """A file (or archive) is bigger than the limit we are willing to download."""


class GitHubValidationError(Exception):
    """GitHub answered 422: it rejected what we sent (e.g. an inline comment on a line
    that is not part of the diff)."""


class GitHubClient:
    """Thin wrapper over the GitHub REST calls we need. It adds auth headers and nothing else."""

    def __init__(self, http: httpx.AsyncClient, auth: GitHubAuth) -> None:
        self._http = http
        self._auth = auth

    async def _headers(self, installation_id: int, accept: str) -> dict[str, str]:
        token = await self._auth.get_installation_token(installation_id)
        return {
            "Authorization": f"Bearer {token}",
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
        }

    async def _paginate(self, path: str, installation_id: int) -> list[dict]:
        headers = await self._headers(installation_id, "application/vnd.github+json")
        items: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            response = await self._http.get(
                path, params={"per_page": PER_PAGE, "page": page}, headers=headers
            )
            response.raise_for_status()
            batch = response.json()
            items.extend(batch)
            if len(batch) < PER_PAGE:  # a short page is the last page
                break
        return items

    async def get_pr_diff(self, repo: str, pr_number: int, installation_id: int) -> str:
        """The whole PR as one unified diff (the .diff media type)."""
        headers = await self._headers(installation_id, "application/vnd.github.diff")
        response = await self._http.get(f"/repos/{repo}/pulls/{pr_number}", headers=headers)
        if response.status_code == 406:
            raise DiffTooLargeError(f"{repo}#{pr_number}: GitHub will not generate this diff")
        response.raise_for_status()
        return response.text

    async def list_pr_files(
        self, repo: str, pr_number: int, installation_id: int
    ) -> list[ChangedFile]:
        items = await self._paginate(f"/repos/{repo}/pulls/{pr_number}/files", installation_id)
        return [ChangedFile.model_validate(item) for item in items]

    async def get_pr_head_sha(self, repo: str, pr_number: int, installation_id: int) -> str:
        """The PR's CURRENT head commit (it moves every time someone pushes)."""
        headers = await self._headers(installation_id, "application/vnd.github+json")
        response = await self._http.get(f"/repos/{repo}/pulls/{pr_number}", headers=headers)
        response.raise_for_status()
        return response.json()["head"]["sha"]

    async def list_pr_reviews(
        self, repo: str, pr_number: int, installation_id: int
    ) -> list[PullRequestReview]:
        items = await self._paginate(f"/repos/{repo}/pulls/{pr_number}/reviews", installation_id)
        return [PullRequestReview.model_validate(item) for item in items]

    async def create_review(
        self,
        repo: str,
        pr_number: int,
        installation_id: int,
        *,
        commit_id: str,
        body: str,
        comments: list[InlineComment],
    ) -> int:
        """Post ONE review: a summary body plus all inline comments, as a single atomic
        request. Event COMMENT, so we never approve or block a merge. Returns the review id."""
        headers = await self._headers(installation_id, "application/vnd.github+json")
        payload = {
            "commit_id": commit_id,
            "body": body,
            "event": "COMMENT",
            "comments": [c.model_dump() for c in comments],
        }
        response = await self._http.post(
            f"/repos/{repo}/pulls/{pr_number}/reviews", json=payload, headers=headers
        )
        if response.status_code == 422:
            raise GitHubValidationError(f"GitHub rejected the review for {repo}#{pr_number}")
        response.raise_for_status()
        return response.json()["id"]

    # ---- reading the repository at a commit (used by the agent's tools) ----

    async def get_file_bytes(
        self, repo: str, path: str, ref: str, installation_id: int, *, max_bytes: int
    ) -> bytes | None:
        """One file as it is at commit `ref`. None if it does not exist (or is a directory).

        `path` must already be validated (app/tools/paths.py). It is URL-quoted here, and the
        commit goes in the query string, never glued into the URL by hand."""
        headers = await self._headers(installation_id, "application/vnd.github.raw+json")
        url = f"/repos/{repo}/contents/{quote(path, safe='/')}"
        async with self._http.stream("GET", url, params={"ref": ref}, headers=headers) as response:
            if response.status_code == 404:
                return None
            response.raise_for_status()
            if response.headers.get("content-type", "").startswith("application/json"):
                return None  # a directory listing, not a file
            return await _read_capped(response, max_bytes, "file")

    async def get_tree(self, repo: str, ref: str, installation_id: int) -> tuple[list[str], bool]:
        """Every file path in the repository at `ref`, plus whether GitHub truncated the list."""
        headers = await self._headers(installation_id, "application/vnd.github+json")
        response = await self._http.get(
            f"/repos/{repo}/git/trees/{quote(ref, safe='')}",
            params={"recursive": "1"},
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()
        paths = [e["path"] for e in data.get("tree", []) if e.get("type") == "blob"]
        return paths, bool(data.get("truncated"))

    async def download_archive(
        self, repo: str, ref: str, installation_id: int, *, max_bytes: int
    ) -> bytes | None:
        """The repository at `ref` as a .tar.gz (one request, however many files).
        None if it is bigger than max_bytes: we stop downloading as soon as we know."""
        headers = await self._headers(installation_id, "application/vnd.github+json")
        url = f"/repos/{repo}/tarball/{quote(ref, safe='')}"
        # GitHub answers with a redirect to its download host; httpx does not follow
        # redirects unless told to (and drops our Authorization header when it leaves GitHub).
        async with self._http.stream(
            "GET", url, headers=headers, follow_redirects=True
        ) as response:
            response.raise_for_status()
            try:
                return await _read_capped(response, max_bytes, "archive")
            except FileTooLargeError:
                return None


async def _read_capped(response: httpx.Response, max_bytes: int, what: str) -> bytes:
    """Read a streamed body, giving up as soon as it exceeds max_bytes (so a huge file never
    sits in memory just to be rejected)."""
    declared = response.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise FileTooLargeError(f"{what} is {declared} bytes (limit {max_bytes})")
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise FileTooLargeError(f"{what} is larger than {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)
