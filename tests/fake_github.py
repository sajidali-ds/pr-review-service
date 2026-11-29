import json
import re
from urllib.parse import unquote

import httpx

from app.services.diff_parser import parse_diff
from tests.fake_repo import make_archive

API = "https://api.github.com"
PR = f"{API}/repos/octo/repo/pulls/7"


class FakeGitHub:
    """Scripts the handful of GitHub endpoints a review touches and records what we POST.

    head_shas: what GET pull returns as the head commit, in order (the last one repeats),
               so a test can simulate "someone pushed while we were reviewing".
    post_statuses: HTTP status for each create-review call, in order (the last one repeats).
    """

    def __init__(
        self,
        mock,
        *,
        diff,
        head_shas=("abc123",),
        reviews=(),
        post_statuses=(200,),
        error_headers=None,
        files=None,
        contents_status=200,
    ):
        self.diff = diff
        self.diff_status = 200
        self.head_shas = list(head_shas)
        self.reviews = list(reviews)
        self.post_statuses = list(post_statuses)
        self.error_headers = error_headers or {}  # sent with every non-200 create-review reply
        self.posts: list[dict] = []  # JSON bodies of create-review requests
        # The repository at the PR's head commit, for the agent's tools and surrounding code.
        self.files = files or {}
        self.contents_status = contents_status  # e.g. 500 to simulate GitHub trouble
        self.content_requests: list[tuple[str, str]] = []  # (path, ref) of each file read
        self.tree_requests: list[str] = []
        self.tarball_requests: list[str] = []

        mock.post(f"{API}/app/installations/999/access_tokens").mock(
            return_value=httpx.Response(
                201, json={"token": "ghs_test", "expires_at": "2099-01-01T00:00:00Z"}
            )
        )
        mock.get(PR).mock(side_effect=self._pull)
        mock.get(f"{PR}/files").mock(side_effect=self._files)
        mock.get(f"{PR}/reviews").mock(side_effect=lambda r: httpx.Response(200, json=self.reviews))
        mock.post(f"{PR}/reviews").mock(side_effect=self._create_review)
        repo = f"{API}/repos/octo/repo"
        mock.get(url__regex=rf"^{re.escape(repo)}/contents/.+").mock(side_effect=self._contents)
        mock.get(url__regex=rf"^{re.escape(repo)}/git/trees/.+").mock(side_effect=self._tree)
        mock.get(url__regex=rf"^{re.escape(repo)}/tarball/.+").mock(side_effect=self._tarball)

    def _pull(self, request: httpx.Request) -> httpx.Response:
        if "diff" in request.headers["accept"]:  # same URL serves the diff and the PR json
            return httpx.Response(self.diff_status, text=self.diff)
        sha = self.head_shas.pop(0) if len(self.head_shas) > 1 else self.head_shas[0]
        return httpx.Response(200, json={"head": {"sha": sha}})

    def _files(self, request: httpx.Request) -> httpx.Response:
        files = [{"filename": f.path, "status": "modified"} for f in parse_diff(self.diff)]
        return httpx.Response(200, json=files)

    def _create_review(self, request: httpx.Request) -> httpx.Response:
        self.posts.append(json.loads(request.content))
        status = self.post_statuses.pop(0) if len(self.post_statuses) > 1 else self.post_statuses[0]
        if status == 200:
            body = self.posts[-1]
            # like the real GitHub: the posted review now exists on the PR (authored by a bot)
            self.reviews.append(
                {
                    "id": 555,
                    "body": body["body"],
                    "commit_id": body["commit_id"],
                    "user": {"type": "Bot"},
                }
            )
            return httpx.Response(200, json={"id": 555})
        return httpx.Response(status, json={"message": "nope"}, headers=self.error_headers)

    def _contents(self, request: httpx.Request) -> httpx.Response:
        path = unquote(request.url.path.split("/contents/", 1)[1])
        self.content_requests.append((path, request.url.params.get("ref", "")))
        if self.contents_status != 200:
            return httpx.Response(self.contents_status, json={"message": "boom"})
        if path not in self.files:
            return httpx.Response(404, json={"message": "Not Found"})
        content = self.files[path]
        data = content if isinstance(content, bytes) else content.encode()
        return httpx.Response(200, content=data, headers={"content-type": "text/plain"})

    def _tree(self, request: httpx.Request) -> httpx.Response:
        self.tree_requests.append(request.url.path.rsplit("/", 1)[1])
        tree = [{"path": p, "type": "blob"} for p in sorted(self.files)]
        return httpx.Response(200, json={"tree": tree, "truncated": False})

    def _tarball(self, request: httpx.Request) -> httpx.Response:
        self.tarball_requests.append(request.url.path.rsplit("/", 1)[1])
        return httpx.Response(200, content=make_archive(self.files))
