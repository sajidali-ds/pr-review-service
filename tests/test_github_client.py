import json

import httpx
import pytest
import respx

from app.clients.github_auth import GitHubAuth
from app.clients.github_client import (
    DiffTooLargeError,
    FileTooLargeError,
    GitHubClient,
    GitHubValidationError,
)
from app.schemas.github import InlineComment
from tests import sample_diffs as d

API = "https://api.github.com"


@pytest.fixture
async def github(rsa_keys):
    async with httpx.AsyncClient(base_url=API) as http:
        yield GitHubClient(http, GitHubAuth("12345", rsa_keys[0], http))


@pytest.fixture
def token_route():
    with respx.mock(assert_all_called=False) as mock:
        mock.post(f"{API}/app/installations/999/access_tokens").mock(
            return_value=httpx.Response(
                201, json={"token": "ghs_test", "expires_at": "2099-01-01T00:00:00Z"}
            )
        )
        yield mock


async def test_get_pr_diff_asks_for_diff_media_type_and_uses_installation_token(
    github, token_route
):
    route = token_route.get(f"{API}/repos/octo/repo/pulls/7").mock(
        return_value=httpx.Response(200, text=d.MODIFIED)
    )
    assert await github.get_pr_diff("octo/repo", 7, 999) == d.MODIFIED
    request = route.calls.last.request
    assert request.headers["accept"] == "application/vnd.github.diff"
    assert request.headers["authorization"] == "Bearer ghs_test"


async def test_diff_too_large_becomes_a_typed_error(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/pulls/7").mock(return_value=httpx.Response(406))
    with pytest.raises(DiffTooLargeError):
        await github.get_pr_diff("octo/repo", 7, 999)


async def test_other_http_errors_are_raised(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/pulls/7").mock(return_value=httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        await github.get_pr_diff("octo/repo", 7, 999)


def _files(n: int, start: int = 0) -> list[dict]:
    return [
        {"filename": f"f{i}.py", "status": "modified", "additions": 1, "deletions": 0,
         "changes": 1, "sha": "ignored", "blob_url": "ignored"}
        for i in range(start, start + n)
    ]  # fmt: skip


async def test_list_pr_files_follows_pagination(github, token_route):
    url = f"{API}/repos/octo/repo/pulls/7/files"
    page1 = token_route.get(url, params={"per_page": "100", "page": "1"}).mock(
        return_value=httpx.Response(200, json=_files(100))
    )
    page2 = token_route.get(url, params={"per_page": "100", "page": "2"}).mock(
        return_value=httpx.Response(200, json=_files(3, start=100))
    )
    files = await github.list_pr_files("octo/repo", 7, 999)
    assert len(files) == 103
    assert files[0].filename == "f0.py" and files[-1].filename == "f102.py"
    assert page1.call_count == 1 and page2.call_count == 1


async def test_list_pr_files_single_short_page_makes_one_request(github, token_route):
    route = token_route.get(f"{API}/repos/octo/repo/pulls/7/files").mock(
        return_value=httpx.Response(200, json=_files(2))
    )
    assert len(await github.list_pr_files("octo/repo", 7, 999)) == 2
    assert route.call_count == 1


async def test_get_pr_head_sha_reads_the_current_head(github, token_route):
    route = token_route.get(f"{API}/repos/octo/repo/pulls/7").mock(
        return_value=httpx.Response(200, json={"head": {"sha": "abc123"}, "title": "x"})
    )
    assert await github.get_pr_head_sha("octo/repo", 7, 999) == "abc123"
    assert route.calls.last.request.headers["accept"] == "application/vnd.github+json"


async def test_list_pr_reviews_parses_author_type_and_tolerates_null_body(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/pulls/7/reviews").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": 1,
                    "body": "hi",
                    "commit_id": "abc",
                    "user": {"type": "Bot", "login": "x[bot]"},
                },
                {"id": 2, "body": None, "commit_id": "abc", "user": None},
            ],
        )
    )
    reviews = await github.list_pr_reviews("octo/repo", 7, 999)
    assert [r.id for r in reviews] == [1, 2]
    assert reviews[0].user.type == "Bot" and reviews[1].body is None


async def test_create_review_sends_one_batched_comment_review(github, token_route):
    route = token_route.post(f"{API}/repos/octo/repo/pulls/7/reviews").mock(
        return_value=httpx.Response(200, json={"id": 555})
    )
    review_id = await github.create_review(
        "octo/repo",
        7,
        999,
        commit_id="abc123",
        body="summary",
        comments=[
            InlineComment(path="a.py", line=3, body="one"),
            InlineComment(path="b.py", line=9, body="two"),
        ],
    )
    assert review_id == 555
    sent = json.loads(route.calls.last.request.content)
    assert sent["event"] == "COMMENT"  # never APPROVE / REQUEST_CHANGES
    assert (sent["commit_id"], sent["body"]) == ("abc123", "summary")
    assert sent["comments"] == [
        {"path": "a.py", "line": 3, "side": "RIGHT", "body": "one"},
        {"path": "b.py", "line": 9, "side": "RIGHT", "body": "two"},
    ]
    assert route.call_count == 1


async def test_create_review_422_becomes_a_validation_error(github, token_route):
    token_route.post(f"{API}/repos/octo/repo/pulls/7/reviews").mock(
        return_value=httpx.Response(422, json={"message": "line must be part of the diff"})
    )
    with pytest.raises(GitHubValidationError):
        await github.create_review("octo/repo", 7, 999, commit_id="abc", body="s", comments=[])


@pytest.mark.parametrize("status", [401, 403, 404, 500, 502])
async def test_create_review_other_errors_are_http_status_errors(github, token_route, status):
    token_route.post(f"{API}/repos/octo/repo/pulls/7/reviews").mock(
        return_value=httpx.Response(status)
    )
    with pytest.raises(httpx.HTTPStatusError):
        await github.create_review("octo/repo", 7, 999, commit_id="abc", body="s", comments=[])


# ---------- reading the repository at a commit ----------


class Chunked(httpx.AsyncByteStream):
    """A body that arrives in pieces with no Content-Length, like a long download."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


async def test_get_file_bytes_asks_for_raw_content_pinned_to_the_commit(github, token_route):
    route = token_route.get(f"{API}/repos/octo/repo/contents/src/a.py").mock(
        return_value=httpx.Response(200, content=b"x = 1\n", headers={"content-type": "text/plain"})
    )
    assert (
        await github.get_file_bytes("octo/repo", "src/a.py", "abc123", 999, max_bytes=1000)
        == b"x = 1\n"
    )
    request = route.calls.last.request
    assert request.headers["accept"] == "application/vnd.github.raw+json"
    assert request.url.params["ref"] == "abc123"  # the commit goes in the query, never in the path
    assert request.headers["authorization"] == "Bearer ghs_test"


async def test_get_file_bytes_url_encodes_the_path(github, token_route):
    route = token_route.get(f"{API}/repos/octo/repo/contents/dir%20x/a%20b.py").mock(
        return_value=httpx.Response(200, content=b"ok")
    )
    await github.get_file_bytes("octo/repo", "dir x/a b.py", "abc123", 999, max_bytes=100)
    assert route.call_count == 1


async def test_a_missing_file_is_none_not_an_error(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/contents/nope.py").mock(
        return_value=httpx.Response(404)
    )
    assert await github.get_file_bytes("octo/repo", "nope.py", "abc123", 999, max_bytes=100) is None


async def test_a_directory_listing_is_not_mistaken_for_a_file(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/contents/src").mock(
        return_value=httpx.Response(200, json=[{"name": "a.py"}])
    )
    assert await github.get_file_bytes("octo/repo", "src", "abc123", 999, max_bytes=100) is None


async def test_other_errors_while_reading_a_file_are_raised(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/contents/a.py").mock(return_value=httpx.Response(502))
    with pytest.raises(httpx.HTTPStatusError):
        await github.get_file_bytes("octo/repo", "a.py", "abc123", 999, max_bytes=100)


async def test_a_file_declared_too_large_is_refused_before_downloading(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/contents/big.bin").mock(
        return_value=httpx.Response(200, content=b"x" * 500)
    )
    with pytest.raises(FileTooLargeError):
        await github.get_file_bytes("octo/repo", "big.bin", "abc123", 999, max_bytes=100)


async def test_a_file_that_turns_out_too_large_while_streaming_is_cut_off(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/contents/big.bin").mock(
        return_value=httpx.Response(200, stream=Chunked(b"x" * 60, b"x" * 60))  # no length header
    )
    with pytest.raises(FileTooLargeError):
        await github.get_file_bytes("octo/repo", "big.bin", "abc123", 999, max_bytes=100)


async def test_get_tree_returns_file_paths_only_and_the_truncation_flag(github, token_route):
    route = token_route.get(f"{API}/repos/octo/repo/git/trees/abc123").mock(
        return_value=httpx.Response(
            200,
            json={
                "truncated": True,
                "tree": [
                    {"path": "src", "type": "tree"},
                    {"path": "src/a.py", "type": "blob"},
                    {"path": "vendor/lib", "type": "commit"},
                    {"path": "README.md", "type": "blob"},
                ],
            },
        )
    )
    paths, truncated = await github.get_tree("octo/repo", "abc123", 999)
    assert paths == ["src/a.py", "README.md"] and truncated is True
    assert route.calls.last.request.url.params["recursive"] == "1"


async def test_download_archive_follows_github_redirect_without_leaking_credentials(
    github, token_route
):
    token_route.get(f"{API}/repos/octo/repo/tarball/abc123").mock(
        return_value=httpx.Response(
            302, headers={"location": "https://codeload.github.com/octo/repo/legacy.tar.gz/abc123"}
        )
    )
    download = token_route.get("https://codeload.github.com/octo/repo/legacy.tar.gz/abc123").mock(
        return_value=httpx.Response(200, content=b"TARBALL")
    )
    assert await github.download_archive("octo/repo", "abc123", 999, max_bytes=1000) == b"TARBALL"
    # the app's token was NOT sent to the other host
    assert "authorization" not in download.calls.last.request.headers


async def test_an_archive_over_the_limit_gives_none_instead_of_filling_memory(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/tarball/abc123").mock(
        return_value=httpx.Response(200, stream=Chunked(b"x" * 600, b"x" * 600))
    )
    assert await github.download_archive("octo/repo", "abc123", 999, max_bytes=1000) is None


async def test_archive_errors_are_raised(github, token_route):
    token_route.get(f"{API}/repos/octo/repo/tarball/abc123").mock(return_value=httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        await github.download_archive("octo/repo", "abc123", 999, max_bytes=1000)
