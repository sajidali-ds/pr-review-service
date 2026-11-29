import httpx
import pytest
import respx

from app.clients.github_auth import GitHubAuth
from app.clients.github_client import GitHubClient
from app.config import Settings
from app.schemas.github import ChangedFile, ReviewJob
from app.services.chunker import DiffChunker
from app.services.diff_pipeline import build_review_input, prepare_review_input
from app.services.file_filter import FilterConfig
from app.services.token_counter import EstimatingTokenCounter
from tests import sample_diffs as d

API = "https://api.github.com"


def changed(*names: str) -> list[ChangedFile]:
    return [ChangedFile(filename=n, status="modified") for n in names]


def build(diff: str, files=(), **filter_kwargs):
    return build_review_input(
        diff,
        changed(*files),
        filter_config=FilterConfig(**filter_kwargs),
        chunker=DiffChunker(EstimatingTokenCounter(), max_tokens=6000),
    )


def test_multi_file_pr_end_to_end():
    lockfile = d.added_file("package-lock.json", 5)
    result = build(d.MULTI_FILE + lockfile)

    assert [r.file.path for r in result.ranked][0] == "app/auth.py"  # auth path + password
    assert {(s.path, s.reason) for s in result.skipped} == {
        ("old.py", "deleted"),
        ("logo.png", "binary"),
        ("package-lock.json", "lockfile"),
    }
    assert len(result.chunks) == 1
    assert "package-lock.json" not in result.chunks[0].text  # skipped files never reach the LLM


def test_missing_files_reveal_a_truncated_diff():
    result = build(d.MODIFIED, files=["app/auth.py", "app/never_in_diff.py"])
    assert result.missing_from_diff == ["app/never_in_diff.py"]


def test_renamed_file_is_matched_by_its_new_name():
    result = build(d.RENAMED_WITH_EDIT, files=["new_name.py"])
    assert result.missing_from_diff == []


def test_empty_diff_gives_empty_result():
    result = build("")
    assert result.ranked == [] and result.chunks == [] and result.skipped == []


@respx.mock
async def test_prepare_review_input_fetches_from_github_and_builds_chunks(rsa_keys, monkeypatch):
    monkeypatch.setenv("GITHUB_APP_ID", "1")
    monkeypatch.setenv("GITHUB_PRIVATE_KEY_PATH", "unused.pem")
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "s")
    settings = Settings(_env_file=None, extra_ignore_globs=["*.txt"])

    respx.post(f"{API}/app/installations/999/access_tokens").mock(
        return_value=httpx.Response(
            201, json={"token": "ghs_test", "expires_at": "2099-01-01T00:00:00Z"}
        )
    )
    diff = d.MODIFIED + d.added_file("notes.txt", 3)
    respx.get(f"{API}/repos/octo/repo/pulls/7").mock(return_value=httpx.Response(200, text=diff))
    respx.get(f"{API}/repos/octo/repo/pulls/7/files").mock(
        return_value=httpx.Response(
            200,
            json=[
                {"filename": "app/auth.py", "status": "modified"},
                {"filename": "notes.txt", "status": "added"},
            ],
        )
    )
    job = ReviewJob(
        delivery_id="d",
        repo_full_name="octo/repo",
        pr_number=7,
        head_sha="abc",
        installation_id=999,
    )

    async with httpx.AsyncClient(base_url=API) as http:
        github = GitHubClient(http, GitHubAuth("1", rsa_keys[0], http))
        result = await prepare_review_input(github, job, settings)

    assert [r.file.path for r in result.ranked] == ["app/auth.py"]
    assert [(s.path, s.reason) for s in result.skipped] == [("notes.txt", "ignored_by_config")]
    assert result.missing_from_diff == []
    assert len(result.chunks) == 1


@pytest.mark.parametrize("budget", [200, 300, 1000])
def test_chunks_never_exceed_budget_for_a_mixed_pr(budget):
    diff = d.MODIFIED + d.added_file("big.py", 400) + d.RENAMED_WITH_EDIT
    result = build_review_input(
        diff,
        [],
        filter_config=FilterConfig(),
        chunker=DiffChunker(EstimatingTokenCounter(), max_tokens=budget),
    )
    assert result.chunks
    assert all(c.tokens <= budget for c in result.chunks)
