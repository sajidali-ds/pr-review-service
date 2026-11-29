import pytest

from app.tools.errors import ToolError
from app.tools.paths import validate_repo_path


@pytest.mark.parametrize(
    "path",
    [
        "../etc/passwd",  # classic traversal
        "a/../../b",  # traversal in the middle
        "..",
        "/etc/passwd",  # absolute
        "%2e%2e/secret",  # URL-encoded '..'
        "a%2Fb",  # URL-encoded slash
        "a\\..\\b",  # backslash separators
        "a//b",  # empty segment
        "./x",  # '.' segment
        "a/./b",
        "x?ref=other-branch",  # would change the query string of the API URL
        "x#fragment",
        "a\x00b",  # NUL byte
        "a\nb",  # control character
        ".git/config",
        "a/b/",  # trailing slash is only for directories
        "",
        "   ",
        "x" * 301,
    ],
)
def test_dangerous_or_malformed_paths_are_rejected(path):
    with pytest.raises(ToolError):
        validate_repo_path(path)


@pytest.mark.parametrize("value", [None, 5, ["a"], {"path": "a"}])
def test_non_strings_are_rejected(value):
    with pytest.raises(ToolError, match="must be a string"):
        validate_repo_path(value)


@pytest.mark.parametrize(
    "path",
    [
        "src/auth/login.py",
        "README.md",
        ".github/workflows/ci.yml",  # dot-directories other than .git are fine
        "a/.hidden",
        "dir with space/file name.py",
        "ünï/cødé.py",
        "pkg/v1.2/x_y-z.js",
    ],
)
def test_ordinary_repository_paths_are_accepted_unchanged(path):
    assert validate_repo_path(path) == path


def test_surrounding_whitespace_is_trimmed():
    assert validate_repo_path("  src/a.py \n") == "src/a.py"


@pytest.mark.parametrize(
    ("raw", "cleaned"), [("src/", "src"), ("src", "src"), ("", ""), (".", ""), ("a/b//", "a/b")]
)
def test_directory_mode_accepts_trailing_slash_and_root(raw, cleaned):
    assert validate_repo_path(raw, allow_dir=True) == cleaned


@pytest.mark.parametrize("path", ["../x", "/etc", "a/../b", ".git", "a%2e%2e"])
def test_directory_mode_still_rejects_traversal(path):
    with pytest.raises(ToolError):
        validate_repo_path(path, allow_dir=True)
