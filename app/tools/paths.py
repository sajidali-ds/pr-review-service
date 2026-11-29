import re
import unicodedata

from app.tools.errors import ToolError

MAX_PATH_CHARS = 300
_FORBIDDEN = re.compile(r"[\x00-\x1f\x7f\\%?#]")


def validate_repo_path(raw: object, *, allow_dir: bool = False) -> str:
    if not isinstance(raw, str):
        raise ToolError("path must be a string")
    path = raw.strip()
    if allow_dir:
        path = path.rstrip("/")
        if path in ("", "."):
            return ""
    if not path:
        raise ToolError("path must not be empty")
    if len(path) > MAX_PATH_CHARS:
        raise ToolError(f"path is too long (max {MAX_PATH_CHARS} characters)")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn") for ch in path):
        raise ToolError("path contains characters that are not allowed")
    for candidate in {path, unicodedata.normalize("NFKC", path)}:
        _check_plain_relative_path(candidate)
    return path


def _check_plain_relative_path(path: str) -> None:
    if path.startswith("/"):
        raise ToolError("path must be relative to the repository root (no leading '/')")
    if _FORBIDDEN.search(path):
        raise ToolError("path contains characters that are not allowed")
    segments = path.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise ToolError("path must not contain empty, '.' or '..' segments")
    if any(segment.lower() == ".git" for segment in segments):
        raise ToolError("the .git directory is not accessible")
