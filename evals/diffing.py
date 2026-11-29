"""Unified diffs between two directories, in the shape GitHub (and our parser) expects."""

import difflib
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache"}


def list_files(root: Path) -> dict[str, bytes]:
    """relative posix path -> bytes, for every file under root (skipping caches and .git)."""
    files: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_file() and not any(part in SKIP_DIRS for part in rel.parts):
            files[rel.as_posix()] = path.read_bytes()
    return files


def _lines(data: bytes) -> list[str] | None:
    """Text lines, or None for a binary file. split('\\n'), like the diff parser does."""
    if b"\x00" in data[:8000]:
        return None
    lines = data.decode("utf-8", errors="replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def file_diff(path: str, old: bytes | None, new: bytes | None, context: int = 3) -> str:
    """The diff of ONE file ('' when nothing changed or the file is binary)."""
    if old == new:
        return ""
    old_lines = [] if old is None else _lines(old)
    new_lines = [] if new is None else _lines(new)
    if old_lines is None or new_lines is None:
        return ""
    out = [f"diff --git a/{path} b/{path}"]
    if old is None:
        out += ["new file mode 100644", "--- /dev/null", f"+++ b/{path}"]
    elif new is None:
        out += ["deleted file mode 100644", f"--- a/{path}", "+++ /dev/null"]
    else:
        out += [f"--- a/{path}", f"+++ b/{path}"]
    body = list(difflib.unified_diff(old_lines, new_lines, n=context, lineterm=""))[2:]
    if not body:
        return ""
    return "\n".join(out + body) + "\n"


def make_diff(base: dict[str, bytes], head: dict[str, bytes], context: int = 3) -> str:
    """Diff of two file sets (path -> bytes), files in path order."""
    parts = [
        file_diff(path, base.get(path), head.get(path), context)
        for path in sorted(set(base) | set(head))
    ]
    return "".join(parts)


def changed_ranges(old_text: str, new_text: str) -> list[tuple[int, int]]:
    """Where the NEW text differs from the old, as 1-based inclusive (start, end) line ranges.

    A pure deletion has no new lines to point at, so it is reported as the two lines around
    the spot where the code was removed (that is where a reviewer would see the gap)."""
    old = old_text.split("\n")
    new = new_text.split("\n")
    ranges: list[tuple[int, int]] = []
    for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(
        None, old, new, autojunk=False
    ).get_opcodes():
        if tag in ("replace", "insert"):
            ranges.append((j1 + 1, j2))
        elif tag == "delete":
            ranges.append((max(j1, 1), min(j1 + 1, len(new))))
    return ranges
