"""Fail if the repository contains a leftover secret, a TODO marker or a stray print().

    python scripts/check_repo.py [ROOT] [--strict]    (also: make check-repo, and a CI job)

* Secrets: any string shaped like a credential (the same patterns the app uses to scrub its
  logs), a PEM private key, or a .env / .pem file that should not be committed.
  tests/ and evals/cases/ are skipped: they hold deliberately fake credentials. A line may opt
  out with the comment `hygiene: allow` (use it only for obviously fake values).
* Markers: TODO, FIXME, XXX, HACK in code under app/, scripts/ and evals/ (not tests).
* print(): application code logs through structlog; a print() is a leftover debug statement.
* Placeholders: "[FILL IN" in Markdown (the README's parts that are yours to write). Reported as
  a notice; they FAIL the check only with --strict, the check to run before publishing.
"""

import re
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.redact import scrub  # noqa: E402

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache"}
SKIP_SECRET_SCAN = ("tests/", "evals/cases/", "evals/results/")
CODE_DIRS = ("app/", "scripts/", "evals/")
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yml",
    ".yaml",
    ".toml",
    ".txt",
    ".json",
    ".ini",
    ".cfg",
    ".sh",
    ".env",
    ".example",
    ".lock",
    ".dockerignore",
    "",
}
FORBIDDEN_FILES = (
    re.compile(r"(^|/)\.env(\.[a-z]+)?$"),
    re.compile(r"\.pem$"),
    re.compile(r"\.key$"),
)
ALLOWED_FILES = {".env.example", ".env.production.example"}
MARKER = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
PRINT = re.compile(r"(?<![\w.])print\(")
OPT_OUT = "hygiene: allow"
PLACEHOLDER = "[FILL IN"


def files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not (set(path.relative_to(root).parts) & SKIP_DIRS):
            yield path


def _git_state(root: Path, rel: str) -> tuple[bool, bool]:
    """Return (tracked, ignored) for a path when root is inside a Git worktree.

    Outside Git (for example, a source ZIP), use a small .gitignore fallback below.
    """
    tracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", rel],
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode == 0:
        return True, False
    ignored = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "--quiet", "--", rel],
        capture_output=True,
        check=False,
    )
    if ignored.returncode in (0, 1):
        # A successful Git command means this is a worktree and check-ignore is authoritative.
        return False, ignored.returncode == 0
    return False, False


def _ignored_by_root_gitignore(root: Path, rel: str) -> bool:
    """Minimal fallback for source archives without .git metadata."""
    ignore_file = root / ".gitignore"
    if not ignore_file.is_file():
        return False
    parts = Path(rel).parts
    ignored = False
    for raw in ignore_file.read_text(encoding="utf-8").splitlines():
        pattern = raw.strip()
        if not pattern or pattern.startswith("#"):
            continue
        negate = pattern.startswith("!")
        pattern = pattern[1:] if negate else pattern
        directory_only = pattern.endswith("/")
        pattern = pattern.strip("/")
        if "/" in pattern:
            candidate = rel == pattern or rel.startswith(pattern + "/")
        else:
            candidate = any(part == pattern for part in parts)
            if "*" in pattern or "?" in pattern:
                candidate = any(fnmatchcase(part, pattern) for part in parts)
        if directory_only:
            candidate = candidate and len(parts) > 1
        if candidate:
            ignored = not negate
    return ignored


def _is_ignored_untracked(root: Path, rel: str) -> bool:
    tracked, ignored = _git_state(root, rel)
    if tracked:
        return False
    if ignored:
        return True
    return _ignored_by_root_gitignore(root, rel)


def check(root: Path) -> list[str]:
    problems: list[str] = []
    for path in files(root):
        rel = path.relative_to(root).as_posix()
        if path.name not in ALLOWED_FILES and any(p.search(rel) for p in FORBIDDEN_FILES):
            # Local .env / key files are commonly gitignored during development. Flag them
            # only when tracked or when not covered by the repository's ignore rules.
            if not _is_ignored_untracked(root, rel):
                problems.append(f"{rel}: a credentials file must not be committed")
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in {"Dockerfile", "Makefile"}:
            continue
        try:
            lines = path.read_text().splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        scan_secrets = not rel.startswith(SKIP_SECRET_SCAN)
        in_code = (
            rel.startswith(CODE_DIRS) and path.suffix == ".py" and rel != "scripts/check_repo.py"
        )
        for number, line in enumerate(lines, 1):
            if OPT_OUT in line:
                continue
            if scan_secrets and scrub(line) != line:
                problems.append(f"{rel}:{number}: looks like a credential")
            if in_code and MARKER.search(line):
                problems.append(f"{rel}:{number}: leftover marker: {line.strip()[:70]}")
            if in_code and rel.startswith("app/") and PRINT.search(line):
                problems.append(f"{rel}:{number}: print() in application code")
    return problems


def placeholders(root: Path) -> list[str]:
    found = []
    for path in files(root):
        if path.suffix == ".md":
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if PLACEHOLDER in line:
                    found.append(f"{path.relative_to(root).as_posix()}:{number}")
    return found


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv
    root = Path(args[0]).resolve() if args else ROOT
    problems = check(root)
    for problem in problems:
        print(problem)
    unfilled = placeholders(root)
    if unfilled:
        files_with = sorted({u.split(":")[0] for u in unfilled})
        label = "ERROR" if strict else "notice"
        print(f"{label}: {len(unfilled)} placeholder(s) still to fill in: {', '.join(files_with)}")
    failed = bool(problems) or (strict and bool(unfilled))
    print(f"{len(problems)} problem(s) found" if problems else "no problems found")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
