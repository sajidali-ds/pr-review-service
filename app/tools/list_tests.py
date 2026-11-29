import re
from pathlib import PurePosixPath

from pydantic import BaseModel, Field

from app.tools.base import Tool
from app.tools.paths import validate_repo_path
from app.tools.snapshot import RepoSnapshot

MAX_RESULTS = 30
_TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "e2e"}
_TEST_NAME = re.compile(
    r"(^test_.+\.py$)|(.+_test\.(py|go|rb)$)|(.+\.(test|spec)\.(js|jsx|ts|tsx|mjs|cjs)$)"
    r"|(.+_spec\.rb$)|(.+Tests?\.(java|kt|cs)$)",
    re.IGNORECASE,
)


class ListTestsArgs(BaseModel):
    path: str = Field(
        default="",
        description="A source file ('src/auth/login.py') or directory ('src/auth') to find tests "
        "for. Empty lists tests across the whole repository.",
    )


class ListTestsTool(Tool):
    name = "list_tests"
    description = (
        "List the test files related to a source file or directory (by naming convention and "
        "location). Use it to check whether a change is covered by tests. Returns paths only; "
        "use read_file to look inside one."
    )
    args_model = ListTestsArgs
    max_output_chars = 4_000

    def __init__(self, snapshot: RepoSnapshot) -> None:
        self._snapshot = snapshot

    async def run(self, args: ListTestsArgs) -> str:
        target = validate_repo_path(args.path, allow_dir=True)
        tree = await self._snapshot.tree()
        tests = sorted(p for p in tree.paths if is_test_path(p))
        note = (
            " (GitHub truncated the file listing, so this may be incomplete)"
            if tree.truncated
            else ""
        )
        if not tests:
            return f"No test files found in the repository{note}."

        if not target:
            return _listing(f"{len(tests)} test file(s){note}", tests)

        related = sorted(
            (p for p in tests if _relevance(p, target) > 0),
            key=lambda p: (-_relevance(p, target), p),
        )
        if related:
            return _listing(f"{len(related)} test file(s) related to {target}{note}", related)

        # Nothing is named after the target or sits next to it. That does NOT mean it is
        # untested (many projects keep tests in one place under other names), so never say
        # "no tests": show what exists and point at the tool that can find references.
        return _listing(
            f"No test file is named after, or located next to, {target}. That does not mean it "
            f"is untested: use grep_repo to find tests that reference it. The repository has "
            f"{len(tests)} test file(s) in total{note}",
            tests,
        )


def _listing(title: str, paths: list[str]) -> str:
    shown = paths[:MAX_RESULTS]
    out = f"{title}:\n" + "\n".join(shown)
    if len(paths) > MAX_RESULTS:
        out += f"\n[{len(paths) - MAX_RESULTS} more not shown; pass a more specific path]"
    return out


_SOURCE_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rb", ".java", ".kt", ".cs",
    ".rs", ".php", ".swift", ".scala",
}  # fmt: skip
_TEST_SUPPORT_FILES = {"__init__.py", "conftest.py", "setup.py"}  # help tests, are not tests


def is_test_path(path: str) -> bool:
    """A test file by NAME (test_x.py, x.spec.ts ...) or a source file inside a test directory.
    Fixtures, certificates, READMEs and Makefiles inside tests/ are not test files."""
    pure = PurePosixPath(path)
    if _TEST_NAME.match(pure.name):
        return True
    in_test_dir = any(part.lower() in _TEST_DIRS for part in pure.parts[:-1])
    return (
        in_test_dir
        and pure.suffix.lower() in _SOURCE_SUFFIXES
        and pure.name.lower() not in _TEST_SUPPORT_FILES
    )


def _relevance(test_path: str, target: str) -> int:
    """3: the test's name contains the source file's name (auth.py -> test_auth.py).
    2: the test lives under, or next to, the target's directory. 0: unrelated."""
    target_path, test = PurePosixPath(target), PurePosixPath(test_path)
    stem = target_path.stem.lower()
    if stem and len(stem) > 1 and stem in test.name.lower():
        return 3
    target_dir = str(target_path) if "." not in target_path.name else str(target_path.parent)
    if target_dir in ("", "."):
        return 0
    if test_path.startswith(target_dir + "/") or target_dir.split("/")[-1] in test.parts[:-1]:
        return 2
    return 0
