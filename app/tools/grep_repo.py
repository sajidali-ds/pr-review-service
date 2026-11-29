import asyncio
import time

import regex
from pydantic import BaseModel, Field

from app.tools.base import Tool
from app.tools.errors import ToolError
from app.tools.paths import validate_repo_path
from app.tools.snapshot import RepoSnapshot

MAX_MATCHES = 40
MAX_LINE_CHARS = 200
SEARCH_SECONDS = 8.0  # the whole search stops here, with whatever it found
PER_LINE_TIMEOUT = 0.05  # one regex evaluation may not take longer than this


class GrepArgs(BaseModel):
    pattern: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "Regular expression to search for (Python syntax), e.g. 'def login\\(' or 'API_KEY'."
        ),
    )
    path_prefix: str | None = Field(
        default=None, description="Only search files under this directory, e.g. 'src/auth'."
    )
    ignore_case: bool = Field(default=False, description="Match upper and lower case alike.")


class GrepRepoTool(Tool):
    name = "grep_repo"
    description = (
        "Search every text file of the repository (as of the pull request's final commit) for a "
        "regular expression. Returns 'path:line: text' for each match. Use it to find where a "
        "function is defined or used, or whether something similar already exists."
    )
    args_model = GrepArgs
    max_output_chars = 8_000
    timeout_seconds = 30.0  # includes the one-off archive download

    def __init__(self, snapshot: RepoSnapshot) -> None:
        self._snapshot = snapshot

    async def run(self, args: GrepArgs) -> str:
        try:
            # The `regex` module can abort a match that takes too long. Python's built-in `re`
            # cannot, so a pattern like (a|aa)+$ would hang the worker.
            compiled = regex.compile(args.pattern, regex.IGNORECASE if args.ignore_case else 0)
        except regex.error as exc:
            raise ToolError(f"invalid regular expression: {exc}") from None
        prefix = validate_repo_path(args.path_prefix, allow_dir=True) if args.path_prefix else ""

        files = await self._snapshot.archive_files()
        matches, searched, stopped_early, more = await asyncio.to_thread(
            _search, files, compiled, prefix
        )
        if not matches:
            note = " (search stopped early: too slow)" if stopped_early else ""
            return f"No matches for {args.pattern!r} in {searched} files{note}."
        out = "\n".join(matches)
        if more:
            out += (
                f"\n[more matches exist; showing the first {MAX_MATCHES}. "
                "Narrow the pattern or use path_prefix]"
            )
        if stopped_early:
            out += "\n[search stopped early: results may be incomplete]"
        return out


def _search(files: dict[str, str], compiled, prefix: str) -> tuple[list[str], int, bool, bool]:
    deadline = time.monotonic() + SEARCH_SECONDS
    matches: list[str] = []
    searched = 0
    for path in sorted(files):
        if prefix and not (path == prefix or path.startswith(prefix + "/")):
            continue
        if time.monotonic() > deadline:
            return matches, searched, True, False
        searched += 1
        for number, line in enumerate(files[path].split("\n"), start=1):
            try:
                found = compiled.search(line, timeout=PER_LINE_TIMEOUT)
            except TimeoutError:
                raise ToolError(
                    "this pattern is too expensive to evaluate (catastrophic backtracking). "
                    "Use a simpler pattern."
                ) from None
            if found:
                if len(matches) >= MAX_MATCHES:
                    return matches, searched, False, True
                shown = line.strip()
                if len(shown) > MAX_LINE_CHARS:
                    shown = shown[:MAX_LINE_CHARS] + "..."
                matches.append(f"{path}:{number}: {shown}")
    return matches, searched, False, False
