import asyncio

import structlog

from app.schemas.diff import DiffLine, FileDiff, RankedFile
from app.tools.snapshot import RepoSnapshot

logger = structlog.get_logger()


async def add_surrounding_context(
    ranked: list[RankedFile],
    snapshot: RepoSnapshot,
    *,
    lines: int,
    max_files: int,
    concurrency: int = 4,
) -> int:
    """Give every changed hunk some of the code around it, read from the full file at the PR's
    head commit. The diff itself only carries 3 lines of context, which is often not enough to
    see, say, which function a change sits in. Returns how many files got extra context.

    Riskiest files first, capped at max_files (each file costs one GitHub request). Failure
    is never fatal: a file we cannot read just keeps its plain diff context.
    """
    targets = [
        r.file
        for r in ranked
        if r.file.hunks and r.file.status != "deleted" and not r.file.is_binary
    ][:max_files]
    gate = asyncio.Semaphore(concurrency)

    async def one(file: FileDiff) -> int:
        async with gate:
            try:
                text = await snapshot.read_text(file.path)
            except Exception:
                logger.warning("surrounding_context_unavailable", path=file.path, exc_info=True)
                return 0
        if text is None:
            return 0
        file_lines = text.splitlines()
        if file_lines and file_lines[-1] == "":
            file_lines.pop()
        attach_context(file, file_lines, lines)
        return 1

    return sum(await asyncio.gather(*(one(f) for f in targets)))


def attach_context(file: FileDiff, file_lines: list[str], n: int) -> None:
    """Fill hunk.before_context / after_context with up to n lines each, never overlapping the
    neighbouring hunk and never past the ends of the file."""
    total = len(file_lines)
    hunks = sorted(file.hunks, key=lambda h: h.new_start)

    def span(h) -> tuple[int, int]:
        # a pure deletion has new_count 0 and new_start is the line BEFORE the removal
        if h.new_count == 0:
            return h.new_start + 1, h.new_start
        return h.new_start, h.new_start + h.new_count - 1

    spans = [span(h) for h in hunks]

    def surrounding(numbers: range) -> list[DiffLine]:
        return [
            DiffLine(kind="surrounding", content=file_lines[k - 1], new_line=k)
            for k in numbers
            if 1 <= k <= total
        ]

    shown_until = 0  # the last file line already shown, as part of a hunk or its context
    for i, hunk in enumerate(hunks):
        first, last = spans[i]
        next_first = spans[i + 1][0] if i + 1 < len(hunks) else total + 1
        # "before" starts after whatever the previous hunk already showed, so code in the gap
        # between two nearby hunks appears exactly once.
        hunk.before_context = surrounding(range(max(shown_until + 1, first - n), first))
        hunk.after_context = surrounding(range(last + 1, min(next_first - 1, last + n) + 1))
        shown_until = hunk.after_context[-1].new_line if hunk.after_context else last
