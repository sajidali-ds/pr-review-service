from typing import Literal

from pydantic import BaseModel, Field

# "surrounding" = unchanged code OUTSIDE the diff, shown for understanding only (never commentable)
LineKind = Literal["context", "added", "removed", "meta", "surrounding"]
FileStatus = Literal["added", "modified", "deleted", "renamed"]
Side = Literal["RIGHT", "LEFT"]  # RIGHT = new version of the file, LEFT = old version


class DiffLine(BaseModel):
    kind: LineKind
    content: str  # the text without the leading '+', '-' or ' '
    old_line: int | None = None  # line number in the old file (context + removed lines)
    new_line: int | None = None  # line number in the new file (context + added lines)
    # GitHub's legacy "position": counts lines below the file's first @@ line
    # (first line under it is 1; later @@ lines and "\ No newline" lines also count).
    position: int | None = None  # None for lines that are not in the diff


class Hunk(BaseModel):
    header: str  # the full '@@ -a,b +c,d @@ section' line
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    position: int  # position of the @@ line itself
    lines: list[DiffLine] = Field(default_factory=list)
    # unchanged code just above/below the hunk, read from the full file (see context_builder)
    before_context: list[DiffLine] = Field(default_factory=list)
    after_context: list[DiffLine] = Field(default_factory=list)


class FileDiff(BaseModel):
    path: str  # the new path (for deleted files: the old path)
    old_path: str | None = None  # only set for renames
    status: FileStatus = "modified"
    is_binary: bool = False
    hunks: list[Hunk] = Field(default_factory=list)

    @property
    def additions(self) -> int:
        return sum(1 for h in self.hunks for line in h.lines if line.kind == "added")

    @property
    def deletions(self) -> int:
        return sum(1 for h in self.hunks for line in h.lines if line.kind == "removed")

    @property
    def changed_lines(self) -> int:
        return self.additions + self.deletions

    def position_for(self, line: int, side: Side = "RIGHT") -> int | None:
        """Where does this file line live in the diff? None means "not in the diff",
        i.e. GitHub would reject an inline comment there."""
        for hunk in self.hunks:
            for diff_line in hunk.lines:
                if side == "RIGHT" and diff_line.kind in ("added", "context"):
                    if diff_line.new_line == line:
                        return diff_line.position
                if side == "LEFT" and diff_line.kind in ("removed", "context"):
                    if diff_line.old_line == line:
                        return diff_line.position
        return None


class RankedFile(BaseModel):
    file: FileDiff
    score: int
    reasons: list[str]


class SkippedFile(BaseModel):
    path: str
    reason: str


class DiffPiece(BaseModel):
    """A hunk (or, for an oversized hunk, a slice of one) rendered as prompt text."""

    path: str
    text: str
    tokens: int
    new_start: int | None  # first/last new-file line number shown (None: only removed lines)
    new_end: int | None
    part_index: int = 1
    part_count: int = 1


class Chunk(BaseModel):
    index: int
    pieces: list[DiffPiece]

    @property
    def tokens(self) -> int:
        return sum(p.tokens for p in self.pieces)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pieces)


class ReviewInput(BaseModel):
    ranked: list[RankedFile]
    skipped: list[SkippedFile]
    missing_from_diff: list[str]  # in the files API but absent from the diff (truncated diff?)
    chunks: list[Chunk]
