from dataclasses import dataclass

from app.schemas.diff import FileDiff
from app.schemas.review import ReviewComment


@dataclass(frozen=True)
class MappedComment:
    """A comment that GitHub will accept: its file and line are really in the diff."""

    comment: ReviewComment
    path: str  # the exact path as it appears in the diff
    line: int  # new-file line to attach to (RIGHT side)
    position: int  # the same spot as a legacy diff position (kept for the record)
    original_line: int | None = None  # set when we had to move the comment

    @property
    def relocated(self) -> bool:
        return self.original_line is not None


@dataclass(frozen=True)
class DroppedComment:
    comment: ReviewComment
    reason: str  # file_not_in_diff | line_not_in_diff


class PositionMapper:
    """Check every LLM comment against the real diff, because the model can hallucinate
    files and line numbers, and GitHub rejects the WHOLE review if one inline comment
    points outside the diff.

    - line is in the diff (added or unchanged context line) -> accepted as is
    - line is just outside the diff                         -> moved to the nearest
      commentable line within `max_distance` lines (the usual "off by one or two" mistake)
    - anything else                                         -> dropped, with a reason
    """

    def __init__(self, files: list[FileDiff], max_distance: int = 3) -> None:
        self._max_distance = max_distance
        # path -> {new_line: (is_added_line, position)}: every line GitHub lets us comment on
        self._commentable: dict[str, dict[int, tuple[bool, int]]] = {}
        for file in files:
            lines: dict[int, tuple[bool, int]] = {}
            for hunk in file.hunks:
                for line in hunk.lines:
                    if line.kind in ("added", "context") and line.new_line is not None:
                        lines[line.new_line] = (line.kind == "added", line.position)
            self._commentable[file.path] = lines

    def map(self, comment: ReviewComment) -> MappedComment | DroppedComment:
        path = self._resolve_path(comment.file)
        if path is None:
            return DroppedComment(comment, "file_not_in_diff")

        lines = self._commentable[path]
        if comment.line in lines:
            return MappedComment(comment, path, comment.line, lines[comment.line][1])

        # Not commentable: look for the closest line that is. Ties: prefer an added line
        # over a context line, then the earlier line.
        nearby = [
            (abs(n - comment.line), 0 if is_added else 1, n)
            for n, (is_added, _) in lines.items()
            if abs(n - comment.line) <= self._max_distance
        ]
        if not nearby:
            return DroppedComment(comment, "line_not_in_diff")
        _, _, new_line = min(nearby)
        return MappedComment(
            comment, path, new_line, lines[new_line][1], original_line=comment.line
        )

    def _resolve_path(self, given: str) -> str | None:
        given = given.removeprefix("./")
        if given in self._commentable:
            return given
        # The model sometimes shortens a path ("auth.py" for "app/auth.py"). Accept that
        # only when it is unambiguous.
        matches = [p for p in self._commentable if p.endswith("/" + given)]
        return matches[0] if len(matches) == 1 else None
