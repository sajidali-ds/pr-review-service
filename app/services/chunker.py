from app.schemas.diff import Chunk, DiffLine, DiffPiece, FileDiff, Hunk, RankedFile
from app.services.token_counter import TokenCounter

MIN_BUDGET = 200


class DiffChunker:
    """Pack ranked files into chunks that each fit a token budget.

    Rules:
    1. A hunk is the smallest unit. A whole hunk always stays together in one chunk.
    2. Files stay in risk order, so the riskiest code lands in the first chunks.
    3. Only a hunk that is bigger than the whole budget is split. Each slice then repeats
       the last `context_lines` lines of the previous slice so the model keeps its bearings.
    """

    def __init__(
        self,
        counter: TokenCounter,
        max_tokens: int,
        context_lines: int = 3,
        max_line_chars: int = 400,
    ) -> None:
        if max_tokens < MIN_BUDGET:
            raise ValueError(f"max_tokens must be at least {MIN_BUDGET}")
        self._counter = counter
        self._max_tokens = max_tokens
        self._context_lines = context_lines
        self._max_line_chars = max_line_chars

    def chunk(self, ranked: list[RankedFile]) -> list[Chunk]:
        pieces: list[DiffPiece] = []
        for ranked_file in ranked:
            for hunk in ranked_file.file.hunks:
                pieces.extend(self._pieces_for_hunk(ranked_file.file, hunk))
        return self._pack(pieces)

    # --- hunk -> pieces ---

    def _pieces_for_hunk(self, file: FileDiff, hunk: Hunk) -> list[DiffPiece]:
        changed = [line for line in hunk.lines if line.kind != "meta"]
        lines = [*hunk.before_context, *changed, *hunk.after_context]
        if not changed:
            return []
        whole = self._make_piece(file.path, hunk, lines, part=(1, 1))
        if whole.tokens <= self._max_tokens:
            return [whole]
        return self._split(file.path, hunk, lines)

    def _split(self, path: str, hunk: Hunk, lines: list[DiffLine]) -> list[DiffPiece]:
        # Room left for lines once the file/hunk header is paid for.
        overhead = self._counter.count(self._header(path, hunk, (99, 99)) + "\n")
        limit = self._max_tokens - overhead
        costs = [self._counter.count(self._render_line(line) + "\n") for line in lines]

        windows: list[tuple[int, int]] = []
        start = 0
        while start < len(lines):
            end, used = start, 0
            while end < len(lines) and (end == start or used + costs[end] <= limit):
                used += costs[end]
                end += 1  # always take at least one line so we make progress
            windows.append((start, end))
            if end >= len(lines):
                break
            start = max(end - self._context_lines, start + 1)  # overlap, but always move forward

        return [
            self._make_piece(path, hunk, lines[s:e], part=(i, len(windows)))
            for i, (s, e) in enumerate(windows, start=1)
        ]

    # --- rendering ---

    def _header(self, path: str, hunk: Hunk, part: tuple[int, int]) -> str:
        suffix = f" [part {part[0]}/{part[1]}]" if part[1] > 1 else ""
        return f"=== {path} ===\n{hunk.header}{suffix}"

    def _render_line(self, line: DiffLine) -> str:
        text = line.content
        if len(text) > self._max_line_chars:
            text = text[: self._max_line_chars] + " ...[line truncated]"
        marker = {"added": "+", "removed": "-", "surrounding": "~"}.get(line.kind, " ")
        # New-file line numbers are printed so the model can cite them without doing
        # arithmetic on @@ headers. Removed lines have no new-file number.
        number = f"{line.new_line:>5}" if line.new_line is not None else "     "
        return f"{number} {marker} {text}"

    def _make_piece(
        self, path: str, hunk: Hunk, lines: list[DiffLine], part: tuple[int, int]
    ) -> DiffPiece:
        body = "\n".join(self._render_line(line) for line in lines)
        text = f"{self._header(path, hunk, part)}\n{body}"
        new_numbers = [line.new_line for line in lines if line.new_line is not None]
        return DiffPiece(
            path=path,
            text=text,
            tokens=self._counter.count(text),
            new_start=min(new_numbers) if new_numbers else None,
            new_end=max(new_numbers) if new_numbers else None,
            part_index=part[0],
            part_count=part[1],
        )

    # --- pieces -> chunks ---

    def _pack(self, pieces: list[DiffPiece]) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[DiffPiece] = []
        used = 0
        for piece in pieces:
            if current and used + piece.tokens > self._max_tokens:
                chunks.append(Chunk(index=len(chunks), pieces=current))
                current, used = [], 0
            current.append(piece)
            used += piece.tokens
        if current:
            chunks.append(Chunk(index=len(chunks), pieces=current))
        return chunks
