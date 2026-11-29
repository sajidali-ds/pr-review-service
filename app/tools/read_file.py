from pydantic import BaseModel, Field

from app.tools.base import Tool
from app.tools.errors import ToolError
from app.tools.paths import validate_repo_path
from app.tools.snapshot import RepoSnapshot

DEFAULT_WINDOW = 200
MAX_WINDOW = 400
MAX_LINE_CHARS = 400


class ReadFileArgs(BaseModel):
    path: str = Field(
        description="File path relative to the repository root, e.g. 'src/auth/login.py'."
    )
    start: int = Field(default=1, ge=1, description="First line to return (1-based).")
    end: int | None = Field(
        default=None,
        ge=1,
        description=f"Last line to return, inclusive. Default: start + {DEFAULT_WINDOW - 1}. "
        f"At most {MAX_WINDOW} lines are returned per call.",
    )


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read lines of a file as it is in the pull request's final commit. Use it to see code "
        "that the diff does not show: a function that is called, a class definition, a config."
    )
    args_model = ReadFileArgs
    max_output_chars = 12_000

    def __init__(self, snapshot: RepoSnapshot) -> None:
        self._snapshot = snapshot

    async def run(self, args: ReadFileArgs) -> str:
        path = validate_repo_path(args.path)
        text = await self._snapshot.read_text(path)
        if text is None:
            raise ToolError(
                f"no file {path!r} at this commit (it may be misspelled, new, or a directory)"
            )
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        total = len(lines)
        if args.start > max(total, 1):
            raise ToolError(f"start ({args.start}) is beyond the end of the file ({total} lines)")
        end = args.end if args.end is not None else args.start + DEFAULT_WINDOW - 1
        if end < args.start:
            raise ToolError("end must not be smaller than start")
        end = min(end, args.start + MAX_WINDOW - 1, total)

        body = "\n".join(f"{n:>5} | {_clip(lines[n - 1])}" for n in range(args.start, end + 1))
        out = f"{path} (lines {args.start}-{end} of {total})\n{body}"
        if end < total:
            out += f"\n[{total - end} more lines below: call again with start={end + 1}]"
        return out


def _clip(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " ...[line cut]"
