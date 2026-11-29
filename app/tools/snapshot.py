import asyncio
import io
import tarfile
from dataclasses import dataclass

from app.clients.github_client import FileTooLargeError
from app.services.file_filter import FilterConfig, ignored_path_reason
from app.tools.errors import ToolError
from app.tools.source import RepoSource, TreeListing


@dataclass(frozen=True)
class SnapshotLimits:
    max_file_bytes: int = 300_000  # read_file refuses bigger files
    archive_max_bytes: int = 40_000_000  # grep gives up on repositories bigger than this
    archive_member_max_bytes: int = 1_000_000  # single files bigger than this are not searched
    archive_text_max_bytes: int = 60_000_000  # total text kept in memory for searching


class RepoSnapshot:
    """One repository at ONE commit (the PR's head SHA), with caching so a review never
    fetches the same thing twice. Everything the tools can see comes through here; there is
    no filesystem access and no shell anywhere in the tool path."""

    def __init__(
        self,
        source: RepoSource,
        limits: SnapshotLimits | None = None,
        filter_config: FilterConfig | None = None,
    ) -> None:
        self._source = source
        self._limits = limits or SnapshotLimits()
        self._filter = filter_config or FilterConfig()
        self._files: dict[str, str | None] = {}  # path -> text (None = does not exist)
        self._tree: TreeListing | None = None
        self._archive: dict[str, str] | None = None
        self._archive_lock = asyncio.Lock()

    async def read_text(self, path: str) -> str | None:
        """The file's text, None if it does not exist at this commit."""
        if path in self._files:
            return self._files[path]
        try:
            data = await self._source.get_file(path, self._limits.max_file_bytes)
        except FileTooLargeError:
            raise ToolError(
                f"{path} is too large to read (over {self._limits.max_file_bytes} bytes). "
                "Use grep_repo to find the part you need."
            ) from None
        if data is not None and _looks_binary(data):
            raise ToolError(f"{path} is a binary file")
        text = None if data is None else data.decode("utf-8", errors="replace")
        self._files[path] = text
        return text

    async def tree(self) -> TreeListing:
        if self._tree is None:
            self._tree = await self._source.get_tree()
        return self._tree

    async def archive_files(self) -> dict[str, str]:
        """Every searchable text file in the repository, loaded ONCE (one download)."""
        async with self._archive_lock:
            if self._archive is None:
                data = await self._source.get_archive(self._limits.archive_max_bytes)
                if data is None:
                    raise ToolError(
                        "this repository is too large to search. Use read_file on specific "
                        "paths instead."
                    )
                # parsing a big archive is CPU work: keep it off the event loop
                self._archive = await asyncio.to_thread(self._parse_archive, data)
            return self._archive

    def _parse_archive(self, data: bytes) -> dict[str, str]:
        files: dict[str, str] = {}
        kept_bytes = 0
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                for member in tar:
                    # Only regular files; symlinks, devices etc. are skipped. Nothing is ever
                    # extracted to disk, so member names cannot write anywhere.
                    if not member.isfile() or member.size > self._limits.archive_member_max_bytes:
                        continue
                    _, _, path = member.name.partition("/")  # drop the "owner-repo-sha/" prefix
                    if not path or ignored_path_reason(path, self._filter):
                        continue
                    if kept_bytes + member.size > self._limits.archive_text_max_bytes:
                        break  # bound memory, whatever the archive contains
                    handle = tar.extractfile(member)
                    raw = handle.read() if handle else b""
                    if _looks_binary(raw):
                        continue
                    kept_bytes += len(raw)
                    files[path] = raw.decode("utf-8", errors="replace")
        except (tarfile.TarError, EOFError, OSError) as exc:
            raise ToolError("could not read the repository archive") from exc
        return files


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8000]
