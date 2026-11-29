"""A RepoSource (the interface the agent's tools read from) backed by a folder on disk,
so the tools work offline: same code path as production, different source."""

import io
import tarfile
from pathlib import Path

from app.clients.github_client import FileTooLargeError
from app.tools.source import TreeListing
from evals.diffing import list_files


class LocalRepoSource:
    def __init__(self, root: Path) -> None:
        self._files = list_files(root)  # one repository at one "commit": read once

    async def get_file(self, path: str, max_bytes: int) -> bytes | None:
        data = self._files.get(path)
        if data is None:
            return None
        if len(data) > max_bytes:
            raise FileTooLargeError(f"{path} too large")
        return data

    async def get_tree(self) -> TreeListing:
        return TreeListing(sorted(self._files), False)

    async def get_archive(self, max_bytes: int) -> bytes | None:
        if sum(len(d) for d in self._files.values()) > max_bytes:
            return None
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for path, data in self._files.items():
                info = tarfile.TarInfo(f"eval-head/{path}")  # GitHub puts one top directory
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return buffer.getvalue()
