"""A fake repository (one commit's worth of files) standing in for the GitHub API."""

import io
import tarfile

from app.clients.github_client import FileTooLargeError
from app.tools.source import TreeListing


def make_archive(files: dict[str, str | bytes], top: str = "octo-repo-abc123") -> bytes:
    """A .tar.gz shaped like GitHub's: everything under one 'owner-repo-sha/' directory. Also
    contains a directory entry and a symlink, which must be ignored."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        directory = tarfile.TarInfo(top)
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
        link = tarfile.TarInfo(f"{top}/a-symlink")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
        for path, content in files.items():
            data = content.encode() if isinstance(content, str) else content
            info = tarfile.TarInfo(f"{top}/{path}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class FakeRepoSource:
    """Implements RepoSource over a dict. Records every request so a test can prove that
    something (e.g. a path-traversal attempt) never reached the 'GitHub API'."""

    def __init__(
        self,
        files: dict[str, str | bytes],
        *,
        tree_truncated: bool = False,
        archive_too_large: bool = False,
        error: Exception | None = None,
    ) -> None:
        self.files = files
        self._tree_truncated = tree_truncated
        self._archive_too_large = archive_too_large
        self._error = error
        self.calls: list[tuple] = []

    async def get_file(self, path: str, max_bytes: int) -> bytes | None:
        self.calls.append(("get_file", path))
        if self._error:
            raise self._error
        content = self.files.get(path)
        if content is None:
            return None
        data = content.encode() if isinstance(content, str) else content
        if len(data) > max_bytes:
            raise FileTooLargeError(f"{path} too large")
        return data

    async def get_tree(self) -> TreeListing:
        self.calls.append(("get_tree",))
        if self._error:
            raise self._error
        return TreeListing(sorted(self.files), self._tree_truncated)

    async def get_archive(self, max_bytes: int) -> bytes | None:
        self.calls.append(("get_archive",))
        if self._error:
            raise self._error
        return None if self._archive_too_large else make_archive(self.files)
