from dataclasses import dataclass
from typing import Protocol

from app.clients.github_client import GitHubClient


@dataclass(frozen=True)
class TreeListing:
    paths: list[str]  # every file (blob) path in the repository at the commit
    truncated: bool  # GitHub cuts huge trees short; the list may be incomplete


class RepoSource(Protocol):
    """Where repository content comes from. Always ONE repository at ONE commit."""

    async def get_file(self, path: str, max_bytes: int) -> bytes | None:
        """The file's bytes, or None if there is no such file at this commit."""

    async def get_tree(self) -> TreeListing: ...

    async def get_archive(self, max_bytes: int) -> bytes | None:
        """The whole repository as a .tar.gz, or None if it is bigger than max_bytes."""


class GitHubRepoSource:
    """The production RepoSource: GitHub's REST API, pinned to the PR's head SHA."""

    def __init__(self, github: GitHubClient, repo: str, sha: str, installation_id: int) -> None:
        self._github, self._repo, self._sha, self._installation = github, repo, sha, installation_id

    async def get_file(self, path: str, max_bytes: int) -> bytes | None:
        return await self._github.get_file_bytes(
            self._repo, path, self._sha, self._installation, max_bytes=max_bytes
        )

    async def get_tree(self) -> TreeListing:
        paths, truncated = await self._github.get_tree(self._repo, self._sha, self._installation)
        return TreeListing(paths, truncated)

    async def get_archive(self, max_bytes: int) -> bytes | None:
        return await self._github.download_archive(
            self._repo, self._sha, self._installation, max_bytes=max_bytes
        )
