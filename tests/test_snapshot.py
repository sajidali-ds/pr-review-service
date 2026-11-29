import io
import tarfile

import pytest

from app.tools.errors import ToolError
from app.tools.snapshot import RepoSnapshot, SnapshotLimits
from tests.fake_repo import FakeRepoSource, make_archive


async def test_files_are_fetched_once_and_cached():
    source = FakeRepoSource({"a.py": "x = 1\n"})
    snapshot = RepoSnapshot(source)
    assert await snapshot.read_text("a.py") == "x = 1\n"
    assert await snapshot.read_text("a.py") == "x = 1\n"
    assert source.calls == [("get_file", "a.py")]


async def test_a_missing_file_is_remembered_as_missing():
    source = FakeRepoSource({})
    snapshot = RepoSnapshot(source)
    assert await snapshot.read_text("nope.py") is None
    assert await snapshot.read_text("nope.py") is None
    assert len(source.calls) == 1


async def test_oversized_file_gives_a_helpful_error():
    snapshot = RepoSnapshot(
        FakeRepoSource({"big.txt": "x" * 100}), SnapshotLimits(max_file_bytes=50)
    )
    with pytest.raises(ToolError, match="too large to read.*grep_repo"):
        await snapshot.read_text("big.txt")


async def test_binary_file_is_refused():
    snapshot = RepoSnapshot(FakeRepoSource({"logo.bin": b"\x89PNG\x00\x01\x02"}))
    with pytest.raises(ToolError, match="binary"):
        await snapshot.read_text("logo.bin")


async def test_invalid_utf8_is_decoded_with_replacement_not_a_crash():
    snapshot = RepoSnapshot(FakeRepoSource({"a.txt": b"caf\xe9 ok"}))
    assert "caf" in await snapshot.read_text("a.txt")


async def test_tree_is_fetched_once():
    source = FakeRepoSource({"a.py": "", "b.py": ""}, tree_truncated=True)
    snapshot = RepoSnapshot(source)
    tree = await snapshot.tree()
    await snapshot.tree()
    assert tree.paths == ["a.py", "b.py"] and tree.truncated
    assert source.calls == [("get_tree",)]


# ---------- the archive (what grep searches) ----------


async def test_archive_is_downloaded_once_and_top_directory_is_stripped():
    source = FakeRepoSource({"src/app.py": "print(1)", "README.md": "# hi"})
    snapshot = RepoSnapshot(source)
    files = await snapshot.archive_files()
    await snapshot.archive_files()
    assert set(files) == {"src/app.py", "README.md"}
    assert source.calls == [("get_archive",)]


async def test_archive_skips_vendor_lockfiles_minified_and_binary_files():
    files = {
        "src/app.py": "keep me",
        "vendor/lib.py": "vendored",
        "node_modules/x/index.js": "dep",
        "package-lock.json": "{}",
        "static/app.min.js": "minified",
        "logo.png": "png",
        "data.bin": b"\x00\x01binary",
    }
    found = await RepoSnapshot(FakeRepoSource(files)).archive_files()
    assert set(found) == {"src/app.py"}


async def test_archive_skips_symlinks_and_directories_and_never_touches_the_disk():
    # make_archive adds a symlink pointing at /etc/passwd and a directory entry
    found = await RepoSnapshot(FakeRepoSource({"a.py": "x"})).archive_files()
    assert set(found) == {"a.py"}


async def test_archive_skips_members_over_the_size_limit():
    limits = SnapshotLimits(archive_member_max_bytes=10)
    found = await RepoSnapshot(
        FakeRepoSource({"small.py": "x" * 5, "big.py": "x" * 50}), limits
    ).archive_files()
    assert set(found) == {"small.py"}


async def test_archive_stops_keeping_text_beyond_the_total_memory_cap():
    limits = SnapshotLimits(archive_text_max_bytes=25)
    files = {f"f{i}.py": "x" * 10 for i in range(5)}
    found = await RepoSnapshot(FakeRepoSource(files), limits).archive_files()
    assert sum(len(t) for t in found.values()) <= 25


async def test_a_repository_too_large_to_download_gives_a_helpful_error():
    snapshot = RepoSnapshot(FakeRepoSource({"a.py": "x"}, archive_too_large=True))
    with pytest.raises(ToolError, match="too large to search.*read_file"):
        await snapshot.archive_files()


async def test_a_corrupt_archive_is_a_tool_error_not_a_crash():
    class Corrupt(FakeRepoSource):
        async def get_archive(self, max_bytes):
            return b"this is not a tarball"

    with pytest.raises(ToolError, match="could not read"):
        await RepoSnapshot(Corrupt({})).archive_files()


def test_make_archive_really_contains_the_traps():
    with tarfile.open(fileobj=io.BytesIO(make_archive({"a.py": "x"})), mode="r:gz") as tar:
        kinds = {
            m.name.split("/")[-1]: ("link" if m.issym() else "dir" if m.isdir() else "file")
            for m in tar
        }
    assert kinds["a-symlink"] == "link" and kinds["a.py"] == "file"
