import pytest

from app.services.diff_parser import parse_diff
from app.services.file_filter import FilterConfig, filter_files, skip_reason
from tests import sample_diffs as d


def one(path: str, lines: int = 3):
    return parse_diff(d.added_file(path, lines))[0]


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("package-lock.json", "lockfile"),
        ("web/yarn.lock", "lockfile"),
        ("poetry.lock", "lockfile"),
        ("go.sum", "lockfile"),
        ("static/app.min.js", "minified"),
        ("static/app.css.map", "minified"),
        ("vendor/lib/util.py", "vendor_dir"),
        ("web/node_modules/x/index.js", "vendor_dir"),
        ("api/service_pb2.py", "generated"),
        ("api/service.pb.go", "generated"),
        ("assets/logo.png", "binary"),
        ("fonts/a.woff2", "binary"),
        ("Vendor/Lib/x.py", "vendor_dir"),  # case-insensitive
    ],
)
def test_default_skips(path, reason):
    assert skip_reason(one(path), FilterConfig()) == reason


@pytest.mark.parametrize("path", ["app/main.py", "src/vendored_utils.py", "README.md"])
def test_normal_files_are_kept(path):
    assert skip_reason(one(path), FilterConfig()) is None


def test_binary_flag_from_diff_is_enough():
    (file,) = parse_diff(d.BINARY)
    assert skip_reason(file, FilterConfig()) == "binary"


def test_deleted_files_are_skipped():
    (file,) = parse_diff(d.DELETED)
    assert skip_reason(file, FilterConfig()) == "deleted"


def test_pure_rename_is_skipped_as_no_content_changes():
    (file,) = parse_diff(d.PURE_RENAME)
    assert skip_reason(file, FilterConfig()) == "no_content_changes"


def test_renamed_file_with_edits_is_kept():
    (file,) = parse_diff(d.RENAMED_WITH_EDIT)
    assert skip_reason(file, FilterConfig()) is None


def test_very_large_file_is_skipped():
    big = one("app/big.py", lines=51)
    assert skip_reason(big, FilterConfig(max_changed_lines=50)) == "too_large"
    assert skip_reason(one("app/ok.py", lines=50), FilterConfig(max_changed_lines=50)) is None


def test_user_configured_globs():
    config = FilterConfig(extra_globs=["docs/*", "*.svg"])
    assert skip_reason(one("docs/guide/intro.md"), config) == "ignored_by_config"
    assert skip_reason(one("img/logo.svg"), config) == "ignored_by_config"
    assert skip_reason(one("app/main.py"), config) is None


def test_filter_files_splits_kept_and_skipped_with_reasons():
    files = parse_diff(d.MULTI_FILE)
    kept, skipped = filter_files(files, FilterConfig())
    assert [f.path for f in kept] == ["app/auth.py", "new_name.py", "new.py"]
    assert {(s.path, s.reason) for s in skipped} == {("old.py", "deleted"), ("logo.png", "binary")}
