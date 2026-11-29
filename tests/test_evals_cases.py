"""Dataset side of the harness: diffs, loading, bug injection."""

# ruff: noqa: E501  (the parametrized snippets below are easier to read on one line)

import json
from pathlib import Path

import pytest

from app.services.diff_parser import parse_diff
from evals import dataset
from evals.diffing import changed_ranges, list_files, make_diff
from evals.inject import REGISTRY, apply_site, find_candidates, inject_cases
from tests.evals_support import make_case, numbered

SAMPLE = Path(__file__).resolve().parent.parent / "evals" / "sample_repo"
BUG_MUTATORS = [n for n, v in REGISTRY.items() if not v[3]]


# ---------- diffs ----------


def test_generated_diff_parses_with_the_production_parser():
    base = {"a.py": numbered(20).encode(), "old.py": b"x = 1\n"}
    head = {"a.py": numbered(20, {10: "CHANGED"}).encode(), "new.py": b"y = 2\nz = 3\n"}
    files = {f.path: f for f in parse_diff(make_diff(base, head))}

    assert files["a.py"].status == "modified" and files["a.py"].additions == 1
    assert files["new.py"].status == "added" and files["new.py"].additions == 2
    assert files["old.py"].status == "deleted" and files["old.py"].deletions == 1
    assert files["a.py"].position_for(10) is not None  # the changed line is commentable


def test_binary_and_unchanged_files_are_left_out_of_the_diff():
    base = {"img.png": b"\x00\x01", "same.py": b"a\n"}
    head = {"img.png": b"\x00\x02", "same.py": b"a\n"}
    assert make_diff(base, head) == ""


def test_changed_ranges_for_replace_insert_and_delete():
    assert changed_ranges("a\nb\nc\n", "a\nB\nc\n") == [(2, 2)]
    assert changed_ranges("a\nb\n", "a\nb\nnew\n") == [(3, 3)]
    # a deletion has no new line: reported as the line before and the line after the gap
    assert changed_ranges("a\nb\nc\nd\n", "a\nb\nd\n") == [(2, 3)]


# ---------- loading ----------


def test_a_case_loads_with_hashes_and_no_problems(tmp_path):
    case = make_case(tmp_path, "c1")
    assert case.repo_dir is not None and not case.is_clean
    assert len(case.content_hash) == 16 and case.id == "c1"


def test_changing_the_repo_or_the_labels_changes_the_right_hash(tmp_path):
    case = make_case(tmp_path, "c1")
    (case.path / "repo" / "app" / "a.py").write_text("different\n" * 30)
    changed = dataset.load_case(case.path)
    assert changed.content_hash != case.content_hash and changed.labels_hash == case.labels_hash

    labels = json.loads((case.path / "labels.json").read_text())
    labels["issues"][0]["description"] = "reworded"
    (case.path / "labels.json").write_text(json.dumps(labels))
    relabelled = dataset.load_case(case.path)
    assert relabelled.labels_hash != changed.labels_hash
    assert relabelled.content_hash == changed.content_hash


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda i: i.update(file="app/other.py"), "not changed by the diff"),
        (lambda i: i.update(end_line=999), "past the end"),
    ],
)
def test_bad_labels_are_reported_with_the_reason(tmp_path, edit, expected):
    case = make_case(tmp_path, "c1")
    labels = json.loads((case.path / "labels.json").read_text())
    edit(labels["issues"][0])
    (case.path / "labels.json").write_text(json.dumps(labels))
    with pytest.raises(dataset.DatasetError, match=expected):
        dataset.load_case(case.path)


def test_missing_labels_file_and_unknown_case_ids_are_errors(tmp_path):
    case = make_case(tmp_path, "c1")
    with pytest.raises(dataset.DatasetError, match="unknown case ids: nope"):
        dataset.load_cases(tmp_path / "cases", only=["nope"])
    (case.path / "labels.json").unlink()
    with pytest.raises(dataset.DatasetError, match="labels.json is missing"):
        dataset.load_cases(tmp_path / "cases")


def test_a_case_can_be_given_as_base_and_repo_without_a_diff_file(tmp_path):
    case = make_case(tmp_path, "c1")
    (case.path / "base" / "app").mkdir(parents=True)
    (case.path / "base" / "app" / "a.py").write_text(numbered(30))
    (case.path / "change.diff").unlink()
    again = dataset.load_case(case.path)
    assert "+line 12 NEW" in again.diff_text


# ---------- injection ----------


def _apply(name: str, source: str) -> str:
    import ast

    tree, lines = ast.parse(source), source.encode().split(b"\n")
    sites = sorted(REGISTRY[name][0](tree, lines), key=lambda s: (s.line, s.col))
    assert sites, f"{name} found nothing"
    return apply_site(source, sites[0])


@pytest.mark.parametrize(
    ("name", "source", "expect_in", "expect_not_in"),
    [
        ("missing_await", "async def f(c):\n    x = await c.get()\n    return x\n", "x = c.get()", "await"),
        ("off_by_one_range", "for i in range(n):\n    pass\n", "range(n + 1)", None),
        ("flip_comparison", "if a < b:\n    pass\n", "a <= b", None),
        ("bool_op_swap", "if a and b:\n    pass\n", "a or b", " and "),
        ("integer_division", "x = total / count\n", "total // count", None),
        ("disable_tls_verify", "r = requests.get(url, timeout=5)\n", "timeout=5, verify=False)", None),
        ("hardcoded_secret", 'k = os.getenv("API_KEY")\n', "sk_live_", "getenv"),
        ("swallow_exception", "try:\n    f()\nexcept E:\n    raise\n", "except E:\n    pass", "raise"),
        ("sql_string_format", 'c.execute("SELECT 1 WHERE a = ? AND b = ?", (x, y.z))\n',
         "f\"SELECT 1 WHERE a = '{x}' AND b = '{y.z}'\"", "?"),
        ("remove_guard_clause", "def f(x):\n    if x is None:\n        return 1\n    return 2\n",
         "def f(x):\n    return 2\n", "x is None"),
    ],
)  # fmt: skip
def test_each_mutator_makes_the_documented_edit(name, source, expect_in, expect_not_in):
    import ast

    new = _apply(name, source)
    ast.parse(new)  # still valid Python
    assert expect_in in new
    if expect_not_in:
        assert expect_not_in not in new


def test_mutations_use_byte_offsets_so_non_ascii_text_survives():
    source = 'async def f(g):\n    s = "é"; y = await g(s)\n    return y\n'
    new = _apply("missing_await", source)
    assert new == 'async def f(g):\n    s = "é"; y = g(s)\n    return y\n'


def test_path_joins_are_not_mistaken_for_divisions():
    import ast

    source = 'p = base / "x"\nq = Path(a) / b\n'
    tree, lines = ast.parse(source), source.encode().split(b"\n")
    assert list(REGISTRY["integer_division"][0](tree, lines)) == []


def test_every_bug_mutator_finds_a_place_in_the_sample_repo():
    found = {c.mutator for c in find_candidates(list_files(SAMPLE), BUG_MUTATORS)}
    assert found == set(BUG_MUTATORS)


def test_inject_writes_valid_cases_whose_labels_point_into_the_diff(tmp_path):
    paths = inject_cases(SAMPLE, tmp_path, count=8, benign=2, seed=3)
    assert len(paths) == 10
    for path in paths:
        case = dataset.load_case(path)  # validates labels against the diff and repo
        files = {f.path: f for f in parse_diff(case.diff_text)}
        assert files, case.id
        for issue in case.labels.issues:
            lines = {
                line.new_line
                for hunk in files[issue.file].hunks
                for line in hunk.lines
                if line.kind in ("added", "context")
            }
            assert any(abs(n - issue.start_line) <= 1 for n in lines), (case.id, issue)
    clean = [dataset.load_case(p) for p in paths if "-clean-" in p.name]
    assert len(clean) == 2 and all(c.is_clean for c in clean)


def test_the_same_seed_gives_the_same_cases(tmp_path):
    a = inject_cases(SAMPLE, tmp_path / "a", count=6, seed=11)
    b = inject_cases(SAMPLE, tmp_path / "b", count=6, seed=11)
    assert [p.name for p in a] == [p.name for p in b]
    for x, y in zip(a, b, strict=True):
        assert (x / "labels.json").read_text() == (y / "labels.json").read_text()
        assert (x / "change.diff").read_text() == (y / "change.diff").read_text()


def test_asking_for_more_bugs_than_places_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="injectable places"):
        inject_cases(SAMPLE, tmp_path, count=500, seed=1)


def test_unknown_mutator_names_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown mutators"):
        inject_cases(SAMPLE, tmp_path, count=1, mutators=["nope"])
