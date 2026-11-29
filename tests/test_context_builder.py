import pytest

from app.schemas.review import ReviewComment
from app.services.chunker import DiffChunker
from app.services.context_builder import add_surrounding_context, attach_context
from app.services.diff_parser import parse_diff
from app.services.position_mapper import DroppedComment, MappedComment, PositionMapper
from app.services.risk_ranker import rank_files
from app.services.token_counter import EstimatingTokenCounter
from app.tools.snapshot import RepoSnapshot
from tests import sample_diffs as d
from tests.fake_repo import FakeRepoSource

# auth.py in d.MODIFIED: hunk 1 covers new lines 10-17, hunk 2 covers new lines 41-44.
AUTH = "\n".join(f"line {n}" for n in range(1, 61))


def file_with_context(n: int, total: int = 60):
    (file,) = parse_diff(d.MODIFIED)
    attach_context(file, [f"line {k}" for k in range(1, total + 1)], n)
    return file


def numbers(lines):
    return [line.new_line for line in lines]


def test_surrounding_code_is_added_above_and_below_each_hunk():
    file = file_with_context(5)
    h1, h2 = file.hunks
    assert numbers(h1.before_context) == [5, 6, 7, 8, 9]
    assert numbers(h1.after_context) == [18, 19, 20, 21, 22]
    assert numbers(h2.before_context) == [36, 37, 38, 39, 40]
    assert numbers(h2.after_context) == [45, 46, 47, 48, 49]
    assert {line.kind for line in h1.before_context + h1.after_context} == {"surrounding"}
    assert h1.before_context[0].content == "line 5"


def test_neighbouring_hunks_never_share_or_repeat_lines():
    file = file_with_context(30)  # the 23-line gap between the hunks is smaller than 2 x 30
    h1, h2 = file.hunks
    # hunk 1's "after" stops right before hunk 2 begins; hunk 2's "before" starts after hunk 1
    assert numbers(h1.after_context)[-1] == 40 and numbers(h1.after_context)[0] == 18
    assert numbers(h2.before_context) == []  # nothing left between: hunk 1's lines already cover it
    # every line of the file is shown at most once across both hunks
    shown = []
    for h in (h1, h2):
        shown += numbers(h.before_context)
        shown += [h.new_start + i for i in range(h.new_count)]
        shown += numbers(h.after_context)
    assert len(shown) == len(set(shown))
    assert sorted(shown) == list(range(1, 61))  # and with n=30 nothing in between is missing


def test_context_stops_at_the_start_and_end_of_the_file():
    file = file_with_context(100, total=45)
    h1, h2 = file.hunks
    assert numbers(h1.before_context) == list(range(1, 10))  # file starts at line 1
    assert numbers(h2.after_context) == [45]  # file ends at line 45


def test_a_pure_deletion_hunk_gets_context_on_both_sides_of_the_removal():
    pure_delete = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -6,2 +5,0 @@\n-a\n-b\n"
    (file,) = parse_diff(pure_delete)
    attach_context(file, [f"line {k}" for k in range(1, 21)], 3)
    (hunk,) = file.hunks
    assert numbers(hunk.before_context) == [
        3,
        4,
        5,
    ]  # 3 lines, ending at the line before the removal
    assert numbers(hunk.after_context) == [6, 7, 8]


async def test_the_builder_reads_each_file_once_and_reports_how_many_it_enriched():
    source = FakeRepoSource({"app/auth.py": AUTH})
    ranked = rank_files(parse_diff(d.MODIFIED))
    count = await add_surrounding_context(ranked, RepoSnapshot(source), lines=5, max_files=10)
    assert count == 1 and source.calls == [("get_file", "app/auth.py")]
    assert ranked[0].file.hunks[0].before_context


async def test_deleted_binary_and_unreadable_files_are_skipped_without_failing():
    diff = d.MODIFIED + d.DELETED + d.BINARY + d.ADDED
    ranked = rank_files(parse_diff(diff))
    source = FakeRepoSource({"app/auth.py": AUTH})  # new.py is missing from the repo
    count = await add_surrounding_context(ranked, RepoSnapshot(source), lines=5, max_files=10)
    assert count == 1
    fetched = [c[1] for c in source.calls]
    assert "old.py" not in fetched and "logo.png" not in fetched  # deleted / binary


async def test_a_failure_reading_a_file_is_not_fatal():
    ranked = rank_files(parse_diff(d.MODIFIED))
    source = FakeRepoSource({}, error=ConnectionError("github down"))
    count = await add_surrounding_context(ranked, RepoSnapshot(source), lines=5, max_files=10)
    assert count == 0
    assert ranked[0].file.hunks[0].before_context == []  # plain diff context only


async def test_only_the_riskiest_files_get_context_when_there_are_many():
    diff = d.MODIFIED + d.added_file("docs/notes.md", 5) + d.added_file("app/utils.py", 5)
    ranked = rank_files(parse_diff(diff))
    files = {r.file.path: "\n".join(f"l{n}" for n in range(1, 80)) for r in ranked}
    source = FakeRepoSource(files)
    count = await add_surrounding_context(ranked, RepoSnapshot(source), lines=3, max_files=2)
    assert count == 2
    assert [c[1] for c in source.calls][0] == "app/auth.py"  # riskiest first
    assert "docs/notes.md" not in [c[1] for c in source.calls]


# ---------- how the extra code reaches the model, and what it must NOT become ----------


def test_chunks_show_surrounding_lines_marked_with_a_tilde_and_their_real_line_numbers():
    file = file_with_context(3)
    ranked = rank_files([file])
    text = DiffChunker(EstimatingTokenCounter(), max_tokens=6000).chunk(ranked)[0].text
    assert "    7 ~ line 7" in text  # surrounding code, real file line number
    assert "   13 +     password = user.password" in text  # the change itself still shows as before
    assert "      -     save(token)" in text


def test_the_extra_lines_make_chunks_bigger_so_they_count_against_the_budget():
    plain = rank_files(parse_diff(d.MODIFIED))
    enriched = rank_files([file_with_context(15)])
    counter = EstimatingTokenCounter()
    small = sum(c.tokens for c in DiffChunker(counter, 6000).chunk(plain))
    large = sum(c.tokens for c in DiffChunker(counter, 6000).chunk(enriched))
    assert large > small


@pytest.mark.parametrize("line", [7, 9, 19, 38, 47])
def test_a_comment_on_surrounding_code_is_never_posted_inline(line):
    """GitHub rejects inline comments on lines outside the diff. Surrounding lines must not
    count as commentable: they are relocated to a real changed line or dropped."""
    file = file_with_context(10)
    comment = ReviewComment(
        file="app/auth.py", line=line, severity="low", category="style", comment="x", confidence=0.9
    )
    result = PositionMapper([file], max_distance=0).map(comment)  # no relocation allowed
    assert isinstance(result, DroppedComment) and result.reason == "line_not_in_diff"


def test_relocation_still_lands_on_a_real_diff_line_not_a_surrounding_one():
    file = file_with_context(10)
    comment = ReviewComment(
        file="app/auth.py", line=19, severity="low", category="style", comment="x", confidence=0.9
    )
    result = PositionMapper([file], max_distance=3).map(comment)
    assert isinstance(result, MappedComment) and result.line == 17  # the diff's last line, not 19
    assert result.position == 9 and file.position_for(result.line) == 9


def test_surrounding_lines_do_not_change_additions_deletions_or_positions():
    plain = parse_diff(d.MODIFIED)[0]
    enriched = file_with_context(15)
    assert (plain.additions, plain.deletions) == (enriched.additions, enriched.deletions)
    assert plain.position_for(13) == enriched.position_for(13) == 5
