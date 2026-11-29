import pytest

from app.schemas.review import ReviewComment
from app.services.diff_parser import parse_diff
from app.services.position_mapper import DroppedComment, MappedComment, PositionMapper
from tests import sample_diffs as d


def comment(file="app/auth.py", line=13) -> ReviewComment:
    return ReviewComment(
        file=file, line=line, severity="high", category="bug", comment="x", confidence=0.9
    )


def mapper(diff=d.MODIFIED, **kwargs) -> PositionMapper:
    return PositionMapper(parse_diff(diff), **kwargs)


# app/auth.py in d.MODIFIED: hunk 1 covers new lines 10-17 (13 and 14 are added),
# hunk 2 covers new lines 41-44 (44 is added). Lines 18-40 are not in the diff.


def test_added_line_maps_to_itself_with_its_diff_position():
    result = mapper().map(comment(line=13))
    assert isinstance(result, MappedComment)
    assert (result.path, result.line, result.position, result.relocated) == (
        "app/auth.py",
        13,
        5,
        False,
    )


def test_context_line_is_commentable_too():
    result = mapper().map(comment(line=11))
    assert (result.line, result.position, result.relocated) == (11, 2, False)


def test_position_agrees_with_file_diff_position_for():
    (file,) = parse_diff(d.MODIFIED)
    for line in (10, 13, 14, 17, 41, 44):
        assert mapper().map(comment(line=line)).position == file.position_for(line)


@pytest.mark.parametrize(("asked", "moved_to"), [(18, 17), (19, 17), (20, 17), (39, 41), (40, 41)])
def test_line_just_outside_the_diff_is_moved_to_the_nearest_changed_line(asked, moved_to):
    result = mapper().map(comment(line=asked))
    assert isinstance(result, MappedComment)
    assert (result.line, result.original_line, result.relocated) == (moved_to, asked, True)


def test_line_too_far_from_any_hunk_is_dropped():
    result = mapper().map(comment(line=28))  # 11 lines from hunk 1, 13 from hunk 2
    assert isinstance(result, DroppedComment) and result.reason == "line_not_in_diff"


def test_line_beyond_the_end_of_the_file_is_dropped():
    assert mapper().map(comment(line=500)).reason == "line_not_in_diff"


def test_relocation_distance_is_configurable_and_zero_disables_it():
    assert mapper(max_distance=0).map(comment(line=18)).reason == "line_not_in_diff"
    assert isinstance(mapper(max_distance=10).map(comment(line=27)), MappedComment)


def test_equidistant_lines_prefer_the_earlier_one():
    two_hunks = (
        "diff --git a/t.py b/t.py\n--- a/t.py\n+++ b/t.py\n"
        "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n"
        "@@ -5,3 +5,3 @@\n e\n-f\n+F\n g\n"
    )
    result = mapper(two_hunks).map(comment(file="t.py", line=4))  # 1 away from 3 and from 5
    assert (result.line, result.original_line) == (3, 4)


def test_equidistant_added_line_beats_context_line():
    diff = (
        "diff --git a/t.py b/t.py\n--- a/t.py\n+++ b/t.py\n"
        "@@ -1 +1,3 @@\n a\n+b\n+c\n"  # new lines 1 (context), 2 and 3 (added)
        "@@ -3 +5 @@\n e\n"  # new line 5 (context)
    )
    result = mapper(diff).map(comment(file="t.py", line=4))  # 1 away from 3 (added), 5 (context)
    assert result.line == 3


def test_file_not_in_the_diff_is_dropped():
    result = mapper().map(comment(file="app/nope.py"))
    assert isinstance(result, DroppedComment) and result.reason == "file_not_in_diff"


def test_leading_dot_slash_is_ignored():
    assert mapper().map(comment(file="./app/auth.py")).path == "app/auth.py"


def test_unambiguous_short_path_is_resolved():
    result = mapper().map(comment(file="auth.py", line=13))
    assert isinstance(result, MappedComment) and result.path == "app/auth.py"


def test_ambiguous_short_path_is_dropped():
    diff = d.added_file("a/x.py", 3) + d.added_file("b/x.py", 3)
    assert mapper(diff).map(comment(file="x.py", line=1)).reason == "file_not_in_diff"


def test_renamed_file_is_addressed_by_its_new_path():
    assert isinstance(
        mapper(d.RENAMED_WITH_EDIT).map(comment(file="new_name.py", line=2)), MappedComment
    )
    assert (
        mapper(d.RENAMED_WITH_EDIT).map(comment(file="old_name.py", line=2)).reason
        == "file_not_in_diff"
    )


def test_a_file_with_only_deleted_lines_has_nothing_to_comment_on():
    assert mapper(d.DELETED).map(comment(file="old.py", line=1)).reason == "line_not_in_diff"


def test_comment_on_a_newly_added_file():
    result = mapper(d.ADDED).map(comment(file="new.py", line=2))
    assert (result.line, result.position, result.relocated) == (2, 2, False)


def test_removed_lines_cannot_be_targeted_directly():
    # new line 2 of q.sql is the ADDED "-- new comment"; the removed line has no new number
    result = mapper(d.DASH_CONTENT).map(comment(file="q.sql", line=2))
    assert (result.line, result.position) == (2, 3)
