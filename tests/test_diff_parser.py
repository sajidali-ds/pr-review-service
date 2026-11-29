from app.services.diff_parser import parse_diff
from tests import sample_diffs as d


def test_modified_file_hunk_headers_and_line_numbers():
    (file,) = parse_diff(d.MODIFIED)
    assert (file.path, file.status) == ("app/auth.py", "modified")
    assert len(file.hunks) == 2

    h1, h2 = file.hunks
    assert (h1.old_start, h1.old_count, h1.new_start, h1.new_count) == (10, 7, 10, 8)
    assert (h2.old_start, h2.old_count, h2.new_start, h2.new_count) == (40, 3, 41, 4)
    assert h1.header.endswith("def login(user):")

    added = [(ln.new_line, ln.content) for ln in h1.lines if ln.kind == "added"]
    assert added == [(13, "    password = user.password"), (14, "    save(token, password)")]
    removed = [(ln.old_line, ln.content) for ln in h1.lines if ln.kind == "removed"]
    assert removed == [(13, "    save(token)")]
    assert (file.additions, file.deletions) == (3, 1)


def test_context_lines_carry_both_old_and_new_numbers():
    (file,) = parse_diff(d.MODIFIED)
    # the context line after the edit: old line 14, but new line 15 (one line was added net)
    token_line = next(ln for ln in file.hunks[0].lines if ln.content == "    return token")
    assert (token_line.old_line, token_line.new_line) == (14, 15)


def test_positions_count_down_from_first_hunk_header_and_continue_across_hunks():
    (file,) = parse_diff(d.MODIFIED)
    h1, h2 = file.hunks
    assert h1.position == 0  # the first @@ line is position 0
    assert [ln.position for ln in h1.lines] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert h2.position == 10  # the second @@ line counts as a position too
    assert [ln.position for ln in h2.lines] == [11, 12, 13, 14]


def test_position_for_maps_file_lines_to_diff_positions():
    (file,) = parse_diff(d.MODIFIED)
    assert file.position_for(13) == 5  # first added line
    assert file.position_for(14) == 6
    assert file.position_for(44) == 14  # the "# end" line in hunk 2
    assert file.position_for(12) == 3  # a context line is commentable too
    assert file.position_for(200) is None  # not in the diff -> GitHub would reject a comment


def test_position_for_left_side_uses_old_line_numbers():
    (file,) = parse_diff(d.MODIFIED)
    assert file.position_for(13, side="LEFT") == 4  # the removed "save(token)"
    assert file.position_for(14, side="LEFT") == 7  # context line, old numbering


def test_removed_lines_are_not_commentable_on_the_right_side():
    (file,) = parse_diff(d.DASH_CONTENT)
    assert file.position_for(2, side="RIGHT") == 3  # the added line
    assert file.position_for(2, side="LEFT") == 2  # the removed line


def test_renamed_file_with_edit():
    (file,) = parse_diff(d.RENAMED_WITH_EDIT)
    assert (file.status, file.old_path, file.path) == ("renamed", "old_name.py", "new_name.py")
    assert file.additions == 1 and file.deletions == 1


def test_pure_rename_has_no_hunks():
    (file,) = parse_diff(d.PURE_RENAME)
    assert (file.status, file.old_path, file.path) == ("renamed", "a.py", "b.py")
    assert file.hunks == []


def test_deleted_file():
    (file,) = parse_diff(d.DELETED)
    assert (file.status, file.path) == ("deleted", "old.py")
    assert (file.additions, file.deletions) == (0, 2)
    assert file.hunks[0].new_count == 0


def test_added_file():
    (file,) = parse_diff(d.ADDED)
    assert (file.status, file.path) == ("added", "new.py")
    assert [ln.new_line for ln in file.hunks[0].lines] == [1, 2]


def test_binary_file():
    (file,) = parse_diff(d.BINARY)
    assert file.is_binary and file.hunks == []
    assert file.path == "logo.png"


def test_multi_file_diff_splits_into_files_in_order():
    files = parse_diff(d.MULTI_FILE)
    assert [f.path for f in files] == ["app/auth.py", "new_name.py", "old.py", "new.py", "logo.png"]


def test_no_newline_marker_is_kept_as_meta_and_counts_as_a_position():
    (file,) = parse_diff(d.NO_NEWLINE)
    kinds = [ln.kind for ln in file.hunks[0].lines]
    assert kinds == ["context", "removed", "meta", "added", "meta"]
    assert file.position_for(2) == 4  # "+new" comes after the "\ No newline" line
    assert (file.additions, file.deletions) == (1, 1)


def test_removed_line_starting_with_dashes_is_not_mistaken_for_a_header():
    (file,) = parse_diff(d.DASH_CONTENT)
    assert [f.path for f in parse_diff(d.DASH_CONTENT)] == ["q.sql"]
    removed = [ln.content for ln in file.hunks[0].lines if ln.kind == "removed"]
    added = [ln.content for ln in file.hunks[0].lines if ln.kind == "added"]
    assert removed == ["-- old comment"]
    assert added == ["-- new comment"]


def test_pure_insertion_header_uses_line_before_the_change():
    (file,) = parse_diff(d.PURE_INSERT)
    hunk = file.hunks[0]
    assert (hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count) == (5, 0, 6, 2)
    assert [ln.new_line for ln in hunk.lines] == [6, 7]
    assert all(ln.old_line is None for ln in hunk.lines)


def test_missing_count_in_header_means_one():
    (file,) = parse_diff(d.SINGLE_LINE)
    hunk = file.hunks[0]
    assert (hunk.old_count, hunk.new_count) == (1, 1)
    assert [ln.kind for ln in hunk.lines] == ["removed", "added"]


def test_form_feed_inside_a_line_does_not_break_numbering():
    diff = d.ADDED.replace("return 1", "return 1\x0c# page break")
    (file,) = parse_diff(diff)
    assert [ln.new_line for ln in file.hunks[0].lines] == [1, 2]


def test_empty_and_garbage_input():
    assert parse_diff("") == []
    assert parse_diff("not a diff at all\n") == []
