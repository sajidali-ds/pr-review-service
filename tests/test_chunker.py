import pytest

from app.services.chunker import DiffChunker
from app.services.diff_parser import parse_diff
from app.services.risk_ranker import rank_files
from app.services.token_counter import EstimatingTokenCounter
from tests import sample_diffs as d

COUNTER = EstimatingTokenCounter()


def chunker(budget: int = 6000, context_lines: int = 3) -> DiffChunker:
    return DiffChunker(COUNTER, max_tokens=budget, context_lines=context_lines)


def ranked(diff_text: str):
    return rank_files(parse_diff(diff_text))


def test_estimator_is_conservative_and_handles_empty():
    assert COUNTER.count("") == 0
    assert COUNTER.count("abc") == 1
    assert COUNTER.count("abcd") == 2  # rounds up


def test_budget_too_small_is_rejected():
    with pytest.raises(ValueError):
        chunker(budget=50)


def test_small_diff_is_one_chunk_with_numbered_lines():
    chunks = chunker().chunk(ranked(d.MODIFIED))
    assert len(chunks) == 1
    text = chunks[0].text
    assert "=== app/auth.py ===" in text
    assert "@@ -10,7 +10,8 @@ def login(user):" in text
    assert "   13 +     password = user.password" in text  # new-file line number + marker
    assert "      -     save(token)" in text  # removed lines have no number
    assert "[part" not in text


def test_hunks_that_fit_are_never_split():
    files = d.added_file("a.py", 20) + d.added_file("b.py", 20)
    chunks = chunker(budget=400).chunk(ranked(files))
    pieces = [p for c in chunks for p in c.pieces]
    assert len(pieces) == 2  # one piece per hunk, none cut
    assert all(p.part_count == 1 for p in pieces)


def test_every_chunk_respects_the_budget_and_packing_keeps_risk_order():
    diff = (
        d.added_file("docs/notes.md", 20)
        + d.added_file("app/auth/login.py", 20)
        + d.added_file("app/utils.py", 20)
    )
    chunks = chunker(budget=400).chunk(ranked(diff))
    assert len(chunks) > 1
    assert all(c.tokens <= 400 for c in chunks)
    order = [p.path for c in chunks for p in c.pieces]
    assert order[0] == "app/auth/login.py"  # riskiest file first
    assert order[-1] == "docs/notes.md"  # docs last


def test_oversized_hunk_is_split_with_overlap_and_full_coverage():
    n = 300
    chunks = chunker(budget=500, context_lines=3).chunk(ranked(d.added_file("big.py", n)))
    pieces = [p for c in chunks for p in c.pieces]

    assert len(pieces) > 1
    assert all(p.tokens <= 500 for p in pieces)
    assert [p.part_index for p in pieces] == list(range(1, len(pieces) + 1))
    assert all(p.part_count == len(pieces) for p in pieces)
    assert "[part 1/" in pieces[0].text

    # Every line number 1..n appears in some piece (nothing lost) ...
    covered = set()
    for p in pieces:
        covered.update(range(p.new_start, p.new_end + 1))
    assert covered == set(range(1, n + 1))
    # ... and consecutive pieces overlap by exactly context_lines lines.
    for prev, nxt in zip(pieces, pieces[1:], strict=False):
        assert prev.new_end - nxt.new_start + 1 == 3


def test_overlap_zero_gives_disjoint_slices():
    pieces = [
        p
        for c in chunker(budget=500, context_lines=0).chunk(ranked(d.added_file("big.py", 200)))
        for p in c.pieces
    ]
    for prev, nxt in zip(pieces, pieces[1:], strict=False):
        assert nxt.new_start == prev.new_end + 1


def test_very_long_line_is_truncated_not_blown_into_the_budget():
    diff = d.added_file("min.py", 1, line_text="x" * 5000)
    (chunk,) = chunker(budget=400).chunk(ranked(diff))
    assert "...[line truncated]" in chunk.text
    assert chunk.tokens <= 400


def test_deleted_only_hunk_renders_without_line_numbers():
    chunks = chunker().chunk(ranked(d.DELETED))
    assert chunks[0].pieces[0].new_start is None
    assert '- print("a")' in chunks[0].text


def test_no_newline_marker_is_not_sent_to_the_model():
    (chunk,) = chunker().chunk(ranked(d.NO_NEWLINE))
    assert "No newline" not in chunk.text


def test_empty_input_gives_no_chunks():
    assert chunker().chunk([]) == []
