from app.schemas.review import ReviewComment
from app.services.comment_filter import select_comments
from app.services.position_mapper import MappedComment


def m(
    line=10,
    *,
    path="a.py",
    severity="medium",
    category="bug",
    text="Possible null pointer dereference here",
    confidence=0.8,
) -> MappedComment:
    comment = ReviewComment(
        file=path,
        line=line,
        severity=severity,
        category=category,
        comment=text,
        confidence=confidence,
    )
    return MappedComment(comment, path, line, position=line)


def select(items, min_confidence=0.6, max_comments=15):
    return select_comments(items, min_confidence=min_confidence, max_comments=max_comments)


def reasons(suppressed):
    return sorted(s.reason for s in suppressed)


def test_low_confidence_is_suppressed():
    kept, suppressed = select([m(1, confidence=0.59), m(50, confidence=0.6)])
    assert [k.line for k in kept] == [50]  # the threshold itself is inclusive
    assert reasons(suppressed) == ["low_confidence"]


def test_similar_comments_on_nearby_lines_are_deduplicated_keeping_the_strongest():
    weak = m(10, severity="medium", confidence=0.7, text="Possible null pointer dereference here")
    strong = m(11, severity="high", confidence=0.6, text="Possible null pointer dereference here!")
    kept, suppressed = select([weak, strong])
    assert kept == [strong]  # higher severity wins even with lower confidence
    assert [(s.item, s.reason) for s in suppressed] == [(weak, "duplicate")]


def test_same_severity_dedupe_keeps_the_more_confident():
    a, b = m(10, confidence=0.7), m(10, confidence=0.9)
    kept, _ = select([a, b])
    assert kept == [b]


def test_overlapping_chunk_duplicates_on_the_same_line_collapse():
    kept, suppressed = select([m(10), m(10), m(10)])
    assert len(kept) == 1 and reasons(suppressed) == ["duplicate", "duplicate"]


def test_different_text_is_not_a_duplicate():
    kept, _ = select(
        [
            m(10, text="SQL injection via string concatenation"),
            m(11, text="Loop never terminates when list empty"),
        ]
    )
    assert len(kept) == 2


def test_different_category_file_or_distant_line_is_not_a_duplicate():
    same_text = "Possible null pointer dereference here"
    kept, _ = select(
        [
            m(10, text=same_text),
            m(10, text=same_text, category="security"),
            m(10, text=same_text, path="b.py"),
            m(13, text=same_text),  # 3 lines away, beyond the 2-line window
        ]
    )
    assert len(kept) == 4


def test_cap_keeps_the_most_severe_then_most_confident():
    items = [
        m(1, severity="low", confidence=0.99, text="alpha one"),
        m(20, severity="critical", confidence=0.7, text="bravo two"),
        m(40, severity="high", confidence=0.9, text="charlie three"),
        m(60, severity="high", confidence=0.8, text="delta four"),
    ]
    kept, suppressed = select(items, max_comments=2)
    assert sorted(k.line for k in kept) == [20, 40]  # critical, then the more confident high
    assert reasons(suppressed) == ["over_cap", "over_cap"]


def test_kept_comments_come_back_in_file_and_line_order():
    items = [
        m(30, path="b.py", text="one"),
        m(5, path="b.py", text="two"),
        m(9, path="a.py", text="three"),
    ]
    kept, _ = select(items)
    assert [(k.path, k.line) for k in kept] == [("a.py", 9), ("b.py", 5), ("b.py", 30)]


def test_order_of_stages_threshold_before_dedupe_before_cap():
    # Duplicates and low-confidence comments must not use up the cap's slots.
    items = [m(1, confidence=0.1), m(10), m(10), m(60, text="completely different issue")]
    kept, suppressed = select(items, max_comments=2)
    assert len(kept) == 2
    assert reasons(suppressed) == ["duplicate", "low_confidence"]


def test_empty_input():
    assert select([]) == ([], [])
