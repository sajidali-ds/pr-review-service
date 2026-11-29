from app.schemas.diff import SkippedFile
from app.schemas.review import ReviewComment
from app.services.position_mapper import MappedComment
from app.services.summary import (
    build_summary,
    defang_mentions,
    marker_for,
    render_fallback_list,
    render_inline,
    safe_inline,
)


def m(line=10, severity="high", category="bug", text="Bad thing", confidence=0.85, original=None):
    comment = ReviewComment(
        file="a.py",
        line=line,
        severity=severity,
        category=category,
        comment=text,
        confidence=confidence,
    )
    return MappedComment(comment, "a.py", line, position=line, original_line=original)


def summary(**overrides) -> str:
    args = dict(
        head_sha="ABCDEF1234567",
        reviewed_files=3,
        total_chunks=1,
        failed_chunks=0,
        posted=[m(1, "high"), m(2, "high"), m(3, "low")],
        skipped_files=[],
        suppressed_reasons=[],
        max_comments=15,
        model="llama-x",
        prompt_version="v1",
    )
    return build_summary(**(args | overrides))


def test_counts_by_severity_in_severity_order():
    text = summary(posted=[m(1, "low"), m(2, "critical"), m(3, "high"), m(4, "high")])
    assert "Posted **4 inline comments**" in text
    table = text[text.index("| Severity") :].splitlines()[:5]
    assert table[2:] == ["| critical | 1 |", "| high | 2 |", "| low | 1 |"]  # medium (0) omitted


def test_singular_forms_and_no_table_without_comments():
    text = summary(reviewed_files=1, posted=[])
    assert "Reviewed **1 file** at `abcdef1`" in text and "**0 inline comments**" in text
    assert "| Severity" not in text


def test_skipped_files_are_grouped_by_reason_and_capped():
    skipped = [SkippedFile(path=f"lock{i}.lock", reason="lockfile") for i in range(8)]
    skipped.append(SkippedFile(path="logo.png", reason="binary"))
    text = summary(skipped_files=skipped)
    assert "**Not reviewed (9 files):**" in text
    assert "- binary: `logo.png`" in text
    names = ", ".join(f"`lock{i}.lock`" for i in range(5))
    assert f"- lockfile: {names} and 3 more" in text


def test_hostile_file_names_cannot_break_out_of_the_code_span_or_the_line():
    text = summary(skipped_files=[SkippedFile(path="a`b\n## injected\nc.py", reason="vendor_dir")])
    assert "`a'b'## injected'c.py`" in text
    assert "\n## injected" not in text


def test_very_long_file_names_are_truncated():
    assert len(safe_inline("x" * 1000)) == 120


def test_filtered_out_counts_and_cap_note():
    text = summary(
        suppressed_reasons=[
            "duplicate",
            "low_confidence",
            "duplicate",
            "over_cap",
            "line_not_in_diff",
        ]
    )
    assert "**Filtered out (5):** 2 duplicate" in text
    assert "1 low confidence" in text and "1 outside the diff" in text
    assert "At most 15 comments are posted per review." in text


def test_incomplete_review_is_called_out():
    assert "2 of 5 parts of this diff could not be reviewed" in summary(
        failed_chunks=2, total_chunks=5
    )
    assert "could not be reviewed" not in summary()


def test_marker_is_last_and_lowercase_sha():
    text = summary()
    assert text.rstrip().endswith(marker_for("ABCDEF1234567"))
    assert marker_for("ABC") == "<!-- ai-pr-reviewer:sha=abc -->"


def test_model_and_prompt_version_are_shown():
    assert "Model `llama-x` · prompt `v1`" in summary()


def test_mentions_are_defanged_but_code_is_left_alone():
    assert (
        defang_mentions("ping @octocat and @org/team") == "ping @\u200boctocat and @\u200borg/team"
    )
    assert (
        defang_mentions("use `@app.route` and user@example.com")
        == "use `@app.route` and user@example.com"
    )


def test_inline_comment_format():
    body = render_inline(m(text="Do not store @admin passwords", confidence=0.857))
    assert body.startswith("**High · bug** · confidence 86%")
    assert "@\u200badmin" in body and "moved" not in body


def test_relocated_comment_says_so():
    assert "pointed at line 18; moved to the nearest changed line" in render_inline(
        m(17, original=18)
    )


def test_longest_allowed_comment_stays_within_a_sane_size():
    assert len(render_inline(m(text="x" * 2000))) < 2200


def test_fallback_list_contains_every_finding():
    text = render_fallback_list([m(1, text="First"), m(2, text="Second")])
    assert "could not be attached inline" in text
    assert "`a.py:1`" in text and "`a.py:2`" in text and "First" in text and "Second" in text
