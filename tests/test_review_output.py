import json

import pytest

from app.services.review_output import InvalidReviewOutput, parse_review_output


def comment(**overrides) -> dict:
    base = {
        "file": "app/auth.py",
        "line": 13,
        "severity": "high",
        "category": "security",
        "comment": "Password is passed around in plain text.",
        "confidence": 0.8,
    }
    return base | overrides


def test_valid_list_is_parsed():
    (parsed,) = parse_review_output(json.dumps([comment()]))
    assert (parsed.file, parsed.line, parsed.severity, parsed.category) == (
        "app/auth.py",
        13,
        "high",
        "security",
    )
    assert parsed.confidence == 0.8


def test_empty_list_is_valid():
    assert parse_review_output("[]") == []


def test_markdown_fences_are_tolerated():
    assert len(parse_review_output("```json\n" + json.dumps([comment()]) + "\n```")) == 1
    assert len(parse_review_output("```\n" + json.dumps([comment()]) + "\n```")) == 1


def test_extra_keys_are_ignored():
    assert len(parse_review_output(json.dumps([comment(extra="hi")]))) == 1


@pytest.mark.parametrize("text", ["", "   ", "Here are my comments:", "[{'file': 'x'}]", '[{"a":'])
def test_not_json_is_rejected_with_a_helpful_message(text):
    with pytest.raises(InvalidReviewOutput) as exc:
        parse_review_output(text)
    assert "JSON" in str(exc.value) or "empty" in str(exc.value)


def test_top_level_object_instead_of_list_is_rejected():
    with pytest.raises(InvalidReviewOutput, match="schema"):
        parse_review_output(json.dumps({"comments": [comment()]}))


def test_schema_violations_name_the_bad_fields():
    bad = comment(severity="urgent", confidence=1.5, line=0)
    with pytest.raises(InvalidReviewOutput) as exc:
        parse_review_output(json.dumps([bad]))
    message = str(exc.value)
    assert "0.severity" in message and "0.confidence" in message and "0.line" in message
    assert "urgent" not in message  # the model's own output is not echoed back


def test_missing_field_is_reported():
    bad = comment()
    del bad["category"]
    with pytest.raises(InvalidReviewOutput, match="0.category"):
        parse_review_output(json.dumps([bad]))


def test_unknown_category_is_rejected():
    with pytest.raises(InvalidReviewOutput, match="category"):
        parse_review_output(json.dumps([comment(category="performance")]))


def test_error_list_is_capped():
    with pytest.raises(InvalidReviewOutput, match="more problems"):
        parse_review_output(json.dumps([comment(line=0, confidence=2) for _ in range(10)]))
