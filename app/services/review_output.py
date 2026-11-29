import re

from pydantic import TypeAdapter, ValidationError

from app.schemas.review import ReviewComment

_comments_adapter = TypeAdapter(list[ReviewComment])
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
MAX_ERRORS_SHOWN = 5


class InvalidReviewOutput(Exception):
    """The model's reply was not a valid JSON list of review comments.
    str(exc) is written to be sent back to the model."""


def parse_review_output(text: str) -> list[ReviewComment]:
    cleaned = text.strip()
    fenced = _FENCE_RE.match(cleaned)  # models sometimes wrap JSON in ```json fences anyway
    if fenced:
        cleaned = fenced.group(1)
    if not cleaned:
        raise InvalidReviewOutput("The reply was empty.")

    try:
        return _comments_adapter.validate_json(cleaned)
    except ValidationError as exc:
        # include_input=False: never echo the model's output (or code) back in the error.
        errors = exc.errors(include_url=False, include_input=False)
        if errors and errors[0]["type"] == "json_invalid":
            raise InvalidReviewOutput(
                f"The reply was not valid JSON ({errors[0]['msg']}). "
                "It must be a single JSON array."
            ) from None
        lines = []
        for err in errors[:MAX_ERRORS_SHOWN]:
            where = ".".join(str(part) for part in err["loc"]) or "(top level)"
            lines.append(f"- {where}: {err['msg']}")
        more = len(errors) - MAX_ERRORS_SHOWN
        if more > 0:
            lines.append(f"- ...and {more} more problems")
        raise InvalidReviewOutput(
            "The JSON did not match the required schema:\n" + "\n".join(lines)
        ) from None
