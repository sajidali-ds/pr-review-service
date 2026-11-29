"""Shared helpers for the evaluation-harness tests."""

import json
import re
from collections.abc import Callable
from pathlib import Path

from app.schemas.llm import LLMMessage, LLMResponse
from app.services.pricing import ModelPrice, PriceBook
from evals.dataset import load_case
from evals.diffing import list_files
from evals.inject import write_case
from evals.schemas import Case, Issue

# FakeLLM-style numbers: 100 input + 20 output tokens at these prices = $0.002 per call.
PRICES = PriceBook({"fake-model-1": ModelPrice(input_per_mtok=10, output_per_mtok=50)})
CALL_COST = "0.002000"


def numbered(n: int, changed: dict[int, str] | None = None) -> str:
    changed = changed or {}
    return "".join(f"{changed.get(i, f'line {i}')}\n" for i in range(1, n + 1))


def make_case(
    root: Path,
    case_id: str,
    path: str = "app/a.py",
    issue_line: int | None = 12,
    category: str = "bug",
) -> Case:
    """A 30-line file where line 12 is changed. issue_line=None makes it a clean case."""
    work = root / "_work" / case_id
    base_dir, head_dir = work / "base", work / "head"
    for directory, text in (
        (base_dir, numbered(30)),
        (head_dir, numbered(30, {12: "line 12 NEW"})),
    ):
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_text(text)
    issues = []
    if issue_line is not None:
        issues = [
            Issue(
                id="issue-1", file=path, start_line=issue_line, end_line=issue_line,
                category=category, description="seeded",  # type: ignore[arg-type]
            )
        ]  # fmt: skip
    case_dir = write_case(
        root / "cases", case_id, list_files(base_dir), list_files(head_dir), issues
    )
    return load_case(case_dir)


def comment(file: str, line: int, text: str = "this is wrong", confidence: float = 0.9) -> dict:
    return {
        "file": file, "line": line, "severity": "high", "category": "bug",
        "comment": text, "confidence": confidence,
    }  # fmt: skip


class ResponderLLM:
    """Answers every call with responder(user message text) -> reply text. Records calls."""

    model = "fake-model"

    def __init__(self, responder: Callable[[str], str]) -> None:
        self._responder = responder
        self.calls: list[list[LLMMessage]] = []

    async def complete(self, *, system, messages, max_tokens, tools=None, tool_choice="auto"):
        self.calls.append([m.model_copy(deep=True) for m in messages])
        text = messages[-1].content if isinstance(messages[-1].content, str) else ""
        return LLMResponse(
            text=self._responder(text), model="fake-model-1", input_tokens=100,
            output_tokens=20, latency_ms=7, stop_reason="end_turn",
        )  # fmt: skip


def by_file(mapping: dict[str, list[dict]]) -> Callable[[str], str]:
    """Reply with the comments registered for the first file INSIDE the <diff_...> tags (the
    instructions above them also mention '=== path ===' as an example)."""

    def respond(text: str) -> str:
        match = re.search(r"<diff_\w+>\n=== (\S+) ===", text)
        return json.dumps(mapping.get(match[1] if match else "", []))

    return respond
