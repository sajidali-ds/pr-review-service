import json

from app.clients.llm.base import LLMError
from app.services.agent import AgentLimits
from app.services.agent_reviewer import AgentChunkReviewer
from app.services.chunker import DiffChunker
from app.services.diff_parser import parse_diff
from app.services.prompt_loader import load_prompts
from app.services.risk_ranker import rank_files
from app.services.token_counter import EstimatingTokenCounter
from app.tools import build_toolset
from app.tools.snapshot import RepoSnapshot
from tests import sample_diffs as d
from tests.fake_repo import FakeRepoSource
from tests.fakes import FakeLLM, tool_reply, tool_use
from tests.harness import settings

COUNTER = EstimatingTokenCounter()
GOOD = json.dumps(
    [
        {
            "file": "app/auth.py",
            "line": 13,
            "severity": "high",
            "category": "security",
            "comment": "Password is handled in plain text.",
            "confidence": 0.8,
        }
    ]
)
FILES = {"app/auth.py": "\n".join(f"line {n}" for n in range(1, 60)), "app/db.py": "x = 1\n"}


def chunks():
    chunker = DiffChunker(COUNTER, max_tokens=6000)
    return chunker.chunk(rank_files(parse_diff(d.MODIFIED)))


def make(replies, *, limits=None, tools=True, deadline=None, clock=None, retries=2):
    llm = FakeLLM(replies)
    registry = (
        build_toolset(RepoSnapshot(FakeRepoSource(FILES)), settings(), COUNTER) if tools else None
    )
    kwargs = {"clock": clock} if clock else {}
    reviewer = AgentChunkReviewer(
        llm,
        load_prompts("v2"),
        tools=registry,
        limits=limits or AgentLimits(),
        counter=COUNTER,
        max_validation_retries=retries,
        deadline=deadline,
        **kwargs,
    )
    return reviewer, llm


async def test_the_model_investigates_then_returns_validated_comments():
    reviewer, llm = make(
        [tool_reply(tool_use("read_file", path="app/auth.py", start=1, end=20)), GOOD]
    )
    (chunk,) = chunks()
    review = await reviewer.review_chunk(chunk, 1)

    assert review.ok and [c.line for c in review.comments] == [13]
    assert review.agent_stop == "final" and review.agent_steps == 2
    assert [(t.tool, t.is_error) for t in review.tool_calls] == [("read_file", False)]
    assert [c.purpose for c in review.calls] == ["agent_step", "agent_step"]
    assert all(c.prompt_version == "v2" for c in review.calls)


async def test_the_prompt_explains_the_tools_and_the_surrounding_code_marker():
    reviewer, llm = make([GOOD])
    await reviewer.review_chunk(chunks()[0], 1, nonce="n0nce")
    task = llm.calls[0]["messages"][0].content
    assert "read_file(path, start, end)" in task and "grep_repo(pattern)" in task
    assert "at most 6 rounds of investigation" in task  # the real limits are stated
    assert "marked `~` is surrounding code" in task
    assert "<diff_n0nce>" in task and "</diff_n0nce>" in task


async def test_without_tools_the_prompt_has_no_tools_section():
    reviewer, llm = make([GOOD], tools=False)
    await reviewer.review_chunk(chunks()[0], 1)
    task = llm.calls[0]["messages"][0].content
    assert "# Tools" not in task and llm.calls[0]["tools"] is None


async def test_invalid_json_after_investigating_is_retried_inside_the_same_conversation():
    reviewer, llm = make([tool_reply(tool_use("list_tests")), "Sure! here you go", GOOD])
    review = await reviewer.review_chunk(chunks()[0], 1)

    assert review.ok and len(llm.calls) == 3
    retry_view = llm.calls[2]["messages"]
    assert [m.role for m in retry_view] == ["user", "assistant", "user", "assistant", "user"]
    assert retry_view[3].content == "Sure! here you go"  # its own bad answer
    assert "not valid JSON" in retry_view[4].content  # and what was wrong with it
    assert [c.status for c in review.calls if c.purpose == "agent_step"] == [
        "ok",
        "invalid_output",
        "ok",
    ]
    assert len(review.tool_calls) == 1  # the earlier investigation is kept, not repeated


async def test_a_limit_hit_still_produces_a_review_from_what_was_seen():
    replies = [tool_reply(tool_use("list_tests", path=f"d{n}")) for n in range(3)] + [GOOD]
    reviewer, llm = make(replies, limits=AgentLimits(max_steps=3))
    review = await reviewer.review_chunk(chunks()[0], 1)
    assert review.ok and len(review.comments) == 1
    assert review.agent_stop == "max_steps" and review.agent_steps == 3
    assert review.calls[-1].purpose == "agent_final"


async def test_retryable_llm_failure_mid_investigation_marks_the_chunk_retryable():
    reviewer, _ = make(
        [
            tool_reply(tool_use("list_tests")),
            LLMError("LLM API returned HTTP 429", retryable=True, retry_after=42.0),
        ]
    )
    review = await reviewer.review_chunk(chunks()[0], 1)
    assert not review.ok and review.comments == []
    assert (review.error_retryable, review.retry_after) == (True, 42.0)
    assert [c.status for c in review.calls] == ["ok", "error"]
    assert len(review.tool_calls) == 1  # what was done before the failure is still reported


async def test_permanent_llm_failure_is_not_retryable():
    reviewer, _ = make([LLMError("LLM API returned HTTP 401", retryable=False)])
    review = await reviewer.review_chunk(chunks()[0], 1)
    assert not review.ok and review.error_retryable is False


async def test_junk_answers_exhaust_the_retries_and_fail_gracefully():
    reviewer, llm = make(["nope", "still nope", "no"])
    review = await reviewer.review_chunk(chunks()[0], 1)
    assert not review.ok and "invalid output after 3 attempts" in review.error
    assert len(llm.calls) == 3 and review.comments == []


async def test_the_retry_count_is_configurable():
    reviewer, llm = make(["nope"], retries=0)
    review = await reviewer.review_chunk(chunks()[0], 1)
    assert not review.ok and len(llm.calls) == 1


async def test_truncated_answer_asks_for_a_shorter_one():
    reviewer, llm = make([('[{"file": "a.py", "li', "max_tokens"), GOOD])
    await reviewer.review_chunk(chunks()[0], 1)
    assert "cut off" in llm.calls[1]["messages"][-1].content


# ---------- sharing the review's remaining time between chunks ----------


def test_a_late_chunk_gets_less_time_to_explore():
    now = [1000.0]
    reviewer, _ = make([], deadline=1100.0, clock=lambda: now[0])  # 100s left
    limits, tools = reviewer._plan_for_chunk()
    assert tools is not None and limits.wall_clock_seconds == 70.0  # 100 - 30s reserved for wrap-up


def test_a_chunk_with_hardly_any_time_left_is_answered_without_tools():
    now = [1000.0]
    reviewer, _ = make([], deadline=1020.0, clock=lambda: now[0])  # 20s left < 30s wrap-up + 10s
    _, tools = reviewer._plan_for_chunk()
    assert tools is None


async def test_without_a_deadline_the_configured_limits_are_used_as_they_are():
    reviewer, _ = make([GOOD], limits=AgentLimits(wall_clock_seconds=99.0))
    limits, tools = reviewer._plan_for_chunk()
    assert limits.wall_clock_seconds == 99.0 and tools is not None


async def test_review_chunks_aggregates_calls_tool_calls_and_failures():
    big = d.added_file("a.py", 40) + d.added_file("b.py", 40)
    two = DiffChunker(COUNTER, max_tokens=600).chunk(rank_files(parse_diff(big)))
    assert len(two) == 2
    reviewer, _ = make(
        [tool_reply(tool_use("list_tests")), GOOD, LLMError("boom", retryable=False)],
    )
    run = await reviewer.review_chunks(two)
    assert run.failed_chunks == [1] and len(run.comments) == 1
    assert len(run.tool_calls) == 1 and run.prompt_version == "v2"
    assert run.input_tokens == 200 and run.output_tokens == 40  # chunk 0 made two calls
