"""The agent loop, driven by a scripted fake LLM and the REAL tools over a fake repository."""

import asyncio

import pytest
from structlog.testing import capture_logs

from app.clients.llm.base import LLMError
from app.schemas.llm import TextBlock, ToolResultBlock, ToolUseBlock
from app.services.agent import AgentLimits, AgentSession
from app.services.prompt_loader import load_prompts
from app.services.token_counter import EstimatingTokenCounter
from app.tools import build_toolset
from app.tools.snapshot import RepoSnapshot
from tests.fake_repo import FakeRepoSource
from tests.fakes import FakeLLM, Slow, tool_reply, tool_use
from tests.harness import settings

COUNTER = EstimatingTokenCounter()
FILES = {
    "app/auth.py": "\n".join(f"auth line {n}" for n in range(1, 21)),
    "app/db.py": "def query(sql):\n    return run(sql)\n",
    "tests/test_auth.py": "def test_login(): pass\n",
}
FINAL = (
    '[{"file": "app/auth.py", "line": 3, "severity": "high", "category": "bug", '
    '"comment": "x", "confidence": 0.9}]'
)


def make_session(replies, *, files=FILES, limits=None, tools=True, cfg=None, tokens=(100, 20)):
    llm = FakeLLM(replies, tokens=tokens)
    source = FakeRepoSource(files)
    registry = build_toolset(RepoSnapshot(source), cfg or settings(), COUNTER) if tools else None
    session = AgentSession(
        llm=llm,
        system="SYSTEM",
        user_message="Review this diff.",
        tools=registry,
        limits=limits or AgentLimits(),
        counter=COUNTER,
        prompts=load_prompts("v2"),
        chunk_index=0,
    )
    return session, llm, source


def roles(messages):
    return [m.role for m in messages]


def blocks(message, kind):
    return (
        [b for b in message.content if isinstance(b, kind)]
        if isinstance(message.content, list)
        else []
    )


# ===================== a tool call, then the final answer =====================


async def test_tool_call_then_final_answer():
    session, llm, source = make_session(
        [tool_reply(tool_use("read_file", path="app/auth.py", start=1, end=5)), FINAL]
    )
    turn = await session.run()

    assert (turn.text, turn.stop_reason) == (FINAL, "final")
    assert session.steps == 2 and len(llm.calls) == 2
    assert source.calls == [("get_file", "app/auth.py")]

    # the second call saw the conversation: task, the model's tool request, our tool result
    second = llm.calls[1]["messages"]
    assert roles(second) == ["user", "assistant", "user"]
    (use,) = blocks(second[1], ToolUseBlock)
    (result,) = blocks(second[2], ToolResultBlock)
    assert use.name == "read_file" and result.tool_use_id == use.id
    assert not result.is_error and "auth line 3" in result.content

    # tools were offered on every exploration call
    assert [s.name for s in llm.calls[0]["tools"]] == ["read_file", "grep_repo", "list_tests"]
    assert llm.calls[0]["tool_choice"] == "auto"


async def test_tokens_are_tracked_across_every_step():
    session, _, _ = make_session(
        [tool_reply(tool_use("list_tests")), tool_reply(tool_use("list_tests", path="app")), FINAL],
        tokens=(1000, 50),
    )
    await session.run()
    assert session.tokens_used == 3 * 1050
    assert [(c.purpose, c.step, c.input_tokens) for c in session.calls] == [
        ("agent_step", 1, 1000),
        ("agent_step", 2, 1000),
        ("agent_step", 3, 1000),
    ]


async def test_several_tool_calls_in_one_step_are_all_answered():
    session, llm, _ = make_session(
        [
            tool_reply(
                tool_use("read_file", path="app/db.py"), tool_use("list_tests", path="app/auth.py")
            ),
            FINAL,
        ]
    )
    await session.run()
    results = blocks(llm.calls[1]["messages"][2], ToolResultBlock)
    uses = blocks(llm.calls[1]["messages"][1], ToolUseBlock)
    assert [r.tool_use_id for r in results] == [u.id for u in uses] and len(results) == 2


async def test_tool_calls_beyond_the_per_step_cap_are_refused_not_run():
    calls = [tool_use("list_tests", path=f"d{n}") for n in range(6)]
    session, llm, _ = make_session(
        [tool_reply(*calls), FINAL], limits=AgentLimits(max_tool_calls_per_step=4)
    )
    await session.run()
    results = blocks(llm.calls[1]["messages"][2], ToolResultBlock)
    assert [r.is_error for r in results] == [False] * 4 + [True] * 2
    assert "too many tool calls in one step (max 4)" in results[4].content
    assert len(session.tool_records) == 4  # only real calls are recorded


async def test_the_model_answering_immediately_costs_one_call_and_runs_no_tools():
    session, llm, source = make_session([FINAL])
    turn = await session.run()
    assert (turn.stop_reason, session.steps, len(llm.calls), source.calls) == ("final", 1, 1, [])


async def test_without_tools_no_tool_specs_are_sent():
    session, llm, _ = make_session([FINAL], tools=False)
    await session.run()
    assert llm.calls[0]["tools"] is None


# ===================== the step limit =====================


async def test_step_limit_stops_exploring_and_wraps_up_with_what_it_has():
    endless = [tool_reply(tool_use("list_tests", path=f"d{n}")) for n in range(10)]
    session, llm, _ = make_session([*endless[:3], FINAL], limits=AgentLimits(max_steps=3))
    turn = await session.run()

    assert turn.stop_reason == "max_steps" and turn.text == FINAL
    assert session.steps == 3
    assert len(llm.calls) == 4  # three exploration calls + exactly ONE wrap-up call

    wrap_up = llm.calls[-1]
    assert wrap_up["tool_choice"] == "none"  # tools are forbidden now
    assert wrap_up["tools"]  # (but declared: the conversation contains tool blocks)
    assert session.calls[-1].purpose == "agent_final"

    last_user = wrap_up["messages"][-1]
    assert last_user.role == "user"
    assert any("step limit was reached" in b.text for b in blocks(last_user, TextBlock))
    # the final tool results are still in that same message: nothing the model asked for is lost
    assert len(blocks(last_user, ToolResultBlock)) == 1


async def test_roles_always_alternate_even_when_wrapping_up():
    session, llm, _ = make_session(
        [tool_reply(tool_use("list_tests")), tool_reply(tool_use("list_tests", path="x")), FINAL],
        limits=AgentLimits(max_steps=2),
    )
    await session.run()
    for call in llm.calls:
        r = roles(call["messages"])
        assert all(a != b for a, b in zip(r, r[1:], strict=False)), r


async def test_if_the_model_still_asks_for_tools_during_wrap_up_they_are_ignored():
    session, _, source = make_session(
        [
            tool_reply(tool_use("list_tests")),
            tool_reply(tool_use("read_file", path="app/db.py"), text=""),
        ],
        limits=AgentLimits(max_steps=1),
    )
    turn = await session.run()
    assert turn.text == "" and turn.stop_reason == "max_steps"
    assert ("get_file", "app/db.py") not in source.calls  # never executed


async def test_a_rejected_answer_cannot_be_used_to_escape_the_limits():
    session, llm, _ = make_session(["not json", FINAL], limits=AgentLimits(max_steps=1))
    first = await session.run(attempt=1)
    assert first.stop_reason == "final" and session.steps == 1

    session.reject(first.text, "Your previous reply could not be used.")
    second = await session.run(attempt=2)  # the single allowed step is already spent
    assert second.stop_reason == "max_steps" and llm.calls[-1]["tool_choice"] == "none"
    assert roles(llm.calls[-1]["messages"]) == ["user", "assistant", "user"]


# ===================== the token budget =====================


async def test_token_budget_stops_exploration_before_it_is_exceeded():
    # Each call costs 120 tokens. The budget leaves room for ~1 step plus an answer.
    limits = AgentLimits(token_budget=420, max_output_tokens=100)
    session, llm, _ = make_session(
        [tool_reply(tool_use("list_tests")), tool_reply(tool_use("list_tests", path="x")), FINAL],
        limits=limits,
    )
    turn = await session.run()
    assert turn.stop_reason == "token_budget" and turn.text == FINAL
    assert session.steps < 3  # it stopped before using up the scripted tool requests
    assert llm.calls[-1]["tool_choice"] == "none"
    # The point of reserving room for the answer: even counting the wrap-up call, the
    # total stays inside the budget.
    assert session.tokens_used <= 420


async def test_a_budget_too_small_for_even_one_step_goes_straight_to_the_answer():
    session, llm, _ = make_session([FINAL], limits=AgentLimits(token_budget=50))
    turn = await session.run()
    assert turn.stop_reason == "token_budget" and len(llm.calls) == 1
    assert llm.calls[0]["tool_choice"] == "none" and session.steps == 0


# ===================== the wall-clock limit =====================


async def test_wall_clock_timeout_interrupts_a_slow_call_and_wraps_up():
    limits = AgentLimits(wall_clock_seconds=0.1, finalize_timeout_seconds=2.0)
    session, llm, _ = make_session(
        [Slow(1.0, tool_reply(tool_use("list_tests"))), FINAL], limits=limits
    )
    turn = await asyncio.wait_for(session.run(), timeout=5)

    assert turn.stop_reason == "timeout" and turn.text == FINAL
    assert [(c.purpose, c.status) for c in session.calls] == [
        ("agent_step", "error"),
        ("agent_final", "ok"),
    ]
    assert "wall-clock" in session.calls[0].error


async def test_an_already_expired_clock_goes_straight_to_wrap_up():
    session, llm, _ = make_session([FINAL], limits=AgentLimits(wall_clock_seconds=0.0))
    turn = await session.run()
    assert (
        turn.stop_reason == "timeout"
        and len(llm.calls) == 1
        and llm.calls[0]["tool_choice"] == "none"
    )


async def test_if_the_wrap_up_call_itself_times_out_the_chunk_fails_as_retryable():
    limits = AgentLimits(wall_clock_seconds=0.0, finalize_timeout_seconds=0.05)
    session, _, _ = make_session([Slow(1.0, FINAL)], limits=limits)
    with pytest.raises(LLMError) as exc:
        await session.run()
    assert exc.value.retryable and "wrap-up" in str(exc.value)


# ===================== bad tool arguments, bad paths =====================


async def test_invalid_tool_arguments_are_reported_to_the_model_which_can_correct_itself():
    session, llm, source = make_session(
        [
            tool_reply(tool_use("read_file", path="app/auth.py", start=0)),  # start must be >= 1
            tool_reply(tool_use("read_file", path="app/auth.py", start=1, end=3)),
            FINAL,
        ]
    )
    turn = await session.run()

    (bad,) = blocks(llm.calls[1]["messages"][2], ToolResultBlock)
    assert bad.is_error
    assert "invalid arguments for read_file" in bad.content and "start" in bad.content
    (good,) = blocks(llm.calls[2]["messages"][4], ToolResultBlock)
    assert not good.is_error and "auth line 2" in good.content
    assert turn.stop_reason == "final"
    assert source.calls == [("get_file", "app/auth.py")]  # the invalid call never ran
    assert [r.is_error for r in session.tool_records] == [True, False]


async def test_missing_required_argument():
    session, llm, _ = make_session([tool_reply(tool_use("grep_repo")), FINAL])
    await session.run()
    (bad,) = blocks(llm.calls[1]["messages"][2], ToolResultBlock)
    assert bad.is_error and "pattern: Field required" in bad.content


@pytest.mark.parametrize(
    "path",
    ["../../etc/passwd", "/etc/passwd", "app/../../secrets", "%2e%2e/%2e%2e/x", "app\\..\\x"],
)
async def test_path_traversal_attempt_is_rejected_and_never_reaches_github(path):
    session, llm, source = make_session(
        [
            tool_reply(tool_use("read_file", path=path)),
            tool_reply(tool_use("read_file", path="app/db.py")),
            FINAL,
        ]
    )
    turn = await session.run()

    (rejected,) = blocks(llm.calls[1]["messages"][2], ToolResultBlock)
    assert rejected.is_error and (
        "not allowed" in rejected.content
        or "relative" in rejected.content
        or "'..'" in rejected.content
    )
    assert source.calls == [("get_file", "app/db.py")]  # ONLY the legitimate request was made
    assert turn.stop_reason == "final"  # and the loop carried on normally
    assert session.tool_records[0].is_error and not session.tool_records[1].is_error


async def test_unknown_tool_is_reported_not_crashed_on():
    session, llm, _ = make_session([tool_reply(tool_use("run_shell", cmd="ls")), FINAL])
    turn = await session.run()
    (bad,) = blocks(llm.calls[1]["messages"][2], ToolResultBlock)
    assert (
        bad.is_error and "unknown tool 'run_shell'" in bad.content and turn.stop_reason == "final"
    )


async def test_repeating_the_exact_same_call_is_refused():
    same = lambda: tool_reply(tool_use("read_file", path="app/db.py"))  # noqa: E731
    session, llm, source = make_session([same(), same(), FINAL])
    await session.run()
    (again,) = blocks(llm.calls[2]["messages"][4], ToolResultBlock)
    assert again.is_error and "already made this exact call" in again.content
    assert source.calls == [("get_file", "app/db.py")]


async def test_the_total_tool_call_cap_is_enforced_inside_the_loop():
    cfg = settings(tool_max_calls_per_review=1)
    session, llm, _ = make_session(
        [
            tool_reply(tool_use("list_tests", path="a")),
            tool_reply(tool_use("list_tests", path="b")),
            FINAL,
        ],
        cfg=cfg,
    )
    await session.run()
    (refused,) = blocks(llm.calls[2]["messages"][4], ToolResultBlock)
    assert refused.is_error and "tool call limit reached" in refused.content


# ===================== other failures =====================


async def test_an_llm_error_mid_loop_propagates_and_earlier_work_is_still_recorded():
    session, _, _ = make_session(
        [tool_reply(tool_use("list_tests")), LLMError("LLM API returned HTTP 529", retryable=True)]
    )
    with pytest.raises(LLMError):
        await session.run()
    assert [c.status for c in session.calls] == ["ok", "error"]
    assert len(session.tool_records) == 1


# ===================== context management =====================


async def test_old_tool_outputs_are_elided_when_the_conversation_grows_too_large():
    big = {
        f"f{n}.py": "\n".join(f"content of file {n} line {i}" for i in range(150)) for n in range(3)
    }
    session, llm, _ = make_session(
        [
            tool_reply(tool_use("read_file", path="f0.py", end=150)),
            tool_reply(tool_use("read_file", path="f1.py", end=150)),
            tool_reply(tool_use("read_file", path="f2.py", end=150)),
            FINAL,
        ],
        files=big,
        limits=AgentLimits(context_token_limit=2500, token_budget=500_000),
    )
    await session.run()

    final_messages = llm.calls[-1]["messages"]
    results = [b for m in final_messages for b in blocks(m, ToolResultBlock)]
    assert len(results) == 3
    assert results[0].content.startswith("[output elided to save context")
    assert "read_file(path='f0.py'" in results[0].content  # the stub says what to re-request
    assert "content of file 2 line 0" in results[2].content  # the newest result is intact


async def test_the_task_message_is_never_elided():
    big = {"f.py": "\n".join(f"line {i} " * 10 for i in range(150))}
    session, llm, _ = make_session(
        [
            tool_reply(tool_use("read_file", path="f.py", end=150)),
            tool_reply(tool_use("list_tests")),
            FINAL,
        ],
        files=big,
        limits=AgentLimits(context_token_limit=100, token_budget=500_000),
    )
    await session.run()
    assert llm.calls[-1]["messages"][0].content == "Review this diff."


# ===================== logging =====================


async def test_every_tool_call_is_logged_with_arguments_and_output_size():
    session, _, _ = make_session(
        [
            tool_reply(tool_use("read_file", path="app/auth.py", end=2)),
            tool_reply(tool_use("grep_repo", pattern="def query")),
            FINAL,
        ]
    )
    with capture_logs() as logs:
        await session.run()
    calls = [e for e in logs if e["event"] == "tool_call"]
    assert [(e["tool"], e["step"], e["is_error"]) for e in calls] == [
        ("read_file", 1, False),
        ("grep_repo", 2, False),
    ]
    assert calls[0]["arguments"] == {"path": "app/auth.py", "end": 2}
    assert all(e["output_chars"] > 0 and e["chunk_index"] == 0 for e in calls)


async def test_hitting_a_limit_is_logged_as_a_warning():
    session, _, _ = make_session(
        [tool_reply(tool_use("list_tests")), FINAL], limits=AgentLimits(max_steps=1)
    )
    with capture_logs() as logs:
        await session.run()
    (hit,) = [e for e in logs if e["event"] == "agent_limit_hit"]
    assert (hit["reason"], hit["steps"], hit["log_level"]) == ("max_steps", 1, "warning")
