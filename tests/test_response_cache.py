import json
from decimal import Decimal

import fakeredis
import pytest

from app.clients.llm.base import LLMError
from app.db import repositories as repo
from app.schemas.diff import Chunk, DiffPiece
from app.schemas.review import ChunkReview, ReviewComment, ReviewRun
from app.services.response_cache import (
    CachingReviewer,
    InMemoryResponseCache,
    RedisResponseCache,
    cache_key,
    decode,
    encode,
)
from tests import sample_diffs as d
from tests.harness import CALL_COST, FAKE_PRICES, c, make_job, reply, settings

# ---------- the key ----------

BASE = dict(
    model="m1",
    prompt_version="v2",
    prompt_fingerprint="fp1",
    mode="agent",
    scope="octo/repo",
    chunk="=== a.py ===\n1 + x",
)


def test_the_same_inputs_give_the_same_key():
    assert cache_key(**BASE) == cache_key(**dict(BASE))


@pytest.mark.parametrize(
    ("field", "other"),
    [
        ("model", "m2"),
        ("prompt_version", "v3"),
        ("prompt_fingerprint", "fp2"),  # someone edited the prompt text in place
        ("mode", "single_pass"),
        ("scope", "other/repo"),  # never share answers between repositories
        ("chunk", "=== a.py ===\n1 + y"),
    ],
)
def test_changing_anything_that_changes_the_answer_changes_the_key(field, other):
    assert cache_key(**{**BASE, field: other}) != cache_key(**BASE)


def test_key_keeps_model_and_prompt_version_readable():
    key = cache_key(**BASE)
    assert key.startswith("reviewcache:v1:m1:v2:")


def test_fields_cannot_be_shifted_into_each_other_to_collide():
    a = cache_key(**{**BASE, "mode": "agent", "scope": "x"})
    b = cache_key(**{**BASE, "mode": "agen", "scope": "tx"})
    assert a != b


# ---------- the stored format ----------


def comment(**kw) -> ReviewComment:
    return ReviewComment(
        **{
            "file": "a.py",
            "line": 3,
            "severity": "high",
            "category": "bug",
            "comment": "x",
            "confidence": 0.8,
            **kw,
        }
    )


def test_comments_round_trip():
    comments = [comment(), comment(line=9, severity="low", category="style", confidence=0.65)]
    assert decode(encode(comments)) == comments


def test_an_empty_answer_round_trips_it_is_a_real_answer_too():
    assert decode(encode([])) == []


@pytest.mark.parametrize("raw", ["", "not json", "{}", '{"comments": [{"file": "a"}]}', "[1]"])
def test_unreadable_entries_decode_to_none(raw):
    assert decode(raw) is None


# ---------- the caching reviewer ----------


def chunk(index=0, text="=== a.py ===\n1 + x") -> Chunk:
    return Chunk(
        index=index,
        pieces=[DiffPiece(path="a.py", text=text, tokens=5, new_start=1, new_end=1)],
    )


class Inner:
    """Stands in for ChunkReviewer / AgentChunkReviewer and counts how often it is asked."""

    def __init__(self, *results: ChunkReview) -> None:
        self.results = list(results)
        self.asked = 0

    async def review_chunk(self, ch, total, *, nonce=None) -> ChunkReview:
        self.asked += 1
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        return result.model_copy(update={"chunk_index": ch.index})


def answer(*comments, **kw) -> ChunkReview:
    return ChunkReview(chunk_index=0, comments=list(comments), calls=[], **kw)


def reviewer(inner, cache, **kw) -> CachingReviewer:
    return CachingReviewer(
        inner,
        cache,
        model="m1",
        prompt_version="v2",
        prompt_fingerprint="fp1",
        mode="agent",
        scope="octo/repo",
        ttl_seconds=60,
        **kw,
    )


async def test_the_second_identical_chunk_is_answered_from_the_cache():
    inner, cache = Inner(answer(comment())), InMemoryResponseCache()
    r = reviewer(inner, cache)

    first = await r.review_chunk(chunk(), 1)
    second = await r.review_chunk(chunk(), 1)

    assert inner.asked == 1  # the model was asked once
    assert (first.cache, second.cache) == ("miss", "hit")
    assert second.comments == first.comments
    assert second.calls == []  # a hit costs no model calls, so no tokens


async def test_a_hit_belongs_to_the_chunk_being_reviewed_now_not_the_one_that_was_stored():
    inner, cache = Inner(answer(comment())), InMemoryResponseCache()
    r = reviewer(inner, cache)
    await r.review_chunk(chunk(index=0), 3)
    hit = await r.review_chunk(chunk(index=2), 3)  # same text, now the third chunk
    assert (hit.cache, hit.chunk_index) == ("hit", 2)


async def test_a_different_chunk_is_a_miss():
    inner, cache = Inner(answer()), InMemoryResponseCache()
    r = reviewer(inner, cache)
    await r.review_chunk(chunk(text="one"), 1)
    await r.review_chunk(chunk(text="two"), 1)
    assert inner.asked == 2


async def test_nothing_to_report_is_cached_as_well():
    inner, cache = Inner(answer()), InMemoryResponseCache()
    r = reviewer(inner, cache)
    await r.review_chunk(chunk(), 1)
    assert (await r.review_chunk(chunk(), 1)).cache == "hit"
    assert inner.asked == 1


async def test_a_failed_chunk_is_not_cached_so_the_next_try_asks_again():
    failed = ChunkReview(chunk_index=0, comments=[], calls=[], error="LLM call failed: boom")
    inner, cache = Inner(failed, answer(comment())), InMemoryResponseCache()
    r = reviewer(inner, cache)
    assert (await r.review_chunk(chunk(), 1)).ok is False
    assert cache.data == {}
    assert (await r.review_chunk(chunk(), 1)).ok is True
    assert inner.asked == 2


@pytest.mark.parametrize("stop", ["max_steps", "token_budget", "timeout"])
async def test_an_answer_cut_short_by_a_limit_is_not_cached(stop):
    inner, cache = Inner(answer(comment(), agent_stop=stop)), InMemoryResponseCache()
    await reviewer(inner, cache).review_chunk(chunk(), 1)
    assert cache.data == {}  # it would be served until the TTL instead of being retried


async def test_an_answer_that_ended_normally_in_agent_mode_is_cached():
    inner, cache = Inner(answer(comment(), agent_stop="final")), InMemoryResponseCache()
    await reviewer(inner, cache).review_chunk(chunk(), 1)
    assert len(cache.data) == 1


async def test_entries_are_written_with_the_configured_ttl():
    redis = fakeredis.FakeAsyncRedis()
    r = reviewer(Inner(answer(comment())), RedisResponseCache(redis))
    await r.review_chunk(chunk(), 1)
    (key,) = [k async for k in redis.scan_iter("reviewcache:*")]
    assert 0 < await redis.ttl(key) <= 60
    assert (await r.review_chunk(chunk(), 1)).cache == "hit"  # bytes from Redis decode fine


async def test_a_corrupt_entry_is_treated_as_a_miss_and_replaced():
    inner, cache = Inner(answer(comment())), InMemoryResponseCache()
    r = reviewer(inner, cache)
    cache.data[r.key_for(chunk())] = "{garbage"
    result = await r.review_chunk(chunk(), 1)
    assert (result.cache, inner.asked) == ("miss", 1)
    assert decode(cache.data[r.key_for(chunk())]) == [comment()]


class BrokenCache:
    async def get(self, key):
        raise ConnectionError("redis is down")

    async def set(self, key, value, ttl_seconds):
        raise ConnectionError("redis is down")


async def test_a_cache_outage_never_fails_the_review():
    inner = Inner(answer(comment()))
    result = await reviewer(inner, BrokenCache()).review_chunk(chunk(), 1)
    assert result.ok and result.comments == [comment()]
    assert (result.cache, inner.asked) == ("error", 1)


async def test_review_chunks_counts_hits_and_misses_across_a_run():
    inner, cache = Inner(answer()), InMemoryResponseCache()
    r = reviewer(inner, cache)
    await r.review_chunk(chunk(text="seen before"), 1)
    run = await r.review_chunks([chunk(0, "seen before"), chunk(1, "new")])
    assert isinstance(run, ReviewRun) and run.prompt_version == "v2"
    assert (run.cache_hits, run.cache_misses) == (1, 1)


# ---------- end to end: the money it saves ----------

TWO_FILES = d.added_file("a.py", 40) + d.added_file("b.py", 40)


def cfg(**kw):
    return settings(chunk_token_budget=600, model_prices=FAKE_PRICES, **kw)


async def test_a_new_push_that_leaves_the_diff_unchanged_costs_nothing(make_harness):
    cache = InMemoryResponseCache()
    found = reply(c(file="a.py", line=5, text="Loop is off by one"))

    # the model is only scripted for ONE answer: a second call would crash the test
    h = make_harness(
        [found], diff=d.added_file("a.py", 40), cfg=cfg(), cache=cache, head_shas=("abc123",)
    )
    first = await h.review(make_job(sha="abc123"))
    assert h.llm.calls and len(h.llm.calls) == 1

    h.github.head_shas = ["def456"]  # an unrelated commit; the diff is the same
    second = await h.review(make_job(sha="def456", delivery="d-2"))

    assert len(h.llm.calls) == 1  # no new model call
    assert h.github.posts[0]["comments"] == h.github.posts[1]["comments"]
    m1 = await repo.get_review_metrics(h.engine, first["id"])
    m2 = await repo.get_review_metrics(h.engine, second["id"])
    assert (m1["cost_usd"], m1["cache_hits"], m1["cache_misses"]) == (Decimal(CALL_COST), 0, 1)
    assert (m2["cost_usd"], m2["cache_hits"], m2["cache_misses"]) == (Decimal("0"), 1, 0)
    assert (m2["input_tokens"], m2["output_tokens"], m2["llm_calls"]) == (0, 0, 0)
    assert second["input_tokens"] == 0  # the reviews row agrees


async def test_a_retry_after_a_failed_post_does_not_pay_for_the_review_again(make_harness):
    """The model answered, then GitHub returned 500 when we posted. The job is retried; the
    retry must come entirely from the cache."""
    h = make_harness(
        [reply(c(file="a.py", line=5, text="Bug in a")), reply(c(file="b.py", line=5, text="b"))],
        diff=TWO_FILES,
        cfg=cfg(),
        cache=InMemoryResponseCache(),
        post_statuses=(500, 200),
    )
    job = make_job()
    review = await h.review(job)
    assert review["status"] == "queued" and len(h.retries) == 1  # retry scheduled
    assert len(h.llm.calls) == 2

    await h.attempt(review["id"], job)  # the retry
    review = await repo.get_review(h.engine, review["id"])

    assert review["status"] == "completed" and len(h.github.posts) == 2
    assert len(h.llm.calls) == 2  # the retry made no model calls
    m = await repo.get_review_metrics(h.engine, review["id"])
    # the stored row describes the run that finished the review: free, entirely from cache
    assert (m["cache_hits"], m["cache_misses"], m["cost_usd"]) == (2, 0, Decimal("0"))


async def test_a_chunk_that_failed_is_asked_again_while_its_sibling_comes_from_the_cache(
    make_harness,
):
    h = make_harness(
        [
            reply(c(file="a.py", line=5, text="Bug in a")),
            LLMError("overloaded", retryable=True),  # chunk 2 fails this time
            reply(c(file="b.py", line=5, text="Bug in b")),
        ],
        diff=TWO_FILES,
        cfg=cfg(),
        cache=InMemoryResponseCache(),
    )
    first = await h.review()
    assert first["status"] == "completed" and len(h.llm.calls) == 2  # review has a gap

    h.github.head_shas = ["def456"]
    await h.review(make_job(sha="def456", delivery="d-2"))
    assert len(h.llm.calls) == 3  # exactly one new call: for b.py
    bodies = " ".join(x["body"] for x in h.github.posts[-1]["comments"])
    assert "Bug in a" in bodies and "Bug in b" in bodies


async def test_cache_disabled_always_asks_the_model(make_harness):
    cache = InMemoryResponseCache()
    h = make_harness(
        [reply(), reply()],
        diff=d.added_file("a.py", 40),
        cfg=cfg(response_cache_enabled=False),
        cache=cache,
    )
    await h.review(make_job(sha="abc123"))
    h.github.head_shas = ["def456"]
    await h.review(make_job(sha="def456", delivery="d-2"))
    assert len(h.llm.calls) == 2 and cache.data == {}


async def test_changing_the_prompt_version_does_not_reuse_answers(make_harness):
    cache = InMemoryResponseCache()
    one = make_harness([reply()], diff=d.added_file("a.py", 40), cfg=cfg(), cache=cache)
    await one.review()
    other = make_harness(
        [reply()],
        diff=d.added_file("a.py", 40),
        cfg=cfg(prompt_version="v3"),
        cache=cache,
        head_shas=("def456",),
    )
    await other.review(make_job(sha="def456", delivery="d-2"))
    assert len(other.llm.calls) == 1  # v3 had to ask: v1's answer is not v3's
    assert len(cache.data) == 2


async def test_cached_comments_still_go_through_noise_control_with_todays_settings(make_harness):
    cache = InMemoryResponseCache()
    answer_ = reply(c(file="a.py", line=5, confidence=0.7))
    first = make_harness([answer_], diff=d.added_file("a.py", 40), cfg=cfg(), cache=cache)
    await first.review()
    assert len(first.github.posts[0]["comments"]) == 1

    strict = make_harness(
        [],
        diff=d.added_file("a.py", 40),
        cfg=cfg(min_confidence=0.9),
        cache=cache,
        head_shas=("def456",),
    )
    review = await strict.review(make_job(sha="def456", delivery="d-2"))
    assert strict.llm.calls == [] and strict.github.posts == []  # 0.7 < 0.9: filtered, no flush
    rows = await repo.get_comments(strict.engine, review["id"])
    assert [r["suppressed_reason"] for r in rows] == ["low_confidence"]


async def test_a_dead_cache_does_not_stop_the_review(make_harness):
    h = make_harness(
        [reply(c(file="a.py", line=5))],
        diff=d.added_file("a.py", 40),
        cfg=cfg(),
        cache=BrokenCache(),
    )
    review = await h.review()
    assert review["status"] == "completed" and len(h.github.posts) == 1
    m = await repo.get_review_metrics(h.engine, review["id"])
    assert (m["cache_hits"], m["cache_misses"]) == (0, 1)


def test_the_stored_entry_is_plain_json():
    raw = encode([comment()])
    assert json.loads(raw)["comments"][0]["file"] == "a.py"
