import asyncio
from decimal import Decimal

import pytest
from sqlalchemy import text

from app.db import repositories as repo
from app.db.engine import create_engine
from app.schemas.github import ReviewJob
from tests.conftest import ADMIN_TOKEN
from tests.harness import STALE

AUTH = {"X-Admin-Token": ADMIN_TOKEN}


def metrics_row(version="v1", **kw) -> dict:
    return {
        "outcome": "completed",
        "prompt_version": version,
        "prompt_fingerprint": "abc",
        "model": "openai/gpt-oss-120b",
        "review_mode": "agent",
        "input_tokens": 1000,
        "output_tokens": 200,
        "cost_usd": Decimal("0.1"),
        "llm_latency_ms": 800,
        "duration_ms": 1000,
        "llm_calls": 2,
        "steps": 2,
        "tool_calls": 1,
        "chunks": 1,
        "chunks_failed": 0,
        "cache_hits": 0,
        "cache_misses": 1,
        "comments_posted": 2,
        **kw,
    }


def seed(client, *rows: tuple[dict, int]) -> None:
    """Insert (metrics row, age in days) pairs through the real repository code."""

    async def go() -> None:
        engine = create_engine(client.database_url)
        try:
            for i, (row, age_days) in enumerate(rows):
                job = ReviewJob(
                    delivery_id=f"d{i}",
                    repo_full_name="octo/repo",
                    pr_number=100 + i,
                    head_sha=f"sha{i}",
                    installation_id=1,
                )
                review_id = await repo.claim_review(engine, job, STALE)
                status = "failed" if row["outcome"] == "failed" else row["outcome"]
                await repo.finish_review(engine, review_id, status=status, metrics=row)
                if age_days:
                    async with engine.begin() as conn:
                        await conn.execute(
                            text(
                                "UPDATE review_metrics"
                                " SET created_at = now() - make_interval(days => :d)"
                                " WHERE review_id = :id"
                            ),
                            {"d": age_days, "id": review_id},
                        )
        finally:
            await engine.dispose()

    asyncio.run(go())


def stats(client, **params) -> dict:
    response = client.get("/admin/stats", headers=AUTH, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def by_version(body: dict) -> dict:
    return {v["prompt_version"]: v for v in body["by_prompt_version"]}


# ---------- access ----------


def test_without_a_configured_token_the_stats_endpoint_does_not_exist(
    client_without_admin_token,
):
    assert client_without_admin_token.get("/admin/stats", headers=AUTH).status_code == 404


@pytest.mark.parametrize("headers", [{}, {"X-Admin-Token": "wrong"}])
def test_stats_need_the_admin_token(client, headers):
    assert client.get("/admin/stats", headers=headers).status_code == 401


@pytest.mark.parametrize("days", [0, -1, 366, "x"])
def test_the_window_must_be_between_1_and_365_days(client, days):
    assert client.get("/admin/stats", headers=AUTH, params={"days": days}).status_code == 422


# ---------- content ----------


def test_empty_database_gives_an_empty_but_complete_answer(client):
    body = stats(client)
    assert body["by_prompt_version"] == [] and body["total_cost_usd"] is None
    assert body["window_days"] == 30
    assert body["configured_prompt_version"] == "v2"
    assert {"v1", "v2", "v3"} <= set(body["available_prompt_versions"])


def test_cost_and_latency_are_summarised_per_prompt_version(client):
    seed(
        client,
        (metrics_row("v1", cost_usd=Decimal("0.10"), duration_ms=1000, comments_posted=2), 0),
        (
            metrics_row(
                "v1",
                cost_usd=Decimal("0.30"),
                duration_ms=3000,
                comments_posted=4,
                cache_hits=1,
                cache_misses=0,
            ),
            0,
        ),
        (metrics_row("v3", cost_usd=Decimal("0.05"), duration_ms=500, steps=0), 0),
    )
    body = stats(client)
    v1, v3 = by_version(body)["v1"], by_version(body)["v3"]

    assert [v["prompt_version"] for v in body["by_prompt_version"]] == ["v1", "v3"]
    assert (v1["reviews"], v1["completed"], v1["failed"], v1["skipped"]) == (2, 2, 0, 0)
    assert v1["cost_usd"] == 0.4 and v1["avg_cost_usd"] == 0.2
    assert (v1["input_tokens"], v1["output_tokens"]) == (2000, 400)
    assert v1["duration_ms"] == {"avg": 2000, "p50": 2000, "p95": 2900}  # interpolated
    assert v1["avg_llm_latency_ms"] == 800
    assert (v1["avg_steps"], v1["avg_comments_posted"]) == (2.0, 3.0)
    assert v1["cache_hit_rate"] == 0.5  # 1 hit, 1 miss
    assert v1["models"] == ["openai/gpt-oss-120b"]
    assert (v3["reviews"], v3["cost_usd"], v3["avg_steps"]) == (1, 0.05, 0.0)
    assert body["total_cost_usd"] == 0.45


def test_failed_and_skipped_reviews_are_counted_and_their_spend_is_included(client):
    seed(
        client,
        (metrics_row("v2", cost_usd=Decimal("0.2")), 0),
        (metrics_row("v2", outcome="failed", cost_usd=Decimal("0.4"), comments_posted=0), 0),
        (metrics_row("v2", outcome="skipped", cost_usd=Decimal("0.1"), comments_posted=0), 0),
    )
    v2 = by_version(stats(client))["v2"]
    assert (v2["reviews"], v2["completed"], v2["failed"], v2["skipped"]) == (3, 1, 1, 1)
    assert v2["cost_usd"] == pytest.approx(0.7)  # failed reviews cost real money


def test_unpriced_reviews_are_flagged_and_left_out_of_the_money_totals(client):
    seed(
        client,
        (metrics_row("v1", cost_usd=Decimal("0.2")), 0),
        (metrics_row("v1", cost_usd=None, model="mystery-model"), 0),
    )
    v1 = by_version(stats(client))["v1"]
    assert v1["unpriced_reviews"] == 1
    assert v1["cost_usd"] == 0.2 and v1["avg_cost_usd"] == 0.2  # the unknown one is not a $0
    assert v1["models"] == ["openai/gpt-oss-120b", "mystery-model"]
    assert (v1["input_tokens"], v1["reviews"]) == (2000, 2)  # but its tokens still count


def test_a_version_with_no_cache_lookups_has_no_hit_rate(client):
    seed(client, (metrics_row("v1", cache_hits=0, cache_misses=0), 0))
    assert by_version(stats(client))["v1"]["cache_hit_rate"] is None


def test_the_days_parameter_limits_the_window(client):
    seed(
        client,
        (metrics_row("v1", cost_usd=Decimal("0.1")), 1),
        (metrics_row("v1", cost_usd=Decimal("0.5")), 60),
    )
    assert by_version(stats(client))["v1"]["reviews"] == 1  # default 30 days
    assert by_version(stats(client, days=7))["v1"]["cost_usd"] == 0.1
    wide = stats(client, days=90)
    assert by_version(wide)["v1"]["cost_usd"] == 0.6 and wide["window_days"] == 90


# ---------- the repository behind it ----------


def test_rerunning_a_review_replaces_its_metrics_row(client):
    async def go():
        engine = create_engine(client.database_url)
        try:
            job = ReviewJob(
                delivery_id="d", repo_full_name="o/r", pr_number=1, head_sha="s", installation_id=1
            )
            review_id = await repo.claim_review(engine, job, STALE)
            await repo.finish_review(
                engine, review_id, status="failed", metrics=metrics_row(outcome="failed")
            )
            await repo.finish_review(
                engine,
                review_id,
                status="completed",
                metrics=metrics_row(cost_usd=Decimal("0.7"), comments_posted=5),
            )
            return await repo.get_review_metrics(engine, review_id)
        finally:
            await engine.dispose()

    row = asyncio.run(go())
    assert (row["outcome"], row["cost_usd"], row["comments_posted"]) == (
        "completed",
        Decimal("0.700000"),
        5,
    )


def test_deleting_a_review_deletes_its_metrics(client):
    seed(client, (metrics_row(), 0))

    async def go():
        engine = create_engine(client.database_url)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("DELETE FROM reviews"))
            async with engine.connect() as conn:
                return (await conn.execute(text("SELECT count(*) FROM review_metrics"))).scalar()
        finally:
            await engine.dispose()

    assert asyncio.run(go()) == 0
