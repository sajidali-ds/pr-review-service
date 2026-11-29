"""Webhook -> Redis -> a real RQ worker -> GitHub, with Postgres as the record. Only the
LLM and GitHub are fake."""

import respx

from app.db import repositories as repo
from tests.conftest import ADMIN_TOKEN, pr_payload, reviews_in_db, sign
from tests.fake_github import FakeGitHub
from tests.fakes import FakeLLM
from tests.harness import DIFF, c, make_job, reply
from tests.worker_support import (
    failed_registry,
    rq_queue,
    run_worker,
    scheduled_registry,
    use_fake_dependencies,
)


def webhook(client, sha="abc123", delivery="d-1"):
    body = pr_payload(sha=sha)
    return client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": delivery,
            "X-Hub-Signature-256": sign(body),
        },
    )


def test_a_webhook_is_reviewed_by_the_worker_and_posted_once(client, monkeypatch, rsa_keys):
    llm = FakeLLM([reply(c())])
    use_fake_dependencies(monkeypatch, llm=llm, rsa_key=rsa_keys[0])
    with respx.mock(assert_all_called=False) as mock:
        github = FakeGitHub(mock, diff=DIFF)

        assert webhook(client).json() == {"status": "accepted"}
        assert github.posts == []  # the webhook alone reviews nothing
        assert rq_queue(client.redis).count == 1

        run_worker(client.redis)

    (row,) = reviews_in_db(client)
    assert (row["status"], row["attempts"], row["post_mode"]) == ("completed", 1, "inline")
    assert row["rq_job_id"] is not None
    assert len(github.posts) == 1 and github.posts[0]["comments"][0]["line"] == 13
    assert rq_queue(client.redis).count == 0 and failed_registry(client.redis).count == 0


def test_a_transient_failure_schedules_a_retry_in_redis_instead_of_failing(
    client, monkeypatch, rsa_keys
):
    use_fake_dependencies(monkeypatch, llm=FakeLLM([reply(c())]), rsa_key=rsa_keys[0])
    with respx.mock(assert_all_called=False) as mock:
        FakeGitHub(mock, diff=DIFF, post_statuses=[502])
        webhook(client)
        run_worker(client.redis)

    (row,) = reviews_in_db(client)
    assert (row["status"], row["attempts"]) == ("queued", 1)
    assert "HTTP 502" in row["error"] and row["next_retry_at"] is not None
    assert failed_registry(client.redis).count == 0  # a retry is not a failure
    (scheduled,) = scheduled_registry(client.redis).get_job_ids()
    retry_job = rq_queue(client.redis).fetch_job(scheduled)
    assert retry_job.kwargs["review_id"] == row["id"]


def test_a_permanent_failure_is_not_retried_and_can_be_recovered_by_an_admin(
    client, monkeypatch, rsa_keys
):
    llm = FakeLLM([reply(c()), reply(c())])
    use_fake_dependencies(monkeypatch, llm=llm, rsa_key=rsa_keys[0])
    headers = {"X-Admin-Token": ADMIN_TOKEN}
    with respx.mock(assert_all_called=False) as mock:
        github = FakeGitHub(mock, diff=DIFF, post_statuses=[404])
        webhook(client)
        run_worker(client.redis)

        # no retry anywhere, the job is in the failed registry, the row says failed
        assert scheduled_registry(client.redis).count == 0
        (row,) = reviews_in_db(client)
        assert (row["status"], row["attempts"]) == ("failed", 1)
        (failed,) = client.get("/admin/failed", headers=headers).json()["jobs"]

        # the cause is fixed; an admin re-enqueues the job
        github.post_statuses[:] = [200]
        assert (
            client.post(f"/admin/failed/{failed['job_id']}/requeue", headers=headers).status_code
            == 200
        )
        run_worker(client.redis)

    (row,) = reviews_in_db(client)
    assert (row["status"], row["attempts"], row["error"]) == ("completed", 2, None)
    assert failed_registry(client.redis).count == 0
    assert len(github.posts) == 2  # the rejected attempt, then the successful one


def test_the_same_job_enqueued_twice_posts_only_one_review(client, monkeypatch, rsa_keys):
    use_fake_dependencies(monkeypatch, llm=FakeLLM([reply(c())]), rsa_key=rsa_keys[0])
    with respx.mock(assert_all_called=False) as mock:
        github = FakeGitHub(mock, diff=DIFF)
        webhook(client)
        (row,) = reviews_in_db(client)
        # the queue delivers at least once: simulate a duplicate of the very same job
        client.app.state.review_queue.enqueue(row["id"], make_job())
        assert rq_queue(client.redis).count == 2

        run_worker(client.redis)

    assert len(github.posts) == 1  # the second copy found the review done and did nothing
    assert (reviews_in_db(client)[0]["attempts"]) == 1


def test_duplicate_webhooks_never_reach_the_worker_twice(client, monkeypatch, rsa_keys):
    use_fake_dependencies(monkeypatch, llm=FakeLLM([reply(c())]), rsa_key=rsa_keys[0])
    with respx.mock(assert_all_called=False) as mock:
        github = FakeGitHub(mock, diff=DIFF)
        statuses = [webhook(client, delivery="d-1").json()["status"] for _ in range(3)]
        assert statuses == ["accepted", "duplicate", "duplicate"]
        assert rq_queue(client.redis).count == 1
        run_worker(client.redis)
    assert len(github.posts) == 1


async def _noop(*args, **kwargs):  # keeps `repo` import used for readability of intent
    return await repo.get_review(*args, **kwargs)
