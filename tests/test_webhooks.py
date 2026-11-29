import asyncio

import pytest
from sqlalchemy import text

from app.db.engine import create_engine
from app.services.webhook_service import verify_signature
from tests.conftest import WEBHOOK_SECRET, pr_payload, queued_jobs, reviews_in_db, sign


def post(client, body, *, event="pull_request", signature=None, delivery="d-1"):
    headers = {"X-GitHub-Event": event, "X-GitHub-Delivery": delivery}
    if signature is not None:
        headers["X-Hub-Signature-256"] = signature
    return client.post("/webhooks/github", content=body, headers=headers)


def post_signed(client, body, **kwargs):
    return post(client, body, signature=sign(body), **kwargs)


def jobs(client) -> list[dict]:
    return queued_jobs(client.redis)


# --- signature function (unit) ---


def test_verify_signature_matches_github_documented_example():
    # Test vector from GitHub's "Validating webhook deliveries" docs.
    header = "sha256=757107ea0eb2509fc211221cce984b8a37570b6d7586c22c46f4379c8b043e17"
    assert verify_signature("It's a Secret to Everybody", b"Hello, World!", header)


def test_verify_signature_rejects_non_ascii_header_without_crashing():
    assert not verify_signature("s", b"body", "sha256=é")


# --- the handler only validates, records, enqueues and answers ---


@pytest.mark.parametrize("action", ["opened", "synchronize", "reopened"])
def test_valid_webhook_records_the_delivery_enqueues_a_job_and_returns_200(client, action):
    response = post_signed(client, pr_payload(action))
    assert (response.status_code, response.json()) == (200, {"status": "accepted"})

    (row,) = reviews_in_db(client)
    assert (row["status"], row["head_sha"], row["delivery_id"], row["attempts"]) == (
        "queued",
        "abc123",
        "d-1",
        0,  # nothing has run yet: the review is only queued
    )

    (queued,) = jobs(client)
    assert queued["review_id"] == row["id"]
    assert queued["job"] == {
        "delivery_id": "d-1",
        "repo_full_name": "octo/repo",
        "pr_number": 7,
        "head_sha": "abc123",
        "installation_id": 999,
    }


def test_the_handler_does_not_run_the_review_itself(client):
    # No LLM key, no GitHub mock: if the handler tried to review, this would blow up.
    assert post_signed(client, pr_payload()).status_code == 200
    assert reviews_in_db(client)[0]["status"] == "queued"


def test_if_redis_is_down_the_handler_returns_503_and_the_delivery_can_be_retried(
    client, monkeypatch
):
    queue = client.app.state.review_queue
    working_enqueue = queue.enqueue

    def boom(*args, **kwargs):
        raise ConnectionError("redis is down")

    monkeypatch.setattr(queue, "enqueue", boom)
    response = post_signed(client, pr_payload(), delivery="d-1")
    assert response.status_code == 503

    (row,) = reviews_in_db(client)
    assert row["status"] == "failed" and "enqueue" in row["error"]  # not left looking 'queued'
    assert jobs(client) == []

    monkeypatch.setattr(queue, "enqueue", working_enqueue)  # Redis is back
    retry = post_signed(client, pr_payload(), delivery="d-1")  # GitHub redelivers
    assert retry.json() == {"status": "accepted"}
    assert len(jobs(client)) == 1


# --- authentication and filtering ---


def test_missing_signature_is_rejected(client):
    assert post(client, pr_payload()).status_code == 401
    assert jobs(client) == [] and reviews_in_db(client) == []


def test_invalid_signature_is_rejected(client):
    body = pr_payload()
    assert post(client, body, signature=sign(body, secret="wrong")).status_code == 401
    assert jobs(client) == [] and reviews_in_db(client) == []


def test_signature_without_sha256_prefix_is_rejected(client):
    body = pr_payload()
    response = post(client, body, signature=sign(body).removeprefix("sha256="))
    assert response.status_code == 401


def test_tampered_body_is_rejected(client):
    response = post(client, pr_payload("closed"), signature=sign(pr_payload("opened")))
    assert response.status_code == 401


def test_other_event_types_are_ignored(client):
    body = b'{"zen": "Keep it logically awesome."}'
    response = post_signed(client, body, event="ping")
    assert (response.status_code, response.json()) == (200, {"status": "ignored"})
    assert jobs(client) == [] and reviews_in_db(client) == []


def test_unhandled_pull_request_action_is_ignored(client):
    response = post_signed(client, pr_payload("closed"))
    assert response.json() == {"status": "ignored"}
    assert jobs(client) == [] and reviews_in_db(client) == []


def test_signed_but_malformed_payload_returns_400(client):
    assert post_signed(client, b'{"action": "opened"}').status_code == 400
    assert jobs(client) == []


def test_secret_never_appears_in_response(client):
    response = post(client, pr_payload(), signature="sha256=bad")
    assert WEBHOOK_SECRET not in response.text


# --- idempotency: duplicate deliveries never create a second job ---


def test_duplicate_delivery_is_not_enqueued_twice(client):
    body = pr_payload()
    first = post_signed(client, body, delivery="d-1")
    second = post_signed(client, body, delivery="d-1")  # GitHub redelivering the same event

    assert first.json() == {"status": "accepted"}
    assert second.json() == {"status": "duplicate"}
    assert len(jobs(client)) == 1
    assert len(reviews_in_db(client)) == 1


def test_different_events_for_the_same_commit_are_one_job(client):
    post_signed(client, pr_payload("opened"), delivery="d-1")
    again = post_signed(client, pr_payload("reopened"), delivery="d-2")
    assert again.json() == {"status": "duplicate"}
    assert len(jobs(client)) == 1


def test_new_commit_on_same_pr_enqueues_a_job_for_the_new_sha_only(client):
    post_signed(client, pr_payload("opened", sha="aaa111"), delivery="d-1")
    pushed = post_signed(client, pr_payload("synchronize", sha="bbb222"), delivery="d-2")

    assert pushed.json() == {"status": "accepted"}
    assert [j["job"]["head_sha"] for j in jobs(client)] == ["aaa111", "bbb222"]

    old = post_signed(client, pr_payload("synchronize", sha="aaa111"), delivery="d-3")
    assert old.json() == {"status": "duplicate"}
    assert len(jobs(client)) == 2


def test_same_sha_in_a_different_pr_is_a_separate_job(client):
    post_signed(client, pr_payload(number=7), delivery="d-1")
    other = post_signed(client, pr_payload(number=8), delivery="d-2")
    assert other.json() == {"status": "accepted"}
    assert len(jobs(client)) == 2


def test_sha_comparison_ignores_case(client):
    post_signed(client, pr_payload(sha="ABC123"), delivery="d-1")
    again = post_signed(client, pr_payload(sha="abc123"), delivery="d-2")
    assert again.json() == {"status": "duplicate"}
    assert reviews_in_db(client)[0]["head_sha"] == "abc123"
    assert jobs(client)[0]["job"]["head_sha"] == "abc123"


def test_a_failed_review_is_enqueued_again_when_the_event_is_redelivered(client):
    post_signed(client, pr_payload(), delivery="d-1")

    async def mark_failed():
        engine = create_engine(client.database_url)
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE reviews SET status = 'failed', error = 'boom'"))
        await engine.dispose()

    asyncio.run(mark_failed())

    retry = post_signed(client, pr_payload(), delivery="d-1")
    assert retry.json() == {"status": "accepted"}
    assert len(jobs(client)) == 2
    (row,) = reviews_in_db(client)
    assert (row["status"], row["error"]) == ("queued", None)


# --- health + request id + startup ---


def test_health(client):
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_request_id_is_generated_and_echoed(client):
    assert client.get("/health").headers["X-Request-ID"]
    assert (
        client.get("/health", headers={"X-Request-ID": "my-id"}).headers["X-Request-ID"] == "my-id"
    )


def test_the_web_app_starts_without_an_llm_key(client):
    # the key now belongs to the worker; the app only needs the queue and the database
    assert client.app.state.review_queue is not None
