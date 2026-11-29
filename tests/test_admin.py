import pytest

from tests.conftest import ADMIN_TOKEN, pr_payload, reviews_in_db, sign
from tests.worker_support import failed_registry, make_setup_fail, rq_queue, run_worker

AUTH = {"X-Admin-Token": ADMIN_TOKEN}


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


def make_a_failed_job(client, monkeypatch) -> str:
    """Webhook -> queue -> a worker that cannot start -> the job lands in the failed registry."""
    assert webhook(client).status_code == 200
    make_setup_fail(monkeypatch)
    run_worker(client.redis)
    (job_id,) = failed_registry(client.redis).get_job_ids()
    return job_id


# ---------- who may call it ----------


@pytest.mark.parametrize(
    ("method", "path"), [("get", "/admin/failed"), ("post", "/admin/failed/x/requeue")]
)
def test_without_a_configured_token_the_admin_api_does_not_exist(
    client_without_admin_token, method, path
):
    response = getattr(client_without_admin_token, method)(path, headers=AUTH)
    assert response.status_code == 404


@pytest.mark.parametrize("headers", [{}, {"X-Admin-Token": "wrong"}, {"X-Admin-Token": ""}])
def test_wrong_or_missing_token_is_rejected(client, headers):
    assert client.get("/admin/failed", headers=headers).status_code == 401
    assert client.post("/admin/failed/x/requeue", headers=headers).status_code == 401


def test_the_token_never_appears_in_a_response(client):
    assert ADMIN_TOKEN not in client.get("/admin/failed", headers={"X-Admin-Token": "x"}).text


# ---------- listing ----------


def test_empty_registry(client):
    response = client.get("/admin/failed", headers=AUTH)
    assert (response.status_code, response.json()) == (200, {"count": 0, "jobs": []})


def test_failed_jobs_are_listed_with_the_database_view_of_the_review(client, monkeypatch):
    job_id = make_a_failed_job(client, monkeypatch)
    body = client.get("/admin/failed", headers=AUTH).json()

    assert body["count"] == 1
    (job,) = body["jobs"]
    assert (job["job_id"], job["repo"], job["pr_number"], job["head_sha"]) == (
        job_id,
        "octo/repo",
        7,
        "abc123",
    )
    assert "worker is misconfigured" in job["error"]
    # the worker recorded the setup failure in Postgres too, so the two views agree
    assert job["review_status"] == "failed"
    (row,) = reviews_in_db(client)
    assert row["status"] == "failed" and "worker setup failed" in row["error"]


# ---------- re-enqueueing ----------


def test_requeue_resets_the_review_and_puts_the_job_back_in_the_queue(client, monkeypatch):
    job_id = make_a_failed_job(client, monkeypatch)
    response = client.post(f"/admin/failed/{job_id}/requeue", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["status"] == "requeued"
    assert failed_registry(client.redis).count == 0
    assert rq_queue(client.redis).count == 1
    (row,) = reviews_in_db(client)
    assert (row["status"], row["error"]) == ("queued", None)  # the job is allowed to run again
    assert client.get("/admin/failed", headers=AUTH).json()["count"] == 0


def test_requeue_of_an_unknown_job_is_404(client):
    assert client.post("/admin/failed/does-not-exist/requeue", headers=AUTH).status_code == 404


def test_requeue_refuses_a_review_that_already_completed(client, monkeypatch):
    import asyncio

    from sqlalchemy import text

    from app.db.engine import create_engine

    job_id = make_a_failed_job(client, monkeypatch)

    async def complete():
        engine = create_engine(client.database_url)
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE reviews SET status = 'completed'"))
        await engine.dispose()

    asyncio.run(complete())

    response = client.post(f"/admin/failed/{job_id}/requeue", headers=AUTH)
    assert response.status_code == 409
    assert failed_registry(client.redis).count == 1  # left alone
