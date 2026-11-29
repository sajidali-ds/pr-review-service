import time

from rq.serializers import JSONSerializer

from app.config import get_settings
from app.workers.queue import TASK, ReviewQueue, summarize_traceback
from tests.harness import make_job, settings
from tests.worker_support import (
    failed_registry,
    make_setup_fail,
    rq_queue,
    run_worker,
    scheduled_registry,
)


def test_enqueue_creates_a_job_with_the_review_and_the_safety_options(redis_conn):
    queue = ReviewQueue(redis_conn, settings())
    job_id = queue.enqueue(41, make_job())

    (rq_job,) = rq_queue(redis_conn).jobs
    assert rq_job.id == job_id and rq_job.func_name == TASK
    assert rq_job.kwargs["review_id"] == 41
    assert rq_job.kwargs["job"]["head_sha"] == "abc123"
    assert rq_job.timeout == 600  # a hung job is killed after 10 minutes
    assert rq_job.failure_ttl == 14 * 86400  # failed jobs stay inspectable for two weeks
    assert rq_job.description == "review octo/repo#7@abc123"


def test_jobs_are_serialised_as_json_never_pickle(redis_conn):
    # pickle in Redis would let anyone who can write there run code inside the worker
    assert ReviewQueue(redis_conn, settings()).queue.serializer is JSONSerializer


def test_a_retry_waits_in_the_scheduled_set_until_its_time(redis_conn):
    queue = ReviewQueue(redis_conn, settings())
    job_id = queue.enqueue_in(90, 41, make_job())

    assert rq_queue(redis_conn).count == 0  # not runnable yet
    registry = scheduled_registry(redis_conn)
    assert registry.get_job_ids() == [job_id]
    due = registry.get_scheduled_time(rq_queue(redis_conn).fetch_job(job_id)).timestamp()
    assert 85 <= due - time.time() <= 95


def test_failed_jobs_are_listed_with_their_review_and_error(redis_conn, monkeypatch):
    for name, value in {
        "GITHUB_APP_ID": "1",
        "GITHUB_PRIVATE_KEY_PATH": "k",
        "GITHUB_WEBHOOK_SECRET": "s",
    }.items():
        monkeypatch.setenv(name, value)  # process_review reads the settings like production
    get_settings.cache_clear()
    queue = ReviewQueue(redis_conn, settings())
    queue.enqueue(41, make_job())
    make_setup_fail(monkeypatch)
    run_worker(redis_conn)  # the job raises -> RQ moves it to the failed registry

    (info,) = queue.failed_jobs()
    assert (info.review_id, info.repo, info.pr_number, info.head_sha) == (
        41,
        "octo/repo",
        7,
        "abc123",
    )
    assert "RuntimeError: worker is misconfigured" in info.error
    assert info.failed_at is not None


def test_requeue_moves_a_failed_job_back_into_the_queue(redis_conn, monkeypatch):
    queue = ReviewQueue(redis_conn, settings())
    job_id = queue.enqueue(41, make_job())
    make_setup_fail(monkeypatch)
    run_worker(redis_conn)
    assert failed_registry(redis_conn).count == 1 and rq_queue(redis_conn).count == 0

    queue.requeue(job_id)
    assert failed_registry(redis_conn).count == 0 and rq_queue(redis_conn).count == 1


def test_get_failed_is_none_for_unknown_or_healthy_jobs(redis_conn):
    queue = ReviewQueue(redis_conn, settings())
    healthy = queue.enqueue(41, make_job())
    assert queue.get_failed("nope") is None
    assert queue.get_failed(healthy) is None  # queued, not failed


def test_summarize_traceback_picks_the_exception_line_not_trailing_noise():
    plain = (
        "Traceback (most recent call last):\n"
        '  File "a.py", line 3, in run\n    boom()\nRuntimeError: it broke\n'
    )
    assert summarize_traceback(plain) == "RuntimeError: it broke"

    pydantic_style = (
        "Traceback (most recent call last):\n"
        '  File "a.py", line 3, in run\n    Settings()\n'
        "pydantic_core.ValidationError: 3 validation errors for Settings\n"
        "github_app_id\n  Field required [type=missing]\n"
        "    For further information visit https://errors.pydantic.dev/2.14/v/missing\n"
    )
    assert (
        summarize_traceback(pydantic_style)
        == "pydantic_core.ValidationError: 3 validation errors for Settings"
    )


def test_summarize_traceback_copes_with_empty_input_and_truncates():
    assert summarize_traceback("") == "unknown"
    assert len(summarize_traceback('  File "x", line 1\n' + "E: " + "y" * 1000)) == 300


def test_listing_sweeps_jobs_of_dead_workers_into_the_failed_registry_first(
    redis_conn, monkeypatch
):
    """RQ files an abandoned job as failed only lazily. We learned that by kill -9ing a real
    worker: the job was missing from the failed list until something happened to read RQ's
    started registry. So listing/looking up failed jobs must trigger that sweep itself."""
    from rq.registry import StartedJobRegistry

    sweeps = []
    real_cleanup = StartedJobRegistry.cleanup
    monkeypatch.setattr(
        StartedJobRegistry,
        "cleanup",
        lambda self, *a, **kw: (sweeps.append(1), real_cleanup(self, *a, **kw))[1],
    )
    queue = ReviewQueue(redis_conn, settings())

    queue.failed_jobs()
    assert len(sweeps) == 1  # swept BEFORE reading the failed registry
    queue.get_failed("some-job-id")
    assert len(sweeps) == 2  # the admin's requeue path sweeps too


def test_the_worker_checks_for_dead_workers_every_minute(redis_conn):
    from app.workers.worker import build_worker

    worker = build_worker(redis_conn, settings())
    assert worker.maintenance_interval == 60
