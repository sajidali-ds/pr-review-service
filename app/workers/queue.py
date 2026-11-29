from datetime import datetime, timedelta

from pydantic import BaseModel
from redis import Redis
from rq import Queue
from rq.registry import FailedJobRegistry, StartedJobRegistry
from rq.serializers import JSONSerializer

from app.config import Settings
from app.schemas.github import ReviewJob

TASK = "app.workers.tasks.process_review"  # the function the worker runs, by import path


def redis_options(settings: Settings, *, blocking: bool = False) -> dict:
    """Connection options shared by the sync and async clients.

    The connect timeout always applies. The READ timeout applies to everything except a worker's
    queue connection (`blocking=True`): RQ's idle worker sits in a blocking pop for minutes, and
    a socket timeout shorter than that would turn every quiet period into a connection error.
    health_check_interval makes an idle connection prove it is alive before it is reused.
    """
    options: dict = {
        "socket_connect_timeout": settings.redis_socket_timeout_seconds,
        "health_check_interval": 30,
    }
    if not blocking:
        options["socket_timeout"] = settings.redis_socket_timeout_seconds
    return options


def make_redis(settings: Settings, *, blocking: bool = False) -> Redis:
    return Redis.from_url(settings.redis_url, **redis_options(settings, blocking=blocking))


def summarize_traceback(text: str) -> str:
    """The exception line of a traceback, e.g. 'RuntimeError: worker is misconfigured'.

    The LAST line is often noise (pydantic appends a documentation URL, for example). The
    exception header is the first unindented line after the final stack frame."""
    lines = text.rstrip().splitlines()  # rstrip only: leading indentation is meaningful
    last_frame = max((i for i, line in enumerate(lines) if line.startswith("  File ")), default=-1)
    for line in lines[last_frame + 1 :]:
        if line and not line.startswith(" "):
            return line[:300]
    return (lines[-1] if lines else "unknown")[:300]


class FailedJobInfo(BaseModel):
    job_id: str
    review_id: int | None
    repo: str | None
    pr_number: int | None
    head_sha: str | None
    enqueued_at: datetime | None
    failed_at: datetime | None
    error: str  # last line of the traceback, truncated


class ReviewQueue:
    """Everything the app knows about RQ, in one place.

    JSONSerializer instead of RQ's default pickle: anyone who can write to Redis could
    otherwise make a worker unpickle (= run) arbitrary code. JSON can only carry data.
    """

    def __init__(self, redis: Redis, settings: Settings) -> None:
        self._settings = settings
        self.queue = Queue(settings.queue_name, connection=redis, serializer=JSONSerializer)
        self._failed = FailedJobRegistry(queue=self.queue)
        self._started = StartedJobRegistry(queue=self.queue)

    # --- producing jobs (sync: RQ talks to Redis synchronously) ---

    def _options(self, review_id: int, job: ReviewJob) -> dict:
        return {
            "job_timeout": self._settings.job_timeout_seconds,
            "failure_ttl": self._settings.failed_job_ttl_days * 86400,
            "result_ttl": 0,  # the database, not Redis, is the record of what happened
            "description": f"review {job.repo_full_name}#{job.pr_number}@{job.head_sha[:7]}",
        }

    def enqueue(self, review_id: int, job: ReviewJob) -> str:
        rq_job = self.queue.enqueue(
            TASK, review_id=review_id, job=job.model_dump(), **self._options(review_id, job)
        )
        return rq_job.id

    def enqueue_in(self, delay_seconds: float, review_id: int, job: ReviewJob) -> str:
        """A retry: the job sits in the 'scheduled' set until the delay passes (the worker's
        scheduler thread then moves it into the queue)."""
        rq_job = self.queue.enqueue_in(
            timedelta(seconds=delay_seconds),
            TASK,
            review_id=review_id,
            job=job.model_dump(),
            **self._options(review_id, job),
        )
        return rq_job.id

    # --- the failed registry ---

    def sweep_abandoned(self) -> None:
        """File jobs whose worker died (their 'started' entry has expired) as failed, NOW.

        RQ only does this lazily (when something reads the started registry, or during a
        worker's periodic maintenance), so without this call a crashed worker's job could
        be missing from the failed list for minutes. Found by kill -9 testing."""
        self._started.cleanup()

    def failed_jobs(self, limit: int = 100) -> list[FailedJobInfo]:
        self.sweep_abandoned()
        infos = []
        for job_id in self._failed.get_job_ids()[:limit]:
            info = self.get_failed(job_id)
            if info:
                infos.append(info)
        return infos

    def get_failed(self, job_id: str) -> FailedJobInfo | None:
        self.sweep_abandoned()
        if job_id not in self._failed.get_job_ids():
            return None
        rq_job = self.queue.fetch_job(job_id)
        if rq_job is None:
            return None
        payload = rq_job.kwargs.get("job") or {}
        result = rq_job.latest_result()  # exc_info is deprecated in RQ 3
        traceback_text = result.exc_string if result and result.exc_string else ""
        return FailedJobInfo(
            job_id=job_id,
            review_id=rq_job.kwargs.get("review_id"),
            repo=payload.get("repo_full_name"),
            pr_number=payload.get("pr_number"),
            head_sha=payload.get("head_sha"),
            enqueued_at=rq_job.enqueued_at,
            failed_at=rq_job.ended_at,
            error=summarize_traceback(traceback_text),
        )

    def requeue(self, job_id: str) -> None:
        self._failed.requeue(job_id)
