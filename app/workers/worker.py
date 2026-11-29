
import sys

from rq import SimpleWorker, Worker
from rq.serializers import JSONSerializer
from rq.timeouts import TimerDeathPenalty

from app.config import get_settings
from app.logging import configure_logging
from app.metrics import start_metrics_server
from app.services.redact import register_settings_secrets
from app.workers.queue import ReviewQueue, make_redis


class FastShutdownMixin:
    """Make a worker stop promptly.

    RQ starts a pub/sub thread that wakes up every 60 s to check whether it should stop.
    With redis-py 8, Worker.unsubscribe() waits for that thread to exit, so every worker
    shutdown (a deploy, SIGTERM, a burst-mode test) blocked for up to a minute against
    a real Redis.

    Waking every second makes the wait negligible. Only the wake-up interval differs
    from RQ's own subscribe().
    """

    def subscribe(self) -> None:
        self.log.info(
            "Worker %s: subscribing to channel %s",
            self.name,
            self.pubsub_channel_name,
        )
        self.pubsub = self.connection.pubsub()
        self.pubsub.subscribe(
            **{self.pubsub_channel_name: self.handle_payload}
        )
        self.pubsub_thread = self.pubsub.run_in_thread(
            sleep_time=1,
            daemon=True,
            exception_handler=self._pubsub_exception_handler,
        )


# Windows does not support os.fork(), which the standard RQ Worker uses.
# SimpleWorker executes jobs in the same process and is suitable for local testing.
# Linux uses the standard Worker for production execution.
if sys.platform == "win32":

    class ReviewWorker(FastShutdownMixin, SimpleWorker):
        death_penalty_class = TimerDeathPenalty

else:

    class ReviewWorker(FastShutdownMixin, Worker):
        pass


def build_worker(redis, settings) -> Worker | SimpleWorker:
    queue = ReviewQueue(redis, settings).queue

    return ReviewWorker(
        [queue],
        connection=redis,
        serializer=JSONSerializer,
        # How often the worker checks for jobs whose worker died.
        # A crashed job should appear in the failed registry within about a minute.
        maintenance_interval=settings.worker_maintenance_seconds,
    )


def main() -> None:
    settings = get_settings()

    configure_logging(settings.log_level)
    register_settings_secrets(settings, worker=True)

    if settings.groq_api_key is None:
        sys.exit("GROQ_API_KEY is not set: the worker cannot review anything")

    try:
        settings.load_github_private_key()
    except RuntimeError as exc:
        sys.exit(f"GitHub App key problem: {exc}")

    # Initialize metrics before the worker starts processing jobs.
    if settings.metrics_port:
        start_metrics_server(settings.metrics_port, settings.metrics_dir)

    redis = make_redis(settings, blocking=True)
    worker = build_worker(redis, settings)

    # The scheduler moves due retries from the scheduled registry into the queue.
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
