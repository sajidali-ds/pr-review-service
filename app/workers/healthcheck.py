import socket
import sys

from redis import Redis
from rq import Worker
from rq.serializers import JSONSerializer

from app.config import get_settings
from app.workers.queue import make_redis


def is_healthy(redis: Redis, hostname: str) -> bool:
    """True if a worker that runs on `hostname` (in Docker: the container id) is registered."""
    return any(
        w.hostname == hostname for w in Worker.all(connection=redis, serializer=JSONSerializer)
    )


def main() -> None:
    try:
        redis = make_redis(get_settings())
        healthy = is_healthy(redis, socket.gethostname())
    except Exception:  # Redis down, bad config: whatever it is, the answer is "not healthy"
        healthy = False
    sys.exit(0 if healthy else 1)


if __name__ == "__main__":
    main()
