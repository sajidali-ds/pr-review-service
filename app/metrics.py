import os
import shutil
from pathlib import Path

from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Histogram,
    multiprocess,
    start_http_server,
    values,
)

REVIEW_SECONDS_BUCKETS = (5, 15, 30, 60, 120, 240, 480, 900)
LLM_CALL_SECONDS_BUCKETS = (0.5, 1, 2, 5, 10, 20, 40, 80)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else REGISTRY
        kw = {"registry": self.registry}
        self.reviews = Counter(
            "reviewer_reviews",
            "Reviews that reached a final state (completed, skipped, failed).",
            ["prompt_version", "outcome"],
            **kw,
        )
        self.review_failures = Counter(
            "reviewer_review_failures",
            "Failed review attempts. transient ones are retried; permanent ones are final.",
            ["prompt_version", "kind"],
            **kw,
        )
        self.review_seconds = Histogram(
            "reviewer_review_duration_seconds",
            "Wall-clock time of a review that reached the model (cache hits included).",
            ["prompt_version"],
            buckets=REVIEW_SECONDS_BUCKETS,
            **kw,
        )
        self.llm_call_seconds = Histogram(
            "reviewer_llm_call_duration_seconds",
            "Latency of one model API call.",
            ["model", "prompt_version"],
            buckets=LLM_CALL_SECONDS_BUCKETS,
            **kw,
        )
        self.tokens = Counter(
            "reviewer_llm_tokens",
            "Tokens billed by the model API.",
            ["model", "prompt_version", "direction"],
            **kw,
        )
        self.cost_usd = Counter(
            "reviewer_llm_cost_usd",
            "Estimated spend in USD (token counts x the configured price table).",
            ["model", "prompt_version"],
            **kw,
        )
        self.unpriced_calls = Counter(
            "reviewer_llm_unpriced_calls",
            "Model calls whose cost is unknown because the model has no configured price.",
            ["model"],
            **kw,
        )
        self.cache_requests = Counter(
            "reviewer_cache_requests",
            "Response cache lookups, one per chunk. result: hit | miss | error.",
            ["prompt_version", "result"],
            **kw,
        )


_default: Metrics | None = None


def get_metrics() -> Metrics:
    """The process-wide instance (created on first use, so importing this module is free)."""
    global _default
    if _default is None:
        _default = Metrics()
    return _default


# ---- multiprocess serving (worker only) ----


def enable_multiprocess(directory: Path) -> CollectorRegistry:
    """Call once in the worker's parent process BEFORE any Metrics() exists (and before the
    horses fork). Clears the previous run's files (counters restart at 0, which Prometheus
    handles like any restart) and returns the registry that serves the combined values."""
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    os.environ["PROMETHEUS_MULTIPROC_DIR"] = str(directory)  # where the writers put their files
    values.ValueClass = values.MultiProcessValue(process_identifier=os.getppid)
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(directory))
    return registry


def start_metrics_server(port: int, directory: Path) -> None:
    start_http_server(port, registry=enable_multiprocess(directory))
