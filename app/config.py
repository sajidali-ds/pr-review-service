from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.pricing import ModelPrice
from app.services.prompt_loader import VERSION_NAME, available_versions


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    github_app_id: str
    github_private_key_path: Path | None = None
    github_private_key: SecretStr | None = None
    # SecretStr: printing or logging this object shows '**********', not the value.
    github_webhook_secret: SecretStr
    github_api_url: str = "https://api.github.com"

    database_url: str = (
        "postgresql://reviewer:reviewer@localhost:5432/reviewer"  # hygiene: allow (local dev only)
    )
    redis_url: str = "redis://localhost:6379/0"

    log_level: str = "INFO"

    @field_validator("prompt_version")
    @classmethod
    def _prompt_version_must_exist(cls, value: str) -> str:
        # Fail at startup, not on the first review.
        if not VERSION_NAME.match(value) or value not in available_versions():
            raise ValueError(
                f"unknown prompt version {value!r} (available: {', '.join(available_versions())})"
            )
        return value

    @model_validator(mode="after")
    def _stale_must_outlast_job_timeout(self) -> "Settings":
        if self.review_stale_minutes * 60 <= self.job_timeout_seconds:
            raise ValueError("review_stale_minutes must be longer than job_timeout_seconds")
        if (
            self.agent_timeout_seconds + self.agent_finalize_timeout_seconds
            >= self.job_timeout_seconds
        ):
            raise ValueError("one chunk's agent time must fit inside job_timeout_seconds")
        if self.prepare_timeout_seconds >= self.job_timeout_seconds * 0.85:
            # the review deadline is 85% of the job timeout and includes the prepare phase
            raise ValueError("prepare_timeout_seconds must be well below job_timeout_seconds")
        return self

    @field_validator(
        "github_timeout_seconds",
        "prepare_timeout_seconds",
        "db_connect_timeout_seconds",
        "db_statement_timeout_seconds",
        "redis_socket_timeout_seconds",
    )
    @classmethod
    def _timeouts_must_be_positive(cls, value: float) -> float:
        # 0 or negative would mean "no timeout" to some libraries: never allow that.
        if value <= 0:
            raise ValueError("timeouts must be greater than 0")
        return value

    def load_github_private_key(self) -> str:
        """The GitHub App private key as PEM text. Raises RuntimeError (never with the key in
        the message) if it is missing or does not look like a private key."""
        if self.github_private_key is not None:
            pem = self.github_private_key.get_secret_value().replace("\\n", "\n").strip()
        elif self.github_private_key_path is not None:
            try:
                pem = self.github_private_key_path.read_text().strip()
            except OSError as exc:
                raise RuntimeError(
                    f"cannot read GITHUB_PRIVATE_KEY_PATH ({self.github_private_key_path}): "
                    f"{type(exc).__name__}"
                ) from None
        else:
            raise RuntimeError("set GITHUB_PRIVATE_KEY_PATH or GITHUB_PRIVATE_KEY")
        if "PRIVATE KEY-----" not in pem:
            raise RuntimeError("the GitHub private key is not a PEM private key")
        return pem

    # Diff pipeline. EXTRA_IGNORE_GLOBS is a JSON list, e.g. '["docs/*", "*.svg"]'.
    extra_ignore_globs: list[str] = []
    max_file_changed_lines: int = 1500
    chunk_token_budget: int = 6000
    chunk_context_lines: int = 3

    # LLM review. The API key is optional so the webhook server still starts without it.
    groq_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_timeout_seconds: float = 60.0
    llm_transport_retries: int = 2  # SDK-level retries for 429/5xx/connection errors
    review_max_output_tokens: int = 4096
    review_validation_retries: int = 2  # re-asks after invalid JSON / schema errors
    prompt_version: str = "v2"  # v2 = v1 + tool-use and surrounding-code instructions

    # Agentic review: the model may call read-only tools (read_file, grep_repo, list_tests)
    # before answering. "single_pass" = the Phase 3 behaviour, no tools.
    review_mode: Literal["single_pass", "agent"] = "agent"
    agent_max_steps: int = 6  # model calls spent exploring (plus one final answer call)
    agent_token_budget: int = 80_000  # input + output tokens across all steps of one chunk
    agent_timeout_seconds: float = 120.0  # wall-clock limit for one chunk's exploration
    agent_finalize_timeout_seconds: float = 30.0  # the one extra call made when a limit is hit
    agent_max_tool_calls_per_step: int = 4
    agent_context_token_limit: int = 24_000  # older tool outputs are elided above this
    tool_max_calls_per_review: int = 30  # hard cap across all chunks
    tool_calls_per_minute: int = 20  # sliding-window rate limit
    tool_max_file_bytes: int = 300_000
    tool_archive_max_bytes: int = 40_000_000  # grep gives up on repositories bigger than this
    surrounding_context_lines: int = 20  # lines of code shown above/below each changed hunk
    surrounding_context_max_files: int = 30  # files that get surrounding code (top risk first)

    # Timeouts. Every outbound call has one; none of these can be 0 (see the validator above).
    github_timeout_seconds: float = 10.0  # per GitHub request (a stalled read, not total time)
    prepare_timeout_seconds: float = 120.0  # fetching + parsing the diff and surrounding code
    db_connect_timeout_seconds: float = 10.0
    db_statement_timeout_seconds: float = 30.0  # enforced by Postgres itself, per statement
    redis_socket_timeout_seconds: float = (
        5.0  # web app / cache; the worker's blocking pop is exempt
    )
    webhook_max_body_bytes: int = 2_000_000  # a pull_request event is a few tens of KB

    # Posting and noise control
    min_confidence: float = 0.6  # comments below this are not posted
    max_comments_per_review: int = 15
    relocate_max_distance: int = 3  # move a misplaced comment to a changed line this close
    post_empty_reviews: bool = False  # post a summary even when no inline comment survives
    review_stale_minutes: int = 15  # a "running" review older than this is considered dead

    # Background queue (Redis + RQ)
    queue_name: str = "reviews"
    job_timeout_seconds: int = 600  # RQ kills a job that runs longer than this
    max_job_attempts: int = 5  # first try + 4 retries, for transient errors only
    retry_base_seconds: float = 30.0  # backoff: 30s, 60s, 120s, 240s ...
    retry_max_seconds: float = 3600.0  # never wait longer than this, even if told to
    failed_job_ttl_days: int = 14  # how long failed jobs stay in the failed registry
    worker_maintenance_seconds: int = 60  # how often a worker files jobs of dead workers as failed

    # Cost tracking. Built-in prices cover supported Groq models (app/services/pricing.py);
    # MODEL_PRICES is a JSON object that adds or overrides models, USD per million tokens.
    model_prices: dict[str, ModelPrice] = {}

    # Response cache: an identical chunk (same repo, model, prompt, mode) is not paid for twice,
    # e.g. when a job is retried or a new push leaves most hunks unchanged. Stored in Redis.
    response_cache_enabled: bool = True
    response_cache_ttl_seconds: int = 3 * 24 * 3600

    # Prometheus. Reviews run in the worker, so the worker serves /metrics (0 = off).
    metrics_port: int = 9100
    metrics_dir: Path = Path("/tmp/reviewer-prometheus")  # per-process counter files

    # Admin API (list / re-enqueue failed jobs). Unset = the endpoints do not exist (404).
    admin_token: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    # Cached so we parse the environment once, not on every request.
    return Settings()  # type: ignore[call-arg]
