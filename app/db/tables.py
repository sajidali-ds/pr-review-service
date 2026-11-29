import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

metadata = sa.MetaData()

reviews = sa.Table(
    "reviews",
    metadata,
    sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
    # --- the idempotency key: one review per (repo, PR, commit) ---
    sa.Column("repo_full_name", sa.Text, nullable=False),
    sa.Column("pr_number", sa.Integer, nullable=False),
    sa.Column("head_sha", sa.Text, nullable=False),
    sa.Column("installation_id", sa.BigInteger, nullable=False),
    sa.Column("delivery_id", sa.Text),  # the webhook delivery that (last) claimed this review
    sa.Column("status", sa.Text, nullable=False, server_default="queued"),
    sa.Column(
        "attempts", sa.Integer, nullable=False, server_default="0"
    ),  # times a worker started it
    sa.Column("error", sa.Text),
    sa.Column("next_retry_at", sa.DateTime(timezone=True)),  # set while waiting to be retried
    sa.Column("rq_job_id", sa.Text),  # the queue job that last ran this review
    sa.Column("skip_reason", sa.Text),  # e.g. superseded, no_reviewable_files, diff_too_large
    sa.Column("post_mode", sa.Text),  # inline | summary_only | none | already_posted
    sa.Column("github_review_id", sa.BigInteger),
    sa.Column("prompt_version", sa.Text),
    sa.Column("model", sa.Text),
    sa.Column("input_tokens", sa.Integer, nullable=False, server_default="0"),
    sa.Column("output_tokens", sa.Integer, nullable=False, server_default="0"),
    sa.Column("llm_latency_ms", sa.Integer, nullable=False, server_default="0"),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.Column(
        "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.Column("completed_at", sa.DateTime(timezone=True)),
    sa.UniqueConstraint("repo_full_name", "pr_number", "head_sha", name="uq_reviews_repo_pr_sha"),
    sa.Index("ix_reviews_status", "status"),
    sa.CheckConstraint(
        "status IN ('queued', 'running', 'completed', 'failed', 'skipped')",
        name="ck_reviews_status",
    ),
)

review_comments = sa.Table(
    "review_comments",
    metadata,
    sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
    sa.Column(
        "review_id", sa.BigInteger, sa.ForeignKey("reviews.id", ondelete="CASCADE"), nullable=False
    ),
    sa.Column("file_path", sa.Text, nullable=False),
    sa.Column("line", sa.Integer, nullable=False),  # the line used (or asked for, if dropped)
    sa.Column("original_line", sa.Integer),  # set only when the comment was relocated
    sa.Column("side", sa.Text, nullable=False, server_default="RIGHT"),
    sa.Column("severity", sa.Text, nullable=False),
    sa.Column("category", sa.Text, nullable=False),
    sa.Column("body", sa.Text, nullable=False),
    sa.Column("confidence", sa.Float, nullable=False),
    sa.Column("posted", sa.Boolean, nullable=False),
    sa.Column("suppressed_reason", sa.Text),  # why it was NOT posted
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.Index("ix_review_comments_review_id", "review_id"),
)

tool_calls = sa.Table(
    "tool_calls",
    metadata,
    sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
    sa.Column(
        "review_id", sa.BigInteger, sa.ForeignKey("reviews.id", ondelete="CASCADE"), nullable=False
    ),
    sa.Column("chunk_index", sa.Integer, nullable=False),
    sa.Column("step", sa.Integer, nullable=False),
    sa.Column("tool", sa.Text, nullable=False),
    sa.Column("arguments", JSONB, nullable=False),  # redacted + truncated
    sa.Column("output_chars", sa.Integer, nullable=False),
    sa.Column("output_tokens", sa.Integer, nullable=False),  # an estimate
    sa.Column("is_error", sa.Boolean, nullable=False),
    sa.Column("error", sa.Text),
    sa.Column("truncated", sa.Boolean, nullable=False),
    sa.Column("duration_ms", sa.Integer, nullable=False),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.Index("ix_tool_calls_review_id", "review_id"),
)

# One row per review that reached the model (not for reviews skipped before any LLM call).
# Written in the same transaction as the review's final status, so a "completed" review always
# has its numbers. A re-run of the same review replaces its row.
review_metrics = sa.Table(
    "review_metrics",
    metadata,
    sa.Column(
        "review_id",
        sa.BigInteger,
        sa.ForeignKey("reviews.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    sa.Column("outcome", sa.Text, nullable=False),  # completed | skipped | failed
    sa.Column("prompt_version", sa.Text, nullable=False),
    sa.Column("prompt_fingerprint", sa.Text),  # hash of the prompt text that was used
    sa.Column("model", sa.Text, nullable=False),
    sa.Column("review_mode", sa.Text, nullable=False),  # agent | single_pass
    sa.Column("input_tokens", sa.Integer, nullable=False, server_default="0"),
    sa.Column("output_tokens", sa.Integer, nullable=False, server_default="0"),
    sa.Column("cost_usd", sa.Numeric(14, 6)),  # NULL = the model has no configured price
    sa.Column("llm_latency_ms", sa.Integer, nullable=False, server_default="0"),  # sum of calls
    sa.Column("duration_ms", sa.Integer, nullable=False, server_default="0"),  # wall clock
    sa.Column("llm_calls", sa.Integer, nullable=False, server_default="0"),
    sa.Column("steps", sa.Integer, nullable=False, server_default="0"),  # agent loop steps
    sa.Column("tool_calls", sa.Integer, nullable=False, server_default="0"),
    sa.Column("chunks", sa.Integer, nullable=False, server_default="0"),
    sa.Column("chunks_failed", sa.Integer, nullable=False, server_default="0"),
    sa.Column("cache_hits", sa.Integer, nullable=False, server_default="0"),
    sa.Column("cache_misses", sa.Integer, nullable=False, server_default="0"),
    sa.Column("comments_posted", sa.Integer, nullable=False, server_default="0"),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    ),
    sa.Index("ix_review_metrics_version_created", "prompt_version", "created_at"),
)
