import asyncio
import time
from decimal import Decimal
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncEngine

from app.clients.github_client import DiffTooLargeError, GitHubClient, GitHubValidationError
from app.clients.llm.base import LLMClient
from app.config import Settings
from app.db import repositories as repo
from app.metrics import Metrics, get_metrics
from app.schemas.github import InlineComment, PullRequestReview, ReviewJob
from app.schemas.review import ReviewRun
from app.services.agent import AgentLimits
from app.services.agent_reviewer import AgentChunkReviewer
from app.services.comment_filter import Suppressed, select_comments
from app.services.diff_pipeline import prepare_review_input
from app.services.failures import PermanentError, TransientError
from app.services.file_filter import FilterConfig
from app.services.llm_reviewer import ChunkReviewer
from app.services.position_mapper import DroppedComment, MappedComment, PositionMapper
from app.services.pricing import CostResult, PriceBook
from app.services.prompt_loader import PromptBundle
from app.services.redact import scrub
from app.services.response_cache import CachingReviewer, ResponseCache
from app.services.summary import (
    build_summary,
    marker_for,
    render_fallback_list,
    render_inline,
)
from app.services.token_counter import EstimatingTokenCounter
from app.tools import build_toolset
from app.tools.snapshot import RepoSnapshot, SnapshotLimits
from app.tools.source import GitHubRepoSource

logger = structlog.get_logger()


class ReviewService:
    """Runs ONE review end to end: fetch -> filter/chunk -> LLM -> map -> noise control ->
    post -> save. The caller (the webhook) has already claimed the review row."""

    def __init__(
        self,
        engine: AsyncEngine,
        github: GitHubClient,
        llm: LLMClient,
        prompts: PromptBundle,
        settings: Settings,
        *,
        cache: ResponseCache | None = None,
        metrics: Metrics | None = None,
        prices: PriceBook | None = None,
    ) -> None:
        self._engine = engine
        self._github = github
        self._llm = llm
        self._prompts = prompts
        self._settings = settings
        self._cache = cache
        self.metrics = metrics or get_metrics()
        self._prices = prices or PriceBook.from_overrides(settings.model_prices)

    @property
    def prompt_version(self) -> str:
        return self._prompts.version

    async def run(self, review_id: int, job: ReviewJob) -> None:
        """Do the review. Ends in 'completed' or 'skipped' by itself; anything that goes
        wrong is RAISED, and the job runner (workers/tasks.py) decides: retry or fail.
        The caller has already moved the row to 'running' (repo.begin_attempt)."""
        s = self._settings
        started = time.monotonic()
        # All chunks must be reviewed before this moment; the rest of the job timeout is for
        # posting. The agent shares this time between chunks.
        deadline = time.monotonic() + s.job_timeout_seconds * 0.85

        if await self._superseded(job):
            return await self._skip(review_id, "superseded")

        # Crash recovery: an earlier attempt may have posted the review and died before
        # saving that fact. If our marker is already on the PR, do not post (or pay) again.
        existing = await self._find_posted_review(job)
        if existing:
            logger.info("review_already_on_github", review_id=review_id, github_review=existing.id)
            return await self._finish(
                review_id,
                status="completed",
                post_mode="already_posted",
                github_review_id=existing.id,
            )

        try:
            # One snapshot of the repository at the PR's head commit, shared by the surrounding
            # code and the agent's tools, so nothing is fetched twice.
            snapshot = RepoSnapshot(
                GitHubRepoSource(
                    self._github, job.repo_full_name, job.head_sha, job.installation_id
                ),
                SnapshotLimits(
                    max_file_bytes=s.tool_max_file_bytes, archive_max_bytes=s.tool_archive_max_bytes
                ),
                FilterConfig(extra_globs=s.extra_ignore_globs),
            )
            # Hard ceiling for everything before the first LLM call (each GitHub request also
            # has its own timeout). A TimeoutError is transient: the job is retried.
            async with asyncio.timeout(s.prepare_timeout_seconds):
                review_input = await prepare_review_input(
                    self._github,
                    job,
                    s,
                    snapshot=snapshot if s.surrounding_context_lines > 0 else None,
                )
        except DiffTooLargeError:
            return await self._skip(review_id, "diff_too_large")
        if not review_input.chunks:
            return await self._skip(review_id, "no_reviewable_files")

        if s.review_mode == "agent":
            counter = EstimatingTokenCounter()
            reviewer = AgentChunkReviewer(
                self._llm,
                self._prompts,
                tools=build_toolset(snapshot, s, counter),
                limits=AgentLimits(
                    max_steps=s.agent_max_steps,
                    token_budget=s.agent_token_budget,
                    wall_clock_seconds=s.agent_timeout_seconds,
                    finalize_timeout_seconds=s.agent_finalize_timeout_seconds,
                    max_tool_calls_per_step=s.agent_max_tool_calls_per_step,
                    context_token_limit=s.agent_context_token_limit,
                    max_output_tokens=s.review_max_output_tokens,
                ),
                counter=counter,
                max_validation_retries=s.review_validation_retries,
                deadline=deadline,
            )
        else:
            reviewer = ChunkReviewer(
                self._llm,
                self._prompts,
                max_validation_retries=s.review_validation_retries,
                max_output_tokens=s.review_max_output_tokens,
            )
        if self._cache is not None and s.response_cache_enabled:
            reviewer = CachingReviewer(
                reviewer,
                self._cache,
                model=self._llm.model,
                prompt_version=self._prompts.version,
                prompt_fingerprint=self._prompts.fingerprint,
                mode=s.review_mode,
                scope=job.repo_full_name,  # never share answers between repositories
                ttl_seconds=s.response_cache_ttl_seconds,
            )
        run = await reviewer.review_chunks(review_input.chunks)
        llm_fields = _llm_fields(run, self._llm.model)
        tool_rows = [t.model_dump() for t in run.tool_calls]
        cost = self._prices.cost_of_calls(run.calls)
        # Counted NOW, before anything below can raise: tokens spent on an attempt that then
        # fails (and is retried) are still real spend.
        self._emit_usage(run, cost)

        def metrics_row(outcome: str, comments_posted: int = 0) -> dict[str, Any]:
            return self._metrics_row(run, cost, started, outcome, comments_posted)

        failed = [r for r in run.chunk_reviews if not r.ok]
        if len(failed) == len(run.chunk_reviews):
            # Nothing was reviewed. If every chunk died of an infrastructure error
            # (timeout, 429, 5xx) a later attempt can succeed; otherwise it cannot.
            if all(r.error_retryable for r in failed):
                hints = [r.retry_after for r in failed if r.retry_after is not None]
                raise TransientError(failed[0].error, retry_after=max(hints) if hints else None)
            row = metrics_row("failed")
            self._observe_duration(row)
            raise PermanentError(failed[0].error, fields=llm_fields, metrics=row)

        # --- map, then noise control ---
        mapper = PositionMapper(
            [r.file for r in review_input.ranked], max_distance=s.relocate_max_distance
        )
        mapped: list[MappedComment] = []
        dropped: list[DroppedComment] = []
        for comment in run.comments:
            result = mapper.map(comment)
            (mapped if isinstance(result, MappedComment) else dropped).append(result)
        selected, suppressed = select_comments(
            mapped, min_confidence=s.min_confidence, max_comments=s.max_comments_per_review
        )
        rows = _comment_rows(selected, suppressed, dropped)

        if not selected and not s.post_empty_reviews:
            logger.info("review_nothing_to_post", review_id=review_id)
            return await self._finish(
                review_id,
                status="completed",
                post_mode="none",
                comments=rows,
                tool_call_rows=tool_rows,
                metrics=metrics_row("completed"),
                **llm_fields,
            )

        summary = build_summary(
            head_sha=job.head_sha,
            reviewed_files=len(review_input.ranked),
            total_chunks=len(run.chunk_reviews),
            failed_chunks=len(failed),
            posted=selected,
            skipped_files=review_input.skipped,
            suppressed_reasons=[x.reason for x in suppressed] + [d.reason for d in dropped],
            max_comments=s.max_comments_per_review,
            model=llm_fields["model"],
            prompt_version=run.prompt_version,
        )

        # The review took a while; if the author pushed again meanwhile, this review would
        # land on an outdated commit. The new push has its own review, so drop this one.
        if await self._superseded(job):
            return await self._skip(
                review_id,
                "superseded",
                tool_call_rows=tool_rows,
                metrics=metrics_row("skipped"),
                **llm_fields,
            )

        post_mode, github_review_id = await self._post(job, summary, selected)
        await self._finish(
            review_id,
            status="completed",
            post_mode=post_mode,
            github_review_id=github_review_id,
            comments=rows,
            tool_call_rows=tool_rows,
            metrics=metrics_row("completed", len(selected)),
            **llm_fields,
        )
        logger.info(
            "review_posted",
            review_id=review_id,
            post_mode=post_mode,
            comments=len(selected),
            suppressed=len(suppressed) + len(dropped),
        )

    # --- GitHub interaction ---

    async def _post(
        self, job: ReviewJob, summary: str, selected: list[MappedComment]
    ) -> tuple[str, int]:
        inline = [InlineComment(path=m.path, line=m.line, body=render_inline(m)) for m in selected]
        args = (job.repo_full_name, job.pr_number, job.installation_id)
        try:
            review_id = await self._github.create_review(
                *args, commit_id=job.head_sha, body=summary, comments=inline
            )
            return "inline", review_id
        except GitHubValidationError:
            # GitHub is all-or-nothing: one bad inline comment rejects the whole review.
            # Rather than lose every finding, post them in the summary body instead.
            logger.warning("inline_comments_rejected", repo=job.repo_full_name, pr=job.pr_number)
            body = summary + "\n\n" + render_fallback_list(selected) if selected else summary
            review_id = await self._github.create_review(
                *args, commit_id=job.head_sha, body=body, comments=[]
            )
            return "summary_only", review_id

    async def _superseded(self, job: ReviewJob) -> bool:
        current = await self._github.get_pr_head_sha(
            job.repo_full_name, job.pr_number, job.installation_id
        )
        return current.lower() != job.head_sha.lower()

    async def _find_posted_review(self, job: ReviewJob) -> PullRequestReview | None:
        marker = marker_for(job.head_sha)
        reviews = await self._github.list_pr_reviews(
            job.repo_full_name, job.pr_number, job.installation_id
        )
        for review in reviews:
            if (
                review.commit_id == job.head_sha
                and review.body
                and marker in review.body
                and review.user is not None
                and review.user.type == "Bot"
            ):
                return review
        return None

    async def _skip(self, review_id: int, reason: str, **fields: Any) -> None:
        logger.info("review_skipped", review_id=review_id, reason=reason)
        await self._finish(review_id, status="skipped", skip_reason=reason, **fields)

    async def _finish(self, review_id: int, *, status: str, **fields: Any) -> None:
        """Save the final state, then count it."""
        await repo.finish_review(self._engine, review_id, status=status, **fields)
        self.metrics.reviews.labels(self._prompts.version, status).inc()
        if fields.get("metrics"):
            self._observe_duration(fields["metrics"])

    # --- cost and metrics ---

    def _metrics_row(
        self, run: ReviewRun, cost: CostResult, started: float, outcome: str, comments: int
    ) -> dict[str, Any]:
        cost_usd: Decimal | None = cost.total
        return {
            "outcome": outcome,
            "prompt_version": run.prompt_version,
            "prompt_fingerprint": self._prompts.fingerprint,
            "model": run.calls[0].model if run.calls else self._llm.model,
            "review_mode": self._settings.review_mode,
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
            "cost_usd": cost_usd,
            "llm_latency_ms": run.latency_ms,
            "duration_ms": round((time.monotonic() - started) * 1000),
            "llm_calls": len(run.calls),
            "steps": run.agent_steps,
            "tool_calls": len(run.tool_calls),
            "chunks": len(run.chunk_reviews),
            "chunks_failed": len(run.failed_chunks),
            "cache_hits": run.cache_hits,
            "cache_misses": run.cache_misses,
            "comments_posted": comments,
        }

    def _observe_duration(self, row: dict[str, Any]) -> None:
        self.metrics.review_seconds.labels(row["prompt_version"]).observe(row["duration_ms"] / 1000)

    def _emit_usage(self, run: ReviewRun, cost: CostResult) -> None:
        m, version = self.metrics, run.prompt_version
        for call in run.calls:
            if call.status != "error":  # the API answered, so the latency means something
                m.llm_call_seconds.labels(call.model, version).observe(call.latency_ms / 1000)
            if call.input_tokens or call.output_tokens:
                m.tokens.labels(call.model, version, "input").inc(call.input_tokens)
                m.tokens.labels(call.model, version, "output").inc(call.output_tokens)
                if call.model in cost.unpriced_models:
                    logger.warning("model_has_no_price", model=call.model)
                    m.unpriced_calls.labels(call.model).inc()
        for model, amount in cost.per_model.items():
            m.cost_usd.labels(model, version).inc(float(amount))
        for chunk_review in run.chunk_reviews:
            if chunk_review.cache:
                m.cache_requests.labels(version, chunk_review.cache).inc()


def _llm_fields(run: ReviewRun, default_model: str) -> dict[str, Any]:
    return {
        "prompt_version": run.prompt_version,
        "model": run.calls[0].model if run.calls else default_model,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "llm_latency_ms": run.latency_ms,
    }


def _comment_rows(
    selected: list[MappedComment], suppressed: list[Suppressed], dropped: list[DroppedComment]
) -> list[dict[str, Any]]:
    def row(m: MappedComment, posted: bool, reason: str | None) -> dict[str, Any]:
        c = m.comment
        return {
            "file_path": m.path,
            "line": m.line,
            "original_line": m.original_line,
            "severity": c.severity,
            "category": c.category,
            "body": scrub(c.comment),  # never store a credential the model echoed
            "confidence": c.confidence,
            "posted": posted,
            "suppressed_reason": reason,
        }

    rows = [row(m, True, None) for m in selected]
    rows += [row(s.item, False, s.reason) for s in suppressed]
    rows += [
        {
            "file_path": d.comment.file,
            "line": d.comment.line,
            "original_line": None,
            "severity": d.comment.severity,
            "category": d.comment.category,
            "body": scrub(d.comment.comment),
            "confidence": d.comment.confidence,
            "posted": False,
            "suppressed_reason": d.reason,
        }
        for d in dropped
    ]
    return rows
