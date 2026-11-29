"""Run the real review pipeline on dataset cases, offline: no GitHub, no database, no queue.

What is shared with production (imported, not copied): diff parsing, filtering, ranking,
chunking, surrounding code, the single-pass and agent reviewers with the same tools, position
mapping and noise control, and the price book. What is different on purpose:
  - the repository comes from the case's repo/ folder (LocalRepoSource);
  - the tool call rate limit is lifted (it protects GitHub's quota, which is not used here);
  - the 'nonce' in the prompt is derived from the case instead of random, so the prompt text
    of a given chunk is identical on every run;
  - there is no shared job deadline (RQ is not involved).
`build_input` mirrors app/services/diff_pipeline.prepare_review_input; keep the two in sync.
"""

import asyncio
import hashlib
import platform
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from importlib.metadata import version as pkg_version
from pathlib import Path

from app.clients.llm.base import LLMClient
from app.config import Settings
from app.schemas.diff import ReviewInput
from app.schemas.llm import LLMCallRecord
from app.schemas.review import ChunkReview, ReviewRun
from app.services.agent import AgentLimits
from app.services.agent_reviewer import AgentChunkReviewer
from app.services.chunker import DiffChunker
from app.services.comment_filter import select_comments
from app.services.context_builder import add_surrounding_context
from app.services.diff_pipeline import build_review_input
from app.services.file_filter import FilterConfig
from app.services.llm_reviewer import ChunkReviewer
from app.services.position_mapper import DroppedComment, MappedComment, PositionMapper
from app.services.pricing import PriceBook
from app.services.prompt_loader import PromptBundle
from app.services.token_counter import EstimatingTokenCounter
from app.tools.base import ToolRegistry
from app.tools.grep_repo import GrepRepoTool
from app.tools.limits import ToolBudget
from app.tools.list_tests import ListTestsTool
from app.tools.read_file import ReadFileTool
from app.tools.snapshot import RepoSnapshot, SnapshotLimits
from evals import HARNESS_VERSION
from evals.cache import CacheEntry, EvalCache, cache_key
from evals.matching import comment_fingerprint
from evals.repo_source import LocalRepoSource
from evals.schemas import Case, CaseResult, CommentRecord, RunConfig, RunRecord


def _default(name: str):
    """The production default of a setting, so the eval cannot drift from app/config.py."""
    return Settings.model_fields[name].default


@dataclass
class EvalConfig:
    model: str
    prompt_version: str
    review_mode: str = "agent"
    temperature: float | None = None
    # everything below defaults to what production uses
    chunk_token_budget: int = field(default_factory=lambda: _default("chunk_token_budget"))
    chunk_context_lines: int = field(default_factory=lambda: _default("chunk_context_lines"))
    surrounding_context_lines: int = field(
        default_factory=lambda: _default("surrounding_context_lines")
    )
    surrounding_context_max_files: int = field(
        default_factory=lambda: _default("surrounding_context_max_files")
    )
    max_file_changed_lines: int = field(default_factory=lambda: _default("max_file_changed_lines"))
    min_confidence: float = field(default_factory=lambda: _default("min_confidence"))
    max_comments_per_review: int = field(
        default_factory=lambda: _default("max_comments_per_review")
    )
    relocate_max_distance: int = field(default_factory=lambda: _default("relocate_max_distance"))
    agent_max_steps: int = field(default_factory=lambda: _default("agent_max_steps"))
    agent_token_budget: int = field(default_factory=lambda: _default("agent_token_budget"))
    agent_timeout_seconds: float = field(default_factory=lambda: _default("agent_timeout_seconds"))
    agent_finalize_timeout_seconds: float = field(
        default_factory=lambda: _default("agent_finalize_timeout_seconds")
    )
    agent_max_tool_calls_per_step: int = field(
        default_factory=lambda: _default("agent_max_tool_calls_per_step")
    )
    agent_context_token_limit: int = field(
        default_factory=lambda: _default("agent_context_token_limit")
    )
    tool_max_calls_per_review: int = field(
        default_factory=lambda: _default("tool_max_calls_per_review")
    )
    tool_max_file_bytes: int = field(default_factory=lambda: _default("tool_max_file_bytes"))
    max_output_tokens: int = field(default_factory=lambda: _default("review_max_output_tokens"))
    validation_retries: int = field(default_factory=lambda: _default("review_validation_retries"))

    def agent_limits(self) -> AgentLimits:
        return AgentLimits(
            max_steps=self.agent_max_steps,
            token_budget=self.agent_token_budget,
            wall_clock_seconds=self.agent_timeout_seconds,
            finalize_timeout_seconds=self.agent_finalize_timeout_seconds,
            max_tool_calls_per_step=self.agent_max_tool_calls_per_step,
            context_token_limit=self.agent_context_token_limit,
            max_output_tokens=self.max_output_tokens,
        )


class EvalAborted(Exception):
    """The run was stopped early because every case fails the same permanent way."""


# ---------- building the review input ----------


async def build_input(case: Case, cfg: EvalConfig) -> tuple[ReviewInput, RepoSnapshot | None]:
    snapshot = None
    if case.repo_dir is not None:
        snapshot = RepoSnapshot(
            LocalRepoSource(case.repo_dir),
            SnapshotLimits(max_file_bytes=cfg.tool_max_file_bytes),
            FilterConfig(),
        )
    chunker = DiffChunker(
        EstimatingTokenCounter(),
        max_tokens=cfg.chunk_token_budget,
        context_lines=cfg.chunk_context_lines,
    )
    review_input = build_review_input(
        case.diff_text,
        [],
        filter_config=FilterConfig(max_changed_lines=cfg.max_file_changed_lines),
        chunker=chunker,
    )
    if snapshot is not None and cfg.surrounding_context_lines > 0 and review_input.ranked:
        enriched = await add_surrounding_context(
            review_input.ranked,
            snapshot,
            lines=cfg.surrounding_context_lines,
            max_files=cfg.surrounding_context_max_files,
        )
        if enriched:
            review_input.chunks = chunker.chunk(review_input.ranked)
    return review_input, snapshot


def _nonce(case: Case, prompt_version: str, chunk_index: int) -> str:
    raw = f"{case.content_hash}:{prompt_version}:{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:8]


def _cache_settings(cfg: EvalConfig, prompts: PromptBundle, tools_available: bool) -> dict:
    """Everything besides the case and the chunk that can change a review's answer."""
    return {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "prompt_fingerprint": prompts.fingerprint,
        "mode": cfg.review_mode,
        "tools": tools_available,
        "limits": {
            "steps": cfg.agent_max_steps,
            "tokens": cfg.agent_token_budget,
            "timeout": cfg.agent_timeout_seconds,
            "finalize": cfg.agent_finalize_timeout_seconds,
            "per_step": cfg.agent_max_tool_calls_per_step,
            "context": cfg.agent_context_token_limit,
            "tool_total": cfg.tool_max_calls_per_review,
            "out": cfg.max_output_tokens,
            "retries": cfg.validation_retries,
        },
    }


def _make_reviewer(
    cfg: EvalConfig, llm: LLMClient, prompts: PromptBundle, snapshot: RepoSnapshot | None
):
    if cfg.review_mode != "agent":
        return ChunkReviewer(
            llm,
            prompts,
            max_validation_retries=cfg.validation_retries,
            max_output_tokens=cfg.max_output_tokens,
        )
    counter = EstimatingTokenCounter()
    tools = None
    if snapshot is not None:
        # 10_000/minute = effectively no rate limit: it exists to protect GitHub's quota.
        budget = ToolBudget(cfg.tool_max_calls_per_review, 10_000)
        tools = ToolRegistry(
            [ReadFileTool(snapshot), GrepRepoTool(snapshot), ListTestsTool(snapshot)],
            budget,
            counter,
        )
    return AgentChunkReviewer(
        llm,
        prompts,
        tools=tools,
        limits=cfg.agent_limits(),
        counter=counter,
        max_validation_retries=cfg.validation_retries,
    )


# ---------- one case ----------


@dataclass
class Context:
    llm: LLMClient
    prompts: PromptBundle
    cache: EvalCache
    prices: PriceBook
    cfg: EvalConfig


def _money(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


async def run_case(case: Case, ctx: Context) -> CaseResult:
    cfg = ctx.cfg
    review_input, snapshot = await build_input(case, cfg)
    base = {
        "case_id": case.id,
        "content_hash": case.content_hash,
        "labels_hash": case.labels_hash,
        "tools_available": snapshot is not None or cfg.review_mode != "agent",
    }
    if not review_input.chunks:
        return CaseResult(**base, status="failed", error="no reviewable files in the diff")

    reviewer = _make_reviewer(cfg, ctx.llm, ctx.prompts, snapshot)
    settings = _cache_settings(cfg, ctx.prompts, snapshot is not None)
    reviews: list[ChunkReview] = []
    live_calls: list[LLMCallRecord] = []
    wall_ms = hits = 0
    total = len(review_input.chunks)
    for chunk in review_input.chunks:
        key = cache_key(
            case_content_hash=case.content_hash, chunk_text=chunk.text, settings=settings
        )
        entry = ctx.cache.get(key)
        if entry is not None:
            reviews.append(entry.review)
            wall_ms += entry.wall_ms
            hits += 1
            continue
        started = time.perf_counter()
        review = await reviewer.review_chunk(
            chunk, total, nonce=_nonce(case, ctx.prompts.version, chunk.index)
        )
        elapsed = round((time.perf_counter() - started) * 1000)
        wall_ms += elapsed
        live_calls += review.calls
        reviews.append(review)
        # Only complete answers are cached: a failed chunk, or one cut short by a limit,
        # is tried again on the next run instead of being frozen.
        if review.ok and review.agent_stop in (None, "final"):
            ctx.cache.put(key, CacheEntry(review=review, wall_ms=elapsed))

    run = ReviewRun(prompt_version=ctx.prompts.version, chunk_reviews=reviews)
    failed = [r for r in reviews if not r.ok]
    cost = ctx.prices.cost_of_calls(run.calls)
    spent = ctx.prices.cost_of_calls(live_calls)
    common = {
        **base,
        "chunks": total,
        "chunks_failed": len(failed),
        "cache_hits": hits,
        "live_chunks": total - hits,
        "llm_calls": len([c for c in run.calls if c.status != "error"]),
        "steps": run.agent_steps,
        "tool_calls": len(run.tool_calls),
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "llm_latency_ms": run.latency_ms,
        "wall_ms": wall_ms,
        "cost_usd": _money(cost.total),
        "spent_usd": _money(spent.total),
        "models": sorted({c.model for c in run.calls if c.input_tokens or c.output_tokens}),
    }
    if len(failed) == total:
        return CaseResult(
            **common,
            status="failed",
            error=failed[0].error,
            retryable_failure=all(r.error_retryable for r in failed),
        )

    comments = _noise_control(case, run, review_input, cfg)
    status = "partial" if failed else "ok"
    return CaseResult(
        **common,
        status=status,
        error=failed[0].error if failed else None,
        comments=comments,
    )


def _noise_control(
    case: Case, run: ReviewRun, review_input: ReviewInput, cfg: EvalConfig
) -> list[CommentRecord]:
    """Exactly what ReviewService does after the model answered: map to the diff, then
    confidence threshold -> dedupe -> cap. Comments that would not be posted are KEPT in the
    result, marked, so you can see what the filters removed."""
    mapper = PositionMapper(
        [r.file for r in review_input.ranked], max_distance=cfg.relocate_max_distance
    )
    mapped: list[MappedComment] = []
    dropped: list[DroppedComment] = []
    for comment in run.comments:
        result = mapper.map(comment)
        (mapped if isinstance(result, MappedComment) else dropped).append(result)
    selected, suppressed = select_comments(
        mapped, min_confidence=cfg.min_confidence, max_comments=cfg.max_comments_per_review
    )

    def record(c, *, path=None, line=None, post: bool, reason: str | None) -> CommentRecord:
        return CommentRecord(
            fingerprint=comment_fingerprint(case.id, c.file, c.line, c.comment),
            file=c.file,
            line=c.line,
            mapped_file=path,
            mapped_line=line,
            severity=c.severity,
            category=c.category,
            confidence=c.confidence,
            body=c.comment,
            would_post=post,
            suppressed_reason=reason,
        )

    out = [record(m.comment, path=m.path, line=m.line, post=True, reason=None) for m in selected]
    out += [
        record(s.item.comment, path=s.item.path, line=s.item.line, post=False, reason=s.reason)
        for s in suppressed
    ]
    out += [record(d.comment, post=False, reason=d.reason) for d in dropped]
    return out


# ---------- planning (dry run) ----------


@dataclass
class CasePlan:
    case_id: str
    chunks: int
    cached_chunks: int
    est_input_tokens: int  # of the chunks that still need a live call
    has_repo: bool


async def plan_case(
    case: Case, cfg: EvalConfig, prompts: PromptBundle, cache: EvalCache
) -> CasePlan:
    review_input, snapshot = await build_input(case, cfg)
    settings = _cache_settings(cfg, prompts, snapshot is not None)
    counter = EstimatingTokenCounter()
    cached = tokens = 0
    for chunk in review_input.chunks:
        key = cache_key(
            case_content_hash=case.content_hash, chunk_text=chunk.text, settings=settings
        )
        if cache.has(key):
            cached += 1
            continue
        message = prompts.build_user_message(chunk.text, chunk.index + 1, len(review_input.chunks))
        tokens += counter.count(prompts.system) + counter.count(message)
    return CasePlan(case.id, len(review_input.chunks), cached, tokens, snapshot is not None)


# ---------- a whole run ----------


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _has_snapshot_suffix(model: str) -> bool:
    return len(model) > 9 and model[-8:].isdigit() and model[-9] == "-"


def run_warnings(cfg: EvalConfig, cases: list[Case]) -> list[str]:
    warnings = []
    if not _has_snapshot_suffix(cfg.model):
        warnings.append(
            f"model {cfg.model!r} looks like an alias, not a dated snapshot: the provider may "
            "change what it points to. The cache keeps REPLAYS identical; for a fresh run to "
            "be comparable with an old one, pass the dated id the API reports (see "
            "models_reported)."
        )
    if cfg.temperature is None:
        warnings.append(
            "temperature was not set (API default). Repeatability comes from the cache, not "
            "from sampling settings."
        )
    no_repo = [c.id for c in cases if c.repo_dir is None]
    if no_repo and cfg.review_mode == "agent":
        warnings.append(
            f"{len(no_repo)} case(s) have no repo/ folder, so the agent ran WITHOUT tools and "
            "without surrounding code there."
        )
    return warnings


async def run_experiment(
    cases: list[Case],
    ctx: Context,
    *,
    experiment: str,
    dataset_path: Path,
    dataset_hash: str,
    results_dir: Path,
    concurrency: int = 1,
    progress=print,
) -> RunRecord:
    cfg = ctx.cfg
    gate = asyncio.Semaphore(concurrency)
    permanent_failures = 0
    done = 0
    results: dict[str, CaseResult] = {}

    async def one(case: Case) -> None:
        nonlocal permanent_failures, done
        async with gate:
            if permanent_failures >= 3:
                return
            result = await run_case(case, ctx)
        results[case.id] = result
        done += 1
        if result.status == "failed" and not result.retryable_failure and result.live_chunks:
            permanent_failures += 1
        elif result.status != "failed":
            permanent_failures = 0
        shown = [c for c in result.comments if c.would_post]
        progress(
            f"[{done}/{len(cases)}] {case.id:<40} {result.status:<7} "
            f"comments={len(shown)} cache={result.cache_hits}/{result.chunks} "
            f"cost=${result.cost_usd or '?'}"
        )

    await asyncio.gather(*(one(c) for c in cases))
    if permanent_failures >= 3:
        first = next(r.error for r in results.values() if r.status == "failed")
        raise EvalAborted(
            f"stopped after 3 cases failed the same permanent way (first error: {first}). "
            "Nothing from this run was saved."
        )

    created = datetime.now(UTC)
    models = sorted({m for r in results.values() for m in r.models})
    record = RunRecord(
        schema_version=HARNESS_VERSION,
        run_id=f"{created:%Y%m%d-%H%M%S}_{cfg.prompt_version}_{cfg.review_mode}",
        experiment=experiment,
        created_at=created.isoformat(timespec="seconds"),
        config=RunConfig(
            model_requested=cfg.model,
            temperature=cfg.temperature,
            prompt_version=cfg.prompt_version,
            prompt_fingerprint=ctx.prompts.fingerprint,
            review_mode=cfg.review_mode,  # type: ignore[arg-type]
            chunk_token_budget=cfg.chunk_token_budget,
            chunk_context_lines=cfg.chunk_context_lines,
            surrounding_context_lines=cfg.surrounding_context_lines,
            min_confidence=cfg.min_confidence,
            max_comments_per_review=cfg.max_comments_per_review,
            relocate_max_distance=cfg.relocate_max_distance,
            agent_max_steps=cfg.agent_max_steps,
            agent_token_budget=cfg.agent_token_budget,
            agent_timeout_seconds=cfg.agent_timeout_seconds,
            max_output_tokens=cfg.max_output_tokens,
            validation_retries=cfg.validation_retries,
        ),
        dataset_path=str(dataset_path),
        dataset_hash=dataset_hash,
        environment={
            "python": platform.python_version(),
            "httpx": pkg_version("httpx"),
            "llm_provider": "groq",
            "git_commit": _git_commit(),
        },
        models_reported=models,
        warnings=run_warnings(cfg, cases),
        cases=[results[c.id] for c in cases],  # dataset order, not completion order
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{record.run_id}.json").write_text(record.model_dump_json(indent=2))
    return record
