import asyncio

import structlog

from app.clients.github_client import GitHubClient
from app.config import Settings
from app.schemas.diff import ReviewInput
from app.schemas.github import ChangedFile, ReviewJob
from app.services.chunker import DiffChunker
from app.services.context_builder import add_surrounding_context
from app.services.diff_parser import parse_diff
from app.services.file_filter import FilterConfig, filter_files
from app.services.risk_ranker import rank_files
from app.services.token_counter import EstimatingTokenCounter
from app.tools.snapshot import RepoSnapshot

logger = structlog.get_logger()


def build_review_input(
    diff_text: str,
    changed_files: list[ChangedFile],
    *,
    filter_config: FilterConfig,
    chunker: DiffChunker,
) -> ReviewInput:
    """Pure function (no network): diff text in, ranked and chunked review input out."""
    parsed = parse_diff(diff_text)
    kept, skipped = filter_files(parsed, filter_config)
    ranked = rank_files(kept)

    # The files API lists every changed file; if the diff text is missing some of them,
    # the diff was probably truncated and we should know about it.
    parsed_paths = {f.path for f in parsed}
    missing = sorted(cf.filename for cf in changed_files if cf.filename not in parsed_paths)

    return ReviewInput(
        ranked=ranked,
        skipped=skipped,
        missing_from_diff=missing,
        chunks=chunker.chunk(ranked),
    )


async def prepare_review_input(
    github: GitHubClient,
    job: ReviewJob,
    settings: Settings,
    snapshot: RepoSnapshot | None = None,
) -> ReviewInput:
    """Fetch the PR from GitHub and build everything the LLM step will need."""
    diff_text, changed_files = await asyncio.gather(
        github.get_pr_diff(job.repo_full_name, job.pr_number, job.installation_id),
        github.list_pr_files(job.repo_full_name, job.pr_number, job.installation_id),
    )
    chunker = DiffChunker(
        EstimatingTokenCounter(),
        max_tokens=settings.chunk_token_budget,
        context_lines=settings.chunk_context_lines,
    )
    result = build_review_input(
        diff_text,
        changed_files,
        filter_config=FilterConfig(
            extra_globs=settings.extra_ignore_globs,
            max_changed_lines=settings.max_file_changed_lines,
        ),
        chunker=chunker,
    )
    if snapshot is not None and result.ranked:
        # Show the code AROUND each hunk, then chunk again (the chunks now carry more text).
        enriched = await add_surrounding_context(
            result.ranked,
            snapshot,
            lines=settings.surrounding_context_lines,
            max_files=settings.surrounding_context_max_files,
        )
        if enriched:
            result.chunks = chunker.chunk(result.ranked)
    # Counts only: never log diff content.
    logger.info(
        "diff_prepared",
        repo=job.repo_full_name,
        pr=job.pr_number,
        files_reviewed=len(result.ranked),
        files_skipped=len(result.skipped),
        files_missing_from_diff=len(result.missing_from_diff),
        chunks=len(result.chunks),
        files_with_surrounding_code=enriched if snapshot is not None and result.ranked else 0,
        tokens=sum(c.tokens for c in result.chunks),
    )
    return result
