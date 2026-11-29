"""The `run` command: plan or execute, one run per prompt version, then the comparison."""

import os
from datetime import datetime

from app.clients.llm.groq_client import GroqLLMClient
from app.services.pricing import PriceBook
from app.services.prompt_loader import available_versions, load_prompts
from evals import dataset
from evals.cache import EvalCache
from evals.labels import load_labels
from evals.paths import REPORTS
from evals.report import write_report
from evals.runner import (
    Context,
    EvalAborted,
    EvalConfig,
    _default,
    plan_case,
    run_experiment,
)

OUTPUT_TOKENS_GUESS = 600  # per live chunk, for the lower-bound estimate only


def _mode_for(version: str, requested: str) -> str:
    """v1 has no tools.md: with tools offered but never explained, 'agent' would not be a fair
    picture of v1, so v1 is run single-pass (as its README says)."""
    if requested == "agent" and not load_prompts(version).tools:
        print(f"note: {version} has no tools section; running it as single_pass")
        return "single_pass"
    return requested


async def run_command(args) -> int:
    cases = dataset.load_cases(args.cases_dir, args.cases)
    dhash = dataset.dataset_hash(cases)
    known = available_versions()
    for version in args.prompt_versions:
        if version not in known:
            print(f"error: unknown prompt version {version!r} (available: {', '.join(known)})")
            return 2
    cache = EvalCache(args.cache_dir, enabled=not args.no_cache)
    prices = PriceBook.default()
    experiment = args.experiment or f"{datetime.now():%Y%m%d-%H%M%S}"
    print(f"{len(cases)} cases, dataset hash {dhash}, experiment {experiment}")

    if args.dry_run:
        return await _dry_run(args, cases, cache, prices)

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("error: set GROQ_API_KEY (or use --dry-run)")
        return 2
    llm = GroqLLMClient(
        api_key,
        args.model,
        temperature=args.temperature,
        timeout_seconds=_default("llm_timeout_seconds"),
        max_retries=_default("llm_transport_retries"),
    )
    runs = []
    try:
        for version in args.prompt_versions:
            cfg = EvalConfig(
                model=args.model,
                prompt_version=version,
                review_mode=_mode_for(version, args.mode),
                temperature=args.temperature,
            )
            print(f"\n=== {version} ({cfg.review_mode}) ===")
            ctx = Context(llm, load_prompts(version), cache, prices, cfg)
            try:
                runs.append(
                    await run_experiment(
                        cases,
                        ctx,
                        experiment=experiment,
                        dataset_path=args.cases_dir,
                        dataset_hash=dhash,
                        results_dir=args.results_dir,
                        concurrency=args.concurrency,
                    )
                )
            except EvalAborted as exc:
                print(f"\nerror: {exc}")
                return 1
    finally:
        await llm.aclose()

    by_id = {c.id: c for c in cases}
    md, csv_path, _, _ = write_report(
        runs,
        by_id,
        load_labels(cases),
        args.line_tolerance,
        REPORTS,
        experiment,
    )
    print("\n" + md.read_text())
    print(f"written: {md}  {csv_path}")
    spent = sum(float(r.spent_usd) for run in runs for r in run.cases if r.spent_usd is not None)
    print(f"spent by this invocation (live calls only): ${spent:.4f}")
    print("next: python -m evals label   then   python -m evals report --experiment " + experiment)
    return 0


async def _dry_run(args, cases, cache, prices) -> int:
    print("DRY RUN: nothing is sent to the API.\n")
    for version in args.prompt_versions:
        cfg = EvalConfig(
            model=args.model,
            prompt_version=version,
            review_mode=_mode_for(version, args.mode),
            temperature=args.temperature,
        )
        prompts = load_prompts(version)
        plans = [await plan_case(c, cfg, prompts, cache) for c in cases]
        chunks = sum(p.chunks for p in plans)
        cached = sum(p.cached_chunks for p in plans)
        live = chunks - cached
        tokens = sum(p.est_input_tokens for p in plans)
        cost = prices.cost(args.model, tokens, live * OUTPUT_TOKENS_GUESS)
        shown = "unknown (no price for this model)" if cost is None else f"${cost:.2f}"
        print(
            f"{version} ({cfg.review_mode}): {chunks} chunks, {cached} cached, {live} live; "
            f"~{tokens:,} input tokens for the live ones; lower-bound cost {shown}"
        )
        if cfg.review_mode == "agent":
            print("   agent mode makes several calls per chunk: expect the real cost to be a "
                  "few times higher")  # fmt: skip
        missing = [p.case_id for p in plans if not p.has_repo]
        if missing:
            print(f"   {len(missing)} case(s) have no repo/: reviewed from the diff alone")
    return 0
