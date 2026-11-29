"""Turning a run's raw results (+ known issues + manual labels) into numbers.

Every metric is a count over a denominator, kept as a Rate(num, den) so the report can show
'25/40' next to the percentage and a 95% Wilson interval. See evals/README.md for what each
one means and where it misleads."""

import math
import statistics
from dataclasses import dataclass, field
from decimal import Decimal

from evals.matching import match_comments
from evals.schemas import Case, CaseResult, CommentLabel, RunRecord


@dataclass(frozen=True)
class Rate:
    num: int
    den: int

    @property
    def value(self) -> float | None:
        return self.num / self.den if self.den else None

    def wilson(self, z: float = 1.96) -> tuple[float, float] | None:
        """95% confidence interval for a proportion (better than +/- sqrt(p(1-p)/n) when n is
        small or p is near 0 or 1). Assumes the n trials are independent, which issues and
        comments from the same PR are not quite: treat it as optimistic."""
        if not self.den:
            return None
        p, n = self.num / self.den, self.den
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile. With ~40 cases p95 is simply the 2nd-largest value."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


@dataclass
class RunMetrics:
    run_id: str
    prompt_version: str
    review_mode: str
    model_requested: str
    models_reported: list[str]
    n_cases: int = 0
    n_clean: int = 0
    n_partial: int = 0
    issues_total: int = 0
    recall: Rate = Rate(0, 0)
    recall_before_filter: Rate = Rate(0, 0)
    verified_recall: Rate = Rate(0, 0)
    recall_by_category: dict[str, Rate] = field(default_factory=dict)
    category_agreement: Rate = Rate(0, 0)
    posted_comments: int = 0
    comments_per_pr: float | None = None
    raw_comments_per_pr: float | None = None
    label_coverage: Rate = Rate(0, 0)
    useful_rate: Rate = Rate(0, 0)
    wrong_rate: Rate = Rate(0, 0)
    noise_rate: Rate = Rate(0, 0)
    unmatched_rate: Rate = Rate(0, 0)
    clean_alarm_rate: Rate = Rate(0, 0)
    cost_per_pr: float | None = None
    cost_total: float | None = None
    spent_this_run: float | None = None
    input_tokens_per_pr: float | None = None
    output_tokens_per_pr: float | None = None
    llm_latency_per_pr_s: float | None = None
    wall_mean_s: float | None = None
    wall_p50_s: float | None = None
    wall_p95_s: float | None = None
    steps_per_pr: float | None = None
    tool_calls_per_pr: float | None = None
    cache_hit_chunks: Rate = Rate(0, 0)
    caught: frozenset[tuple[str, str]] = frozenset()  # (case id, issue id) caught when posted


def _sum_money(values: list[str | None]) -> Decimal | None:
    """None if ANY value is unknown: a partial sum would look like a real total."""
    if any(v is None for v in values):
        return None
    return sum((Decimal(v) for v in values if v is not None), Decimal(0))


def usable(run: RunRecord) -> dict[str, CaseResult]:
    return {r.case_id: r for r in run.cases if r.status != "failed"}


def compute(
    run: RunRecord,
    cases: dict[str, Case],
    labels: dict[tuple[str, str], CommentLabel],
    *,
    tolerance: int,
    case_ids: set[str] | None = None,
) -> RunMetrics:
    results = [r for r in usable(run).values() if r.case_id in cases]
    if case_ids is not None:
        results = [r for r in results if r.case_id in case_ids]
    m = RunMetrics(
        run_id=run.run_id,
        prompt_version=run.config.prompt_version,
        review_mode=run.config.review_mode,
        model_requested=run.config.model_requested,
        models_reported=run.models_reported,
        n_cases=len(results),
        n_partial=sum(1 for r in results if r.status == "partial"),
    )

    caught: set[tuple[str, str]] = set()
    caught_raw = verified = 0
    by_cat: dict[str, list[int]] = {}
    agree = pairs = 0
    posted_total = unmatched = 0
    useful = wrong = noise = labelled = 0
    clean_alarms = 0
    for r in results:
        case = cases[r.case_id]
        posted = [c for c in r.comments if c.would_post]
        posted_total += len(posted)
        issues = case.labels.issues
        hits_posted = match_comments(posted, issues, tolerance)
        hits_raw = match_comments(r.comments, issues, tolerance)
        unmatched += len(hits_posted.unmatched)
        agree += sum(hits_posted.category_pairs)
        pairs += len(hits_posted.category_pairs)
        for issue in issues:
            m.issues_total += 1
            cell = by_cat.setdefault(issue.category, [0, 0])
            cell[1] += 1
            if hits_posted.by_issue[issue.id]:
                caught.add((case.id, issue.id))
                cell[0] += 1
                if any(
                    labels.get((case.id, fp)) == "useful" for fp in hits_posted.by_issue[issue.id]
                ):
                    verified += 1
            if hits_raw.by_issue[issue.id]:
                caught_raw += 1
        if case.is_clean:
            m.n_clean += 1
            clean_alarms += bool(posted)
        for comment in posted:
            label = labels.get((case.id, comment.fingerprint))
            if label:
                labelled += 1
                useful += label == "useful"
                wrong += label == "wrong"
                noise += label == "noise"

    n = len(results)
    m.recall = Rate(len(caught), m.issues_total)
    m.recall_before_filter = Rate(caught_raw, m.issues_total)
    m.verified_recall = Rate(verified, m.issues_total)
    m.recall_by_category = {cat: Rate(a, b) for cat, (a, b) in sorted(by_cat.items())}
    m.category_agreement = Rate(agree, pairs)
    m.posted_comments = posted_total
    m.comments_per_pr = posted_total / n if n else None
    m.raw_comments_per_pr = sum(len(r.comments) for r in results) / n if n else None
    m.label_coverage = Rate(labelled, posted_total)
    m.useful_rate, m.wrong_rate, m.noise_rate = (
        Rate(useful, labelled),
        Rate(wrong, labelled),
        Rate(noise, labelled),
    )
    m.unmatched_rate = Rate(unmatched, posted_total)
    m.clean_alarm_rate = Rate(clean_alarms, m.n_clean)
    m.caught = frozenset(caught)

    total = _sum_money([r.cost_usd for r in results])
    m.cost_total = float(total) if total is not None else None
    m.cost_per_pr = float(total) / n if total is not None and n else None
    spent = _sum_money([r.spent_usd for r in results])
    m.spent_this_run = float(spent) if spent is not None else None
    m.input_tokens_per_pr = mean([r.input_tokens for r in results])
    m.output_tokens_per_pr = mean([r.output_tokens for r in results])
    m.llm_latency_per_pr_s = mean([r.llm_latency_ms / 1000 for r in results]) if results else None
    walls = [r.wall_ms / 1000 for r in results]
    m.wall_mean_s, m.wall_p50_s, m.wall_p95_s = (
        mean(walls),
        percentile(walls, 50),
        percentile(walls, 95),
    )
    m.steps_per_pr = mean([r.steps for r in results])
    m.tool_calls_per_pr = mean([r.tool_calls for r in results])
    m.cache_hit_chunks = Rate(sum(r.cache_hits for r in results), sum(r.chunks for r in results))
    return m
