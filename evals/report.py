import csv
import io
import json
from dataclasses import fields
from pathlib import Path

from evals.metrics import Rate, RunMetrics, compute, usable
from evals.schemas import Case, CommentLabel, RunRecord


def load_run(path: Path) -> RunRecord:
    return RunRecord.model_validate_json(path.read_text())


def find_runs(
    results_dir: Path,
    ids: list[str] | None = None,
    experiment: str | None = None,
    latest: int | None = None,
) -> list[Path]:
    if ids:
        paths = []
        for item in ids:
            candidate = Path(item)
            if not candidate.is_file():
                candidate = results_dir / (item if item.endswith(".json") else f"{item}.json")
            if not candidate.is_file():
                raise FileNotFoundError(f"no run {item!r} in {results_dir}")
            paths.append(candidate)
        return paths
    paths = sorted(results_dir.glob("*.json"))  # run ids start with a timestamp
    if experiment:
        paths = [p for p in paths if load_run(p).experiment == experiment]
    if latest:
        paths = paths[-latest:]
    if not paths:
        raise FileNotFoundError(f"no runs found in {results_dir}")
    return paths


def common_case_ids(runs: list[RunRecord], cases: dict[str, Case]) -> set[str]:
    ids = set(cases)
    for run in runs:
        ids &= set(usable(run))
    return ids


def build(
    runs: list[RunRecord],
    cases: dict[str, Case],
    labels: dict[tuple[str, str], CommentLabel],
    tolerance: int,
) -> tuple[list[RunMetrics], set[str]]:
    ids = common_case_ids(runs, cases)
    return [compute(r, cases, labels, tolerance=tolerance, case_ids=ids) for r in runs], ids


def notes(runs: list[RunRecord], cases: dict[str, Case], ids: set[str], metrics) -> list[str]:
    out = []
    excluded = sorted(set(cases) - ids)
    if excluded:
        out.append(
            f"{len(excluded)} case(s) failed in at least one run and are excluded from ALL "
            f"runs: {', '.join(excluded[:8])}{' ...' if len(excluded) > 8 else ''}"
        )
    if len({r.dataset_hash for r in runs}) > 1:
        out.append("the runs were made on DIFFERENT versions of the dataset.")
    stale = sorted(
        {
            res.case_id
            for r in runs
            for res in r.cases
            if res.case_id in cases and res.content_hash != cases[res.case_id].content_hash
        }
    )
    if stale:
        out.append(
            f"{len(stale)} case(s) changed (diff or repo/) after they were run: "
            f"{', '.join(stale[:5])}. Re-run to measure the current version."
        )
    if len({tuple(r.models_reported) for r in runs}) > 1:
        out.append("the runs report DIFFERENT model ids: differences may come from the model.")
    if any(m.label_coverage.value is not None and m.label_coverage.value < 1 for m in metrics):
        out.append(
            "not every posted comment is labelled: useful/wrong/noise rates only describe the "
            "labelled ones (see 'Label coverage'). Run `python -m evals label`."
        )
    for warning in dict.fromkeys(w for r in runs for w in r.warnings):  # once, not per run
        out.append(warning)
    return out


# ---------- markdown ----------


def _pct(rate: Rate, ci: bool = True) -> str:
    if rate.value is None:
        return "n/a"
    text = f"{rate.value:.0%} ({rate.num}/{rate.den})"
    interval = rate.wilson()
    if ci and interval:
        text += f" [{interval[0]:.0%}–{interval[1]:.0%}]"
    return text


def _num(value: float | None, fmt: str = "{:.1f}") -> str:
    return "n/a" if value is None else fmt.format(value)


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


ROWS = [
    ("**Quality**", None),
    ("Recall (issues caught by a posted comment)", lambda m: _pct(m.recall)),
    ("Recall before noise control", lambda m: _pct(m.recall_before_filter)),
    ("Verified recall (caught by a comment labelled useful)", lambda m: _pct(m.verified_recall)),
    ("Useful-comment rate (labelled)", lambda m: _pct(m.useful_rate)),
    ("False-positive rate: labelled wrong", lambda m: _pct(m.wrong_rate)),
    ("Noise rate: labelled noise", lambda m: _pct(m.noise_rate)),
    ("Unmatched rate (posted, hits no known issue)", lambda m: _pct(m.unmatched_rate, ci=False)),
    ("Clean PRs with ≥1 posted comment", lambda m: _pct(m.clean_alarm_rate)),
    ("Label coverage (posted comments labelled)", lambda m: _pct(m.label_coverage, ci=False)),
    ("**Volume**", None),
    ("Comments per PR (posted)", lambda m: _num(m.comments_per_pr, "{:.2f}")),
    ("Comments per PR (before noise control)", lambda m: _num(m.raw_comments_per_pr, "{:.2f}")),
    ("**Cost and speed (per PR)**", None),
    ("Cost", lambda m: _usd(m.cost_per_pr)),
    ("Input / output tokens", lambda m: f"{_num(m.input_tokens_per_pr, '{:,.0f}')} / "
        f"{_num(m.output_tokens_per_pr, '{:,.0f}')}"),
    ("LLM time (s)", lambda m: _num(m.llm_latency_per_pr_s)),
    ("Wall time mean / p50 / p95 (s)", lambda m: f"{_num(m.wall_mean_s)} / {_num(m.wall_p50_s)}"
        f" / {_num(m.wall_p95_s)}"),
    ("Agent steps / tool calls", lambda m: f"{_num(m.steps_per_pr)} / {_num(m.tool_calls_per_pr)}"),
    ("**Run**", None),
    ("Chunks replayed from cache", lambda m: _pct(m.cache_hit_chunks, ci=False)),
    ("Spent by this run (live calls only)", lambda m: _usd(m.spent_this_run)),
]  # fmt: skip


def to_markdown(runs: list[RunRecord], metrics: list[RunMetrics], cases, ids, tolerance) -> str:
    base = metrics[0]
    n_issues = base.issues_total
    lines = [
        "# Evaluation comparison",
        "",
        f"{len(ids)} cases ({base.n_clean} clean, {n_issues} known issues), "
        f"line tolerance ±{tolerance}. Intervals are 95% Wilson, optimistic: see evals/README.md.",
        "",
    ]
    header = ["Metric"] + [f"{m.prompt_version} ({m.review_mode})" for m in metrics]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, getter in ROWS:
        cells = [""] * len(metrics) if getter is None else [getter(m) for m in metrics]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Recall by category: "]
    for m in metrics:
        parts = ", ".join(f"{c} {_pct(r, ci=False)}" for c, r in m.recall_by_category.items())
        lines.append(f"- {m.prompt_version}: {parts or 'n/a'}")

    if len(metrics) > 1:
        lines += ["", f"## Versus {base.prompt_version} (same {len(ids)} cases)", ""]
        lines += [
            "| Run | Recall Δ | Issues gained | Issues lost | Cost Δ |",
            "|---|---|---|---|---|",
        ]
        for m in metrics[1:]:
            gained, lost = sorted(m.caught - base.caught), sorted(base.caught - m.caught)
            delta = (m.recall.value or 0) - (base.recall.value or 0)
            cost = (
                f"{(m.cost_per_pr / base.cost_per_pr - 1):+.0%}"
                if m.cost_per_pr is not None and base.cost_per_pr
                else "n/a"
            )
            lines.append(
                f"| {m.prompt_version} ({m.review_mode}) | {delta * 100:+.1f} pp | {len(gained)} "
                f"| {len(lost)} | {cost} |"
            )
        lines += ["", "Issues gained/lost are the ones that decide whether a recall difference "
                  "is real: a few issues flipping either way is within noise.", ""]  # fmt: skip
        flips = _flips(metrics)
        if flips:
            lines += ["Issues caught by some runs but not all (✓ caught, · missed):", ""]
            lines += ["| Case / issue | " + " | ".join(m.prompt_version for m in metrics) + " |"]
            lines += ["|---|" + "---|" * len(metrics)]
            for key in flips:
                marks = " | ".join("✓" if key in m.caught else "·" for m in metrics)
                lines.append(f"| {key[0]} / {key[1]} | {marks} |")
    never = sorted(
        (c.id, i.id)
        for c in cases.values()
        if c.id in ids
        for i in c.labels.issues
        if all((c.id, i.id) not in m.caught for m in metrics)
    )
    if never:
        lines += ["", "Missed by every run: " + ", ".join(f"{a}/{b}" for a, b in never[:20])]

    for note in notes(runs, cases, ids, metrics):
        lines.append(f"\n> ⚠ {note}")
    return "\n".join(lines) + "\n"


def _flips(metrics: list[RunMetrics]) -> list[tuple[str, str]]:
    everything = set().union(*(m.caught for m in metrics))
    return sorted(k for k in everything if any(k not in m.caught for m in metrics))


# ---------- csv ----------


def to_csv(metrics: list[RunMetrics]) -> str:
    """One row per run; every Rate becomes <name>, <name>_num, <name>_den, <name>_lo, _hi."""
    rows = []
    for m in metrics:
        row: dict[str, object] = {}
        for f in fields(m):
            value = getattr(m, f.name)
            if f.name == "caught":
                row["issues_caught"] = len(value)
            elif isinstance(value, Rate):
                interval = value.wilson()
                row[f.name] = "" if value.value is None else round(value.value, 4)
                row[f"{f.name}_num"], row[f"{f.name}_den"] = value.num, value.den
                row[f"{f.name}_lo"] = "" if not interval else round(interval[0], 4)
                row[f"{f.name}_hi"] = "" if not interval else round(interval[1], 4)
            elif isinstance(value, dict):
                for key, rate in value.items():
                    row[f"{f.name}_{key}"] = "" if rate.value is None else round(rate.value, 4)
            elif isinstance(value, list):
                row[f.name] = "|".join(value)
            else:
                row[f.name] = "" if value is None else value
        rows.append(row)
    names = list(dict.fromkeys(k for row in rows for k in row))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=names)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def write_report(
    runs: list[RunRecord],
    cases: dict[str, Case],
    labels,
    tolerance: int,
    out_dir: Path,
    name: str,
) -> tuple[Path, Path, list[RunMetrics], set[str]]:
    metrics, ids = build(runs, cases, labels, tolerance)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path, csv_path = out_dir / f"{name}.md", out_dir / f"{name}.csv"
    md_path.write_text(
    to_markdown(runs, metrics, cases, ids, tolerance),
    encoding="utf-8"
    )
    csv_path.write_text(to_csv(metrics), newline="")
    (out_dir / f"{name}.json").write_text(
        json.dumps({"runs": [r.run_id for r in runs], "cases": sorted(ids)}, indent=2)
    )
    return md_path, csv_path, metrics, ids
