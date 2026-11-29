"""python -m evals <command>. Run `python -m evals <command> --help` for details.

run        review every case with one or more prompt versions, cache the results
report     comparison table (markdown + CSV) of runs, using the manual labels
label      mark generated comments as useful / wrong / noise
inject     create cases by injecting known bugs into a clean Python repository
new-case   create one case by hand from a base folder and a head folder
list       summarize the dataset
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from evals import dataset
from evals.cache import DEFAULT_CACHE_DIR
from evals.labelling import collect, coverage_line, run_labelling
from evals.labels import load_labels
from evals.matching import DEFAULT_LINE_TOLERANCE
from evals.paths import REPORTS, RESULTS


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cases-dir", type=Path, default=dataset.DEFAULT_CASES_DIR)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="review the cases and save a run per prompt version")
    _common(run)
    run.add_argument("--prompt-versions", nargs="+", required=True, metavar="V")
    run.add_argument("--model", required=True, help="pin a dated snapshot id for reproducibility")
    run.add_argument("--mode", choices=["agent", "single_pass"], default="agent")
    run.add_argument("--temperature", type=float, default=None, help="default: API default")
    run.add_argument("--cases", nargs="+", metavar="ID", help="only these case ids")
    run.add_argument("--experiment", help="name that groups the runs (default: a timestamp)")
    run.add_argument("--concurrency", type=int, default=1, help="cases reviewed at once")
    run.add_argument("--no-cache", action="store_true", help="ignore AND do not write the cache")
    run.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    run.add_argument("--results-dir", type=Path, default=RESULTS)
    run.add_argument("--dry-run", action="store_true", help="plan and estimate, no API calls")
    run.add_argument("--line-tolerance", type=int, default=DEFAULT_LINE_TOLERANCE)

    report = sub.add_parser("report", help="comparison table of runs (markdown + CSV)")
    _common(report)
    report.add_argument("runs", nargs="*", help="run ids or files (default: see --latest)")
    report.add_argument("--experiment")
    report.add_argument("--latest", type=int, help="the N most recent runs")
    report.add_argument("--results-dir", type=Path, default=RESULTS)
    report.add_argument("--out-dir", type=Path, default=REPORTS)
    report.add_argument("--name", help="report file name (default: comparison)")
    report.add_argument("--line-tolerance", type=int, default=DEFAULT_LINE_TOLERANCE)

    label = sub.add_parser("label", help="label generated comments (blind to prompt version)")
    _common(label)
    label.add_argument("runs", nargs="*", help="run ids or files (default: all runs)")
    label.add_argument("--experiment")
    label.add_argument("--results-dir", type=Path, default=RESULTS)
    label.add_argument("--include-suppressed", action="store_true")
    label.add_argument("--relabel", action="store_true", help="also show labelled comments")
    label.add_argument("--reveal-matches", action="store_true", help="show known issue at spot")
    label.add_argument("--line-tolerance", type=int, default=DEFAULT_LINE_TOLERANCE)

    inject = sub.add_parser("inject", help="inject known bugs into a clean Python repo")
    inject.add_argument("repo", type=Path, help="folder with CLEAN code")
    inject.add_argument("--count", type=int, default=10, help="cases with one injected bug")
    inject.add_argument("--benign", type=int, default=0, help="extra clean cases (no bug)")
    inject.add_argument("--seed", type=int, default=0)
    inject.add_argument("--prefix", default="inj")
    inject.add_argument("--mutators", nargs="+", metavar="NAME")
    inject.add_argument("--out", type=Path, default=dataset.DEFAULT_CASES_DIR)

    new = sub.add_parser("new-case", help="create a case from a base and a head folder")
    new.add_argument("--id", required=True)
    new.add_argument("--base", type=Path, required=True, help="repo BEFORE the change")
    new.add_argument("--head", type=Path, required=True, help="repo AFTER the change")
    new.add_argument(
        "--issue", action="append", default=[], metavar="FILE:START-END:CATEGORY:TEXT",
        help="a known issue; repeat for several. None = a clean PR",
    )  # fmt: skip
    new.add_argument("--out", type=Path, default=dataset.DEFAULT_CASES_DIR)

    listing = sub.add_parser("list", help="summarize the dataset")
    _common(listing)
    return parser


# ---------- commands ----------


def cmd_list(args) -> int:
    cases = dataset.load_cases(args.cases_dir)
    by_cat: dict[str, int] = {}
    for c in cases:
        for i in c.labels.issues:
            by_cat[i.category] = by_cat.get(i.category, 0) + 1
    clean = sum(c.is_clean for c in cases)
    print(f"{len(cases)} cases: {clean} clean, {len(cases) - clean} with issues")
    print(
        "issues by category: " + (", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())) or "-")
    )
    print(f"cases without repo/ (no tools, no surrounding code): "
          f"{sum(c.repo_dir is None for c in cases)}")  # fmt: skip
    print(f"dataset hash: {dataset.dataset_hash(cases)}")
    if len(cases) < 30:
        print("note: fewer than 30 cases; differences between prompts will be mostly noise")
    return 0


def cmd_new_case(args) -> int:
    from evals.diffing import list_files
    from evals.inject import write_case
    from evals.schemas import Issue

    issues = []
    for n, spec in enumerate(args.issue, 1):
        try:
            file, lines, category, text = spec.split(":", 3)
            start, _, end = lines.partition("-")
            issues.append(
                Issue(id=f"issue-{n}", file=file, start_line=int(start),
                      end_line=int(end or start), category=category, description=text)  # type: ignore[arg-type]
            )  # fmt: skip
        except ValueError as exc:
            sys.exit(f"bad --issue {spec!r} (want FILE:START-END:CATEGORY:TEXT): {exc}")
    path = write_case(args.out, args.id, list_files(args.base), list_files(args.head), issues)
    dataset.load_case(path)  # validates what we just wrote
    print(f"created {path} ({len(issues)} issue(s)); read change.diff to check it")
    return 0


def cmd_inject(args) -> int:
    from evals.inject import inject_cases

    try:
        paths = inject_cases(
            args.repo, args.out, count=args.count, benign=args.benign, seed=args.seed,
            prefix=args.prefix, mutators=args.mutators,
        )  # fmt: skip
    except (ValueError, FileExistsError) as exc:
        sys.exit(str(exc))
    for path in paths:
        case = dataset.load_case(path)
        issue = case.labels.issues[0] if case.labels.issues else None
        what = (
            f"{issue.file}:{issue.start_line}-{issue.end_line} {issue.category}"
            if issue
            else "clean"
        )
        print(f"{path.name:<45} {what}")
    print(f"\n{len(paths)} cases written to {args.out}. Open a few change.diff files to confirm "
          "each label is a real bug.")  # fmt: skip
    return 0


def cmd_run(args) -> int:
    from evals.run_command import run_command

    return asyncio.run(run_command(args))


def cmd_report(args) -> int:
    from evals.report import find_runs, load_run, write_report

    cases = {c.id: c for c in dataset.load_cases(args.cases_dir)}
    paths = find_runs(args.results_dir, args.runs, args.experiment, args.latest)
    runs = [load_run(p) for p in paths]
    labels = load_labels(list(cases.values()))
    md, csv_path, metrics, ids = write_report(
        runs, cases, labels, args.line_tolerance, args.out_dir, args.name or "comparison"
    )
    print(md.read_text())
    print(f"written: {md}  {csv_path}")
    return 0


def cmd_label(args) -> int:
    from evals.report import find_runs, load_run

    cases = {c.id: c for c in dataset.load_cases(args.cases_dir)}
    paths = find_runs(args.results_dir, args.runs, args.experiment)
    runs = [load_run(p) for p in paths]
    items = collect(runs, cases, include_suppressed=args.include_suppressed, relabel=args.relabel)
    if not items:
        print("nothing to label. " + coverage_line(runs, cases))
        return 0
    run_labelling(items, tolerance=args.line_tolerance, reveal_matches=args.reveal_matches)
    print(coverage_line(runs, cases))
    return 0


COMMANDS = {
    "run": cmd_run, "report": cmd_report, "label": cmd_label,
    "inject": cmd_inject, "new-case": cmd_new_case, "list": cmd_list,
}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (dataset.DatasetError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
