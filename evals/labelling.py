"""`python -m evals label`: mark each generated comment as useful, wrong or noise.

Blind on purpose: comments from all selected runs are merged, de-duplicated by fingerprint
and shown WITHOUT the prompt version that wrote them, so a favourite version cannot sway you.
Each answer is saved immediately; quit any time and continue later."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from evals.labels import load_case_labels, remove_label, save_label
from evals.matching import match_comments, similarity
from evals.schemas import Case, CommentLabel, CommentRecord, RunRecord

HELP = """\
  u = useful  a real problem the author should look at (even if it is not in labels.json)
  w = wrong   incorrect, hallucinated, or not actually a problem
  n = noise   technically true but not worth a comment (nitpick, pre-existing, trivial)
  s = skip    decide later          b = back (undo the previous label)      q = quit
"""
KEYS: dict[str, CommentLabel] = {"u": "useful", "w": "wrong", "n": "noise"}


@dataclass
class Item:
    case: Case
    comment: CommentRecord


def collect(
    runs: list[RunRecord],
    cases: dict[str, Case],
    *,
    include_suppressed: bool,
    relabel: bool,
    seed: int = 0,
) -> list[Item]:
    seen: set[tuple[str, str]] = set()
    items: list[Item] = []
    for run in runs:
        for result in run.cases:
            case = cases.get(result.case_id)
            if case is None:
                continue
            existing = load_case_labels(case.path)
            for comment in result.comments:
                key = (case.id, comment.fingerprint)
                if key in seen or not (comment.would_post or include_suppressed):
                    continue
                seen.add(key)
                if comment.fingerprint in existing and not relabel:
                    continue
                items.append(Item(case, comment))
    # Group by case (read the code once), cases in random order, comments in line order.
    order = {cid: i for i, cid in enumerate(random.Random(seed).sample(sorted(cases), len(cases)))}
    return sorted(items, key=lambda i: (order[i.case.id], i.comment.file, i.comment.line))


def _code_context(case: Case, comment: CommentRecord, radius: int = 4) -> str:
    if case.repo_dir is None:
        return "(no repo/ folder: see change.diff)"
    path = case.repo_dir / comment.effective_file
    if not path.is_file():
        return "(file not found in repo/)"
    lines = path.read_text(errors="replace").split("\n")
    first = max(1, comment.effective_line - radius)
    last = min(len(lines), comment.effective_line + radius)
    return "\n".join(
        f"{'>' if n == comment.effective_line else ' '} {n:4d}  {lines[n - 1]}"
        for n in range(first, last + 1)
    )


def _similar_label(item: Item) -> str | None:
    """Information, never an answer: how a similar earlier comment was labelled."""
    for fingerprint, entry in load_case_labels(item.case.path).items():
        if (
            entry["file"] == item.comment.file
            and abs(entry["line"] - item.comment.line) <= 2
            and similarity(entry["preview"], item.comment.body[:80]) >= 0.5
            and fingerprint != item.comment.fingerprint
        ):
            return entry["label"]
    return None


def run_labelling(
    items: list[Item],
    *,
    tolerance: int,
    reveal_matches: bool = False,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    """Returns how many labels were written."""
    print_fn(f"{len(items)} comment(s) to label.\n{HELP}")
    written = 0
    history: list[Item] = []
    i = 0
    while i < len(items):
        item = items[i]
        c = item.comment
        print_fn("-" * 78)
        print_fn(f"[{i + 1}/{len(items)}] case {item.case.id}   {c.file}:{c.line}")
        print_fn(f"severity={c.severity}  category={c.category}  confidence={c.confidence:.2f}")
        if not c.would_post:
            print_fn(f"(this comment would NOT be posted: {c.suppressed_reason})")
        print_fn(f"\n{c.body}\n")
        print_fn(_code_context(item.case, c))
        if reveal_matches:
            hits = [
                issue.id
                for issue in item.case.labels.issues
                if match_comments([c], [issue], tolerance).by_issue[issue.id]
            ]
            print_fn(f"\nknown issue at this spot: {', '.join(hits) if hits else 'none'}")
        hint = _similar_label(item)
        if hint:
            print_fn(f"(a similar comment was labelled: {hint})")
        while True:
            answer = input_fn("\nlabel [u/w/n/s/b/q/?] > ").strip().lower()
            if answer in KEYS:
                save_label(item.case.path, c, KEYS[answer])
                history.append(item)
                written += 1
                i += 1
            elif answer == "s":
                i += 1
            elif answer == "b":
                if not history:
                    print_fn("nothing to undo")
                    continue
                previous = history.pop()
                remove_label(previous.case.path, previous.comment.fingerprint)
                written -= 1
                i = items.index(previous)
            elif answer == "q":
                print_fn(f"\nSaved {written} label(s).")
                return written
            else:
                print_fn(HELP)
                continue
            break
    print_fn(f"\nDone. {written} label(s) written.")
    return written


def coverage_line(runs: list[RunRecord], cases: dict[str, Case]) -> str:
    total = labelled = 0
    seen: set[tuple[str, str]] = set()
    for run in runs:
        for result in run.cases:
            case = cases.get(result.case_id)
            if case is None:
                continue
            existing = load_case_labels(Path(case.path))
            for c in result.comments:
                if c.would_post and (case.id, c.fingerprint) not in seen:
                    seen.add((case.id, c.fingerprint))
                    total += 1
                    labelled += c.fingerprint in existing
    return f"{labelled}/{total} distinct posted comments are labelled"
