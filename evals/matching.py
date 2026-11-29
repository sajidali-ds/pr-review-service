"""Deciding which generated comments 'catch' which known issues, and a stable id per comment."""

import hashlib
import re
from dataclasses import dataclass

from evals.schemas import CommentRecord, Issue

DEFAULT_LINE_TOLERANCE = 2


def comment_fingerprint(case_id: str, file: str, line: int, body: str) -> str:
    """Same case + file + line + wording (whitespace/case ignored) = same comment, so a
    manual label carries over between runs that produced the identical comment."""
    normalized = re.sub(r"\s+", " ", body.strip().lower())
    raw = f"{case_id}\0{file}\0{line}\0{normalized}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _clean_path(path: str) -> str:
    return path.removeprefix("./")


def comment_hits_issue(comment: CommentRecord, issue: Issue, tolerance: int) -> bool:
    """Same file, and the comment's line is inside the issue's range, give or take
    `tolerance` lines (models are often off by one or two)."""
    if _clean_path(comment.effective_file) != _clean_path(issue.file):
        return False
    return issue.start_line - tolerance <= comment.effective_line <= issue.end_line + tolerance


@dataclass(frozen=True)
class Matches:
    # issue id -> fingerprints of the comments that hit it
    by_issue: dict[str, list[str]]
    # fingerprints of comments that hit no known issue
    unmatched: list[str]
    # (comment category == issue category) for each (comment, issue) hit
    category_pairs: list[bool]


def match_comments(
    comments: list[CommentRecord], issues: list[Issue], tolerance: int = DEFAULT_LINE_TOLERANCE
) -> Matches:
    by_issue: dict[str, list[str]] = {i.id: [] for i in issues}
    unmatched: list[str] = []
    pairs: list[bool] = []
    for comment in comments:
        hit = False
        for issue in issues:
            if comment_hits_issue(comment, issue, tolerance):
                by_issue[issue.id].append(comment.fingerprint)
                pairs.append(comment.category == issue.category)
                hit = True
        if not hit:
            unmatched.append(comment.fingerprint)
    return Matches(by_issue, unmatched, pairs)


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of the word sets (shared words / all words), 0 to 1."""
    wa, wb = set(re.findall(r"[a-z0-9_]+", a.lower())), set(re.findall(r"[a-z0-9_]+", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0
