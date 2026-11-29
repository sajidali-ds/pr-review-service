import re
from dataclasses import dataclass

from app.services.position_mapper import MappedComment

SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
DUPLICATE_LINE_DISTANCE = 2
DUPLICATE_SIMILARITY = 0.5


@dataclass(frozen=True)
class Suppressed:
    item: MappedComment
    reason: str  # low_confidence | duplicate | over_cap


def _quality_key(m: MappedComment) -> tuple:
    """Best comments sort first: severity, then confidence, then a stable tiebreak."""
    return (SEVERITY_RANK[m.comment.severity], -m.comment.confidence, m.path, m.line)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _similarity(a: str, b: str) -> float:
    """Jaccard similarity of the word sets: shared words / all words (0 to 1)."""
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def _is_duplicate(a: MappedComment, b: MappedComment) -> bool:
    return (
        a.path == b.path
        and abs(a.line - b.line) <= DUPLICATE_LINE_DISTANCE
        and a.comment.category == b.comment.category
        and _similarity(a.comment.comment, b.comment.comment) >= DUPLICATE_SIMILARITY
    )


def select_comments(
    mapped: list[MappedComment], *, min_confidence: float, max_comments: int
) -> tuple[list[MappedComment], list[Suppressed]]:
    """Noise control, in this order: confidence threshold -> dedupe -> cap.
    Returns (comments to post in file/line order, everything suppressed with its reason)."""
    suppressed: list[Suppressed] = []

    confident = []
    for m in mapped:
        if m.comment.confidence < min_confidence:
            suppressed.append(Suppressed(m, "low_confidence"))
        else:
            confident.append(m)

    # Dedupe: walk best-first, keep a comment only if it is not a near-copy of one we kept.
    # That way, from each cluster of near-duplicates the strongest one survives.
    unique: list[MappedComment] = []
    for m in sorted(confident, key=_quality_key):
        if any(_is_duplicate(m, kept) for kept in unique):
            suppressed.append(Suppressed(m, "duplicate"))
        else:
            unique.append(m)

    # `unique` is already best-first, so the cap simply cuts the tail.
    kept, overflow = unique[:max_comments], unique[max_comments:]
    suppressed.extend(Suppressed(m, "over_cap") for m in overflow)

    return sorted(kept, key=lambda m: (m.path, m.line)), suppressed
