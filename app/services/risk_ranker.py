import re

from app.schemas.diff import FileDiff, RankedFile

# (pattern on the lowercase path, weight, reason). Negative weight = lower priority.
# These are cheap heuristics, not truth: they only decide the ORDER files are reviewed in.
_PATH_RULES: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"auth(?!ors?\b|ored\b)|login|logout|session|oauth|jwt|password|credential"
                r"|permission|rbac"), 30, "auth/security path"),
    (re.compile(r"payment|billing|checkout|invoice|stripe|wallet|ledger|refund"), 30,
     "payments path"),
    (re.compile(r"secret|token|crypto|encrypt|cert"), 25, "secrets/crypto path"),
    (re.compile(r"\.sql$|migration"), 20, "SQL/migration file"),
    (re.compile(r"(^|/)(db|database|models?|repositor(y|ies)|queries)(/|\.|_)"), 12,
     "database access code"),
    (re.compile(r"config|settings|\.env|dockerfile|docker-compose|\.github/workflows|\.tf$"
                r"|\.ya?ml$"), 12, "config/infra file"),
    (re.compile(r"(^|[/_.-])(routes?|routers?|views?|controllers?|handlers?|middleware"
                r"|webhooks?|api)([/_.-]|$)"), 10, "request-handling code"),
    (re.compile(r"(^|/)(tests?|__tests__|spec)/|(_test|\.test|\.spec)\."), -20, "test file"),
    (re.compile(r"\.(md|rst|txt)$|(^|/)docs?/"), -25, "documentation"),
]  # fmt: skip

# (pattern on ADDED lines, weight, reason). Each rule counts once per file.
_CONTENT_RULES: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"\b(eval|exec)\("), 20, "dynamic code execution"),
    (re.compile(r"subprocess|os\.system|shell\s*=\s*True"), 20, "shell/process execution"),
    (re.compile(r"verify\s*=\s*False"), 20, "TLS verification disabled"),
    (re.compile(r"(?i)\b(select|insert\s+into|update|delete\s+from)\b.*\b(from|set|values|where)\b"),
     15, "SQL statement"),
    (re.compile(r"(?i)(password|secret|api[_-]?key|token)\s*[=:]"), 15, "credential handling"),
    (re.compile(r"pickle\.loads|yaml\.load\("), 15, "unsafe deserialization"),
]  # fmt: skip


def score_file(file: FileDiff) -> RankedFile:
    path = file.path.lower()
    score = 0
    reasons: list[str] = []

    for pattern, weight, reason in _PATH_RULES:
        if pattern.search(path):
            score += weight
            reasons.append(f"{reason} ({weight:+d})")

    added_text = [
        line.content for hunk in file.hunks for line in hunk.lines if line.kind == "added"
    ]
    for pattern, weight, reason in _CONTENT_RULES:
        if any(pattern.search(text) for text in added_text):
            score += weight
            reasons.append(f"{reason} ({weight:+d})")

    size_bonus = min(file.additions, 100) // 10  # bigger changes get a little more attention
    if size_bonus:
        score += size_bonus
        reasons.append(f"size ({size_bonus:+d})")

    return RankedFile(file=file, score=score, reasons=reasons)


def rank_files(files: list[FileDiff]) -> list[RankedFile]:
    """Highest risk first. Ties: bigger change first, then path (so order is deterministic)."""
    ranked = [score_file(f) for f in files]
    ranked.sort(key=lambda r: (-r.score, -r.file.changed_lines, r.file.path))
    return ranked
