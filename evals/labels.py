"""Manual labels of generated comments, stored next to the case they belong to:

    evals/cases/<case-id>/comment_labels.json   {fingerprint: {"label": "useful", ...}}

The key is the comment's fingerprint (see matching.comment_fingerprint), so the same comment
produced by two prompt versions or two runs is labelled once."""

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from evals.schemas import Case, CommentLabel, CommentRecord

FILE_NAME = "comment_labels.json"
VALID: tuple[CommentLabel, ...] = ("useful", "wrong", "noise")


def load_case_labels(case_dir: Path) -> dict[str, dict]:
    try:
        data = json.loads((case_dir / FILE_NAME).read_text())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict) and v.get("label") in VALID}


def save_label(case_dir: Path, comment: CommentRecord, label: CommentLabel) -> None:
    """Write ONE label, right now (atomic), so Ctrl-C never loses work."""
    data = load_case_labels(case_dir)
    data[comment.fingerprint] = {
        "label": label,
        "file": comment.file,
        "line": comment.line,
        "preview": comment.body[:80],
        "labelled_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write(case_dir / FILE_NAME, data)


def remove_label(case_dir: Path, fingerprint: str) -> None:
    data = load_case_labels(case_dir)
    if data.pop(fingerprint, None) is not None:
        _write(case_dir / FILE_NAME, data)


def _write(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_labels(cases: list[Case]) -> dict[tuple[str, str], CommentLabel]:
    """(case id, fingerprint) -> label, for the whole dataset."""
    out: dict[tuple[str, str], CommentLabel] = {}
    for case in cases:
        for fingerprint, entry in load_case_labels(case.path).items():
            out[(case.id, fingerprint)] = entry["label"]
    return out
