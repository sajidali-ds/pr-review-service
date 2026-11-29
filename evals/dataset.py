"""Loading cases from a folder.

evals/cases/<case-id>/
    labels.json     known issues (file, line range, category) - [] for a clean PR
    change.diff     the pull request as a unified diff
    repo/           optional: the whole repository AT THE HEAD COMMIT. It gives the
                    reviewer its surrounding code and tools. Without it the case is
                    reviewed from the diff alone.
    base/           optional, instead of change.diff: the repository BEFORE the change;
                    the diff is then computed from base/ and repo/.
"""

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from evals.diffing import list_files, make_diff
from evals.schemas import Case, CaseLabels

DEFAULT_CASES_DIR = Path(__file__).resolve().parent / "cases"


class DatasetError(Exception):
    """The dataset is malformed. str(exc) lists every problem found, not just the first."""


def _hash(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()[:16]


def load_case(path: Path) -> Case:
    problems: list[str] = []
    labels_file = path / "labels.json"
    if not labels_file.is_file():
        raise DatasetError(f"{path.name}: labels.json is missing")
    try:
        labels = CaseLabels.model_validate_json(labels_file.read_text())
    except (ValidationError, ValueError) as exc:
        raise DatasetError(f"{path.name}: labels.json is invalid: {exc}") from None

    repo_dir = path / "repo" if (path / "repo").is_dir() else None
    repo_files = list_files(repo_dir) if repo_dir else {}
    if (path / "change.diff").is_file():
        diff_text = (path / "change.diff").read_text()
    elif (path / "base").is_dir() and repo_dir:
        diff_text = make_diff(list_files(path / "base"), repo_files)
    else:
        raise DatasetError(f"{path.name}: needs change.diff, or base/ + repo/")
    if not diff_text.strip():
        raise DatasetError(f"{path.name}: the diff is empty")

    ids = [i.id for i in labels.issues]
    if len(set(ids)) != len(ids):
        problems.append("duplicate issue ids")
    for issue in labels.issues:
        if f"diff --git a/{issue.file} b/{issue.file}" not in diff_text:
            problems.append(f"issue {issue.id}: {issue.file} is not changed by the diff")
        if repo_dir:
            data = repo_files.get(issue.file)
            if data is None:
                problems.append(f"issue {issue.id}: {issue.file} is not in repo/")
            elif issue.end_line > len(data.decode("utf-8", errors="replace").split("\n")):
                problems.append(f"issue {issue.id}: end_line is past the end of {issue.file}")
    if problems:
        raise DatasetError(f"{path.name}: " + "; ".join(problems))

    repo_bytes = [p.encode() + b"\0" + d for p, d in sorted(repo_files.items())]
    return Case(
        id=path.name,
        path=path,
        diff_text=diff_text,
        repo_dir=repo_dir,
        labels=labels,
        content_hash=_hash(diff_text.encode(), *repo_bytes),
        labels_hash=_hash(json.dumps(labels.model_dump(), sort_keys=True).encode()),
    )


def load_cases(root: Path = DEFAULT_CASES_DIR, only: list[str] | None = None) -> list[Case]:
    if not root.is_dir():
        raise DatasetError(f"no dataset folder at {root}")
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if only:
        missing = sorted(set(only) - {p.name for p in folders})
        if missing:
            raise DatasetError(f"unknown case ids: {', '.join(missing)}")
        folders = [p for p in folders if p.name in only]
    cases, errors = [], []
    for folder in folders:
        try:
            cases.append(load_case(folder))
        except DatasetError as exc:
            errors.append(str(exc))
    if errors:
        raise DatasetError("\n".join(errors))
    if not cases:
        raise DatasetError(f"{root} has no cases")
    return cases


def dataset_hash(cases: list[Case]) -> str:
    """Identifies the set of CHANGES reviewed (not the labels, which you may keep fixing)."""
    return _hash(*(f"{c.id}:{c.content_hash}".encode() for c in cases))
