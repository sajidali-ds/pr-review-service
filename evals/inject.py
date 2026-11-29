"""Creating cases: inject KNOWN bugs into clean code (or make benign changes for clean cases).

Each mutator finds places in Python source where one small, realistic bug can be introduced
(a missing `await`, an off-by-one, an SQL string built with an f-string...). A mutation is a
text edit at an exact position, so the rest of the file keeps its formatting and comments, and
the result is checked to still parse. The issue's line range is NOT predicted by the mutator:
it is read back from the diff of old vs new file, so labels always agree with the diff.

Limits you should know: Python only; mutations are small and local, so an injected bug is
usually easier to spot than a bug in a real PR. Use this to get volume, and add real PRs by
hand (`evals new-case`) for realism.
"""

import ast
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from evals.diffing import changed_ranges, list_files, make_diff
from evals.schemas import CaseLabels, Issue

MAX_REPO_BYTES = 5_000_000


@dataclass(frozen=True)
class Site:
    """Replace source[(line, col) : (end_line, end_col)] with `replacement`.
    Lines are 1-based; columns are 0-based BYTE offsets (what Python's ast reports)."""

    line: int
    col: int
    end_line: int
    end_col: int
    replacement: str
    description: str
    category: str | None = None  # overrides the mutator's default
    severity: str | None = None


def apply_site(source: str, site: Site) -> str:
    lines = source.encode().split(b"\n")
    head = lines[site.line - 1][: site.col]
    tail = lines[site.end_line - 1][site.end_col :] if site.end_line <= len(lines) else b""
    lines[site.line - 1 : site.end_line] = [head + site.replacement.encode() + tail]
    return b"\n".join(lines).decode()


def _text(lines: list[bytes], node: ast.AST) -> str | None:
    """Source text of a single-line node (None for multi-line nodes)."""
    if node.lineno != node.end_lineno:  # type: ignore[attr-defined]
        return None
    return lines[node.lineno - 1][node.col_offset : node.end_col_offset].decode()  # type: ignore[attr-defined]


def _gap(lines: list[bytes], left: ast.AST, right: ast.AST) -> tuple[str, int, int, int] | None:
    """The text between two nodes on one line: (text, line, start_col, end_col)."""
    if left.end_lineno != right.lineno:  # type: ignore[attr-defined]
        return None
    start, end = left.end_col_offset, right.col_offset  # type: ignore[attr-defined]
    return lines[right.lineno - 1][start:end].decode(), right.lineno, start, end  # type: ignore[attr-defined]


Finder = Callable[[ast.AST, list[bytes]], Iterator[Site]]
REGISTRY: dict[
    str, tuple[Finder, str, str, bool]
] = {}  # name -> (finder, category, severity, benign)


def mutator(name: str, category: str, severity: str, benign: bool = False):
    def register(fn: Finder) -> Finder:
        REGISTRY[name] = (fn, category, severity, benign)
        return fn

    return register


# ---------- bugs ----------


@mutator("missing_await", "bug", "high")
def _missing_await(tree, lines):
    for node in ast.walk(tree):
        if isinstance(node, ast.Await) and isinstance(node.value, ast.Call):
            yield Site(
                node.lineno, node.col_offset, node.value.lineno, node.value.col_offset, "",
                "`await` removed: the coroutine is never awaited, so the code uses a "
                "coroutine object instead of its result",
            )  # fmt: skip


@mutator("off_by_one_range", "bug", "high")
def _off_by_one(tree, lines):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and len(node.args) == 1
            and (arg := _text(lines, node.args[0]))
        ):
            a = node.args[0]
            yield Site(
                a.lineno, a.col_offset, a.end_lineno, a.end_col_offset, f"{arg} + 1",
                f"range({arg}) became range({arg} + 1): the loop runs one time too many",
            )  # fmt: skip


_FLIP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">")}


@mutator("flip_comparison", "bug", "medium")
def _flip_comparison(tree, lines):
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _FLIP:
            old, new = _FLIP[type(node.ops[0])]
            gap = _gap(lines, node.left, node.comparators[0])
            if gap and gap[0].strip() == old:
                text, line, start, end = gap
                yield Site(
                    line, start, line, end, text.replace(old, new),
                    f"boundary changed from `{old}` to `{new}`: wrong at the edge value",
                )  # fmt: skip


@mutator("bool_op_swap", "bug", "high")
def _bool_op_swap(tree, lines):
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and len(node.values) == 2:
            old, new = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
            gap = _gap(lines, node.values[0], node.values[1])
            if gap and gap[0].strip() == old:
                text, line, start, end = gap
                yield Site(
                    line, start, line, end, text.replace(old, new),
                    f"`{old}` replaced by `{new}` in a condition",
                )  # fmt: skip


_AUTH_WORDS = re.compile(r"auth|permission|forbidden|unauthori|admin|token|role|owner|user", re.I)


@mutator("remove_guard_clause", "bug", "high")
def _remove_guard(tree, lines):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and not node.orelse
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Return | ast.Raise)
        ):
            text = b"\n".join(lines[node.lineno - 1 : node.end_lineno]).decode()
            security = bool(_AUTH_WORDS.search(text))
            yield Site(
                node.lineno, 0, node.end_lineno + 1, 0, "",
                "an early-exit check was removed"
                + (" (looks like an authorization/identity check)" if security else ""),
                category="security" if security else "bug",
                severity="critical" if security else "high",
            )  # fmt: skip


def _to_fstring(sql: str, sources: list[str]) -> str:
    """Replace each %s / ? placeholder by '{expression}' (the classic injectable query)."""
    values = iter(sources)

    def fill(_match: re.Match) -> str:
        return "'{" + next(values) + "}'"

    return re.sub(r"%s|\?", fill, sql)


@mutator("sql_string_format", "security", "critical")
def _sql_format(tree, lines):
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "execute"
            and len(node.args) == 2
        ):
            continue
        sql, params = node.args
        if not (isinstance(sql, ast.Constant) and isinstance(sql.value, str)):
            continue
        if not isinstance(params, ast.Tuple | ast.List) or sql.lineno != sql.end_lineno:
            continue
        text = sql.value
        if re.search(r"[\"'{}\\\n]", text):
            continue
        placeholders = re.findall(r"%s|\?", text)
        sources = [_text(lines, e) for e in params.elts]
        if not placeholders or len(placeholders) != len(sources) or None in sources:
            continue
        formatted = _to_fstring(text, sources)  # type: ignore[arg-type]
        yield Site(
            sql.lineno, sql.col_offset, params.end_lineno, params.end_col_offset,
            f'f"{formatted}"',
            "the query is built with an f-string instead of bound parameters: SQL injection",
        )  # fmt: skip


@mutator("hardcoded_secret", "security", "high")
def _hardcoded_secret(tree, lines):
    secret = re.compile(r"key|secret|token|pass", re.I)
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = _text(lines, node.func) or ""
            if func in ("os.getenv", "os.environ.get"):
                name = node.args[0].value
        elif isinstance(node, ast.Subscript) and (_text(lines, node.value) == "os.environ"):
            if isinstance(node.slice, ast.Constant):
                name = node.slice.value
        if isinstance(name, str) and secret.search(name) and node.lineno == node.end_lineno:
            yield Site(
                node.lineno, node.col_offset, node.end_lineno, node.end_col_offset,
                '"sk_live_51Hf3kExampleDoNotUse"',  # hygiene: allow (deliberately fake)
                f"the value of {name} is hard-coded in the source instead of read from the "
                "environment",
            )  # fmt: skip


_HTTP_VERBS = {"get", "post", "put", "patch", "delete", "head", "request"}


@mutator("disable_tls_verify", "security", "high")
def _disable_tls(tree, lines):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("requests", "httpx")
            and node.func.attr in _HTTP_VERBS
            and not any(k.arg == "verify" for k in node.keywords)
            and node.lineno == node.end_lineno
        ):
            line = lines[node.lineno - 1]
            close = node.end_col_offset - 1
            if line[close : close + 1] != b")":
                continue
            comma = "" if line[:close].rstrip().endswith(b",") else ","
            yield Site(
                node.lineno, close, node.lineno, close, f"{comma} verify=False",
                "TLS certificate verification is disabled for this request",
            )  # fmt: skip


@mutator("swallow_exception", "bug", "medium")
def _swallow(tree, lines):
    for handler in ast.walk(tree):
        if isinstance(handler, ast.ExceptHandler):
            for stmt in handler.body:
                if isinstance(stmt, ast.Raise) and stmt.lineno == stmt.end_lineno:
                    yield Site(
                        stmt.lineno, stmt.col_offset, stmt.end_lineno, stmt.end_col_offset,
                        "pass", "the exception is swallowed instead of being re-raised",
                    )  # fmt: skip


@mutator("integer_division", "bug", "medium")
def _int_division(tree, lines):
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            operands = [node.left, node.right]
            if any(isinstance(o, ast.Constant) and isinstance(o.value, str) for o in operands):
                continue
            text = _text(lines, node) or ""
            if "path" in text.lower():  # Path / "x" is a join, not a division
                continue
            gap = _gap(lines, node.left, node.right)
            if gap and gap[0].strip() == "/":
                text, line, start, end = gap
                yield Site(
                    line, start, line, end, text.replace("/", "//"),
                    "`/` replaced by `//`: the fractional part is silently dropped",
                )  # fmt: skip


# ---------- benign changes (for clean cases) ----------


@mutator("add_docstring", "style", "low", benign=True)
def _add_docstring(tree, lines):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and not ast.get_docstring(node):
            first = node.body[0]
            if first.lineno > node.lineno:
                indent = " " * first.col_offset
                yield Site(
                    first.lineno, 0, first.lineno, 0,
                    f'{indent}"""{node.name.replace("_", " ").capitalize()}."""\n',
                    "docstring added (no behaviour change)",
                )  # fmt: skip


@mutator("add_comment", "style", "low", benign=True)
def _add_comment(tree, lines):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and len(node.body) > 1:
            stmt = node.body[1]
            yield Site(
                stmt.lineno, 0, stmt.lineno, 0, f"{' ' * stmt.col_offset}# Keep this simple.\n",
                "comment added (no behaviour change)",
            )  # fmt: skip


# ---------- finding and choosing sites ----------


@dataclass(frozen=True)
class Candidate:
    file: str
    mutator: str
    site: Site
    new_source: str


def eligible(path: str) -> bool:
    parts = path.split("/")
    return (
        path.endswith(".py")
        and parts[-1] != "__init__.py"
        and not any(p in ("tests", "test", "migrations") for p in parts)
    )


def find_candidates(
    files: dict[str, bytes], names: list[str], max_per_file_mutator: int = 5, seed: int = 0
) -> list[Candidate]:
    """Every mutation that applies and still parses, sorted so a given seed always picks the
    same ones."""
    rng = random.Random(seed)
    found: list[Candidate] = []
    for path in sorted(files):
        if not eligible(path):
            continue
        source = files[path].decode("utf-8", errors="replace")
        if source.count("\n") < 10:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        lines = source.encode().split(b"\n")
        for name in names:
            sites = sorted(REGISTRY[name][0](tree, lines), key=lambda s: (s.line, s.col))
            rng.shuffle(sites)
            kept = 0
            for site in sites:
                new = apply_site(source, site)
                try:
                    ast.parse(new)
                except SyntaxError:
                    continue
                if new != source:
                    found.append(Candidate(path, name, site, new))
                    kept += 1
                if kept >= max_per_file_mutator:
                    break
    return found


def pick(candidates: list[Candidate], count: int, seed: int) -> list[Candidate]:
    """Round-robin over mutators (so categories are mixed), preferring files not used yet."""
    rng = random.Random(seed)
    pools: dict[str, list[Candidate]] = {}
    for c in candidates:
        pools.setdefault(c.mutator, []).append(c)
    order = sorted(pools)
    rng.shuffle(order)
    used: dict[str, int] = {}
    chosen: list[Candidate] = []
    while len(chosen) < count and any(pools.values()):
        for name in order:
            if not pools[name] or len(chosen) >= count:
                continue
            least = min(used.get(c.file, 0) for c in pools[name])
            options = [c for c in pools[name] if used.get(c.file, 0) == least]
            c = rng.choice(options)
            pools[name].remove(c)
            used[c.file] = used.get(c.file, 0) + 1
            chosen.append(c)
    return chosen


# ---------- writing cases ----------


def write_case(
    out_dir: Path,
    case_id: str,
    base: dict[str, bytes],
    head: dict[str, bytes],
    issues: list[Issue],
    notes: str = "",
) -> Path:
    case = out_dir / case_id
    if case.exists():
        raise FileExistsError(f"{case} already exists")
    (case / "repo").mkdir(parents=True)
    for path, data in head.items():
        target = case / "repo" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (case / "change.diff").write_text(make_diff(base, head))
    (case / "labels.json").write_text(
        CaseLabels(issues=issues, notes=notes).model_dump_json(indent=2) + "\n"
    )
    return case


def inject_cases(
    repo_dir: Path,
    out_dir: Path,
    *,
    count: int,
    benign: int = 0,
    seed: int = 0,
    prefix: str = "inj",
    mutators: list[str] | None = None,
) -> list[Path]:
    base = list_files(repo_dir)
    if sum(len(d) for d in base.values()) > MAX_REPO_BYTES:
        raise ValueError(
            f"{repo_dir} is bigger than {MAX_REPO_BYTES // 1_000_000} MB; every case stores a "
            "copy of it. Point at a smaller folder."
        )
    bug_names = mutators or [n for n, v in REGISTRY.items() if not v[3]]
    unknown = sorted(set(bug_names) - set(REGISTRY))
    if unknown:
        raise ValueError(f"unknown mutators: {', '.join(unknown)} (known: {', '.join(REGISTRY)})")
    benign_names = [n for n, v in REGISTRY.items() if v[3]]
    written: list[Path] = []
    counters: dict[str, int] = {}

    def make(cand: Candidate, is_bug: bool) -> Path:
        n = counters[cand.mutator] = counters.get(cand.mutator, 0) + 1
        head = {**base, cand.file: cand.new_source.encode()}
        issues: list[Issue] = []
        if is_bug:
            old = base[cand.file].decode("utf-8", errors="replace")
            start, end = changed_ranges(old, cand.new_source)[0]
            _, category, severity, _ = REGISTRY[cand.mutator]
            issues = [
                Issue(
                    id=f"{cand.mutator}-1",
                    file=cand.file,
                    start_line=start,
                    end_line=end,
                    category=cand.site.category or category,  # type: ignore[arg-type]
                    severity=cand.site.severity or severity,  # type: ignore[arg-type]
                    description=cand.site.description,
                    injected=True,
                    bug_type=cand.mutator,
                )
            ]
        name = f"{prefix}-{'clean-' if not is_bug else ''}{cand.mutator}-{n:02d}"
        return write_case(
            out_dir, name, base, head, issues,
            notes=f"generated by `evals inject` (seed {seed}); check change.diff before trusting",
        )  # fmt: skip

    bugs = pick(find_candidates(base, bug_names, seed=seed), count, seed)
    if len(bugs) < count:
        raise ValueError(f"only {len(bugs)} injectable places found, you asked for {count}")
    written += [make(c, True) for c in bugs]
    if benign:
        clean = pick(find_candidates(base, benign_names, seed=seed), benign, seed)
        if len(clean) < benign:
            raise ValueError(f"only {len(clean)} benign changes possible, you asked for {benign}")
        written += [make(c, False) for c in clean]
    return written
