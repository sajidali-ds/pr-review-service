from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from pydantic import BaseModel, Field

from app.schemas.diff import FileDiff, SkippedFile

# Everything below is lowercase because we lowercase the file path before comparing.
DEFAULT_LOCKFILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "npm-shrinkwrap.json", "bun.lockb",
    "poetry.lock", "pipfile.lock", "uv.lock", "cargo.lock", "composer.lock", "gemfile.lock",
    "go.sum", "mix.lock", "pubspec.lock", "podfile.lock", "flake.lock", "packages.lock.json",
}  # fmt: skip
DEFAULT_IGNORED_DIRS = {
    "vendor", "node_modules", "third_party", "bower_components", "dist", "site-packages",
    "__pycache__", ".venv", "venv", ".git", "pods", ".next", "coverage",
}  # fmt: skip
DEFAULT_BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".pdf", ".zip", ".gz", ".tar", ".jar",
    ".woff", ".woff2", ".ttf", ".eot", ".otf", ".mp3", ".mp4", ".mov", ".exe", ".dll", ".so",
    ".dylib", ".pyc", ".class", ".bin",
}  # fmt: skip
DEFAULT_MINIFIED_GLOBS = ["*.min.js", "*.min.css", "*.bundle.js", "*.map"]
DEFAULT_GENERATED_GLOBS = [
    "*_pb2.py", "*_pb2_grpc.py", "*.pb.go", "*.generated.*", "*_generated.*",
    "*.g.dart", "*.designer.cs", "*.snap",
]  # fmt: skip


class FilterConfig(BaseModel):
    """What to leave out of a review. Every list can be overridden or extended."""

    lockfiles: set[str] = Field(default_factory=lambda: set(DEFAULT_LOCKFILES))
    ignored_dirs: set[str] = Field(default_factory=lambda: set(DEFAULT_IGNORED_DIRS))
    binary_extensions: set[str] = Field(default_factory=lambda: set(DEFAULT_BINARY_EXTENSIONS))
    minified_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_MINIFIED_GLOBS))
    generated_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_GENERATED_GLOBS))
    extra_globs: list[str] = Field(default_factory=list)  # user-configured (EXTRA_IGNORE_GLOBS)
    max_changed_lines: int = 1500  # added + removed; bigger files are skipped


def _matches(path: str, name: str, globs: list[str]) -> bool:
    for pattern in globs:
        pattern = pattern.lower()
        # A pattern with a "/" is matched against the whole path, otherwise only the file name.
        # Note fnmatch's "*" also matches "/", so "docs/*" covers everything under docs/.
        if fnmatchcase(path if "/" in pattern else name, pattern):
            return True
    return False


def ignored_path_reason(path: str, config: FilterConfig) -> str | None:
    """The path-only part of the skip rules (no diff needed), so the same ignore lists
    also decide which files of the repository are worth searching."""
    path = path.lower()
    pure = PurePosixPath(path)
    name = pure.name
    if pure.suffix in config.binary_extensions:
        return "binary"
    if any(part in config.ignored_dirs for part in pure.parts[:-1]):
        return "vendor_dir"
    if name in config.lockfiles or name.endswith(".lock"):
        return "lockfile"
    if _matches(path, name, config.minified_globs):
        return "minified"
    if _matches(path, name, config.generated_globs):
        return "generated"
    if _matches(path, name, config.extra_globs):
        return "ignored_by_config"
    return None


def skip_reason(file: FileDiff, config: FilterConfig) -> str | None:
    """Why this file should not be reviewed, or None if it should be."""
    path_reason = ignored_path_reason(file.path, config)
    if file.is_binary or path_reason == "binary":
        return "binary"
    if file.status == "deleted":
        return "deleted"  # nothing left in the new code to comment on
    if path_reason:
        return path_reason
    if file.changed_lines > config.max_changed_lines:
        return "too_large"
    if not file.hunks:
        return "no_content_changes"  # e.g. a pure rename or a permissions change
    return None


def filter_files(
    files: list[FileDiff], config: FilterConfig
) -> tuple[list[FileDiff], list[SkippedFile]]:
    kept: list[FileDiff] = []
    skipped: list[SkippedFile] = []
    for file in files:
        reason = skip_reason(file, config)
        if reason:
            skipped.append(SkippedFile(path=file.path, reason=reason))
        else:
            kept.append(file)
    return kept, skipped
