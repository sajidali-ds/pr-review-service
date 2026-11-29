"""Cached results, so a re-run costs nothing and gives the same answers.

One JSON file per chunk review under evals/.cache/. Unlike the production response cache
(app/services/response_cache.py), an entry stores the WHOLE ChunkReview: comments AND the
LLM calls, tool calls and timings. Replaying an entry therefore reproduces the original cost
and latency instead of reporting $0 and 0 ms, which would make a cached run look free.

The key covers everything that can change the answer: the reviewed change (case content),
the chunk text, requested model, temperature, prompt text (fingerprint), review mode and
the agent limits. Change any of them and the old entry is simply not found.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.schemas.review import ChunkReview
from evals import HARNESS_VERSION

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


class CacheEntry(BaseModel):
    review: ChunkReview
    wall_ms: int  # how long the chunk took when it ran live (tools included)


def cache_key(*, case_content_hash: str, chunk_text: str, settings: dict) -> str:
    payload = json.dumps(
        {
            "harness": HARNESS_VERSION,
            "case": case_content_hash,
            "chunk": hashlib.sha256(chunk_text.encode()).hexdigest(),
            "settings": settings,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class EvalCache:
    def __init__(self, directory: Path = DEFAULT_CACHE_DIR, *, enabled: bool = True) -> None:
        self._dir = directory
        self.enabled = enabled

    def _path(self, key: str) -> Path:
        return self._dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> CacheEntry | None:
        if not self.enabled:
            return None
        try:
            return CacheEntry.model_validate_json(self._path(key).read_text())
        except (OSError, ValidationError, ValueError):
            return None  # missing or unreadable: just review it again

    def has(self, key: str) -> bool:
        return self.enabled and self._path(key).is_file()

    def put(self, key: str, entry: CacheEntry) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # write to a temp file, then rename: a crash never leaves a half-written entry
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as handle:
            handle.write(entry.model_dump_json())
        os.replace(tmp, path)
