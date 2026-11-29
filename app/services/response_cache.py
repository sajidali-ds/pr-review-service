"""Do not pay twice for the same question.

The unit cached is one chunk's VALIDATED comments, before any noise control (confidence
threshold, comment cap, position mapping). So changing MIN_CONFIDENCE or MAX_COMMENTS needs no
cache flush, and a cached answer is exactly what the model would have said.

Where it pays off:
  - a review retried because POSTING failed (GitHub 5xx / rate limit) after the model had
    already answered: the retry re-reads every chunk from the cache instead of paying again;
  - a new push to a PR whose hunks mostly did not change, and an admin re-queue;
  - a chunk that failed while its siblings succeeded: only the failed one is asked again.

Key = (model, prompt version, chunk hash), plus three things that also change the answer:
  - the prompt FINGERPRINT (hash of the prompt text): editing a prompt in place cannot serve
    answers written under the old wording;
  - the review mode (an agent that read the repository answers differently from single-pass);
  - the REPOSITORY. In agent mode a comment can quote files the model read elsewhere in the
    repo; sharing entries between repositories would leak private code across tenants.

Known limit: in agent mode an answer can depend on repository files outside the chunk, which
may have changed since. The TTL bounds how stale that can get.
"""

import hashlib
import json
from typing import Protocol

import structlog
from pydantic import ValidationError

from app.schemas.diff import Chunk
from app.schemas.review import ChunkReview, ReviewComment, ReviewRun

logger = structlog.get_logger()

KEY_VERSION = "v1"  # bump when the stored format changes: old entries are simply never read


class ResponseCache(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...


class InMemoryResponseCache:
    """For tests and scripts. No expiry."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self.data[key] = value


class RedisResponseCache:
    """Backed by redis.asyncio.Redis. Entries expire by themselves (TTL)."""

    def __init__(self, client) -> None:  # a redis.asyncio.Redis
        self._client = client

    async def get(self, key: str) -> str | None:
        raw = await self._client.get(key)
        return raw.decode() if isinstance(raw, bytes) else raw

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._client.set(key, value, ex=ttl_seconds)


def cache_key(
    *, model: str, prompt_version: str, prompt_fingerprint: str, mode: str, scope: str, chunk: str
) -> str:
    chunk_hash = hashlib.sha256(chunk.encode()).hexdigest()
    rest = json.dumps([prompt_fingerprint, mode, scope, chunk_hash])
    digest = hashlib.sha256(rest.encode()).hexdigest()[:32]
    # model and prompt version stay readable so `redis-cli --scan` is useful
    return f"reviewcache:{KEY_VERSION}:{model}:{prompt_version}:{digest}"


def encode(comments: list[ReviewComment]) -> str:
    return json.dumps({"comments": [c.model_dump() for c in comments]})


def decode(raw: str) -> list[ReviewComment] | None:
    """None for anything unreadable (corrupt, or written by an older format)."""
    try:
        return [ReviewComment.model_validate(c) for c in json.loads(raw)["comments"]]
    except (ValueError, KeyError, TypeError, ValidationError):
        return None


class CachingReviewer:
    """Same contract as ChunkReviewer / AgentChunkReviewer, with a cache in front."""

    def __init__(
        self,
        inner,
        cache: ResponseCache,
        *,
        model: str,
        prompt_version: str,
        prompt_fingerprint: str,
        mode: str,
        scope: str,
        ttl_seconds: int,
    ) -> None:
        self._inner, self._cache = inner, cache
        self._key_parts = {
            "model": model,
            "prompt_version": prompt_version,
            "prompt_fingerprint": prompt_fingerprint,
            "mode": mode,
            "scope": scope,
        }
        self._prompt_version = prompt_version
        self._ttl = ttl_seconds

    def key_for(self, chunk: Chunk) -> str:
        return cache_key(**self._key_parts, chunk=chunk.text)

    async def review_chunk(
        self, chunk: Chunk, total_chunks: int, *, nonce: str | None = None
    ) -> ChunkReview:
        key = self.key_for(chunk)
        status: str = "miss"
        try:
            raw = await self._cache.get(key)
        except Exception:
            # A cache outage must never fail (or even slow down) a review.
            logger.warning("response_cache_unavailable", op="get", exc_info=True)
            raw, status = None, "error"
        if raw is not None:
            comments = decode(raw)
            if comments is not None:
                logger.info("response_cache_hit", chunk=chunk.index, comments=len(comments))
                return ChunkReview(
                    chunk_index=chunk.index, comments=comments, calls=[], cache="hit"
                )
            logger.warning("response_cache_entry_unreadable", chunk=chunk.index)

        review = await self._inner.review_chunk(chunk, total_chunks, nonce=nonce)
        review.cache = status  # type: ignore[assignment]
        # Only complete answers are stored. A failed chunk has no answer, and one that was
        # cut short (step/token/time limit) is a degraded answer that would be served
        # until the TTL ran out instead of being tried again.
        if review.ok and review.agent_stop in (None, "final"):
            try:
                await self._cache.set(key, encode(review.comments), self._ttl)
            except Exception:
                logger.warning("response_cache_unavailable", op="set", exc_info=True)
                review.cache = "error"
        return review

    async def review_chunks(self, chunks: list[Chunk]) -> ReviewRun:
        reviews = [await self.review_chunk(chunk, len(chunks)) for chunk in chunks]
        return ReviewRun(prompt_version=self._prompt_version, chunk_reviews=reviews)
