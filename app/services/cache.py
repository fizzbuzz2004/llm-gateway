"""Semantic caching for chat completions.

Two tiers, chosen automatically:

* **Exact cache** — SHA-256 of the canonicalised request. Always safe, used for
  any temperature. Cheap, O(1) Redis ``GET``.
* **Semantic cache** — only for deterministic requests (``temperature <= 0.2``).
  Prompts are embedded into a hashed bag-of-ngrams vector and compared by cosine
  similarity against recent entries in the tenant's namespace. A match above the
  threshold returns the stored completion.

Why the temperature gate: at high temperature the same prompt is *expected* to
produce different output, so returning a cached answer would silently change
application behaviour. This is the single most important correctness rule here.

Why hashed n-gram vectors instead of a model call: it keeps the gateway free of
extra provider dependencies and latency, is deterministic, and is testable. The
``Embedder`` protocol is pluggable so a real embedding model (or Redis Vector
Search / pgvector) can be substituted without touching the cache logic.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.logging_config import get_logger
from app.storage.backend import StorageBackend

logger = get_logger(__name__)

#: Requests above this temperature are never served from the semantic cache.
SEMANTIC_MAX_TEMPERATURE = 0.2
#: Default cosine-similarity threshold; higher = stricter.
DEFAULT_SIMILARITY_THRESHOLD = 0.92
#: How many candidate vectors to compare per namespace lookup.
MAX_SEMANTIC_CANDIDATES = 200

_DIMENSIONS = 256
_TOKEN_RE = __import__("re").compile(r"[a-z0-9]+")
#: Function words that carry no semantic content; removing them makes
#: paraphrases ("... figures please") collapse onto the same vector.
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "that",
        "this",
        "these",
        "those",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "having",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "it",
        "they",
        "them",
        "their",
        "please",
        "kindly",
        "just",
        "really",
        "about",
        "into",
        "over",
        "under",
        "again",
        "further",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "too",
        "very",
        "can",
        "will",
        "would",
        "should",
        "could",
        "may",
        "might",
        "must",
        "shall",
    ]
)


class Embedder(Protocol):
    """Pluggable text -> vector interface."""

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic feature-hashing embedder over word unigrams and bigrams.

    Not a neural model, but it captures lexical overlap well enough to catch
    paraphrases that share content words ("summarise Q3 revenue" vs "Q3 revenue
    summary") while remaining fast and dependency-free.
    """

    def __init__(self, dimensions: int = _DIMENSIONS) -> None:
        self._dims = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dims
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens
        if not tokens:
            return vector
        # Unigrams carry the meaning; bigrams add order sensitivity at half
        # weight so "audit inventory" and "inventory audit" stay close.
        weighted: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
        weighted.extend((f"{a}_{b}", 0.6) for a, b in zip(tokens, tokens[1:], strict=False))
        for gram, weight in weighted:
            digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
            index = struct.unpack("<Q", digest)[0] % self._dims
            # Signed hashing reduces collision bias.
            sign = 1.0 if digest[0] & 1 else -1.0
            vector[index] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [v / norm for v in vector]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    # Vectors are pre-normalised; fall back to computing norms if not.
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


@dataclass(slots=True)
class CacheSettings:
    """Resolved cache policy for one request."""

    enabled: bool = True
    ttl_seconds: int = 300
    semantic: bool = True
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    #: Per-tenant maximum entries considered for semantic matching.
    max_candidates: int = MAX_SEMANTIC_CANDIDATES


@dataclass(slots=True)
class CacheEntry:
    key: str
    response: dict[str, Any]
    model: str
    created_at: float
    provider: str
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    hits: int = 0

    def to_json(self) -> str:
        return json.dumps(
            {
                "response": self.response,
                "model": self.model,
                "created_at": self.created_at,
                "provider": self.provider,
                "usage": self.usage,
                "cost_usd": self.cost_usd,
                "hits": self.hits,
            },
            separators=(",", ":"),
            default=str,
        )

    @classmethod
    def from_json(cls, key: str, raw: str) -> CacheEntry:
        data = json.loads(raw)
        return cls(
            key=key,
            response=data.get("response") or {},
            model=data.get("model", ""),
            created_at=float(data.get("created_at", 0)),
            provider=data.get("provider", ""),
            usage=data.get("usage") or {},
            cost_usd=float(data.get("cost_usd", 0)),
            hits=int(data.get("hits", 0)),
        )


def canonical_request_hash(payload: dict[str, Any], model: str) -> str:
    """Stable hash of the semantic parts of a request.

    Excludes ephemeral fields (``stream``, ``user``, request ids) that do not
    change the answer, and sorts keys so client key ordering does not matter.
    """
    messages = []
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        messages.append(
            {
                "role": message.get("role"),
                "content": message.get("content"),
            }
        )
    material = {
        "model": model,
        "messages": messages,
        "temperature": payload.get("temperature"),
        "max_tokens": payload.get("max_tokens"),
        "top_p": payload.get("top_p"),
        "stop": payload.get("stop"),
        "system": payload.get("system"),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


class SemanticCache:
    """Redis-backed exact + semantic cache, tenant-scoped."""

    def __init__(
        self,
        backend: StorageBackend,
        *,
        embedder: Embedder | None = None,
        prefix: str = "cache",
    ) -> None:
        self._backend = backend
        self._embedder = embedder or HashingEmbedder()
        self._prefix = prefix

    # -- key layout -------------------------------------------------------
    def _exact_key(self, tenant_id: str, digest: str) -> str:
        return f"{self._prefix}:exact:{tenant_id}:{digest}"

    def _index_key(self, tenant_id: str) -> str:
        return f"{self._prefix}:index:{tenant_id}"

    def _vector_key(self, tenant_id: str, digest: str) -> str:
        return f"{self._prefix}:vec:{tenant_id}:{digest}"

    # -- public API -------------------------------------------------------
    async def get(
        self,
        *,
        tenant_id: str,
        payload: dict[str, Any],
        model: str,
        settings: CacheSettings,
    ) -> CacheEntry | None:
        """Look up an exact match, then fall back to semantic similarity."""
        if not settings.enabled:
            return None
        digest = canonical_request_hash(payload, model)

        exact_raw = await self._backend.get(self._exact_key(tenant_id, digest))
        if exact_raw:
            entry = CacheEntry.from_json(digest, exact_raw)
            entry.hits += 1
            return entry

        if not settings.semantic or not self._semantic_eligible(payload):
            return None

        prompt_text = _prompt_text(payload)
        if not prompt_text:
            return None
        query_vector = self._embedder.embed(prompt_text)

        candidates = await self._backend.get(self._index_key(tenant_id))
        digests = json.loads(candidates) if candidates else []
        best: tuple[float, str] | None = None
        for candidate in digests[: settings.max_candidates]:
            raw_vector = await self._backend.get(self._vector_key(tenant_id, candidate))
            if not raw_vector:
                continue
            vector = json.loads(raw_vector)
            score = cosine_similarity(query_vector, vector)
            if best is None or score > best[0]:
                best = (score, candidate)

        if best and best[0] >= settings.similarity_threshold:
            raw = await self._backend.get(self._exact_key(tenant_id, best[1]))
            if raw:
                entry = CacheEntry.from_json(best[1], raw)
                entry.hits += 1
                logger.info(
                    "cache_semantic_hit",
                    extra={"tenant_id": tenant_id, "similarity": round(best[0], 4)},
                )
                return entry
        return None

    async def store(
        self,
        *,
        tenant_id: str,
        payload: dict[str, Any],
        model: str,
        response: dict[str, Any],
        provider: str,
        usage: dict[str, int],
        cost_usd: float,
        settings: CacheSettings,
    ) -> None:
        if not settings.enabled or settings.ttl_seconds <= 0:
            return
        digest = canonical_request_hash(payload, model)
        entry = CacheEntry(
            key=digest,
            response=response,
            model=model,
            created_at=time.time(),
            provider=provider,
            usage=usage,
            cost_usd=cost_usd,
        )
        await self._backend.set(
            self._exact_key(tenant_id, digest), entry.to_json(), settings.ttl_seconds
        )
        if not settings.semantic or not self._semantic_eligible(payload):
            return
        prompt_text = _prompt_text(payload)
        if not prompt_text:
            return
        vector = self._embedder.embed(prompt_text)
        await self._backend.set(
            self._vector_key(tenant_id, digest), json.dumps(vector), settings.ttl_seconds
        )
        raw_index = await self._backend.get(self._index_key(tenant_id))
        index: list[str] = json.loads(raw_index) if raw_index else []
        if digest not in index:
            index.insert(0, digest)
        # Bound the index so lookups stay O(candidates), not O(all history).
        index = index[: MAX_SEMANTIC_CANDIDATES * 2]
        await self._backend.set(self._index_key(tenant_id), json.dumps(index), settings.ttl_seconds)

    async def invalidate(self, tenant_id: str) -> int:
        """Drop a tenant's index (entries expire on their own TTL)."""
        raw_index = await self._backend.get(self._index_key(tenant_id))
        index: list[str] = json.loads(raw_index) if raw_index else []
        await self._backend.set(self._index_key(tenant_id), json.dumps([]), 1)
        return len(index)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _semantic_eligible(payload: dict[str, Any]) -> bool:
        temperature = payload.get("temperature")
        if temperature is None:
            return True
        try:
            return float(temperature) <= SEMANTIC_MAX_TEMPERATURE
        except (TypeError, ValueError):
            return False


def _prompt_text(payload: dict[str, Any]) -> str:
    pieces: list[str] = []
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            pieces.append(content)
        elif isinstance(content, list):
            pieces.extend(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
    return "\n".join(pieces)


def resolve_cache_settings(tenant, payload: dict[str, Any]) -> CacheSettings:  # noqa: ANN001
    """Merge tenant defaults with per-request overrides.

    Request-level control (enterprise clients need this to bypass the cache for
    legally-sensitive queries)::

        {"cache": {"enabled": false}}
        {"cache": {"ttl_seconds": 60, "semantic": false}}
    """
    base = CacheSettings(
        enabled=tenant.cache_enabled,
        ttl_seconds=tenant.cache_ttl_seconds,
        semantic=tenant.cache_semantic,
        similarity_threshold=tenant.cache_similarity_threshold,
    )
    override = payload.get("cache")
    if isinstance(override, dict):
        if "enabled" in override:
            base.enabled = bool(override["enabled"])
        if "ttl_seconds" in override:
            with contextlib.suppress(TypeError, ValueError):
                base.ttl_seconds = max(0, int(override["ttl_seconds"]))
        if "semantic" in override:
            base.semantic = bool(override["semantic"])
    return base
