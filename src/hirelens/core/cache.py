"""LRU/TTL caching, optional disk-backed L2 cache, and content hashing helpers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import functools
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, Generic, Optional, TypeVar

V = TypeVar("V")
_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def content_hash(payload: Any, digest_size: int = 32) -> str:
    """Compute a deterministic SHA-256 hex digest for bytes, str, or JSON-able data."""
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return digest[: max(8, min(64, digest_size))]


def fingerprint_text(text: str, digest_size: int = 24) -> str:
    """Hash normalized text ignoring casing, punctuation, and whitespace variance."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    normalized = _WS_RE.sub(" ", cleaned).strip()
    return content_hash(normalized, digest_size=digest_size)


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache hit/miss/eviction counters."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class _CacheEntry(Generic[V]):
    value: V
    expires_at: Optional[float]


class LRUTTLCache(Generic[V]):
    """Thread-safe bounded LRU cache with per-entry monotonic TTL."""

    def __init__(
        self,
        max_size: int = 512,
        default_ttl_seconds: Optional[float] = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._max_size = max_size
        self._default_ttl = default_ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._store: OrderedDict[str, _CacheEntry[V]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _is_expired(self, entry: _CacheEntry[V], now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def get(self, key: str, default: Optional[V] = None) -> Optional[V]:
        """Fetch an entry if present and unexpired, updating LRU recency."""
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return default
            if self._is_expired(entry, now):
                del self._store[key]
                self._expirations += 1
                self._misses += 1
                return default
            self._store.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: str, value: V, ttl_seconds: Optional[float] = None) -> None:
        """Insert or update ``key`` with an optional TTL override."""
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        expires_at = None if ttl is None else self._clock() + max(0.0, ttl)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(value=value, expires_at=expires_at)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)
                self._evictions += 1

    def get_or_set(self, key: str, factory: Callable[[], V], ttl_seconds: Optional[float] = None) -> V:
        """Return cached value for ``key`` or compute and store it via ``factory``."""
        sentinel = object()
        existing = self.get(key, default=sentinel)  # type: ignore[arg-type]
        if existing is not sentinel:
            return existing  # type: ignore[return-value]
        value = factory()
        self.set(key, value, ttl_seconds=ttl_seconds)
        return value

    def delete(self, key: str) -> bool:
        """Remove a specific cache key."""
        with self._lock:
            return self._store.pop(key, None) is not None

    def invalidate_prefix(self, prefix: str) -> int:
        """Delete all entries whose keys begin with ``prefix``."""
        with self._lock:
            targets = [k for k in self._store if k.startswith(prefix)]
            for key in targets:
                del self._store[key]
            return len(targets)

    def purge_expired(self) -> int:
        """Eagerly remove all expired entries and return the count dropped."""
        now = self._clock()
        removed = 0
        with self._lock:
            expired = [k for k, v in self._store.items() if self._is_expired(v, now)]
            for key in expired:
                del self._store[key]
                removed += 1
            self._expirations += removed
        return removed

    def stats(self) -> CacheStats:
        """Return current cache utilization and hit-rate metrics."""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._store),
            )

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class TwoTierCache:
    """L1 memory cache backed by an L2 directory of JSON cache files."""

    def __init__(self, directory: Path, max_memory_items: int = 256, ttl_seconds: float = 3600.0) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._ttl = ttl_seconds
        self._l1: LRUTTLCache[Any] = LRUTTLCache(max_size=max_memory_items, default_ttl_seconds=ttl_seconds)

    def _path(self, key: str) -> Path:
        return self._dir / f"{content_hash(key, digest_size=32)}.json"

    def get(self, key: str) -> Optional[Any]:
        sentinel = object()
        hit = self._l1.get(key, default=sentinel)
        if hit is not sentinel:
            return hit
        path = self._path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        expires_at = payload.get("expires_at")
        if expires_at is not None and time.time() >= float(expires_at):
            path.unlink(missing_ok=True)
            return None
        value = payload.get("value")
        self._l1.set(key, value)
        return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[float] = None) -> None:
        ttl = self._ttl if ttl_seconds is None else ttl_seconds
        self._l1.set(key, value, ttl_seconds=ttl)
        record = {"key": key, "expires_at": time.time() + ttl if ttl is not None else None, "value": value}
        self._path(key).write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def cached(
    cache: LRUTTLCache[Any],
    *,
    key_fn: Optional[Callable[..., str]] = None,
    ttl_seconds: Optional[float] = None,
) -> Callable[[Callable[..., V]], Callable[..., V]]:
    """Decorator storing function return values in ``cache``."""

    def decorator(func: Callable[..., V]) -> Callable[..., V]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> V:
            key = key_fn(*args, **kwargs) if key_fn else f"{func.__qualname__}:{content_hash({'a': args, 'k': kwargs})}"
            return cache.get_or_set(key, lambda: func(*args, **kwargs), ttl_seconds=ttl_seconds)

        return wrapper

    return decorator
