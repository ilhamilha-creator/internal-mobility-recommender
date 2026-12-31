"""In-process TTL cache for recommendation payloads.

Production note: replace with Redis (`GET/SETEX` + `DEL` on feedback) — the
interface here is intentionally trivial to swap. TTL is short (2 min) because
recommendations must reflect fresh interactions; feedback invalidates the
user's entries immediately.
"""
from __future__ import annotations

import threading
import time

_TTL = 120.0
_cache: dict[tuple, tuple[float, object]] = {}
_lock = threading.Lock()
_hits = _misses = 0


def get(key: tuple):
    global _hits, _misses
    with _lock:
        ent = _cache.get(key)
        if ent and ent[0] > time.time():
            _hits += 1
            return ent[1]
        _misses += 1
        return None


def set(key: tuple, value, ttl: float = _TTL) -> None:
    with _lock:
        _cache[key] = (time.time() + ttl, value)
        if len(_cache) > 10_000:  # crude bound
            oldest = min(_cache, key=lambda k: _cache[k][0])
            _cache.pop(oldest, None)


def invalidate_user(user_id: str) -> int:
    """Drop all cached entries mentioning a user (called on feedback)."""
    global _cache
    with _lock:
        before = len(_cache)
        _cache = {k: v for k, v in _cache.items() if user_id not in k}
        return before - len(_cache)


def stats() -> dict:
    with _lock:
        return {"entries": len(_cache), "hits": _hits, "misses": _misses}
