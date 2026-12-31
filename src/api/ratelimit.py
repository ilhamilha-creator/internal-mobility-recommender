"""Simple in-process per-IP token-bucket rate limiter.

Production note: replace with Envoy/nginx or API-gateway limits; this protects
the demo from accidental loops. Limits are configurable via
``api.rate_limit_per_minute`` (default 600).
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

_hits: dict[str, deque] = defaultdict(deque)


def allow(ip: str, per_minute: int = 600) -> bool:
    now = time.time()
    q = _hits[ip]
    while q and q[0] < now - 60:
        q.popleft()
    if len(q) >= per_minute:
        return False
    q.append(now)
    return True


def reset() -> None:
    _hits.clear()
