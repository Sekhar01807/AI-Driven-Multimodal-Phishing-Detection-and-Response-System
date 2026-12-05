"""
Lightweight in-memory sliding-window rate limiter and optional analyst key guard
for public-facing FastAPI endpoints.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple

from fastapi import HTTPException, Request, status

from backend.app.core.config import Settings


def get_client_ip(request: Request) -> str:
    """Resolve client IP from X-Forwarded-For first hop or direct socket address."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_hop = forwarded.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: Optional[float] = None) -> Tuple[bool, int]:
        """Record a request if under quota; returns (allowed, retry_after_seconds)."""
        if self.max_requests <= 0:
            return True, 0

        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (current - bucket[0])) + 1)
                return False, retry_after

            bucket.append(current)
            return True, 0


def check_analyst_key(request: Request, settings: Settings) -> None:
    """Enforce X-Analyst-Key header when ANALYST_API_KEY is configured."""
    expected = (settings.analyst_api_key or "").strip()
    if not expected:
        return

    provided = request.headers.get("x-analyst-key", "").strip()
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Valid X-Analyst-Key header is required to update analyst triage records.",
        )
