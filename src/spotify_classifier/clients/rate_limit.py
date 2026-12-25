"""Shared async rate limiter and tenacity retry helpers for HTTP clients."""

from __future__ import annotations

import asyncio
import time

from tenacity import RetryCallState


class AsyncRateLimiter:
    """Async rate limiter spacing requests so rate stays <= rps."""

    def __init__(self, rps: float, min_interval: float = 0.0) -> None:
        base_interval = 1.0 / rps if rps > 0 else 0.0
        self.interval = max(base_interval, min_interval)
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def acquire(self) -> None:
        if self.interval <= 0.0:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self.interval - (now - self._last_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_ts = time.monotonic()


class RetryableHTTPError(Exception):
    """Transient HTTP error (429 / 5xx) carrying optional Retry-After delay."""

    def __init__(self, status_code: int, retry_after: float | None = None) -> None:
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(f"Transient HTTP {status_code}")


def wait_retry_after_or_exponential(retry_state: RetryCallState) -> float:
    """Honor Retry-After header when present, otherwise exponential backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, RetryableHTTPError) and exc.retry_after is not None:
        return max(0.0, exc.retry_after)
    attempt = max(1, retry_state.attempt_number)
    return float(min(30.0, 0.5 * (2 ** (attempt - 1))))
