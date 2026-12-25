"""Discogs API client for genres, styles, and record labels with album-level caching."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from spotify_classifier.clients.rate_limit import (
    AsyncRateLimiter,
    RetryableHTTPError,
    wait_retry_after_or_exponential,
)

DISCOGS_BASE = "https://api.discogs.com"


@dataclass
class DiscogsMetadata:
    discogs_id: int | None
    genres: list[str]
    styles: list[str]
    label: str | None


class DiscogsClient:
    """Async Discogs Database Search client respecting X-Discogs-Ratelimit-Remaining."""

    def __init__(
        self,
        token: str,
        user_agent: str,
        rpm: int = 55,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 5,
        low_quota_sleep_seconds: float = 2.0,
    ) -> None:
        self.token = token
        self.user_agent = user_agent
        self.max_retries = max_retries
        self.low_quota_sleep_seconds = low_quota_sleep_seconds
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        self._limiter = AsyncRateLimiter(min(rpm, 55) / 60.0)

    async def __aenter__(self) -> DiscogsClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": self.user_agent}
        if self.token:
            headers["Authorization"] = f"Discogs token={self.token}"
        return headers

    async def _search(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        url = f"{DISCOGS_BASE}/database/search"
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(RetryableHTTPError),
            wait=wait_retry_after_or_exponential,
            stop=stop_after_attempt(self.max_retries),
            reraise=True,
        ):
            with attempt:
                await self._limiter.acquire()
                resp = await self._client.get(
                    url, params=params, headers=self._headers()
                )
                if resp.status_code == 429:
                    ra = resp.headers.get("Retry-After")
                    raise RetryableHTTPError(
                        429, retry_after=float(ra) if ra is not None else None
                    )
                if resp.status_code >= 500:
                    raise RetryableHTTPError(resp.status_code)

                remaining_hdr = resp.headers.get("X-Discogs-Ratelimit-Remaining")
                if remaining_hdr is not None:
                    try:
                        if int(remaining_hdr) <= 2 and self.low_quota_sleep_seconds > 0:
                            await asyncio.sleep(self.low_quota_sleep_seconds)
                    except ValueError:
                        pass

                if resp.status_code == 404:
                    return []
                resp.raise_for_status()
                data = resp.json()
                results = data.get("results") or []
                return results if isinstance(results, list) else []
        return []

    async def search_release(
        self,
        artist: str,
        album: str | None,
        track_name: str,
    ) -> DiscogsMetadata | None:
        """Query Discogs master release by artist+album, falling back to track release."""
        results: list[dict[str, Any]] = []
        if album:
            results = await self._search(
                {
                    "artist": artist,
                    "release_title": album,
                    "type": "master",
                    "per_page": 3,
                }
            )

        if not results and track_name:
            results = await self._search(
                {
                    "artist": artist,
                    "track": track_name,
                    "type": "release",
                    "per_page": 3,
                }
            )

        if not results:
            return None

        top = results[0]
        raw_genres = top.get("genre") or []
        raw_styles = top.get("style") or []
        raw_labels = top.get("label") or []
        genres = [str(g) for g in raw_genres if g] if isinstance(raw_genres, list) else []
        styles = [str(s) for s in raw_styles if s] if isinstance(raw_styles, list) else []
        label = (
            str(raw_labels[0])
            if isinstance(raw_labels, list) and raw_labels and raw_labels[0]
            else None
        )
        discogs_id = int(top["id"]) if top.get("id") is not None else None
        return DiscogsMetadata(
            discogs_id=discogs_id,
            genres=genres,
            styles=styles,
            label=label,
        )
