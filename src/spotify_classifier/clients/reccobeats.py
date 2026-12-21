"""ReccoBeats API client for batch track mapping and audio features."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

import httpx

RECCOBEATS_BASE = "https://api.reccobeats.com/v1"

AUDIO_FEATURE_KEYS = (
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
)

_SPOTIFY_ID_IN_HREF_RE = re.compile(r"/track/([A-Za-z0-9]+)")


class AsyncRateLimiter:
    """Simple async rate limiter spacing requests to <= rps."""

    def __init__(self, rps: float, min_interval: float | None = None) -> None:
        self.interval = max(1.0 / rps, min_interval or 0.0)
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self.interval - (now - self._last_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_ts = time.monotonic()


def _extract_spotify_id(item: dict[str, Any]) -> str | None:
    for key in ("spotifyId", "spotify_id", "spotifyTrackId"):
        if item.get(key):
            return str(item[key])
    href = item.get("href") or ""
    m = _SPOTIFY_ID_IN_HREF_RE.search(href)
    if m:
        return m.group(1)
    return None


class ReccoBeatsClient:
    """Async client for ReccoBeats track mapping and audio features."""

    def __init__(
        self,
        rps: float = 5.0,
        http_client: httpx.AsyncClient | None = None,
        user_agent: str = "SpotifyClassifier/0.1.0",
    ) -> None:
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        self._limiter = AsyncRateLimiter(rps)
        self.user_agent = user_agent

    async def __aenter__(self) -> ReccoBeatsClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        max_retries: int = 4,
    ) -> httpx.Response:
        url = f"{RECCOBEATS_BASE}{path}"
        for attempt in range(max_retries + 1):
            await self._limiter.acquire()
            resp = await self._client.get(
                url,
                params=params,
                headers={"User-Agent": self.user_agent},
            )
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", 1.0))
                backoff = max(retry_after, float(2**attempt))
                await asyncio.sleep(backoff)
                continue
            if resp.status_code >= 500 and attempt < max_retries:
                await asyncio.sleep(float(2**attempt))
                continue
            return resp
        raise RuntimeError(f"ReccoBeats request failed after retries: {url}")

    async def map_tracks_batch(
        self, spotify_ids: list[str], batch_size: int = 30
    ) -> dict[str, str]:
        """Map Spotify track IDs to ReccoBeats track IDs in batches of 20-40."""
        mapping: dict[str, str] = {}
        for i in range(0, len(spotify_ids), batch_size):
            chunk = spotify_ids[i : i + batch_size]
            if not chunk:
                continue
            resp = await self._get("/track", params={"ids": ",".join(chunk)})
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()
            items = data.get("content", data) if isinstance(data, dict) else data
            if not isinstance(items, list):
                continue
            for item in items:
                rb_id = item.get("id")
                sp_id = _extract_spotify_id(item)
                if rb_id and sp_id:
                    mapping[sp_id] = str(rb_id)
        return mapping

    async def get_audio_features(self, reccobeats_id: str) -> dict[str, Any] | None:
        """Fetch 9 audio features for a ReccoBeats track ID."""
        resp = await self._get(f"/track/{reccobeats_id}/audio-features")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            return None
        features = {k: data.get(k) for k in AUDIO_FEATURE_KEYS}
        if all(v is None for v in features.values()):
            return None
        features["reccobeats_id"] = reccobeats_id
        return features
