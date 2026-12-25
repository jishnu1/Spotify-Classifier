"""ReccoBeats API client for batch track mapping and 9 audio features."""

from __future__ import annotations

import re
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from spotify_classifier.clients.rate_limit import (
    AsyncRateLimiter,
    RetryableHTTPError,
    wait_retry_after_or_exponential,
)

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


def _extract_spotify_id(item: dict[str, Any]) -> str | None:
    for key in ("spotifyId", "spotify_id", "spotifyTrackId"):
        if item.get(key):
            return str(item[key])
    href = str(item.get("href") or "")
    match = _SPOTIFY_ID_IN_HREF_RE.search(href)
    if match:
        return match.group(1)
    return None


class ReccoBeatsClient:
    """Async client for ReccoBeats batch track mapping and audio features."""

    def __init__(
        self,
        rps: float = 5.0,
        http_client: httpx.AsyncClient | None = None,
        user_agent: str = "SpotifyClassifier/0.2.0",
        max_retries: int = 5,
    ) -> None:
        self.user_agent = user_agent
        self.max_retries = max_retries
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        self._limiter = AsyncRateLimiter(rps)

    async def __aenter__(self) -> ReccoBeatsClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get(
        self, path: str, params: dict[str, Any] | None = None
    ) -> httpx.Response:
        url = f"{RECCOBEATS_BASE}{path}"
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(RetryableHTTPError),
            wait=wait_retry_after_or_exponential,
            stop=stop_after_attempt(self.max_retries),
            reraise=True,
        ):
            with attempt:
                await self._limiter.acquire()
                resp = await self._client.get(
                    url,
                    params=params,
                    headers={"User-Agent": self.user_agent},
                )
                if resp.status_code == 429:
                    ra = resp.headers.get("Retry-After")
                    raise RetryableHTTPError(
                        429, retry_after=float(ra) if ra is not None else None
                    )
                if resp.status_code >= 500:
                    raise RetryableHTTPError(resp.status_code)
                return resp
        raise RuntimeError(f"ReccoBeats request failed: {url}")

    async def map_tracks_batch(
        self, spotify_ids: list[str], batch_size: int = 30
    ) -> dict[str, str]:
        """Map Spotify Track IDs to ReccoBeats Track IDs in batches of 20-40."""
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
                if not isinstance(item, dict):
                    continue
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
        features: dict[str, Any] = {k: data.get(k) for k in AUDIO_FEATURE_KEYS}
        if all(v is None for v in features.values()):
            return None
        features["reccobeats_id"] = reccobeats_id
        return features
