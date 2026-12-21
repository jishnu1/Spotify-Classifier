"""Last.fm API client for track tags, artist tags, and similar tracks."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from spotify_classifier.clients.reccobeats import AsyncRateLimiter
from spotify_classifier.normalize import normalize_tag

LASTFM_BASE = "https://ws.audioscrobbler.com/2.0/"


def _parse_tags(
    raw_tags: Any, stoplist: set[str], weight_multiplier: float = 1.0
) -> list[tuple[str, float]]:
    if isinstance(raw_tags, dict):
        raw_tags = [raw_tags]
    if not isinstance(raw_tags, list):
        return []

    parsed: dict[str, float] = {}
    for item in raw_tags:
        if not isinstance(item, dict):
            continue
        name = normalize_tag(str(item.get("name") or ""))
        if not name or name in stoplist:
            continue
        try:
            count = float(item.get("count", 100))
        except (TypeError, ValueError):
            count = 50.0
        weight = max(0.0, min(1.0, count / 100.0)) * weight_multiplier
        if weight > 0.0:
            parsed[name] = max(parsed.get(name, 0.0), weight)
    return list(parsed.items())


class LastFmClient:
    """Async client for Last.fm 2.0 API."""

    def __init__(
        self,
        api_key: str,
        user_agent: str,
        rps: float = 4.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.user_agent = user_agent
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        self._limiter = AsyncRateLimiter(rps)

    async def __aenter__(self) -> LastFmClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _call(
        self, params: dict[str, Any], max_retries: int = 4
    ) -> dict[str, Any]:
        query = {
            **params,
            "api_key": self.api_key,
            "format": "json",
            "autocorrect": "1",
        }
        for attempt in range(max_retries + 1):
            await self._limiter.acquire()
            resp = await self._client.get(
                LASTFM_BASE,
                params=query,
                headers={"User-Agent": self.user_agent},
            )
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", 1.0))
                await asyncio.sleep(max(retry_after, float(2**attempt)))
                continue
            if resp.status_code >= 500 and attempt < max_retries:
                await asyncio.sleep(float(2**attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("error") == 29:
                # Last.fm rate limit exceeded error code 29
                await asyncio.sleep(float(2**attempt))
                continue
            return data if isinstance(data, dict) else {}
        raise RuntimeError("Last.fm API request failed after retries")

    async def get_track_top_tags(
        self, artist: str, track: str, stoplist: set[str] | None = None
    ) -> list[tuple[str, float]]:
        data = await self._call(
            {"method": "track.getTopTags", "artist": artist, "track": track}
        )
        if data.get("error"):
            return []
        tags = (data.get("toptags") or {}).get("tag") or []
        return _parse_tags(tags, stoplist or set(), weight_multiplier=1.0)

    async def get_artist_top_tags(
        self, artist: str, stoplist: set[str] | None = None
    ) -> list[tuple[str, float]]:
        data = await self._call({"method": "artist.getTopTags", "artist": artist})
        if data.get("error"):
            return []
        tags = (data.get("toptags") or {}).get("tag") or []
        return _parse_tags(tags, stoplist or set(), weight_multiplier=0.6)

    async def get_similar_tracks(
        self, artist: str, track: str, limit: int = 15
    ) -> list[dict[str, Any]]:
        data = await self._call(
            {
                "method": "track.getSimilar",
                "artist": artist,
                "track": track,
                "limit": limit,
            }
        )
        if data.get("error"):
            return []
        raw = (data.get("similartracks") or {}).get("track") or []
        if isinstance(raw, dict):
            raw = [raw]
        results: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            art_obj = item.get("artist")
            art_name = (
                art_obj.get("name") if isinstance(art_obj, dict) else str(art_obj or "")
            )
            if name and art_name:
                try:
                    score = float(item.get("match", 0.0))
                except (TypeError, ValueError):
                    score = 0.0
                results.append(
                    {
                        "similar_artist": art_name,
                        "similar_name": name,
                        "match_score": score,
                    }
                )
        return results
