"""MusicBrainz API ISRC fallback client with strict 1 req/sec rate limiting."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from spotify_classifier.clients.reccobeats import AsyncRateLimiter
from spotify_classifier.normalize import normalize_tag

MUSICBRAINZ_BASE = "https://musicbrainz.org/ws/2"


class MusicBrainzClient:
    """Async client for MusicBrainz ISRC lookup fallback."""

    def __init__(
        self,
        user_agent: str,
        rps: float = 1.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.user_agent = user_agent
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        # Strict 1 req/sec ceiling per MusicBrainz policy
        self._limiter = AsyncRateLimiter(min(rps, 1.0), min_interval=1.05)

    async def __aenter__(self) -> MusicBrainzClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def lookup_by_isrc(
        self,
        isrc: str,
        stoplist: set[str] | None = None,
        max_retries: int = 3,
    ) -> list[tuple[str, float]]:
        """Query MusicBrainz ISRC endpoint for genres and tags."""
        url = f"{MUSICBRAINZ_BASE}/isrc/{isrc}"
        params = {"inc": "genres+tags+artist-credits", "fmt": "json"}
        stop = stoplist or set()

        for attempt in range(max_retries + 1):
            await self._limiter.acquire()
            resp = await self._client.get(
                url,
                params=params,
                headers={"User-Agent": self.user_agent},
            )
            if resp.status_code == 404:
                return []
            if resp.status_code in (429, 503):
                retry_after = float(resp.headers.get("Retry-After", 1.5))
                await asyncio.sleep(max(retry_after, float(2**attempt)))
                continue
            resp.raise_for_status()
            data = resp.json()
            return self._extract_tags(data, stop)
        raise RuntimeError(f"MusicBrainz request failed after retries for ISRC {isrc}")

    @staticmethod
    def _extract_tags(
        data: dict[str, Any], stoplist: set[str]
    ) -> list[tuple[str, float]]:
        raw_counts: dict[str, float] = {}
        recordings = data.get("recordings") or []
        for rec in recordings:
            for g in rec.get("genres") or []:
                name = normalize_tag(str(g.get("name") or ""))
                if name and name not in stoplist:
                    count = float(g.get("count") or 1)
                    raw_counts[name] = max(raw_counts.get(name, 0.0), count)
            for t in rec.get("tags") or []:
                name = normalize_tag(str(t.get("name") or ""))
                if name and name not in stoplist:
                    count = float(t.get("count") or 1)
                    raw_counts[name] = max(raw_counts.get(name, 0.0), count)
            for ac in rec.get("artist-credit") or []:
                artist = ac.get("artist") or {}
                for g in artist.get("genres") or []:
                    name = normalize_tag(str(g.get("name") or ""))
                    if name and name not in stoplist:
                        count = float(g.get("count") or 1) * 0.6
                        raw_counts[name] = max(raw_counts.get(name, 0.0), count)

        if not raw_counts:
            return []
        max_c = max(raw_counts.values()) or 1.0
        return [(tag, min(1.0, max(0.1, val / max_c))) for tag, val in raw_counts.items()]
