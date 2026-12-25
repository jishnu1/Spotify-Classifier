"""MusicBrainz API ISRC fallback client with strict <= 1 req/sec rate limiter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from spotify_classifier.clients.rate_limit import (
    AsyncRateLimiter,
    RetryableHTTPError,
    wait_retry_after_or_exponential,
)
from spotify_classifier.normalize import normalize_tag

MUSICBRAINZ_BASE = "https://musicbrainz.org/ws/2"


@dataclass
class MusicBrainzResult:
    recording_mbid: str | None
    artist_mbid: str | None
    tags: list[tuple[str, float]]


class MusicBrainzClient:
    """Async MusicBrainz ISRC lookup client with strict <= 1 req/sec hard cap."""

    def __init__(
        self,
        user_agent: str,
        rps: float = 0.95,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 4,
    ) -> None:
        if not user_agent or not user_agent.strip():
            raise ValueError("MusicBrainz requires a descriptive APP_USER_AGENT header.")
        self.user_agent = user_agent
        self.max_retries = max_retries
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        # Hard ceiling <= 1 req/sec per MusicBrainz API policy
        self._limiter = AsyncRateLimiter(min(rps, 0.95), min_interval=1.05)

    async def __aenter__(self) -> MusicBrainzClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def lookup_by_isrc(self, isrc: str) -> MusicBrainzResult | None:
        """Query GET /ws/2/isrc/{ISRC}?inc=genres+tags+artist-credits&fmt=json."""
        url = f"{MUSICBRAINZ_BASE}/isrc/{isrc}"
        params = {"inc": "genres+tags+artist-credits", "fmt": "json"}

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
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 503) or resp.status_code >= 500:
                    ra = resp.headers.get("Retry-After")
                    raise RetryableHTTPError(
                        resp.status_code,
                        retry_after=float(ra) if ra is not None else None,
                    )
                resp.raise_for_status()
                return self._parse_response(resp.json())
        return None

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> MusicBrainzResult | None:
        recordings = data.get("recordings") or []
        if not recordings:
            return None

        first_rec = recordings[0]
        recording_mbid = first_rec.get("id")
        artist_mbid: str | None = None
        for ac in first_rec.get("artist-credit") or []:
            artist = ac.get("artist") or {}
            if artist.get("id"):
                artist_mbid = str(artist["id"])
                break

        raw_counts: dict[str, float] = {}
        for rec in recordings:
            for g in rec.get("genres") or []:
                name = normalize_tag(str(g.get("name") or ""))
                if name:
                    cnt = float(g.get("count") or 1.0)
                    raw_counts[name] = max(raw_counts.get(name, 0.0), cnt)
            for t in rec.get("tags") or []:
                name = normalize_tag(str(t.get("name") or ""))
                if name:
                    cnt = float(t.get("count") or 1.0)
                    raw_counts[name] = max(raw_counts.get(name, 0.0), cnt)
            for ac in rec.get("artist-credit") or []:
                artist = ac.get("artist") or {}
                for g in artist.get("genres") or []:
                    name = normalize_tag(str(g.get("name") or ""))
                    if name:
                        cnt = float(g.get("count") or 1.0) * 0.6
                        raw_counts[name] = max(raw_counts.get(name, 0.0), cnt)

        tags: list[tuple[str, float]] = []
        if raw_counts:
            max_c = max(raw_counts.values()) or 1.0
            tags = [
                (tag, min(1.0, max(0.1, val / max_c)))
                for tag, val in raw_counts.items()
            ]

        return MusicBrainzResult(
            recording_mbid=str(recording_mbid) if recording_mbid else None,
            artist_mbid=artist_mbid,
            tags=tags,
        )
