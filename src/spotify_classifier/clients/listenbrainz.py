"""ListenBrainz Labs API client for MBID lookup, bulk tags, and similarity graph."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from spotify_classifier.clients.rate_limit import (
    AsyncRateLimiter,
    RetryableHTTPError,
    wait_retry_after_or_exponential,
)
from spotify_classifier.normalize import normalize_tag

LISTENBRAINZ_LABS_BASE = "https://labs.api.listenbrainz.org"


class ListenBrainzClient:
    """Async client for ListenBrainz Labs endpoints."""

    def __init__(
        self,
        user_agent: str,
        token: str = "",
        rps: float = 5.0,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 5,
    ) -> None:
        self.user_agent = user_agent
        self.token = token
        self.max_retries = max_retries
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        self._limiter = AsyncRateLimiter(rps)

    async def __aenter__(self) -> ListenBrainzClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": self.user_agent}
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        return headers

    async def _post(self, path: str, payload: Any) -> httpx.Response:
        url = f"{LISTENBRAINZ_LABS_BASE}{path}"
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(RetryableHTTPError),
            wait=wait_retry_after_or_exponential,
            stop=stop_after_attempt(self.max_retries),
            reraise=True,
        ):
            with attempt:
                await self._limiter.acquire()
                resp = await self._client.post(
                    url,
                    json=payload,
                    headers=self._headers(),
                )
                if resp.status_code == 429:
                    ra = resp.headers.get("Retry-After") or resp.headers.get(
                        "X-RateLimit-Reset-In"
                    )
                    raise RetryableHTTPError(
                        429, retry_after=float(ra) if ra is not None else None
                    )
                if resp.status_code >= 500:
                    raise RetryableHTTPError(resp.status_code)

                # Respect X-RateLimit-* headers proactively
                remaining = resp.headers.get("X-RateLimit-Remaining")
                reset_in = resp.headers.get("X-RateLimit-Reset-In")
                if remaining is not None and reset_in is not None:
                    try:
                        if int(remaining) <= 0:
                            sleep_for = max(0.0, float(reset_in))
                            if sleep_for > 0:
                                await asyncio.sleep(sleep_for)
                    except ValueError:
                        pass
                return resp
        raise RuntimeError(f"ListenBrainz Labs request failed: {url}")

    async def lookup_mbids_batch(
        self,
        queries: list[dict[str, str]],
        batch_size: int = 50,
    ) -> dict[int, tuple[str | None, str | None]]:
        """Resolve (recording_mbid, artist_mbid) via acrr-lookup with acr-lookup fallback.

        Each query dict contains: artist_credit_name, recording_name, release_name.
        Returns mapping from input query index -> (recording_mbid, artist_mbid).
        """
        results: dict[int, tuple[str | None, str | None]] = {}
        for start in range(0, len(queries), batch_size):
            chunk = queries[start : start + batch_size]
            if not chunk:
                continue

            acrr_hits = await self._call_mbid_endpoint("/acrr-lookup/json", chunk)
            missed_local_indices: list[int] = []
            for local_idx in range(len(chunk)):
                pair = acrr_hits.get(local_idx)
                if pair and pair[0]:
                    results[start + local_idx] = pair
                else:
                    missed_local_indices.append(local_idx)

            if missed_local_indices:
                fallback_chunk = [
                    {
                        "artist_credit_name": chunk[i]["artist_credit_name"],
                        "recording_name": chunk[i]["recording_name"],
                    }
                    for i in missed_local_indices
                ]
                acr_hits = await self._call_mbid_endpoint(
                    "/acr-lookup/json", fallback_chunk
                )
                for fb_pos, orig_local_idx in enumerate(missed_local_indices):
                    pair = acr_hits.get(fb_pos)
                    if pair and pair[0]:
                        results[start + orig_local_idx] = pair
        return results

    async def _call_mbid_endpoint(
        self, path: str, chunk: list[dict[str, str]]
    ) -> dict[int, tuple[str | None, str | None]]:
        resp = await self._post(path, chunk)
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            return {}

        parsed: dict[int, tuple[str | None, str | None]] = {}
        for pos, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            target_idx = int(idx) if idx is not None else pos
            rec_mbid = item.get("recording_mbid")
            art_mbid = item.get("artist_mbid")
            if not art_mbid:
                art_mbids = item.get("artist_mbids") or []
                if isinstance(art_mbids, list) and art_mbids:
                    art_mbid = art_mbids[0]
            if rec_mbid:
                parsed[target_idx] = (
                    str(rec_mbid),
                    str(art_mbid) if art_mbid else None,
                )
        return parsed

    async def bulk_tag_lookup(
        self,
        recording_mbids: list[str],
        batch_size: int = 100,
    ) -> dict[str, list[tuple[str, float]]]:
        """Fetch community tags for batches of recording_mbids via /bulk-tag-lookup/json."""
        tags_by_mbid: dict[str, dict[str, float]] = {}
        for start in range(0, len(recording_mbids), batch_size):
            chunk = recording_mbids[start : start + batch_size]
            if not chunk:
                continue
            payload = [{"recording_mbid": mbid} for mbid in chunk]
            resp = await self._post("/bulk-tag-lookup/json", payload)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                continue

            raw_counts: dict[str, dict[str, float]] = {}
            for item in data:
                if not isinstance(item, dict):
                    continue
                mbid = str(item.get("recording_mbid") or "")
                tag_raw = normalize_tag(str(item.get("tag") or ""))
                if not mbid or not tag_raw:
                    continue
                cnt = float(item.get("count") or 1.0)
                if item.get("source") == "artist":
                    cnt *= 0.6
                raw_counts.setdefault(mbid, {})
                raw_counts[mbid][tag_raw] = max(
                    raw_counts[mbid].get(tag_raw, 0.0), cnt
                )

            for mbid, tag_map in raw_counts.items():
                max_c = max(tag_map.values()) or 1.0
                tags_by_mbid[mbid] = {
                    t: min(1.0, max(0.1, c / max_c)) for t, c in tag_map.items()
                }

        return {mbid: list(tmap.items()) for mbid, tmap in tags_by_mbid.items()}

    async def get_similar_recordings(
        self,
        recording_mbid: str,
        algorithm: str = "session_based_days_7500_session_300_contribution_5_threshold_15_limit_50_skip_30_top_n_listeners_1000",
    ) -> list[tuple[str, float]]:
        """Query /similar-recordings/json with /mlhd-similar-recordings/json fallback."""
        payload = [{"recording_mbids": [recording_mbid], "algorithm": algorithm}]
        sims = await self._query_similar_recordings("/similar-recordings/json", payload)
        if not sims:
            sims = await self._query_similar_recordings(
                "/mlhd-similar-recordings/json",
                [
                    {
                        "recording_mbids": [recording_mbid],
                        "algorithm": "session_based_mlhd_session_300_contribution_5_threshold_15_limit_50_skip_30",
                    }
                ],
            )
        return sims

    async def _query_similar_recordings(
        self, path: str, payload: list[dict[str, Any]]
    ) -> list[tuple[str, float]]:
        resp = await self._post(path, payload)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            return []
        results: list[tuple[str, float]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            sim_mbid = item.get("recording_mbid") or item.get("similar_recording_mbid")
            if not sim_mbid:
                continue
            score = float(item.get("score") or 0.0)
            results.append((str(sim_mbid), score))
        return results

    async def get_similar_artists(
        self,
        artist_mbid: str,
        algorithm: str = "session_based_days_1800_session_300_contribution_3_threshold_10_limit_100_filter_True_skip_30",
    ) -> list[tuple[str, float]]:
        """Query /similar-artists/json for artist similarity graph."""
        payload = [{"artist_mbids": [artist_mbid], "algorithm": algorithm}]
        resp = await self._post("/similar-artists/json", payload)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            return []
        results: list[tuple[str, float]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            sim_mbid = item.get("artist_mbid") or item.get("similar_artist_mbid")
            if not sim_mbid:
                continue
            score = float(item.get("score") or 0.0)
            results.append((str(sim_mbid), score))
        return results
