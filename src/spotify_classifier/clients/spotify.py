"""Spotify Web API client with OAuth 2.0 PKCE, tenacity retries, and Feb 2026 /items schema."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import json
import os
import secrets
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
)

from spotify_classifier.normalize import normalize_title

SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

REQUIRED_SCOPES = [
    "user-library-read",
    "playlist-read-private",
    "playlist-read-collaborative",
    "playlist-modify-private",
    "playlist-modify-public",
]

DEFAULT_TOKEN_PATH = Path.home() / ".config" / "spotify-classifier" / "token.json"


class RetryableSpotifyError(Exception):
    """Transient Spotify HTTP error (429 or 5xx) suitable for tenacity retry."""

    def __init__(self, status_code: int, retry_after: float | None = None) -> None:
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(f"Transient Spotify HTTP {status_code}")


def _wait_retry_after_or_exponential(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, RetryableSpotifyError) and exc.retry_after is not None:
        return max(0.0, exc.retry_after)
    attempt = max(1, retry_state.attempt_number)
    return float(min(30.0, 0.5 * (2 ** (attempt - 1))))


def generate_pkce_pair() -> tuple[str, str]:
    """Generate a (code_verifier, code_challenge) pair for OAuth 2.0 PKCE."""
    verifier = (
        base64.urlsafe_b64encode(secrets.token_bytes(64)).decode("ascii").rstrip("=")
    )
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def build_authorize_url(
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
    scopes: list[str] | None = None,
) -> str:
    """Build Spotify OAuth 2.0 PKCE authorization URL."""
    params = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "code_challenge_method": "S256",
        "code_challenge": code_challenge,
        "state": state,
        "scope": " ".join(scopes or REQUIRED_SCOPES),
    }
    return f"{SPOTIFY_AUTH_URL}?{urllib.parse.urlencode(params)}"


def parse_track_item(
    item: dict[str, Any] | None,
    added_at: str | None = None,
    is_liked: int = 0,
) -> dict[str, Any] | None:
    """Parse a Spotify track object into a DB-ready dict.

    Returns None for non-track items (episodes, local files without IDs, or null items).
    """
    if not item or item.get("type", "track") != "track":
        return None
    spotify_id = item.get("id")
    if not spotify_id or item.get("is_local"):
        return None

    name = str(item.get("name") or "")
    artists = item.get("artists") or []
    primary_artist = artists[0] if artists else {}
    artist_id = str(primary_artist.get("id") or "unknown")
    artist_name = str(primary_artist.get("name") or "Unknown Artist")

    album = item.get("album") or {}
    album_name = album.get("name")
    release_date = str(album.get("release_date") or "")
    raw_year = (
        int(release_date[:4])
        if len(release_date) >= 4 and release_date[:4].isdigit()
        else None
    )
    release_year = raw_year if (raw_year is not None and raw_year >= 1900) else None

    external_ids = item.get("external_ids") or {}
    isrc = external_ids.get("isrc")

    return {
        "spotify_id": str(spotify_id),
        "name": name,
        "normalized_name": normalize_title(name),
        "artist_id": artist_id,
        "artist_name": artist_name,
        "album_name": album_name,
        "release_year": release_year,
        "duration_ms": item.get("duration_ms"),
        "isrc": isrc,
        "is_liked": is_liked,
        "added_at": added_at,
    }


class _OAuthCallbackHandler(http.server.BaseHTTPRequestHandler):
    """Minimal local HTTP handler to capture Spotify OAuth callback code."""

    auth_code: str | None = None
    auth_error: str | None = None
    expected_state: str | None = None

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        state = (qs.get("state") or [None])[0]
        if self.expected_state and state != self.expected_state:
            _OAuthCallbackHandler.auth_error = "state_mismatch"
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"State mismatch. Please retry.")
            return

        if "error" in qs:
            _OAuthCallbackHandler.auth_error = qs["error"][0]
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"Authorization failed. You may close this window.")
            return

        code = (qs.get("code") or [None])[0]
        if code:
            _OAuthCallbackHandler.auth_code = code
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b"Spotify authorization successful! You may close this window."
            )
        else:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"Missing authorization code.")

    def log_message(self, format: str, *args: Any) -> None:
        return


class SpotifyClient:
    """Async Spotify Web API client with PKCE auth, token refresh, and tenacity retries."""

    def __init__(
        self,
        client_id: str,
        redirect_uri: str = "http://127.0.0.1:8888/callback",
        token_path: Path | None = None,
        http_client: httpx.AsyncClient | None = None,
        user_agent: str = "SpotifyClassifier/0.2.0",
        max_retries: int = 5,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self.token_path = token_path or DEFAULT_TOKEN_PATH
        self.user_agent = user_agent
        self.max_retries = max_retries
        self.on_progress = on_progress
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=30.0)
        self._token_data: dict[str, Any] = {}
        self._load_token()

    def _log(self, message: str) -> None:
        if self.on_progress is not None:
            self.on_progress(message)

    async def __aenter__(self) -> SpotifyClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _load_token(self) -> None:
        if self.token_path.exists():
            try:
                self._token_data = json.loads(
                    self.token_path.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, OSError):
                self._token_data = {}

    def _save_token(self, data: dict[str, Any]) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        expires_in = int(data.get("expires_in", 3600))
        stored = {
            "access_token": data["access_token"],
            "refresh_token": data.get("refresh_token")
            or self._token_data.get("refresh_token"),
            "token_type": data.get("token_type", "Bearer"),
            "scope": data.get("scope", ""),
            "expires_at": time.time() + expires_in - 60,
        }
        self._token_data = stored
        self.token_path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        os.chmod(self.token_path, 0o600)

    def has_valid_token(self) -> bool:
        return bool(
            self._token_data.get("access_token")
            and (
                time.time() < float(self._token_data.get("expires_at", 0))
                or self._token_data.get("refresh_token")
            )
        )

    async def exchange_code(self, code: str, code_verifier: str) -> dict[str, Any]:
        resp = await self._client.post(
            SPOTIFY_TOKEN_URL,
            data={
                "client_id": self.client_id,
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
                "code_verifier": code_verifier,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp.raise_for_status()
        data = resp.json()
        self._save_token(data)
        return data

    async def refresh_access_token(self) -> str:
        refresh_token = self._token_data.get("refresh_token")
        if not refresh_token:
            raise RuntimeError(
                "No refresh token available. Run 'spotify-classifier sync' to authenticate."
            )
        resp = await self._client.post(
            SPOTIFY_TOKEN_URL,
            data={
                "client_id": self.client_id,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp.raise_for_status()
        data = resp.json()
        self._save_token(data)
        return str(self._token_data["access_token"])

    async def ensure_access_token(self) -> str:
        if not self._token_data.get("access_token"):
            raise RuntimeError(
                "Not authenticated with Spotify. Run 'spotify-classifier sync' to authenticate."
            )
        if time.time() >= float(self._token_data.get("expires_at", 0)):
            return await self.refresh_access_token()
        return str(self._token_data["access_token"])

    async def authenticate_interactive(self) -> None:
        """Run local PKCE browser OAuth flow and persist refresh token."""
        if not self.client_id:
            raise ValueError("SPOTIFY_CLIENT_ID is required for authentication.")
        verifier, challenge = generate_pkce_pair()
        state = secrets.token_urlsafe(24)
        url = build_authorize_url(self.client_id, self.redirect_uri, challenge, state)

        parsed = urllib.parse.urlparse(self.redirect_uri)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8888

        _OAuthCallbackHandler.auth_code = None
        _OAuthCallbackHandler.auth_error = None
        _OAuthCallbackHandler.expected_state = state

        server = http.server.HTTPServer((host, port), _OAuthCallbackHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            webbrowser.open(url)
            print(f"Open this URL in your browser to authorize Spotify:\n{url}")
            deadline = time.time() + 180
            while time.time() < deadline:
                if _OAuthCallbackHandler.auth_code or _OAuthCallbackHandler.auth_error:
                    break
                await asyncio.sleep(0.25)
            if _OAuthCallbackHandler.auth_error:
                raise RuntimeError(
                    f"Spotify OAuth error: {_OAuthCallbackHandler.auth_error}"
                )
            if not _OAuthCallbackHandler.auth_code:
                raise TimeoutError("Timed out waiting for Spotify OAuth callback.")
            await self.exchange_code(_OAuthCallbackHandler.auth_code, verifier)
        finally:
            server.shutdown()
            server.server_close()

    async def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = path if path.startswith("http") else f"{SPOTIFY_API_BASE}{path}"
        refreshed = False

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(RetryableSpotifyError),
            wait=_wait_retry_after_or_exponential,
            stop=stop_after_attempt(self.max_retries),
            reraise=True,
        ):
            with attempt:
                token = await self.ensure_access_token()
                headers = {
                    "Authorization": f"Bearer {token}",
                    "User-Agent": self.user_agent,
                }
                resp = await self._client.request(
                    method, url, params=params, json=json_body, headers=headers
                )

                if (
                    resp.status_code == 401
                    and not refreshed
                    and self._token_data.get("refresh_token")
                ):
                    refreshed = True
                    await self.refresh_access_token()
                    raise RetryableSpotifyError(401, retry_after=0.0)

                if resp.status_code == 429:
                    retry_after_raw = resp.headers.get("Retry-After")
                    retry_after = (
                        float(retry_after_raw) if retry_after_raw is not None else None
                    )
                    wait_msg = (
                        f"{retry_after:.1f}s" if retry_after is not None else "backoff"
                    )
                    self._log(
                        f"Spotify 429 rate limit on {method} {path} — waiting {wait_msg}..."
                    )
                    raise RetryableSpotifyError(429, retry_after=retry_after)

                if resp.status_code >= 500:
                    self._log(
                        f"Spotify {resp.status_code} on {method} {path} — retrying..."
                    )
                    raise RetryableSpotifyError(resp.status_code)

                resp.raise_for_status()
                return resp.json() if resp.content else {}

        raise RuntimeError(f"Spotify API request failed: {method} {url}")

    async def get_liked_tracks(self) -> list[dict[str, Any]]:
        """Fetch all user Liked Songs via GET /v1/me/tracks."""
        tracks: list[dict[str, Any]] = []
        offset = 0
        limit = 50
        while True:
            data = await self._request(
                "GET", "/me/tracks", params={"limit": limit, "offset": offset}
            )
            items = data.get("items") or []
            for entry in items:
                parsed = parse_track_item(
                    entry.get("track"),
                    added_at=entry.get("added_at"),
                    is_liked=1,
                )
                if parsed:
                    tracks.append(parsed)
            total = data.get("total")
            if total is not None:
                self._log(f"Fetched liked songs: {offset + len(items)}/{total}")
            else:
                self._log(f"Fetched liked songs: {offset + len(items)}")
            if not data.get("next") or len(items) < limit:
                break
            offset += limit
        return tracks

    async def get_user_playlists(self) -> list[dict[str, Any]]:
        """Fetch all user playlists via GET /v1/me/playlists."""
        playlists: list[dict[str, Any]] = []
        offset = 0
        limit = 50
        while True:
            data = await self._request(
                "GET", "/me/playlists", params={"limit": limit, "offset": offset}
            )
            items = data.get("items") or []
            for p in items:
                if not p or not p.get("id"):
                    continue
                playlists.append(
                    {
                        "playlist_id": str(p["id"]),
                        "name": str(p.get("name") or ""),
                        "description": p.get("description"),
                        "snapshot_id": p.get("snapshot_id"),
                    }
                )
            if not data.get("next") or len(items) < limit:
                break
            offset += limit
        return playlists

    async def get_playlist_items(self, playlist_id: str) -> list[dict[str, Any]]:
        """Fetch playlist items via Post-Feb 2026 GET /v1/playlists/{id}/items schema."""
        tracks: list[dict[str, Any]] = []
        offset = 0
        limit = 100
        while True:
            data = await self._request(
                "GET",
                f"/playlists/{playlist_id}/items",
                params={"limit": limit, "offset": offset},
            )
            items = data.get("items") or []
            for entry in items:
                # Feb 2026 schema: items[].item (NOT deprecated tracks[].track)
                item_obj = entry.get("item")
                parsed = parse_track_item(
                    item_obj, added_at=entry.get("added_at"), is_liked=0
                )
                if parsed:
                    tracks.append(parsed)
            total = data.get("total")
            if total is not None:
                self._log(
                    f"  Playlist {playlist_id}: {offset + len(items)}/{total} items"
                )
            if not data.get("next") or len(items) < limit:
                break
            offset += limit
        return tracks

    async def add_items_to_playlist(
        self, playlist_id: str, track_uris: list[str]
    ) -> list[dict[str, Any]]:
        """Add track URIs in chunks of 100 via POST /v1/playlists/{id}/items."""
        responses: list[dict[str, Any]] = []
        for i in range(0, len(track_uris), 100):
            chunk = track_uris[i : i + 100]
            res = await self._request(
                "POST",
                f"/playlists/{playlist_id}/items",
                json_body={"uris": chunk},
            )
            responses.append(res)
        return responses
