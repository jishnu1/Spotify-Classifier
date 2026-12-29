"""Tests for Spotify OAuth PKCE client, pagination, retries, and sync CLI."""

import json
import os
import stat
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from spotify_classifier.cli import app
from spotify_classifier.clients.spotify import (
    SPOTIFY_API_BASE,
    SPOTIFY_TOKEN_URL,
    SpotifyClient,
    build_authorize_url,
    generate_pkce_pair,
)
from spotify_classifier.config import AppConfig, PlaylistsConfig
from spotify_classifier.db import Database
from spotify_classifier.pipeline import sync_library


def test_pkce_generation_and_authorize_url():
    verifier, challenge = generate_pkce_pair()
    assert len(verifier) >= 43
    assert len(challenge) >= 43
    assert verifier != challenge

    url = build_authorize_url(
        client_id="cid_123",
        redirect_uri="http://127.0.0.1:8888/callback",
        code_challenge=challenge,
        state="state_abc",
    )
    assert "client_id=cid_123" in url
    assert "code_challenge_method=S256" in url
    assert f"code_challenge={challenge}" in url
    assert "playlist-modify-private" in url


@pytest.mark.asyncio
async def test_token_persistence_chmod_600_and_refresh(tmp_path: Path):
    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps(
            {
                "access_token": "expired_tok",
                "refresh_token": "ref_tok_1",
                "expires_at": 0,
            }
        ),
        encoding="utf-8",
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.post(SPOTIFY_TOKEN_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "access_token": "fresh_tok",
                    "refresh_token": "ref_tok_2",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                },
            )
        )
        async with SpotifyClient(client_id="cid", token_path=token_path) as sp:
            tok = await sp.ensure_access_token()
            assert tok == "fresh_tok"

    if os.name != "nt":
        mode = stat.S_IMODE(token_path.stat().st_mode)
        assert mode == 0o600
    saved = json.loads(token_path.read_text(encoding="utf-8"))
    assert saved["refresh_token"] == "ref_tok_2"


@pytest.mark.asyncio
async def test_spotify_429_retry_after_and_5xx_backoff(tmp_path: Path):
    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps(
            {
                "access_token": "valid_tok",
                "refresh_token": "ref_tok",
                "expires_at": 9999999999,
            }
        ),
        encoding="utf-8",
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            f"{SPOTIFY_API_BASE}/me/playlists", params={"limit": "50", "offset": "0"}
        ).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0.01"}),
                httpx.Response(503),
                httpx.Response(
                    200,
                    json={
                        "items": [
                            {"id": "pl1", "name": "Synthwave", "snapshot_id": "s1"}
                        ],
                        "next": None,
                    },
                ),
            ]
        )
        async with SpotifyClient(client_id="cid", token_path=token_path) as sp:
            playlists = await sp.get_user_playlists()
            assert len(playlists) == 1
            assert playlists[0]["playlist_id"] == "pl1"


@pytest.mark.asyncio
async def test_spotify_feb2026_items_pagination_and_sync_library(tmp_path: Path):
    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps(
            {
                "access_token": "valid_tok",
                "refresh_token": "ref_tok",
                "expires_at": 9999999999,
            }
        ),
        encoding="utf-8",
    )

    def _track_obj(tid: str, name: str, isrc: str | None = None) -> dict:
        return {
            "id": tid,
            "type": "track",
            "name": name,
            "duration_ms": 200000,
            "artists": [{"id": f"art_{tid}", "name": f"Artist {tid}"}],
            "album": {"name": "Album", "release_date": "2021-05-01"},
            "external_ids": {"isrc": isrc} if isrc else {},
        }

    with respx.mock(assert_all_called=True) as mock:
        page1_tracks = [
            {
                "added_at": "2026-01-01T00:00:00Z",
                "track": _track_obj(f"l{i}", f"Liked {i}", f"ISRC{i}"),
            }
            for i in range(50)
        ]
        mock.get(
            f"{SPOTIFY_API_BASE}/me/tracks", params={"limit": "50", "offset": "0"}
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": page1_tracks,
                    "next": f"{SPOTIFY_API_BASE}/me/tracks?offset=50&limit=50",
                },
            )
        )
        mock.get(
            f"{SPOTIFY_API_BASE}/me/tracks", params={"limit": "50", "offset": "50"}
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "added_at": "2026-01-02T00:00:00Z",
                            "track": _track_obj(
                                "l50", "Liked 50 (Remastered 2020)", "ISRC50"
                            ),
                        }
                    ],
                    "next": None,
                },
            )
        )
        mock.get(
            f"{SPOTIFY_API_BASE}/me/playlists", params={"limit": "50", "offset": "0"}
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "pl_target",
                            "name": "Indie Mix",
                            "description": "Indie",
                            "snapshot_id": "s1",
                        },
                        {
                            "id": "pl_other",
                            "name": "Workout",
                            "description": "",
                            "snapshot_id": "s2",
                        },
                    ],
                    "next": None,
                },
            )
        )

        # Post-Feb 2026 schema: GET /v1/playlists/{id}/items with items[].item
        pl_page1 = [
            {
                "added_at": "2026-01-03T00:00:00Z",
                "item": _track_obj(f"p{i}", f"PL Track {i}"),
            }
            for i in range(100)
        ]
        mock.get(
            f"{SPOTIFY_API_BASE}/playlists/pl_target/items",
            params={"limit": "100", "offset": "0"},
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": pl_page1,
                    "next": f"{SPOTIFY_API_BASE}/playlists/pl_target/items?offset=100&limit=100",
                },
            )
        )
        mock.get(
            f"{SPOTIFY_API_BASE}/playlists/pl_target/items",
            params={"limit": "100", "offset": "100"},
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "added_at": "2026-01-04T00:00:00Z",
                            "item": _track_obj("l0", "Liked 0", "ISRC0"),
                        },
                        {
                            "added_at": "2026-01-04T00:00:00Z",
                            "item": {
                                "id": None,
                                "type": "track",
                                "is_local": True,
                                "name": "Local",
                            },
                        },
                        {
                            "added_at": "2026-01-04T00:00:00Z",
                            "item": {
                                "id": "ep1",
                                "type": "episode",
                                "name": "Podcast Ep",
                            },
                        },
                    ],
                    "next": None,
                },
            )
        )
        db = Database(tmp_path / "library.db")
        cfg = AppConfig(
            database_path=tmp_path / "library.db",
            playlists=PlaylistsConfig(target_ids=["pl_target"]),
        )
        async with SpotifyClient(client_id="cid", token_path=token_path) as sp:
            stats = await sync_library(cfg, db, sp)

        assert stats["liked_tracks"] == 51
        assert stats["playlists"] == 2
        assert stats["playlist_tracks"] == 101

        with db.session() as conn:
            liked_count = conn.execute(
                "SELECT COUNT(*) FROM tracks WHERE is_liked = 1"
            ).fetchone()[0]
            assert liked_count == 51
            row_l50 = conn.execute(
                "SELECT normalized_name, isrc FROM tracks WHERE spotify_id = 'l50'"
            ).fetchone()
            assert row_l50["normalized_name"] == "Liked 50"
            assert row_l50["isrc"] == "ISRC50"

            target_row = conn.execute(
                "SELECT is_target FROM playlists WHERE playlist_id = 'pl_target'"
            ).fetchone()
            assert target_row["is_target"] == 1
            other_row = conn.execute(
                "SELECT is_target FROM playlists WHERE playlist_id = 'pl_other'"
            ).fetchone()
            assert other_row["is_target"] == 0


def test_cli_list_playlists(tmp_path: Path):
    db_path = tmp_path / "library.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f'database_path: "{db_path.as_posix()}"\n', encoding="utf-8")

    db = Database(db_path)
    db.init_schema()
    db.upsert_playlists(
        [
            {"playlist_id": "pl_a", "name": "Ambient", "is_target": 1},
            {"playlist_id": "pl_b", "name": "Trash", "is_target": 0},
        ]
    )
    db.upsert_tracks(
        [
            {
                "spotify_id": "t1",
                "name": "Song",
                "normalized_name": "Song",
                "artist_id": "a1",
                "artist_name": "Art",
            }
        ]
    )
    db.upsert_playlist_tracks("pl_a", [{"spotify_id": "t1"}])

    runner = CliRunner()
    res = runner.invoke(app, ["list-playlists", "--config", str(cfg_path)])
    assert res.exit_code == 0
    assert "pl_a" in res.stdout
    assert "Ambient" in res.stdout
    assert "yes" in res.stdout


@pytest.mark.asyncio
async def test_sync_library_playlists_only(tmp_path: Path):
    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps(
            {
                "access_token": "valid_tok",
                "refresh_token": "ref_tok",
                "expires_at": 9999999999,
            }
        ),
        encoding="utf-8",
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            f"{SPOTIFY_API_BASE}/me/playlists", params={"limit": "50", "offset": "0"}
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {"id": "pl1", "name": "Focus", "snapshot_id": "s1"},
                        {"id": "pl2", "name": "Gym", "snapshot_id": "s2"},
                    ],
                    "next": None,
                },
            )
        )
        db = Database(tmp_path / "library.db")
        cfg = AppConfig(
            database_path=tmp_path / "library.db",
            playlists=PlaylistsConfig(target_ids=["pl1"]),
        )
        async with SpotifyClient(client_id="cid", token_path=token_path) as sp:
            stats = await sync_library(cfg, db, sp, playlists_only=True)

    assert stats == {"liked_tracks": 0, "playlists": 2, "playlist_tracks": 0}
    playlists = db.get_playlists()
    assert len(playlists) == 2
    by_id = {p["playlist_id"]: p for p in playlists}
    assert by_id["pl1"]["is_target"] == 1
    assert by_id["pl2"]["is_target"] == 0
