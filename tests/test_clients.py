"""Tests for external API clients (Milestone 2: Spotify PKCE & Sync)."""

import json
import stat
from pathlib import Path

import httpx
import pytest
import respx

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
        async with SpotifyClient(
            client_id="cid", token_path=token_path
        ) as sp:
            tok = await sp.ensure_access_token()
            assert tok == "fresh_tok"

    mode = stat.S_IMODE(token_path.stat().st_mode)
    assert mode == 0o600
    saved = json.loads(token_path.read_text(encoding="utf-8"))
    assert saved["refresh_token"] == "ref_tok_2"


@pytest.mark.asyncio
async def test_spotify_pagination_and_sync_library(tmp_path: Path):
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
        # /v1/me/tracks page 1 (50 items triggers page 2)
        page1_tracks = [
            {"added_at": "2026-01-01T00:00:00Z", "track": _track_obj(f"l{i}", f"Liked {i}", f"ISRC{i}")}
            for i in range(50)
        ]
        mock.get(f"{SPOTIFY_API_BASE}/me/tracks", params={"limit": "50", "offset": "0"}).mock(
            return_value=httpx.Response(
                200,
                json={"items": page1_tracks, "next": f"{SPOTIFY_API_BASE}/me/tracks?offset=50&limit=50"},
            )
        )
        # /v1/me/tracks page 2
        mock.get(f"{SPOTIFY_API_BASE}/me/tracks", params={"limit": "50", "offset": "50"}).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {"added_at": "2026-01-02T00:00:00Z", "track": _track_obj("l50", "Liked 50 (Remastered 2020)", "ISRC50")}
                    ],
                    "next": None,
                },
            )
        )
        # /v1/me/playlists
        mock.get(f"{SPOTIFY_API_BASE}/me/playlists", params={"limit": "50", "offset": "0"}).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {"id": "pl_target", "name": "Indie Mix", "description": "Indie", "snapshot_id": "s1"},
                        {"id": "pl_other", "name": "Workout", "description": "", "snapshot_id": "s2"},
                    ],
                    "next": None,
                },
            )
        )
        # /v1/playlists/pl_target/items (Feb 2026 items[].item schema, 2 pages)
        pl_page1 = [
            {"added_at": "2026-01-03T00:00:00Z", "item": _track_obj(f"p{i}", f"PL Track {i}")}
            for i in range(100)
        ]
        mock.get(f"{SPOTIFY_API_BASE}/playlists/pl_target/items", params={"limit": "100", "offset": "0"}).mock(
            return_value=httpx.Response(
                200,
                json={"items": pl_page1, "next": f"{SPOTIFY_API_BASE}/playlists/pl_target/items?offset=100&limit=100"},
            )
        )
        mock.get(f"{SPOTIFY_API_BASE}/playlists/pl_target/items", params={"limit": "100", "offset": "100"}).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {"added_at": "2026-01-04T00:00:00Z", "item": _track_obj("l0", "Liked 0", "ISRC0")},
                        {"added_at": "2026-01-04T00:00:00Z", "item": {"id": None, "type": "track", "is_local": True, "name": "Local"}},
                    ],
                    "next": None,
                },
            )
        )
        # /v1/playlists/pl_other/items
        mock.get(f"{SPOTIFY_API_BASE}/playlists/pl_other/items", params={"limit": "100", "offset": "0"}).mock(
            return_value=httpx.Response(200, json={"items": [], "next": None})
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
            liked_count = conn.execute("SELECT COUNT(*) FROM tracks WHERE is_liked = 1").fetchone()[0]
            assert liked_count == 51
            row_l50 = conn.execute("SELECT normalized_name, isrc FROM tracks WHERE spotify_id = 'l50'").fetchone()
            assert row_l50["normalized_name"] == "Liked 50"
            assert row_l50["isrc"] == "ISRC50"

            target_row = conn.execute("SELECT is_target FROM playlists WHERE playlist_id = 'pl_target'").fetchone()
            assert target_row["is_target"] == 1
            other_row = conn.execute("SELECT is_target FROM playlists WHERE playlist_id = 'pl_other'").fetchone()
            assert other_row["is_target"] == 0


@pytest.mark.asyncio
async def test_reccobeats_batching_and_429_retry():
    from spotify_classifier.clients.reccobeats import RECCOBEATS_BASE, ReccoBeatsClient

    ids = [f"sp{i}" for i in range(35)]
    with respx.mock(assert_all_called=True) as mock:
        # First batch (30 IDs): 429 then 200
        mock.get(f"{RECCOBEATS_BASE}/track", params={"ids": ",".join(ids[:30])}).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0.01"}),
                httpx.Response(
                    200,
                    json={
                        "content": [
                            {"id": "rb_0", "href": "https://open.spotify.com/track/sp0"}
                        ]
                    },
                ),
            ]
        )
        # Second batch (5 IDs)
        mock.get(f"{RECCOBEATS_BASE}/track", params={"ids": ",".join(ids[30:])}).mock(
            return_value=httpx.Response(
                200,
                json={"content": [{"id": "rb_30", "spotifyId": "sp30"}]},
            )
        )
        mock.get(f"{RECCOBEATS_BASE}/track/rb_0/audio-features").mock(
            return_value=httpx.Response(
                200,
                json={
                    "acousticness": 0.1,
                    "danceability": 0.8,
                    "energy": 0.9,
                    "instrumentalness": 0.0,
                    "liveness": 0.1,
                    "loudness": -5.0,
                    "speechiness": 0.05,
                    "tempo": 120.0,
                    "valence": 0.7,
                },
            )
        )

        async with ReccoBeatsClient(rps=100.0) as rb:
            mapping = await rb.map_tracks_batch(ids, batch_size=30)
            assert mapping == {"sp0": "rb_0", "sp30": "rb_30"}
            feats = await rb.get_audio_features("rb_0")
            assert feats is not None
            assert feats["danceability"] == 0.8


@pytest.mark.asyncio
async def test_musicbrainz_strict_rate_limit_and_enrichment_negative_cache(tmp_path: Path):
    import time
    from spotify_classifier.clients.lastfm import LASTFM_BASE, LastFmClient
    from spotify_classifier.clients.musicbrainz import MUSICBRAINZ_BASE, MusicBrainzClient
    from spotify_classifier.clients.reccobeats import RECCOBEATS_BASE, ReccoBeatsClient
    from spotify_classifier.config import EnvSettings
    from spotify_classifier.pipeline import enrich_tracks

    db = Database(tmp_path / "library.db")
    db.init_schema()
    db.upsert_tracks(
        [
            {
                "spotify_id": "t1",
                "name": "Song One",
                "normalized_name": "Song One",
                "artist_id": "a1",
                "artist_name": "Artist One",
                "isrc": "USRC11111111",
            },
            {
                "spotify_id": "t2",
                "name": "Song Two",
                "normalized_name": "Song Two",
                "artist_id": "a2",
                "artist_name": "Artist Two",
                "isrc": "USRC22222222",
            },
        ]
    )

    cfg = AppConfig(
        database_path=tmp_path / "library.db",
        env=EnvSettings(lastfm_api_key="lfm_key", app_user_agent="TestAgent/1.0"),
    )

    with respx.mock(assert_all_called=True) as mock:
        # ReccoBeats maps t1, misses t2
        mock.get(f"{RECCOBEATS_BASE}/track", params={"ids": "t1,t2"}).mock(
            return_value=httpx.Response(
                200,
                json={"content": [{"id": "rb_t1", "spotifyId": "t1"}]},
            )
        )
        mock.get(f"{RECCOBEATS_BASE}/track/rb_t1/audio-features").mock(
            return_value=httpx.Response(200, json={"energy": 0.75, "tempo": 128.0})
        )

        # Last.fm: t1 has 0 track tags -> artist fallback; t2 has 0 track & 0 artist tags -> MusicBrainz fallback
        mock.get(LASTFM_BASE).mock(
            side_effect=[
                # t1 track.getTopTags (filtered stoplist -> 0 valid)
                httpx.Response(200, json={"toptags": {"tag": [{"name": "seen live", "count": 100}]}}),
                # t1 artist.getTopTags (down-weighted 0.6)
                httpx.Response(200, json={"toptags": {"tag": [{"name": "indie rock", "count": 100}]}}),
                # t1 track.getSimilar
                httpx.Response(200, json={"similartracks": {"track": [{"name": "Sim1", "artist": {"name": "ArtSim"}, "match": "0.9"}]}}),
                # t2 track.getTopTags (empty)
                httpx.Response(200, json={"toptags": {"tag": []}}),
                # t2 artist.getTopTags (empty)
                httpx.Response(200, json={"toptags": {"tag": []}}),
                # t2 track.getSimilar (empty)
                httpx.Response(200, json={"similartracks": {"track": []}}),
            ]
        )

        # MusicBrainz: t1 has artist tag already so skipped; t2 has 0 tags -> queried
        mock.get(f"{MUSICBRAINZ_BASE}/isrc/USRC22222222").mock(
            return_value=httpx.Response(
                200,
                json={"recordings": [{"genres": [{"name": "ambient", "count": 5}]}]},
            )
        )

        async with (
            ReccoBeatsClient(rps=100.0) as rb,
            LastFmClient(api_key="lfm_key", user_agent="TestAgent/1.0", rps=100.0) as lfm,
            MusicBrainzClient(user_agent="TestAgent/1.0", rps=1.0) as mb,
        ):
            stats1 = await enrich_tracks(cfg, db, rb, lfm, mb)
            assert stats1["reccobeats_found"] == 1
            assert stats1["reccobeats_missed"] == 1
            assert stats1["lastfm_found"] == 1
            assert stats1["lastfm_missed"] == 1
            assert stats1["musicbrainz_found"] == 1

            # Second run should hit negative & positive caches and make 0 HTTP calls
            stats2 = await enrich_tracks(cfg, db, rb, lfm, mb)
            assert stats2 == {
                "reccobeats_found": 0,
                "reccobeats_missed": 0,
                "lastfm_found": 0,
                "lastfm_missed": 0,
                "musicbrainz_found": 0,
                "musicbrainz_missed": 0,
            }

            # Verify strict 1 req/sec throttling on MusicBrainzClient
            mock.get(f"{MUSICBRAINZ_BASE}/isrc/ISRC_A").mock(return_value=httpx.Response(404))
            mock.get(f"{MUSICBRAINZ_BASE}/isrc/ISRC_B").mock(return_value=httpx.Response(404))
            t0 = time.monotonic()
            await mb.lookup_by_isrc("ISRC_A")
            await mb.lookup_by_isrc("ISRC_B")
            elapsed = time.monotonic() - t0
            assert elapsed >= 1.0

    with db.session() as conn:
        t1_tag = conn.execute(
            "SELECT source, weight FROM track_tags WHERE spotify_id = 't1'"
        ).fetchone()
        assert t1_tag["source"] == "lastfm_artist"
        assert t1_tag["weight"] == pytest.approx(0.6)

        t2_tag = conn.execute(
            "SELECT source, tag FROM track_tags WHERE spotify_id = 't2'"
        ).fetchone()
        assert t2_tag["source"] == "musicbrainz"
        assert t2_tag["tag"] == "ambient"

