"""Tests for free enrichment clients (ReccoBeats, ListenBrainz, Discogs, MusicBrainz)."""

import json
import time
from pathlib import Path

import httpx
import pytest
import respx

from spotify_classifier.clients.discogs import DISCOGS_BASE, DiscogsClient
from spotify_classifier.clients.listenbrainz import (
    LISTENBRAINZ_LABS_BASE,
    ListenBrainzClient,
)
from spotify_classifier.clients.musicbrainz import (
    MUSICBRAINZ_BASE,
    MusicBrainzClient,
)
from spotify_classifier.clients.reccobeats import RECCOBEATS_BASE, ReccoBeatsClient
from spotify_classifier.config import AppConfig, EnvSettings
from spotify_classifier.db import Database
from spotify_classifier.pipeline import enrich_tracks


@pytest.mark.asyncio
async def test_reccobeats_batching_429_and_5xx_retry():
    ids = [f"sp{i}" for i in range(35)]
    with respx.mock(assert_all_called=True) as mock:
        mock.get(f"{RECCOBEATS_BASE}/track", params={"ids": ",".join(ids[:30])}).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0.01"}),
                httpx.Response(502),
                httpx.Response(
                    200,
                    json={
                        "content": [
                            {
                                "id": "rb_0",
                                "href": "https://open.spotify.com/track/sp0",
                            }
                        ]
                    },
                ),
            ]
        )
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
                    "danceability": 0.82,
                    "energy": 0.91,
                    "instrumentalness": 0.0,
                    "liveness": 0.12,
                    "loudness": -4.5,
                    "speechiness": 0.04,
                    "tempo": 124.0,
                    "valence": 0.71,
                },
            )
        )

        async with ReccoBeatsClient(rps=100.0) as rb:
            mapping = await rb.map_tracks_batch(ids, batch_size=30)
            assert mapping == {"sp0": "rb_0", "sp30": "rb_30"}
            feats = await rb.get_audio_features("rb_0")
            assert feats is not None
            assert feats["danceability"] == 0.82


@pytest.mark.asyncio
async def test_listenbrainz_mbid_tags_and_similarity_endpoints():
    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/acrr-lookup/json").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "index": 0,
                        "recording_mbid": "rec-0",
                        "artist_mbids": ["art-0"],
                    }
                ],
                headers={"X-RateLimit-Remaining": "5", "X-RateLimit-Reset-In": "1"},
            )
        )
        # Index 1 missed acrr-lookup -> falls back to acr-lookup
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/acr-lookup/json").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "index": 0,
                        "recording_mbid": "rec-1",
                        "artist_mbid": "art-1",
                    }
                ],
            )
        )
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/bulk-tag-lookup/json").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "recording_mbid": "rec-0",
                        "tag": "Dream Pop",
                        "count": 10,
                        "source": "recording",
                    },
                    {
                        "recording_mbid": "rec-0",
                        "tag": "ShoEgaZe",
                        "count": 5,
                        "source": "artist",
                    },
                ],
            )
        )
        # similar-recordings returns empty -> falls back to mlhd-similar-recordings
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/similar-recordings/json").mock(
            return_value=httpx.Response(200, json=[])
        )
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/mlhd-similar-recordings/json").mock(
            return_value=httpx.Response(
                200,
                json=[{"recording_mbid": "rec-sim-99", "score": 0.91}],
            )
        )
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/similar-artists/json").mock(
            return_value=httpx.Response(
                200,
                json=[{"artist_mbid": "art-sim-77", "score": 0.84}],
            )
        )

        async with ListenBrainzClient(
            user_agent="TestAgent/0.2.0", token="lb_tok", rps=100.0
        ) as lb:
            mbids = await lb.lookup_mbids_batch(
                [
                    {
                        "artist_credit_name": "Beach House",
                        "recording_name": "Space Song",
                        "release_name": "Depression Cherry",
                    },
                    {
                        "artist_credit_name": "Slowdive",
                        "recording_name": "Alison",
                        "release_name": "Souvlaki",
                    },
                ]
            )
            assert mbids == {
                0: ("rec-0", "art-0"),
                1: ("rec-1", "art-1"),
            }
            tags = await lb.bulk_tag_lookup(["rec-0"])
            tag_map = dict(tags["rec-0"])
            assert tag_map["dream pop"] == pytest.approx(1.0)
            assert tag_map["shoegaze"] == pytest.approx(0.3)

            sim_recs = await lb.get_similar_recordings("rec-0")
            assert sim_recs == [("rec-sim-99", 0.91)]
            sim_arts = await lb.get_similar_artists("art-0")
            assert sim_arts == [("art-sim-77", 0.84)]


@pytest.mark.asyncio
async def test_discogs_rate_limit_header_and_fallback_search():
    with respx.mock(assert_all_called=True) as mock:
        # First call: master search misses -> fallback release search succeeds with low remaining quota
        mock.get(f"{DISCOGS_BASE}/database/search").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0.01"}),
                httpx.Response(200, json={"results": []}),
                httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": 999,
                                "genre": ["Electronic"],
                                "style": ["IDM", "Ambient"],
                                "label": ["Warp Records"],
                            }
                        ]
                    },
                    headers={"X-Discogs-Ratelimit-Remaining": "1"},
                ),
            ]
        )

        async with DiscogsClient(
            token="disc_tok",
            user_agent="TestAgent/0.2.0",
            rpm=55,
            low_quota_sleep_seconds=0.05,
        ) as dc:
            dc._limiter.interval = 0.0  # fast for unit test
            t0 = time.monotonic()
            meta = await dc.search_release(
                artist="Boards of Canada",
                album="Geogaddi",
                track_name="Music Is Math",
            )
            elapsed = time.monotonic() - t0
            assert elapsed >= 0.045
            assert meta is not None
            assert meta.discogs_id == 999
            assert meta.genres == ["Electronic"]
            assert meta.styles == ["IDM", "Ambient"]
            assert meta.label == "Warp Records"


@pytest.mark.asyncio
async def test_musicbrainz_strict_1rps_and_user_agent():
    with respx.mock(assert_all_called=True) as mock:
        r1 = mock.get(f"{MUSICBRAINZ_BASE}/isrc/ISRC1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "recordings": [
                        {
                            "id": "mb-rec-1",
                            "artist-credit": [{"artist": {"id": "mb-art-1"}}],
                            "genres": [{"name": "ambient", "count": 4}],
                        }
                    ]
                },
            )
        )
        mock.get(f"{MUSICBRAINZ_BASE}/isrc/ISRC2").mock(
            return_value=httpx.Response(404)
        )

        async with MusicBrainzClient(
            user_agent="SpotifyClassifier/0.2.0", rps=0.95
        ) as mb:
            t0 = time.monotonic()
            res1 = await mb.lookup_by_isrc("ISRC1")
            res2 = await mb.lookup_by_isrc("ISRC2")
            elapsed = time.monotonic() - t0

        assert r1.calls[0].request.headers["User-Agent"] == "SpotifyClassifier/0.2.0"
        assert res1 is not None
        assert res1.recording_mbid == "mb-rec-1"
        assert res1.artist_mbid == "mb-art-1"
        assert res1.tags == [("ambient", 1.0)]
        assert res2 is None
        assert elapsed >= 1.0


@pytest.mark.asyncio
async def test_enrich_tracks_waterfall_album_dedup_and_idempotent_cache(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    db.init_schema()

    # 3 tracks: tr1 & tr2 share the SAME album (should trigger only 1 Discogs call!)
    # tr3 misses ListenBrainz MBID -> falls back to MusicBrainz ISRC
    db.upsert_tracks(
        [
            {
                "spotify_id": "tr1",
                "name": "Track One (Remastered 2020)",
                "normalized_name": "Track One",
                "artist_id": "a1",
                "artist_name": "Boards of Canada",
                "album_name": "Music Has the Right to Children (Deluxe Edition)",
                "isrc": "GB111111",
            },
            {
                "spotify_id": "tr2",
                "name": "Track Two",
                "normalized_name": "Track Two",
                "artist_id": "a1",
                "artist_name": "Boards of Canada",
                "album_name": "Music Has the Right to Children",
                "isrc": "GB222222",
            },
            {
                "spotify_id": "tr3",
                "name": "Obscure Track",
                "normalized_name": "Obscure Track",
                "artist_id": "a2",
                "artist_name": "Rare Artist",
                "album_name": "Rare EP",
                "isrc": "US333333",
            },
        ]
    )

    cfg = AppConfig(
        database_path=tmp_path / "library.db",
        env=EnvSettings(
            discogs_token="disc_tok",
            app_user_agent="SpotifyClassifier/0.2.0",
        ),
    )

    with respx.mock(assert_all_called=True) as mock:
        # Stage 1: ReccoBeats (maps tr1, tr2; misses tr3)
        mock.get(f"{RECCOBEATS_BASE}/track", params={"ids": "tr1,tr2,tr3"}).mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [
                        {"id": "rb1", "spotifyId": "tr1"},
                        {"id": "rb2", "spotifyId": "tr2"},
                    ]
                },
            )
        )
        mock.get(f"{RECCOBEATS_BASE}/track/rb1/audio-features").mock(
            return_value=httpx.Response(200, json={"energy": 0.6, "tempo": 110.0})
        )
        mock.get(f"{RECCOBEATS_BASE}/track/rb2/audio-features").mock(
            return_value=httpx.Response(200, json={"energy": 0.5, "tempo": 100.0})
        )

        # Stage 2A: ListenBrainz resolves tr1 & tr2, misses tr3
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/acrr-lookup/json").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {"index": 0, "recording_mbid": "rec-1", "artist_mbid": "art-1"},
                    {"index": 1, "recording_mbid": "rec-2", "artist_mbid": "art-1"},
                ],
            )
        )
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/acr-lookup/json").mock(
            return_value=httpx.Response(200, json=[])
        )

        # Stage 2B: MusicBrainz ISRC fallback called ONLY for tr3 (since tr1 & tr2 already resolved)
        mock.get(f"{MUSICBRAINZ_BASE}/isrc/US333333").mock(
            return_value=httpx.Response(
                200,
                json={
                    "recordings": [
                        {
                            "id": "rec-3",
                            "artist-credit": [{"artist": {"id": "art-3"}}],
                            "tags": [{"name": "downtempo", "count": 3}],
                        }
                    ]
                },
            )
        )

        # Stage 3: ListenBrainz bulk tags + similarity
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/bulk-tag-lookup/json").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {"recording_mbid": "rec-1", "tag": "idm", "count": 10},
                    {"recording_mbid": "rec-2", "tag": "ambient", "count": 8},
                ],
            )
        )
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/similar-recordings/json").mock(
            return_value=httpx.Response(
                200, json=[{"recording_mbid": "rec-sim", "score": 0.85}]
            )
        )
        mock.post(f"{LISTENBRAINZ_LABS_BASE}/similar-artists/json").mock(
            return_value=httpx.Response(
                200, json=[{"artist_mbid": "art-sim", "score": 0.75}]
            )
        )

        # Stage 4: Discogs — called ONLY ONCE for tr1+tr2 (same album) and once for tr3 = 2 calls total!
        discogs_route = mock.get(f"{DISCOGS_BASE}/database/search").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": 101,
                                "genre": ["Electronic"],
                                "style": ["IDM"],
                                "label": ["Warp Records"],
                            }
                        ]
                    },
                ),
                httpx.Response(200, json={"results": []}),
                httpx.Response(200, json={"results": []}),
            ]
        )

        async with (
            ReccoBeatsClient(rps=100.0) as rb,
            ListenBrainzClient(user_agent="Test/0.2.0", rps=100.0) as lb,
            MusicBrainzClient(user_agent="Test/0.2.0", rps=0.95) as mb,
            DiscogsClient(token="disc_tok", user_agent="Test/0.2.0", rpm=55) as dc,
        ):
            dc._limiter.interval = 0.0
            stats1 = await enrich_tracks(cfg, db, rb, lb, mb, dc)
            assert stats1["reccobeats_found"] == 2
            assert stats1["reccobeats_missed"] == 1
            assert stats1["listenbrainz_mbid_found"] == 2
            assert stats1["listenbrainz_mbid_missed"] == 1
            assert stats1["musicbrainz_found"] == 1
            assert stats1["listenbrainz_tags_found"] == 2
            assert stats1["discogs_found"] == 2
            assert stats1["discogs_missed"] == 1
            # 1 master search for Boards of Canada (shared by tr1 & tr2) + 1 master & 1 track fallback for tr3 = 3 HTTP calls
            assert len(discogs_route.calls) == 3
            assert stats1["discogs_api_calls"] == 2

            # Second run hits SQLite positive & negative caches and makes ZERO HTTP calls!
            stats2 = await enrich_tracks(cfg, db, rb, lb, mb, dc)
            assert all(v == 0 for v in stats2.values())

    with db.session() as conn:
        tr1 = conn.execute("SELECT * FROM tracks WHERE spotify_id='tr1'").fetchone()
        tr2 = conn.execute("SELECT * FROM tracks WHERE spotify_id='tr2'").fetchone()
        tr3 = conn.execute("SELECT * FROM tracks WHERE spotify_id='tr3'").fetchone()
        assert tr1["record_label"] == "Warp Records"
        assert tr2["record_label"] == "Warp Records"
        assert tr3["recording_mbid"] == "rec-3"

        tr2_styles = conn.execute(
            "SELECT tag, weight FROM track_tags WHERE spotify_id='tr2' AND source='discogs_style'"
        ).fetchall()
        assert [(r["tag"], r["weight"]) for r in tr2_styles] == [("idm", 1.0)]

        tr2_genres = conn.execute(
            "SELECT tag, weight FROM track_tags WHERE spotify_id='tr2' AND source='discogs_genre'"
        ).fetchall()
        assert [(r["tag"], r["weight"]) for r in tr2_genres] == [("electronic", 0.7)]

        assert (
            conn.execute("SELECT COUNT(*) FROM similar_recordings").fetchone()[0] >= 1
        )
        assert conn.execute("SELECT COUNT(*) FROM similar_artists").fetchone()[0] >= 1
