"""Tests for SQLite schema, idempotent upserts, and negative caching."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from spotify_classifier.db import Database


def test_schema_creates_all_v2_tables_and_idempotent_upserts(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    db.init_schema()

    with db.session() as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }

    expected_tables = {
        "tracks",
        "playlists",
        "playlist_tracks",
        "audio_features",
        "track_tags",
        "similar_recordings",
        "similar_artists",
        "discogs_album_cache",
        "enrichment_status",
        "predictions",
    }
    assert expected_tables.issubset(tables)

    track = {
        "spotify_id": "tr1",
        "name": "Track One (Remastered 2020)",
        "normalized_name": "Track One",
        "artist_id": "ar1",
        "artist_name": "Artist One",
        "album_name": "Album One",
        "release_year": 2020,
        "duration_ms": 210000,
        "isrc": "USRC17607839",
        "recording_mbid": "rec-mbid-1",
        "artist_mbid": "art-mbid-1",
        "record_label": "Warp Records",
        "is_liked": 1,
        "added_at": "2026-01-01T00:00:00Z",
    }
    db.upsert_tracks([track])
    # Re-upserting with nulls/is_liked=0 preserves existing metadata and is_liked=1
    db.upsert_tracks(
        [
            {
                "spotify_id": "tr1",
                "name": "Track One (Remastered 2020)",
                "normalized_name": "Track One",
                "artist_id": "ar1",
                "artist_name": "Artist One",
                "is_liked": 0,
            }
        ]
    )

    db.upsert_playlists(
        [
            {
                "playlist_id": "pl1",
                "name": "Electronic",
                "description": "Synths",
                "is_target": 1,
                "snapshot_id": "snap1",
            }
        ]
    )
    db.upsert_playlist_tracks("pl1", [{"spotify_id": "tr1", "added_at": "2026-01-02"}])
    db.upsert_playlist_tracks("pl1", [{"spotify_id": "tr1", "added_at": "2026-01-02"}])

    db.upsert_track_tags("tr1", "discogs_style", [("style:synthwave", 1.0)])
    db.upsert_track_tags("tr1", "discogs_style", [("style:synthwave", 0.9)])

    db.upsert_similar_recordings("rec-mbid-1", [("rec-mbid-2", 0.88)])
    db.upsert_similar_artists("art-mbid-1", [("art-mbid-2", 0.77)])

    with db.session() as conn:
        row = conn.execute("SELECT * FROM tracks WHERE spotify_id='tr1'").fetchone()
        assert row["is_liked"] == 1
        assert row["album_name"] == "Album One"
        assert row["recording_mbid"] == "rec-mbid-1"
        assert row["record_label"] == "Warp Records"
        assert conn.execute("SELECT COUNT(*) FROM playlist_tracks").fetchone()[0] == 1
        tag_row = conn.execute("SELECT weight FROM track_tags WHERE spotify_id='tr1'").fetchone()
        assert tag_row["weight"] == 0.9


def test_discogs_album_cache_and_negative_ttl(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    db.init_schema()
    now = datetime.now(timezone.utc)

    db.upsert_discogs_album_cache(
        artist_norm="boards of canada",
        album_norm="music has the right to children",
        discogs_id=12345,
        genres=["Electronic"],
        styles=["IDM", "Ambient"],
        label="Warp Records",
        status="found",
        fetched_at=now.isoformat(),
    )
    hit = db.get_discogs_album_cache("boards of canada", "music has the right to children")
    assert hit is not None
    assert hit["discogs_id"] == 12345
    assert json.loads(hit["styles_json"]) == ["IDM", "Ambient"]

    # Recent not_found stays cached; expired not_found returns None
    db.upsert_discogs_album_cache(
        artist_norm="unknown",
        album_norm="recent",
        discogs_id=None,
        genres=[],
        styles=[],
        label=None,
        status="not_found",
        fetched_at=(now - timedelta(days=5)).isoformat(),
    )
    db.upsert_discogs_album_cache(
        artist_norm="unknown",
        album_norm="expired",
        discogs_id=None,
        genres=[],
        styles=[],
        label=None,
        status="not_found",
        fetched_at=(now - timedelta(days=45)).isoformat(),
    )
    assert db.get_discogs_album_cache("unknown", "recent", negative_cache_ttl_days=30) is not None
    assert db.get_discogs_album_cache("unknown", "expired", negative_cache_ttl_days=30) is None


def test_enrichment_negative_cache_and_retry_errors(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    db.init_schema()
    db.upsert_tracks(
        [
            {"spotify_id": "tr_new", "name": "New", "normalized_name": "New", "artist_id": "a", "artist_name": "A"},
            {"spotify_id": "tr_miss_recent", "name": "Miss1", "normalized_name": "Miss1", "artist_id": "a", "artist_name": "A"},
            {"spotify_id": "tr_miss_old", "name": "Miss2", "normalized_name": "Miss2", "artist_id": "a", "artist_name": "A"},
            {"spotify_id": "tr_err", "name": "Err", "normalized_name": "Err", "artist_id": "a", "artist_name": "A"},
        ]
    )
    now = datetime.now(timezone.utc)
    db.upsert_enrichment_status("tr_miss_recent", "discogs", "not_found", (now - timedelta(days=5)).isoformat())
    db.upsert_enrichment_status("tr_miss_old", "discogs", "not_found", (now - timedelta(days=40)).isoformat())
    db.upsert_enrichment_status("tr_err", "discogs", "error", (now - timedelta(days=1)).isoformat())

    ids = {r["spotify_id"] for r in db.get_tracks_needing_enrichment("discogs", negative_cache_ttl_days=30)}
    assert ids == {"tr_new", "tr_miss_old"}

    ids_retry = {
        r["spotify_id"]
        for r in db.get_tracks_needing_enrichment("discogs", negative_cache_ttl_days=30, retry_errors=True)
    }
    assert ids_retry == {"tr_new", "tr_miss_old", "tr_err"}
