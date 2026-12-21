"""Tests for SQLite schema, idempotent upserts, and config loading."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from spotify_classifier.config import load_config
from spotify_classifier.db import Database


def test_config_loads_defaults(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
database_path: "data/test.db"
playlists:
  target_ids: ["pl1", "pl2"]
  min_tracks_for_training: 15
""",
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, env_file=None)
    assert cfg.database_path == Path("data/test.db")
    assert cfg.playlists.target_ids == ["pl1", "pl2"]
    assert cfg.playlists.min_tracks_for_training == 15
    assert cfg.rate_limits.musicbrainz_rps == 1.0


def test_schema_creation_and_idempotent_upserts(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    db.init_schema()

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
        "is_liked": 1,
        "added_at": "2026-01-01T00:00:00Z",
    }
    db.upsert_tracks([track])
    # Upsert again with is_liked=0 should preserve is_liked=1 via MAX()
    db.upsert_tracks([{**track, "is_liked": 0, "album_name": None}])

    db.upsert_playlists(
        [
            {
                "playlist_id": "pl1",
                "name": "Chill",
                "description": "Chill vibes",
                "is_target": 1,
                "snapshot_id": "snap1",
            }
        ]
    )
    db.upsert_playlist_tracks("pl1", [{"spotify_id": "tr1", "added_at": "2026-01-02"}])
    db.upsert_playlist_tracks("pl1", [{"spotify_id": "tr1", "added_at": "2026-01-02"}])

    with db.session() as conn:
        tracks = conn.execute("SELECT * FROM tracks").fetchall()
        assert len(tracks) == 1
        assert tracks[0]["is_liked"] == 1
        assert tracks[0]["album_name"] == "Album One"

        pt = conn.execute("SELECT * FROM playlist_tracks").fetchall()
        assert len(pt) == 1

    playlists = db.get_playlists()
    assert len(playlists) == 1
    assert playlists[0]["track_count"] == 1


def test_negative_cache_filtering(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    db.init_schema()
    db.upsert_tracks(
        [
            {
                "spotify_id": "tr_new",
                "name": "New",
                "normalized_name": "New",
                "artist_id": "ar1",
                "artist_name": "Artist",
            },
            {
                "spotify_id": "tr_recent_miss",
                "name": "Miss",
                "normalized_name": "Miss",
                "artist_id": "ar1",
                "artist_name": "Artist",
            },
            {
                "spotify_id": "tr_old_miss",
                "name": "Old Miss",
                "normalized_name": "Old Miss",
                "artist_id": "ar1",
                "artist_name": "Artist",
            },
            {
                "spotify_id": "tr_err",
                "name": "Err",
                "normalized_name": "Err",
                "artist_id": "ar1",
                "artist_name": "Artist",
            },
        ]
    )
    now = datetime.now(timezone.utc)
    db.upsert_enrichment_status(
        "tr_recent_miss", "lastfm", "not_found", (now - timedelta(days=5)).isoformat()
    )
    db.upsert_enrichment_status(
        "tr_old_miss", "lastfm", "not_found", (now - timedelta(days=45)).isoformat()
    )
    db.upsert_enrichment_status(
        "tr_err", "lastfm", "error", (now - timedelta(days=1)).isoformat()
    )

    needing = db.get_tracks_needing_enrichment("lastfm", negative_cache_ttl_days=30)
    ids = {r["spotify_id"] for r in needing}
    assert ids == {"tr_new", "tr_old_miss"}

    needing_retry = db.get_tracks_needing_enrichment(
        "lastfm", negative_cache_ttl_days=30, retry_errors=True
    )
    ids_retry = {r["spotify_id"] for r in needing_retry}
    assert ids_retry == {"tr_new", "tr_old_miss", "tr_err"}
