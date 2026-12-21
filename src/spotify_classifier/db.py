"""SQLite database schema initialization and repository helpers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tracks (
    spotify_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    artist_id TEXT NOT NULL,
    artist_name TEXT NOT NULL,
    album_name TEXT,
    release_year INTEGER,
    duration_ms INTEGER,
    isrc TEXT,
    is_liked INTEGER NOT NULL DEFAULT 0,
    added_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playlists (
    playlist_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    is_target INTEGER NOT NULL DEFAULT 0,
    snapshot_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playlist_tracks (
    playlist_id TEXT NOT NULL,
    spotify_id TEXT NOT NULL,
    added_at TEXT,
    PRIMARY KEY (playlist_id, spotify_id),
    FOREIGN KEY (playlist_id) REFERENCES playlists(playlist_id),
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS audio_features (
    spotify_id TEXT PRIMARY KEY,
    reccobeats_id TEXT,
    acousticness REAL,
    danceability REAL,
    energy REAL,
    instrumentalness REAL,
    liveness REAL,
    loudness REAL,
    speechiness REAL,
    tempo REAL,
    valence REAL,
    fetched_at TEXT NOT NULL,
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS track_tags (
    spotify_id TEXT NOT NULL,
    source TEXT NOT NULL,
    tag TEXT NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY (spotify_id, source, tag),
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS similar_tracks (
    spotify_id TEXT NOT NULL,
    similar_artist TEXT NOT NULL,
    similar_name TEXT NOT NULL,
    match_score REAL NOT NULL,
    PRIMARY KEY (spotify_id, similar_artist, similar_name)
);

CREATE TABLE IF NOT EXISTS enrichment_status (
    spotify_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    last_attempt_at TEXT NOT NULL,
    PRIMARY KEY (spotify_id, provider)
);

CREATE TABLE IF NOT EXISTS predictions (
    run_id TEXT NOT NULL,
    spotify_id TEXT NOT NULL,
    playlist_id TEXT NOT NULL,
    probability REAL NOT NULL,
    bucket TEXT NOT NULL,
    explanation_json TEXT,
    user_decision TEXT DEFAULT 'pending',
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, spotify_id, playlist_id)
);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """SQLite repository for Spotify Classifier."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if str(self.db_path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_tracks(self, tracks: list[dict[str, Any]]) -> None:
        if not tracks:
            return
        now = utc_now_iso()
        rows = [
            {
                "spotify_id": t["spotify_id"],
                "name": t["name"],
                "normalized_name": t["normalized_name"],
                "artist_id": t["artist_id"],
                "artist_name": t["artist_name"],
                "album_name": t.get("album_name"),
                "release_year": t.get("release_year"),
                "duration_ms": t.get("duration_ms"),
                "isrc": t.get("isrc"),
                "is_liked": int(t.get("is_liked", 0)),
                "added_at": t.get("added_at"),
                "updated_at": t.get("updated_at", now),
            }
            for t in tracks
        ]
        sql = """
        INSERT INTO tracks (
            spotify_id, name, normalized_name, artist_id, artist_name,
            album_name, release_year, duration_ms, isrc, is_liked, added_at, updated_at
        ) VALUES (
            :spotify_id, :name, :normalized_name, :artist_id, :artist_name,
            :album_name, :release_year, :duration_ms, :isrc, :is_liked, :added_at, :updated_at
        )
        ON CONFLICT(spotify_id) DO UPDATE SET
            name = excluded.name,
            normalized_name = excluded.normalized_name,
            artist_id = excluded.artist_id,
            artist_name = excluded.artist_name,
            album_name = COALESCE(excluded.album_name, tracks.album_name),
            release_year = COALESCE(excluded.release_year, tracks.release_year),
            duration_ms = COALESCE(excluded.duration_ms, tracks.duration_ms),
            isrc = COALESCE(excluded.isrc, tracks.isrc),
            is_liked = MAX(tracks.is_liked, excluded.is_liked),
            added_at = COALESCE(tracks.added_at, excluded.added_at),
            updated_at = excluded.updated_at;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def upsert_playlists(self, playlists: list[dict[str, Any]]) -> None:
        if not playlists:
            return
        now = utc_now_iso()
        rows = [
            {
                "playlist_id": p["playlist_id"],
                "name": p["name"],
                "description": p.get("description"),
                "is_target": int(p.get("is_target", 0)),
                "snapshot_id": p.get("snapshot_id"),
                "updated_at": p.get("updated_at", now),
            }
            for p in playlists
        ]
        sql = """
        INSERT INTO playlists (
            playlist_id, name, description, is_target, snapshot_id, updated_at
        ) VALUES (
            :playlist_id, :name, :description, :is_target, :snapshot_id, :updated_at
        )
        ON CONFLICT(playlist_id) DO UPDATE SET
            name = excluded.name,
            description = excluded.description,
            is_target = excluded.is_target,
            snapshot_id = excluded.snapshot_id,
            updated_at = excluded.updated_at;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def set_target_playlists(self, target_ids: list[str]) -> None:
        with self.session() as conn:
            conn.execute("UPDATE playlists SET is_target = 0;")
            if target_ids:
                placeholders = ",".join("?" for _ in target_ids)
                conn.execute(
                    f"UPDATE playlists SET is_target = 1 WHERE playlist_id IN ({placeholders});",
                    target_ids,
                )

    def upsert_playlist_tracks(
        self, playlist_id: str, items: list[dict[str, Any]]
    ) -> None:
        if not items:
            return
        rows = [
            {
                "playlist_id": playlist_id,
                "spotify_id": item["spotify_id"],
                "added_at": item.get("added_at"),
            }
            for item in items
        ]
        sql = """
        INSERT INTO playlist_tracks (playlist_id, spotify_id, added_at)
        VALUES (:playlist_id, :spotify_id, :added_at)
        ON CONFLICT(playlist_id, spotify_id) DO UPDATE SET
            added_at = COALESCE(excluded.added_at, playlist_tracks.added_at);
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def upsert_audio_features(self, features: list[dict[str, Any]]) -> None:
        if not features:
            return
        now = utc_now_iso()
        rows = [
            {
                "spotify_id": f["spotify_id"],
                "reccobeats_id": f.get("reccobeats_id"),
                "acousticness": f.get("acousticness"),
                "danceability": f.get("danceability"),
                "energy": f.get("energy"),
                "instrumentalness": f.get("instrumentalness"),
                "liveness": f.get("liveness"),
                "loudness": f.get("loudness"),
                "speechiness": f.get("speechiness"),
                "tempo": f.get("tempo"),
                "valence": f.get("valence"),
                "fetched_at": f.get("fetched_at", now),
            }
            for f in features
        ]
        sql = """
        INSERT INTO audio_features (
            spotify_id, reccobeats_id, acousticness, danceability, energy,
            instrumentalness, liveness, loudness, speechiness, tempo, valence, fetched_at
        ) VALUES (
            :spotify_id, :reccobeats_id, :acousticness, :danceability, :energy,
            :instrumentalness, :liveness, :loudness, :speechiness, :tempo, :valence, :fetched_at
        )
        ON CONFLICT(spotify_id) DO UPDATE SET
            reccobeats_id = excluded.reccobeats_id,
            acousticness = excluded.acousticness,
            danceability = excluded.danceability,
            energy = excluded.energy,
            instrumentalness = excluded.instrumentalness,
            liveness = excluded.liveness,
            loudness = excluded.loudness,
            speechiness = excluded.speechiness,
            tempo = excluded.tempo,
            valence = excluded.valence,
            fetched_at = excluded.fetched_at;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def upsert_track_tags(
        self, spotify_id: str, source: str, tags: list[tuple[str, float]]
    ) -> None:
        if not tags:
            return
        rows = [
            {
                "spotify_id": spotify_id,
                "source": source,
                "tag": tag,
                "weight": float(weight),
            }
            for tag, weight in tags
        ]
        sql = """
        INSERT INTO track_tags (spotify_id, source, tag, weight)
        VALUES (:spotify_id, :source, :tag, :weight)
        ON CONFLICT(spotify_id, source, tag) DO UPDATE SET
            weight = excluded.weight;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def upsert_similar_tracks(
        self, spotify_id: str, similar: list[dict[str, Any]]
    ) -> None:
        if not similar:
            return
        rows = [
            {
                "spotify_id": spotify_id,
                "similar_artist": s["similar_artist"],
                "similar_name": s["similar_name"],
                "match_score": float(s["match_score"]),
            }
            for s in similar
        ]
        sql = """
        INSERT INTO similar_tracks (spotify_id, similar_artist, similar_name, match_score)
        VALUES (:spotify_id, :similar_artist, :similar_name, :match_score)
        ON CONFLICT(spotify_id, similar_artist, similar_name) DO UPDATE SET
            match_score = excluded.match_score;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def upsert_enrichment_status(
        self,
        spotify_id: str,
        provider: str,
        status: str,
        last_attempt_at: str | None = None,
    ) -> None:
        ts = last_attempt_at or utc_now_iso()
        sql = """
        INSERT INTO enrichment_status (spotify_id, provider, status, last_attempt_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(spotify_id, provider) DO UPDATE SET
            status = excluded.status,
            last_attempt_at = excluded.last_attempt_at;
        """
        with self.session() as conn:
            conn.execute(sql, (spotify_id, provider, status, ts))

    def get_tracks_needing_enrichment(
        self,
        provider: str,
        negative_cache_ttl_days: int = 30,
        retry_errors: bool = False,
    ) -> list[sqlite3.Row]:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=negative_cache_ttl_days)
        ).isoformat()
        with self.session() as conn:
            if retry_errors:
                sql = """
                SELECT t.*
                FROM tracks t
                LEFT JOIN enrichment_status es
                    ON t.spotify_id = es.spotify_id AND es.provider = ?
                WHERE es.status IS NULL
                   OR es.status = 'error'
                   OR (es.status = 'not_found' AND es.last_attempt_at < ?);
                """
            else:
                sql = """
                SELECT t.*
                FROM tracks t
                LEFT JOIN enrichment_status es
                    ON t.spotify_id = es.spotify_id AND es.provider = ?
                WHERE es.status IS NULL
                   OR (es.status = 'not_found' AND es.last_attempt_at < ?);
                """
            return conn.execute(sql, (provider, cutoff)).fetchall()

    def get_playlists(self) -> list[sqlite3.Row]:
        with self.session() as conn:
            return conn.execute(
                """
                SELECT p.*, COUNT(pt.spotify_id) AS track_count
                FROM playlists p
                LEFT JOIN playlist_tracks pt ON p.playlist_id = pt.playlist_id
                GROUP BY p.playlist_id
                ORDER BY p.name COLLATE NOCASE;
                """
            ).fetchall()

    def upsert_predictions(self, predictions: list[dict[str, Any]]) -> None:
        if not predictions:
            return
        now = utc_now_iso()
        rows = [
            {
                "run_id": p["run_id"],
                "spotify_id": p["spotify_id"],
                "playlist_id": p["playlist_id"],
                "probability": float(p["probability"]),
                "bucket": p["bucket"],
                "explanation_json": (
                    json.dumps(p["explanation_json"])
                    if isinstance(p.get("explanation_json"), dict)
                    else p.get("explanation_json")
                ),
                "user_decision": p.get("user_decision", "pending"),
                "created_at": p.get("created_at", now),
            }
            for p in predictions
        ]
        sql = """
        INSERT INTO predictions (
            run_id, spotify_id, playlist_id, probability, bucket,
            explanation_json, user_decision, created_at
        ) VALUES (
            :run_id, :spotify_id, :playlist_id, :probability, :bucket,
            :explanation_json, :user_decision, :created_at
        )
        ON CONFLICT(run_id, spotify_id, playlist_id) DO UPDATE SET
            probability = excluded.probability,
            bucket = excluded.bucket,
            explanation_json = excluded.explanation_json,
            user_decision = excluded.user_decision,
            created_at = excluded.created_at;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def get_latest_run_id(self) -> str | None:
        with self.session() as conn:
            row = conn.execute(
                "SELECT run_id FROM predictions ORDER BY created_at DESC LIMIT 1;"
            ).fetchone()
            return row["run_id"] if row else None

    def get_predictions(
        self,
        run_id: str | None = None,
        buckets: list[str] | None = None,
        decisions: list[str] | None = None,
    ) -> list[sqlite3.Row]:
        target_run = run_id or self.get_latest_run_id()
        if not target_run:
            return []
        clauses = ["pr.run_id = ?"]
        params: list[Any] = [target_run]
        if buckets:
            ph = ",".join("?" for _ in buckets)
            clauses.append(f"pr.bucket IN ({ph})")
            params.extend(buckets)
        if decisions:
            ph = ",".join("?" for _ in decisions)
            clauses.append(f"pr.user_decision IN ({ph})")
            params.extend(decisions)
        where = " AND ".join(clauses)
        sql = f"""
        SELECT pr.*, t.name AS track_name, t.artist_name, p.name AS playlist_name
        FROM predictions pr
        JOIN tracks t ON pr.spotify_id = t.spotify_id
        JOIN playlists p ON pr.playlist_id = p.playlist_id
        WHERE {where}
        ORDER BY pr.probability DESC;
        """
        with self.session() as conn:
            return conn.execute(sql, params).fetchall()

    def update_prediction_decision(
        self, run_id: str, spotify_id: str, playlist_id: str, decision: str
    ) -> None:
        with self.session() as conn:
            conn.execute(
                """
                UPDATE predictions
                SET user_decision = ?
                WHERE run_id = ? AND spotify_id = ? AND playlist_id = ?;
                """,
                (decision, run_id, spotify_id, playlist_id),
            )
