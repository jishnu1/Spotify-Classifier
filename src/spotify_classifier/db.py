"""SQLite database schema initialization and repository helpers."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tracks (
    spotify_id      TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    artist_id       TEXT NOT NULL,
    artist_name     TEXT NOT NULL,
    album_name      TEXT,
    release_year    INTEGER,
    duration_ms     INTEGER,
    isrc            TEXT,
    recording_mbid  TEXT,
    artist_mbid     TEXT,
    record_label    TEXT,
    is_liked        INTEGER NOT NULL DEFAULT 0,
    added_at        TEXT,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playlists (
    playlist_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    description TEXT,
    is_target   INTEGER NOT NULL DEFAULT 0,
    snapshot_id TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playlist_tracks (
    playlist_id TEXT NOT NULL,
    spotify_id  TEXT NOT NULL,
    added_at    TEXT,
    PRIMARY KEY (playlist_id, spotify_id),
    FOREIGN KEY (playlist_id) REFERENCES playlists(playlist_id),
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS audio_features (
    spotify_id       TEXT PRIMARY KEY,
    reccobeats_id    TEXT,
    acousticness     REAL,
    danceability     REAL,
    energy           REAL,
    instrumentalness REAL,
    liveness         REAL,
    loudness         REAL,
    speechiness      REAL,
    tempo            REAL,
    valence          REAL,
    fetched_at       TEXT NOT NULL,
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS track_tags (
    spotify_id TEXT NOT NULL,
    source     TEXT NOT NULL, -- 'lb_bulk_tag' | 'mb_isrc' | 'discogs_genre' | 'discogs_style'
    tag        TEXT NOT NULL,
    weight     REAL NOT NULL, -- Normalized 0.0 to 1.0
    PRIMARY KEY (spotify_id, source, tag),
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS similar_recordings (
    recording_mbid         TEXT NOT NULL,
    similar_recording_mbid TEXT NOT NULL,
    score                  REAL NOT NULL,
    PRIMARY KEY (recording_mbid, similar_recording_mbid)
);

CREATE TABLE IF NOT EXISTS similar_artists (
    artist_mbid         TEXT NOT NULL,
    similar_artist_mbid TEXT NOT NULL,
    score               REAL NOT NULL,
    PRIMARY KEY (artist_mbid, similar_artist_mbid)
);

CREATE TABLE IF NOT EXISTS discogs_album_cache (
    artist_norm TEXT NOT NULL,
    album_norm  TEXT NOT NULL,
    discogs_id  INTEGER,
    genres_json TEXT,
    styles_json TEXT,
    label       TEXT,
    status      TEXT NOT NULL, -- 'found' | 'not_found'
    fetched_at  TEXT NOT NULL,
    PRIMARY KEY (artist_norm, album_norm)
);

CREATE TABLE IF NOT EXISTS enrichment_status (
    spotify_id      TEXT NOT NULL,
    provider        TEXT NOT NULL,
    status          TEXT NOT NULL, -- 'found' | 'not_found' | 'error'
    last_attempt_at TEXT NOT NULL,
    PRIMARY KEY (spotify_id, provider)
);

CREATE TABLE IF NOT EXISTS predictions (
    run_id           TEXT NOT NULL,
    spotify_id       TEXT NOT NULL,
    playlist_id      TEXT NOT NULL,
    probability      REAL NOT NULL,
    bucket           TEXT NOT NULL, -- 'auto' | 'review' | 'low'
    explanation_json TEXT,
    user_decision    TEXT DEFAULT 'pending', -- 'pending' | 'approved' | 'rejected' | 'applied'
    created_at       TEXT NOT NULL,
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
                "recording_mbid": t.get("recording_mbid"),
                "artist_mbid": t.get("artist_mbid"),
                "record_label": t.get("record_label"),
                "is_liked": int(t.get("is_liked", 0)),
                "added_at": t.get("added_at"),
                "updated_at": t.get("updated_at", now),
            }
            for t in tracks
        ]
        sql = """
        INSERT INTO tracks (
            spotify_id, name, normalized_name, artist_id, artist_name,
            album_name, release_year, duration_ms, isrc,
            recording_mbid, artist_mbid, record_label,
            is_liked, added_at, updated_at
        ) VALUES (
            :spotify_id, :name, :normalized_name, :artist_id, :artist_name,
            :album_name, :release_year, :duration_ms, :isrc,
            :recording_mbid, :artist_mbid, :record_label,
            :is_liked, :added_at, :updated_at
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
            recording_mbid = COALESCE(excluded.recording_mbid, tracks.recording_mbid),
            artist_mbid = COALESCE(excluded.artist_mbid, tracks.artist_mbid),
            record_label = COALESCE(excluded.record_label, tracks.record_label),
            is_liked = MAX(tracks.is_liked, excluded.is_liked),
            added_at = COALESCE(tracks.added_at, excluded.added_at),
            updated_at = excluded.updated_at;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def update_track_mbids(
        self,
        spotify_id: str,
        recording_mbid: str | None,
        artist_mbid: str | None = None,
    ) -> None:
        with self.session() as conn:
            conn.execute(
                """
                UPDATE tracks
                SET recording_mbid = COALESCE(?, recording_mbid),
                    artist_mbid = COALESCE(?, artist_mbid),
                    updated_at = ?
                WHERE spotify_id = ?;
                """,
                (recording_mbid, artist_mbid, utc_now_iso(), spotify_id),
            )

    def update_track_label(self, spotify_id: str, record_label: str | None) -> None:
        if not record_label:
            return
        with self.session() as conn:
            conn.execute(
                """
                UPDATE tracks
                SET record_label = ?,
                    updated_at = ?
                WHERE spotify_id = ?;
                """,
                (record_label, utc_now_iso(), spotify_id),
            )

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

    def upsert_similar_recordings(
        self, recording_mbid: str, items: list[tuple[str, float]]
    ) -> None:
        if not items:
            return
        rows = [
            {
                "recording_mbid": recording_mbid,
                "similar_recording_mbid": sim_mbid,
                "score": float(score),
            }
            for sim_mbid, score in items
        ]
        sql = """
        INSERT INTO similar_recordings (recording_mbid, similar_recording_mbid, score)
        VALUES (:recording_mbid, :similar_recording_mbid, :score)
        ON CONFLICT(recording_mbid, similar_recording_mbid) DO UPDATE SET
            score = excluded.score;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def upsert_similar_artists(
        self, artist_mbid: str, items: list[tuple[str, float]]
    ) -> None:
        if not items:
            return
        rows = [
            {
                "artist_mbid": artist_mbid,
                "similar_artist_mbid": sim_mbid,
                "score": float(score),
            }
            for sim_mbid, score in items
        ]
        sql = """
        INSERT INTO similar_artists (artist_mbid, similar_artist_mbid, score)
        VALUES (:artist_mbid, :similar_artist_mbid, :score)
        ON CONFLICT(artist_mbid, similar_artist_mbid) DO UPDATE SET
            score = excluded.score;
        """
        with self.session() as conn:
            conn.executemany(sql, rows)

    def has_similar_recording(self, recording_mbid: str) -> bool:
        with self.session() as conn:
            row = conn.execute(
                "SELECT 1 FROM similar_recordings WHERE recording_mbid = ? LIMIT 1",
                (recording_mbid,),
            ).fetchone()
            return row is not None

    def has_similar_artist(self, artist_mbid: str) -> bool:
        with self.session() as conn:
            row = conn.execute(
                "SELECT 1 FROM similar_artists WHERE artist_mbid = ? LIMIT 1",
                (artist_mbid,),
            ).fetchone()
            return row is not None

    def get_discogs_album_cache(
        self,
        artist_norm: str,
        album_norm: str,
        negative_cache_ttl_days: int = 30,
    ) -> sqlite3.Row | None:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=negative_cache_ttl_days)
        ).isoformat()
        with self.session() as conn:
            row = conn.execute(
                """
                SELECT * FROM discogs_album_cache
                WHERE artist_norm = ? AND album_norm = ?;
                """,
                (artist_norm, album_norm),
            ).fetchone()
        if row is None:
            return None
        if row["status"] == "not_found" and row["fetched_at"] < cutoff:
            return None
        return row

    def upsert_discogs_album_cache(
        self,
        artist_norm: str,
        album_norm: str,
        discogs_id: int | None,
        genres: list[str],
        styles: list[str],
        label: str | None,
        status: str,
        fetched_at: str | None = None,
    ) -> None:
        ts = fetched_at or utc_now_iso()
        sql = """
        INSERT INTO discogs_album_cache (
            artist_norm, album_norm, discogs_id, genres_json, styles_json,
            label, status, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(artist_norm, album_norm) DO UPDATE SET
            discogs_id = excluded.discogs_id,
            genres_json = excluded.genres_json,
            styles_json = excluded.styles_json,
            label = excluded.label,
            status = excluded.status,
            fetched_at = excluded.fetched_at;
        """
        with self.session() as conn:
            conn.execute(
                sql,
                (
                    artist_norm,
                    album_norm,
                    discogs_id,
                    json.dumps(genres),
                    json.dumps(styles),
                    label,
                    status,
                    ts,
                ),
            )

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

    def get_playlist_track_ids(self, playlist_id: str) -> set[str]:
        """Return set of spotify_ids already present in a playlist."""
        with self.session() as conn:
            rows = conn.execute(
                "SELECT spotify_id FROM playlist_tracks WHERE playlist_id = ?;",
                (playlist_id,),
            ).fetchall()
        return {str(r["spotify_id"]) for r in rows}

    def get_acceptance_stats(
        self, run_id: str | None = None, all_runs: bool = False
    ) -> dict[str, Any]:
        """Return decision counts and acceptance rate for a run or across all runs."""
        counts: dict[str, Any] = {
            "pending": 0,
            "approved": 0,
            "rejected": 0,
            "applied": 0,
            "reviewed": 0,
            "acceptance_rate": None,
        }
        with self.session() as conn:
            if all_runs:
                rows = conn.execute(
                    """
                    SELECT user_decision, COUNT(*) AS cnt
                    FROM predictions
                    GROUP BY user_decision;
                    """
                ).fetchall()
            else:
                target_run = run_id or self.get_latest_run_id()
                if not target_run:
                    return counts
                rows = conn.execute(
                    """
                    SELECT user_decision, COUNT(*) AS cnt
                    FROM predictions
                    WHERE run_id = ?
                    GROUP BY user_decision;
                    """,
                    (target_run,),
                ).fetchall()

        for r in rows:
            counts[r["user_decision"]] = int(r["cnt"])
        accepted = counts["approved"] + counts["applied"]
        reviewed = accepted + counts["rejected"]
        counts["reviewed"] = reviewed
        counts["acceptance_rate"] = (
            round(accepted / reviewed, 4) if reviewed > 0 else None
        )
        return counts

    def get_review_stats_by_playlist(
        self, run_id: str | None = None, all_runs: bool = False
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Return per-playlist decision counts split by bucket (auto/review) for a run or all runs."""
        with self.session() as conn:
            if all_runs:
                label = "all runs"
                rows = conn.execute(
                    """
                    SELECT pr.playlist_id,
                           COALESCE(p.name, pr.playlist_id) AS playlist_name,
                           pr.bucket,
                           pr.user_decision,
                           COUNT(*) AS cnt
                    FROM predictions pr
                    LEFT JOIN playlists p ON pr.playlist_id = p.playlist_id
                    GROUP BY pr.playlist_id, playlist_name, pr.bucket, pr.user_decision
                    ORDER BY playlist_name COLLATE NOCASE;
                    """
                ).fetchall()
            else:
                target_run = run_id or self.get_latest_run_id()
                if not target_run:
                    return None, []
                label = target_run
                rows = conn.execute(
                    """
                    SELECT pr.playlist_id,
                           COALESCE(p.name, pr.playlist_id) AS playlist_name,
                           pr.bucket,
                           pr.user_decision,
                           COUNT(*) AS cnt
                    FROM predictions pr
                    LEFT JOIN playlists p ON pr.playlist_id = p.playlist_id
                    WHERE pr.run_id = ?
                    GROUP BY pr.playlist_id, playlist_name, pr.bucket, pr.user_decision
                    ORDER BY playlist_name COLLATE NOCASE;
                    """,
                    (target_run,),
                ).fetchall()

        by_pl: dict[str, dict[str, Any]] = {}
        for r in rows:
            pid = str(r["playlist_id"])
            entry = by_pl.setdefault(
                pid,
                {
                    "playlist_id": pid,
                    "playlist_name": str(r["playlist_name"]),
                    "auto_accepted": 0,
                    "auto_rejected": 0,
                    "review_accepted": 0,
                    "review_rejected": 0,
                    "approved": 0,
                    "applied": 0,
                    "rejected": 0,
                    "pending": 0,
                },
            )
            bucket = str(r["bucket"])
            dec = str(r["user_decision"])
            cnt = int(r["cnt"])
            if dec in ("approved", "applied", "rejected", "pending"):
                entry[dec] += cnt
            if bucket in ("auto", "review"):
                if dec in ("approved", "applied"):
                    entry[f"{bucket}_accepted"] += cnt
                elif dec == "rejected":
                    entry[f"{bucket}_rejected"] += cnt

        return label, list(by_pl.values())

    def get_playlist_profiles(
        self, playlist_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Build descriptive profiles for target playlists (artists, tags, audio, overlap)."""
        with self.session() as conn:
            target_rows = conn.execute(
                """
                SELECT p.playlist_id, p.name, COUNT(pt.spotify_id) AS cnt
                FROM playlists p
                JOIN playlist_tracks pt ON p.playlist_id = pt.playlist_id
                WHERE p.is_target = 1
                GROUP BY p.playlist_id
                ORDER BY p.name COLLATE NOCASE;
                """
            ).fetchall()
            if not target_rows:
                return []

            all_pids = [str(r["playlist_id"]) for r in target_rows]
            name_by_pid = {str(r["playlist_id"]): str(r["name"]) for r in target_rows}
            ph = ",".join("?" for _ in all_pids)

            # Track sets per target playlist for overlap calculation
            track_sets: dict[str, set[str]] = {pid: set() for pid in all_pids}
            for r in conn.execute(
                f"SELECT playlist_id, spotify_id FROM playlist_tracks WHERE playlist_id IN ({ph});",
                all_pids,
            ).fetchall():
                track_sets[str(r["playlist_id"])].add(str(r["spotify_id"]))

            if playlist_filter:
                needle = playlist_filter.strip().lower()
                def _norm_name(s: str) -> str:
                    return re.sub(r"[^\w\s&+-]", "", s).strip().lower()
                exact = [
                    r for r in target_rows if _norm_name(str(r["name"])) == needle
                ]
                if exact:
                    selected = exact
                else:
                    pat = re.compile(rf"\b{re.escape(needle)}\b")
                    selected = [
                        r for r in target_rows if pat.search(str(r["name"]).lower())
                    ]
            else:
                selected = list(target_rows)
            profiles: list[dict[str, Any]] = []
            for row in selected:
                pid = str(row["playlist_id"])
                pname = str(row["name"])
                size = int(row["cnt"])

                top_artists = [
                    (str(r["artist_name"]), int(r["cnt"]))
                    for r in conn.execute(
                        """
                        SELECT t.artist_name, COUNT(*) AS cnt
                        FROM playlist_tracks pt
                        JOIN tracks t ON pt.spotify_id = t.spotify_id
                        WHERE pt.playlist_id = ?
                        GROUP BY t.artist_id, t.artist_name
                        ORDER BY cnt DESC, t.artist_name COLLATE NOCASE
                        LIMIT 5;
                        """,
                        (pid,),
                    ).fetchall()
                ]

                top_tags = [
                    (str(r["tag_tok"]), int(r["cnt"]))
                    for r in conn.execute(
                        """
                        SELECT (CASE tt.source
                                    WHEN 'discogs_style' THEN 'style:'
                                    WHEN 'discogs_genre' THEN 'genre:'
                                    ELSE 'tag:'
                                END || tt.tag) AS tag_tok,
                               COUNT(DISTINCT tt.spotify_id) AS cnt
                        FROM playlist_tracks pt
                        JOIN track_tags tt ON pt.spotify_id = tt.spotify_id
                        WHERE pt.playlist_id = ?
                        GROUP BY tag_tok
                        ORDER BY cnt DESC
                        LIMIT 6;
                        """,
                        (pid,),
                    ).fetchall()
                ]

                audio_row = conn.execute(
                    """
                    SELECT AVG(af.tempo) AS tempo,
                           AVG(af.energy) AS energy,
                           AVG(af.danceability) AS danceability,
                           AVG(af.valence) AS valence,
                           AVG(af.acousticness) AS acousticness,
                           AVG(af.instrumentalness) AS instrumentalness,
                           AVG(CASE WHEN t.release_year >= 1900 THEN t.release_year END) AS avg_year,
                           COUNT(af.spotify_id) AS audio_n
                    FROM playlist_tracks pt
                    JOIN tracks t ON pt.spotify_id = t.spotify_id
                    LEFT JOIN audio_features af ON pt.spotify_id = af.spotify_id
                    WHERE pt.playlist_id = ?;
                    """,
                    (pid,),
                ).fetchone()

                # Compute overlap with other target playlists (% of this playlist shared)
                my_tracks = track_sets[pid]
                overlaps: list[tuple[str, int, float]] = []
                if my_tracks:
                    for other_pid in all_pids:
                        if other_pid == pid:
                            continue
                        shared = len(my_tracks & track_sets[other_pid])
                        if shared > 0:
                            overlaps.append(
                                (name_by_pid[other_pid], shared, shared / len(my_tracks))
                            )
                overlaps.sort(key=lambda x: x[1], reverse=True)

                profiles.append(
                    {
                        "playlist_id": pid,
                        "name": pname,
                        "size": size,
                        "top_artists": top_artists,
                        "top_tags": top_tags,
                        "audio": dict(audio_row) if audio_row else {},
                        "overlaps": overlaps[:3],
                    }
                )
            return profiles
