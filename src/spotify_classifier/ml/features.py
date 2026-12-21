"""Feature engineering and dataset construction for Spotify Classifier."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from spotify_classifier.db import Database
from spotify_classifier.normalize import normalize_for_matching, normalize_tag

ACOUSTIC_COLUMNS = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
    "duration_ms",
    "release_year",
]


@dataclass
class TrackRecord:
    spotify_id: str
    name: str
    normalized_name: str
    artist_id: str
    artist_name: str
    acoustic_values: list[float]
    tags: dict[str, float]
    similar_tracks: list[tuple[str, str, float]]
    playlist_ids: set[str] = field(default_factory=set)

    @property
    def match_key(self) -> tuple[str, str]:
        return (
            normalize_for_matching(self.artist_name),
            normalize_for_matching(self.normalized_name or self.name),
        )


def _fetch_track_records(
    db: Database,
    spotify_ids: list[str],
    stoplist: set[str],
    playlist_map: dict[str, set[str]] | None = None,
) -> list[TrackRecord]:
    if not spotify_ids:
        return []
    ph = ",".join("?" for _ in spotify_ids)
    with db.session() as conn:
        track_rows = conn.execute(
            f"""
            SELECT t.spotify_id, t.name, t.normalized_name, t.artist_id, t.artist_name,
                   t.duration_ms, t.release_year,
                   af.acousticness, af.danceability, af.energy, af.instrumentalness,
                   af.liveness, af.loudness, af.speechiness, af.tempo, af.valence
            FROM tracks t
            LEFT JOIN audio_features af ON t.spotify_id = af.spotify_id
            WHERE t.spotify_id IN ({ph})
            ORDER BY t.spotify_id;
            """,
            spotify_ids,
        ).fetchall()

        tag_rows = conn.execute(
            f"SELECT spotify_id, tag, weight FROM track_tags WHERE spotify_id IN ({ph});",
            spotify_ids,
        ).fetchall()

        sim_rows = conn.execute(
            f"SELECT spotify_id, similar_artist, similar_name, match_score FROM similar_tracks WHERE spotify_id IN ({ph});",
            spotify_ids,
        ).fetchall()

    tags_by_id: dict[str, dict[str, float]] = defaultdict(dict)
    for r in tag_rows:
        norm = normalize_tag(r["tag"])
        if norm and norm not in stoplist:
            sid = r["spotify_id"]
            tags_by_id[sid][norm] = max(tags_by_id[sid].get(norm, 0.0), float(r["weight"]))

    sims_by_id: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for r in sim_rows:
        sims_by_id[r["spotify_id"]].append(
            (
                normalize_for_matching(r["similar_artist"]),
                normalize_for_matching(r["similar_name"]),
                float(r["match_score"]),
            )
        )

    records: list[TrackRecord] = []
    for r in track_rows:
        sid = r["spotify_id"]
        acoustic = [
            float(r[col]) if r[col] is not None else np.nan
            for col in ACOUSTIC_COLUMNS
        ]
        records.append(
            TrackRecord(
                spotify_id=sid,
                name=r["name"],
                normalized_name=r["normalized_name"],
                artist_id=r["artist_id"],
                artist_name=r["artist_name"],
                acoustic_values=acoustic,
                tags=tags_by_id.get(sid, {}),
                similar_tracks=sims_by_id.get(sid, []),
                playlist_ids=set(playlist_map.get(sid, set())) if playlist_map else set(),
            )
        )
    return records


def load_training_data(
    db: Database,
    min_tracks_for_training: int = 10,
    stoplist: set[str] | None = None,
) -> tuple[list[TrackRecord], list[dict[str, Any]], np.ndarray]:
    """Load labeled training tracks and binary multi-label indicator matrix Y_train."""
    stop = {normalize_tag(s) for s in (stoplist or set())}
    with db.session() as conn:
        target_playlists = conn.execute(
            """
            SELECT p.playlist_id, p.name, COUNT(pt.spotify_id) AS cnt
            FROM playlists p
            JOIN playlist_tracks pt ON p.playlist_id = pt.playlist_id
            WHERE p.is_target = 1
            GROUP BY p.playlist_id
            HAVING cnt >= ?
            ORDER BY p.name COLLATE NOCASE;
            """,
            (min_tracks_for_training,),
        ).fetchall()

        if not target_playlists:
            return [], [], np.zeros((0, 0), dtype=int)

        pids = [p["playlist_id"] for p in target_playlists]
        ph = ",".join("?" for _ in pids)
        pt_rows = conn.execute(
            f"SELECT playlist_id, spotify_id FROM playlist_tracks WHERE playlist_id IN ({ph});",
            pids,
        ).fetchall()

    playlist_map: dict[str, set[str]] = defaultdict(set)
    for r in pt_rows:
        playlist_map[r["spotify_id"]].add(r["playlist_id"])

    track_ids = sorted(playlist_map.keys())
    records = _fetch_track_records(db, track_ids, stop, playlist_map)

    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    Y = np.zeros((len(records), len(pids)), dtype=int)
    for row_idx, rec in enumerate(records):
        for pid in rec.playlist_ids:
            if pid in pid_to_idx:
                Y[row_idx, pid_to_idx[pid]] = 1

    playlist_meta = [
        {"playlist_id": p["playlist_id"], "name": p["name"], "count": p["cnt"]}
        for p in target_playlists
    ]
    return records, playlist_meta, Y


def load_inference_data(
    db: Database,
    target_ids: list[str] | None = None,
    stoplist: set[str] | None = None,
) -> list[TrackRecord]:
    """Load unclassified Liked Songs not in any target playlist."""
    stop = {normalize_tag(s) for s in (stoplist or set())}
    with db.session() as conn:
        if target_ids:
            ph = ",".join("?" for _ in target_ids)
            rows = conn.execute(
                f"""
                SELECT spotify_id
                FROM tracks
                WHERE is_liked = 1
                  AND spotify_id NOT IN (
                      SELECT spotify_id FROM playlist_tracks WHERE playlist_id IN ({ph})
                  );
                """,
                target_ids,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT spotify_id
                FROM tracks
                WHERE is_liked = 1
                  AND spotify_id NOT IN (
                      SELECT pt.spotify_id
                      FROM playlist_tracks pt
                      JOIN playlists p ON pt.playlist_id = p.playlist_id
                      WHERE p.is_target = 1
                  );
                """
            ).fetchall()

    sids = [r["spotify_id"] for r in rows]
    return _fetch_track_records(db, sids, stop)


def _tags_to_document(tags: dict[str, float]) -> str:
    tokens: list[str] = []
    for tag, weight in tags.items():
        token = tag.replace(" ", "_")
        repeats = max(1, int(round(weight * 4)))
        tokens.extend([token] * repeats)
    return " ".join(tokens)


class FeatureBuilder:
    """Builds acoustic + TF-IDF tag + per-playlist graph/artist-prior features."""

    def __init__(self, min_df: int = 2, max_features: int = 2000) -> None:
        self.acoustic_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        self.min_df = min_df
        self.max_features = max_features
        self.tag_vectorizer: TfidfVectorizer | None = None
        self.has_tags = False

    def fit_transform(self, records: list[TrackRecord]) -> csr_matrix:
        acoustic_mat = np.array([r.acoustic_values for r in records], dtype=float)
        # Drop columns that are completely NaN before fitting SimpleImputer, or fill 0
        # SimpleImputer skips all-NaN columns in sklearn; guard by ensuring at least fallback
        self._all_nan_cols = np.all(np.isnan(acoustic_mat), axis=0)
        if np.any(self._all_nan_cols):
            acoustic_mat = acoustic_mat.copy()
            acoustic_mat[:, self._all_nan_cols] = 0.0

        X_acoustic = self.acoustic_pipeline.fit_transform(acoustic_mat)

        docs = [_tags_to_document(r.tags) for r in records]
        non_empty = sum(1 for d in docs if d.strip())
        if non_empty >= 2:
            eff_min_df = 1 if non_empty < self.min_df else self.min_df
            self.tag_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=eff_min_df,
                max_features=self.max_features,
                sublinear_tf=True,
            )
            X_tags = self.tag_vectorizer.fit_transform(docs)
            self.has_tags = True
            return hstack([csr_matrix(X_acoustic), X_tags]).tocsr()

        self.has_tags = False
        return csr_matrix(X_acoustic)

    def transform(self, records: list[TrackRecord]) -> csr_matrix:
        if not records:
            return csr_matrix((0, 0))
        acoustic_mat = np.array([r.acoustic_values for r in records], dtype=float)
        if hasattr(self, "_all_nan_cols") and np.any(self._all_nan_cols):
            acoustic_mat = acoustic_mat.copy()
            acoustic_mat[:, self._all_nan_cols] = 0.0

        X_acoustic = self.acoustic_pipeline.transform(acoustic_mat)
        if self.has_tags and self.tag_vectorizer is not None:
            docs = [_tags_to_document(r.tags) for r in records]
            X_tags = self.tag_vectorizer.transform(docs)
            return hstack([csr_matrix(X_acoustic), X_tags]).tocsr()
        return csr_matrix(X_acoustic)

    @staticmethod
    def compute_playlist_signals(
        records: list[TrackRecord],
        playlist_track_keys: set[tuple[str, str]],
        artist_counts: dict[str, int],
        playlist_size: int,
        exclude_self_in_training: bool = False,
    ) -> np.ndarray:
        """Compute [graph_similarity, capped_artist_prior] for each track relative to a playlist."""
        signals = np.zeros((len(records), 2), dtype=float)
        denom = max(1.0, float(playlist_size) + 5.0)

        for i, rec in enumerate(records):
            # 1. Graph similarity: fraction of Last.fm similar tracks in playlist
            if rec.similar_tracks and playlist_track_keys:
                matches = sum(
                    1
                    for art, name, _ in rec.similar_tracks
                    if (art, name) in playlist_track_keys
                )
                signals[i, 0] = matches / len(rec.similar_tracks)

            # 2. Capped & smoothed artist prior
            cnt = artist_counts.get(rec.artist_id, 0)
            if exclude_self_in_training and cnt > 0:
                cnt = max(0, cnt - 1)
            signals[i, 1] = min(0.5, cnt / denom)

        return signals
