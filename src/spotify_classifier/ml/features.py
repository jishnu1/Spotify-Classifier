"""4-block feature engineering and dataset construction for Spotify Classifier."""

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
from spotify_classifier.normalize import format_namespaced_tag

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

SOURCE_TO_NAMESPACE = {
    "discogs_style": "style",
    "discogs_genre": "genre",
    "lb_bulk_tag": "tag",
    "mb_isrc": "tag",
}


@dataclass
class TrackRecord:
    spotify_id: str
    name: str
    normalized_name: str
    artist_id: str
    artist_name: str
    recording_mbid: str | None
    artist_mbid: str | None
    record_label: str | None
    acoustic_values: list[float]
    namespaced_tags: dict[str, float]
    similar_recordings: list[tuple[str, float]]
    similar_artists: list[tuple[str, float]]
    release_year: int | None = None
    playlist_ids: set[str] = field(default_factory=set)


def _fetch_track_records(
    db: Database,
    spotify_ids: list[str],
    playlist_map: dict[str, set[str]] | None = None,
) -> list[TrackRecord]:
    if not spotify_ids:
        return []
    ph = ",".join("?" for _ in spotify_ids)
    with db.session() as conn:
        track_rows = conn.execute(
            f"""
            SELECT t.spotify_id, t.name, t.normalized_name, t.artist_id, t.artist_name,
                   t.recording_mbid, t.artist_mbid, t.record_label,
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
            f"SELECT spotify_id, source, tag, weight FROM track_tags WHERE spotify_id IN ({ph});",
            spotify_ids,
        ).fetchall()

        rec_mbids = list({str(r["recording_mbid"]) for r in track_rows if r["recording_mbid"]})
        art_mbids = list({str(r["artist_mbid"]) for r in track_rows if r["artist_mbid"]})

        sim_recs_by_mbid: dict[str, list[tuple[str, float]]] = defaultdict(list)
        if rec_mbids:
            rph = ",".join("?" for _ in rec_mbids)
            for sr in conn.execute(
                f"SELECT recording_mbid, similar_recording_mbid, score FROM similar_recordings WHERE recording_mbid IN ({rph});",
                rec_mbids,
            ).fetchall():
                sim_recs_by_mbid[sr["recording_mbid"]].append(
                    (sr["similar_recording_mbid"], float(sr["score"]))
                )

        sim_arts_by_mbid: dict[str, list[tuple[str, float]]] = defaultdict(list)
        if art_mbids:
            aph = ",".join("?" for _ in art_mbids)
            for sa in conn.execute(
                f"SELECT artist_mbid, similar_artist_mbid, score FROM similar_artists WHERE artist_mbid IN ({aph});",
                art_mbids,
            ).fetchall():
                sim_arts_by_mbid[sa["artist_mbid"]].append(
                    (sa["similar_artist_mbid"], float(sa["score"]))
                )

    tags_by_id: dict[str, dict[str, float]] = defaultdict(dict)
    for r in tag_rows:
        ns = SOURCE_TO_NAMESPACE.get(r["source"], "tag")
        token = format_namespaced_tag(ns, r["tag"])
        if token:
            sid = r["spotify_id"]
            tags_by_id[sid][token] = max(
                tags_by_id[sid].get(token, 0.0), float(r["weight"])
            )

    records: list[TrackRecord] = []
    for r in track_rows:
        sid = r["spotify_id"]
        ns_tags = dict(tags_by_id.get(sid, {}))
        if r["record_label"]:
            lbl_tok = format_namespaced_tag("label", str(r["record_label"]))
            if lbl_tok:
                ns_tags[lbl_tok] = max(ns_tags.get(lbl_tok, 0.0), 0.8)

        acoustic = [
            float(r[col])
            if (r[col] is not None and not (col == "release_year" and float(r[col]) < 1900))
            else np.nan
            for col in ACOUSTIC_COLUMNS
        ]
        rec_mbid = str(r["recording_mbid"]) if r["recording_mbid"] else None
        art_mbid = str(r["artist_mbid"]) if r["artist_mbid"] else None
        raw_year = int(r["release_year"]) if r["release_year"] is not None else None
        release_year = raw_year if (raw_year is not None and raw_year >= 1900) else None
        records.append(
            TrackRecord(
                spotify_id=sid,
                name=r["name"],
                normalized_name=r["normalized_name"],
                artist_id=r["artist_id"],
                artist_name=r["artist_name"],
                recording_mbid=rec_mbid,
                artist_mbid=art_mbid,
                record_label=r["record_label"],
                acoustic_values=acoustic,
                namespaced_tags=ns_tags,
                similar_recordings=sim_recs_by_mbid.get(rec_mbid, []) if rec_mbid else [],
                similar_artists=sim_arts_by_mbid.get(art_mbid, []) if art_mbid else [],
                release_year=release_year,
                playlist_ids=set(playlist_map.get(sid, set())) if playlist_map else set(),
            )
        )
    return records


def load_training_data(
    db: Database,
    min_tracks_for_training: int = 10,
) -> tuple[list[TrackRecord], list[dict[str, Any]], np.ndarray]:
    """Load labeled training tracks and binary multi-label indicator matrix Y_train."""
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
    records = _fetch_track_records(db, track_ids, playlist_map)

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
) -> list[TrackRecord]:
    """Load unplaylisted Liked Songs not in any target playlist."""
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
    return _fetch_track_records(db, sids)


def _tags_to_document(namespaced_tags: dict[str, float]) -> str:
    tokens: list[str] = []
    for token, weight in namespaced_tags.items():
        repeats = max(1, int(round(weight * 4)))
        tokens.extend([token] * repeats)
    return " ".join(tokens)


class GraphFeatureScaler:
    """log1p + StandardScaler fit strictly on training fold graph similarity features."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()

    def fit_transform(self, sim_mat: np.ndarray) -> np.ndarray:
        if sim_mat.shape[0] == 0:
            return sim_mat.astype(float)
        return self.scaler.fit_transform(np.log1p(np.maximum(0.0, sim_mat)))

    def transform(self, sim_mat: np.ndarray) -> np.ndarray:
        if sim_mat.shape[0] == 0:
            return sim_mat.astype(float)
        return self.scaler.transform(np.log1p(np.maximum(0.0, sim_mat)))


class FeatureBuilder:
    """4-block feature matrix builder (Audio, Namespaced Tags, Graph Sim, Artist Prior)."""

    def __init__(self, min_df: int = 2, max_features: int = 3000) -> None:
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
        self._all_nan_cols: np.ndarray = np.zeros(len(ACOUSTIC_COLUMNS), dtype=bool)

    def fit_transform_blocks(
        self, records: list[TrackRecord]
    ) -> tuple[csr_matrix, csr_matrix]:
        """Fit Block A (Audio) and Block B (Namespaced TF-IDF Tags) and return (X_audio, X_tags)."""
        acoustic_mat = np.array([r.acoustic_values for r in records], dtype=float)
        self._all_nan_cols = np.all(np.isnan(acoustic_mat), axis=0)
        if np.any(self._all_nan_cols):
            acoustic_mat = acoustic_mat.copy()
            acoustic_mat[:, self._all_nan_cols] = 0.0

        X_audio = csr_matrix(self.acoustic_pipeline.fit_transform(acoustic_mat))

        docs = [_tags_to_document(r.namespaced_tags) for r in records]
        non_empty = sum(1 for d in docs if d.strip())
        if non_empty >= 2:
            eff_min_df = 1 if non_empty < self.min_df else self.min_df
            self.tag_vectorizer = TfidfVectorizer(
                ngram_range=(1, 1),
                min_df=eff_min_df,
                max_features=self.max_features,
                sublinear_tf=True,
                lowercase=False,
                token_pattern=r"\S+",
            )
            X_tags = self.tag_vectorizer.fit_transform(docs)
            self.has_tags = True
        else:
            self.has_tags = False
            X_tags = csr_matrix((len(records), 0), dtype=float)

        return X_audio, X_tags

    def transform_blocks(
        self, records: list[TrackRecord]
    ) -> tuple[csr_matrix, csr_matrix]:
        """Transform records into (X_audio, X_tags)."""
        if not records:
            return csr_matrix((0, 0)), csr_matrix((0, 0))
        acoustic_mat = np.array([r.acoustic_values for r in records], dtype=float)
        if np.any(self._all_nan_cols):
            acoustic_mat = acoustic_mat.copy()
            acoustic_mat[:, self._all_nan_cols] = 0.0

        X_audio = csr_matrix(self.acoustic_pipeline.transform(acoustic_mat))
        if self.has_tags and self.tag_vectorizer is not None:
            docs = [_tags_to_document(r.namespaced_tags) for r in records]
            X_tags = self.tag_vectorizer.transform(docs)
        else:
            X_tags = csr_matrix((len(records), 0), dtype=float)
        return X_audio, X_tags

    def fit_transform(self, records: list[TrackRecord]) -> csr_matrix:
        X_audio, X_tags = self.fit_transform_blocks(records)
        return hstack([X_audio, X_tags]).tocsr() if X_tags.shape[1] > 0 else X_audio

    def transform(self, records: list[TrackRecord]) -> csr_matrix:
        X_audio, X_tags = self.transform_blocks(records)
        return hstack([X_audio, X_tags]).tocsr() if X_tags.shape[1] > 0 else X_audio

    @staticmethod
    def compute_graph_similarity(
        records: list[TrackRecord],
        playlist_rec_mbids: set[str],
        playlist_art_mbids: set[str],
    ) -> np.ndarray:
        """Block C: [sim_rec_score(track, p), sim_artist_score(track, p)]."""
        mat = np.zeros((len(records), 2), dtype=float)
        for i, rec in enumerate(records):
            if rec.similar_recordings and playlist_rec_mbids:
                mat[i, 0] = sum(
                    score
                    for sim_mbid, score in rec.similar_recordings
                    if sim_mbid in playlist_rec_mbids and sim_mbid != rec.recording_mbid
                )
            if rec.similar_artists and playlist_art_mbids:
                mat[i, 1] = sum(
                    score
                    for sim_mbid, score in rec.similar_artists
                    if sim_mbid in playlist_art_mbids and sim_mbid != rec.artist_mbid
                )
        return mat

    @staticmethod
    def compute_artist_prior(
        records: list[TrackRecord],
        artist_counts: dict[str, int],
        playlist_size: int,
        exclude_self_in_training: bool = False,
    ) -> np.ndarray:
        """Block D: Smoothed & capped artist proportion in playlist p."""
        mat = np.zeros((len(records), 1), dtype=float)
        denom = max(1.0, float(playlist_size) + 5.0)
        for i, rec in enumerate(records):
            cnt = artist_counts.get(rec.artist_id, 0)
            if exclude_self_in_training and cnt > 0:
                cnt = max(0, cnt - 1)
            mat[i, 0] = min(0.5, cnt / denom)
        return mat
