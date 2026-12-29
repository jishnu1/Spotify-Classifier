"""Inference, confidence bucketing, and explanation generator."""

from __future__ import annotations

import csv
import uuid
from pathlib import Path
from typing import Any

import joblib
from scipy.sparse import csr_matrix, hstack

from spotify_classifier.config import AppConfig
from spotify_classifier.db import Database, utc_now_iso
from spotify_classifier.ml.features import (
    ACOUSTIC_COLUMNS,
    FeatureBuilder,
    TrackRecord,
    load_inference_data,
)
from spotify_classifier.ml.train import PlaylistModelArtifact


def _build_explanation(
    rec: TrackRecord, artifact: PlaylistModelArtifact
) -> dict[str, Any]:
    overlapping: list[tuple[str, float]] = []
    for token, tr_w in rec.namespaced_tags.items():
        if token in artifact.tag_weights:
            score = tr_w * artifact.tag_weights[token]
            overlapping.append((token, round(score, 4)))
    overlapping.sort(key=lambda x: x[1], reverse=True)
    top_tags = [t for t, _ in overlapping[:3]]

    diffs: list[tuple[str, float]] = []
    for idx, col in enumerate(ACOUSTIC_COLUMNS[:9]):
        val = rec.acoustic_values[idx]
        if val == val and col in artifact.acoustic_mean:
            mean = artifact.acoustic_mean[col]
            std = artifact.acoustic_std[col]
            z_dist = abs(val - mean) / std
            diffs.append((col, z_dist))
    diffs.sort(key=lambda x: x[1])
    closest_features = [c for c, _ in diffs[:2]]

    sim_rec_hits = [
        mbid
        for mbid, _ in rec.similar_recordings
        if mbid in artifact.rec_mbids and mbid != rec.recording_mbid
    ][:5]
    sim_art_hits = [
        mbid
        for mbid, _ in rec.similar_artists
        if mbid in artifact.art_mbids and mbid != rec.artist_mbid
    ][:5]

    return {
        "top_tags": top_tags,
        "closest_audio_features": closest_features,
        "similar_recording_mbids_in_playlist": sim_rec_hits,
        "similar_artist_mbids_in_playlist": sim_art_hits,
    }


def assign_bucket(
    probability: float, auto_threshold: float, review_threshold: float
) -> str:
    if probability >= auto_threshold:
        return "auto"
    if probability >= review_threshold:
        return "review"
    return "low"


def predict_unclassified(
    config: AppConfig,
    db: Database,
    export_csv: Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Run calibrated inference on unplaylisted Liked Songs and persist predictions."""
    bundle = joblib.load(config.model_path)
    fb: FeatureBuilder = bundle["feature_builder"]
    artifacts: dict[str, PlaylistModelArtifact] = bundle["playlists"]

    target_ids = config.playlists.target_ids or list(artifacts.keys())
    records = load_inference_data(db, target_ids=target_ids)
    run_id = uuid.uuid4().hex[:12]
    if not records:
        return run_id, []

    X_audio, X_tags = fb.transform_blocks(records)
    per_track: dict[int, list[tuple[str, float, PlaylistModelArtifact]]] = {
        i: [] for i in range(len(records))
    }

    for pid, artifact in artifacts.items():
        raw_sim_mat = FeatureBuilder.compute_graph_similarity(
            records, artifact.rec_mbids, artifact.art_mbids
        )
        sim_mat = (
            artifact.graph_scaler.transform(raw_sim_mat)
            if artifact.graph_scaler is not None
            else raw_sim_mat
        )
        prior_mat = FeatureBuilder.compute_artist_prior(
            records,
            artifact.artist_counts,
            artifact.playlist_size,
            exclude_self_in_training=False,
        )
        parts = [X_audio]
        if X_tags.shape[1] > 0:
            parts.append(X_tags)
        parts.extend([csr_matrix(sim_mat), csr_matrix(prior_mat)])
        X_p = hstack(parts).tocsr()

        probs = artifact.estimator.predict_proba(X_p)[:, 1]
        for idx, prob in enumerate(probs):
            if prob >= config.classification.review_threshold:
                per_track[idx].append((pid, float(prob), artifact))

    now = utc_now_iso()
    predictions: list[dict[str, Any]] = []
    max_per_track = config.classification.max_playlists_per_track
    auto_th = config.classification.auto_add_threshold
    rev_th = config.classification.review_threshold

    for idx, candidates in per_track.items():
        rec = records[idx]
        candidates.sort(key=lambda x: x[1], reverse=True)
        for pid, prob, artifact in candidates[:max_per_track]:
            bucket = assign_bucket(prob, auto_th, rev_th)
            explanation = _build_explanation(rec, artifact)
            predictions.append(
                {
                    "run_id": run_id,
                    "spotify_id": rec.spotify_id,
                    "track_name": rec.name,
                    "artist_name": rec.artist_name,
                    "playlist_id": pid,
                    "playlist_name": artifact.playlist_name,
                    "probability": round(prob, 4),
                    "bucket": bucket,
                    "explanation_json": explanation,
                    "user_decision": "pending",
                    "created_at": now,
                }
            )

    db.upsert_predictions(predictions)

    if export_csv is not None:
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        with export_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "run_id",
                    "spotify_id",
                    "track_name",
                    "artist_name",
                    "playlist_id",
                    "playlist_name",
                    "probability",
                    "bucket",
                    "explanation_json",
                ],
            )
            writer.writeheader()
            for p in predictions:
                writer.writerow({k: p[k] for k in writer.fieldnames})

    return run_id, predictions
