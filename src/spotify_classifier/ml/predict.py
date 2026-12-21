"""Inference, thresholding, bucket assignment, and explanation generator."""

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
    # Top 3 overlapping tags
    overlapping = []
    for tag, tr_w in rec.tags.items():
        if tag in artifact.tag_weights:
            score = tr_w * artifact.tag_weights[tag]
            overlapping.append((tag, round(score, 4)))
    overlapping.sort(key=lambda x: x[1], reverse=True)
    top_tags = [t for t, _ in overlapping[:3]]

    # Top 2 closest audio features to playlist mean (by z-distance)
    diffs: list[tuple[str, float]] = []
    for idx, col in enumerate(ACOUSTIC_COLUMNS[:9]):  # 9 ReccoBeats features
        val = rec.acoustic_values[idx]
        if val == val and col in artifact.acoustic_mean:  # not NaN
            mean = artifact.acoustic_mean[col]
            std = artifact.acoustic_std[col]
            z_dist = abs(val - mean) / std
            diffs.append((col, z_dist))
    diffs.sort(key=lambda x: x[1])
    closest_features = [c for c, _ in diffs[:2]]

    # Matched Last.fm similar tracks already in that playlist
    matched_similar = [
        f"{art} - {name}"
        for art, name, _ in rec.similar_tracks
        if (art, name) in artifact.track_keys
    ][:5]

    return {
        "top_tags": top_tags,
        "closest_audio_features": closest_features,
        "similar_tracks_in_playlist": matched_similar,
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
    """Run inference on unplaylisted Liked Songs and persist predictions."""
    bundle = joblib.load(config.model_path)
    fb: FeatureBuilder = bundle["feature_builder"]
    artifacts: dict[str, PlaylistModelArtifact] = bundle["playlists"]

    target_ids = config.playlists.target_ids or list(artifacts.keys())
    records = load_inference_data(
        db, target_ids=target_ids, stoplist=set(config.classification.tag_stoplist)
    )
    run_id = uuid.uuid4().hex[:12]
    if not records:
        return run_id, []

    X_base = fb.transform(records)
    per_track: dict[int, list[tuple[str, float, PlaylistModelArtifact]]] = {
        i: [] for i in range(len(records))
    }

    for pid, artifact in artifacts.items():
        sig = FeatureBuilder.compute_playlist_signals(
            records,
            artifact.track_keys,
            artifact.artist_counts,
            artifact.playlist_size,
            exclude_self_in_training=False,
        )
        X_p = hstack([X_base, csr_matrix(sig)]).tocsr()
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
