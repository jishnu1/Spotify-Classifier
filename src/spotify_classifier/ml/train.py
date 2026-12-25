"""Multi-label training, GroupKFold(artist_id) evaluation, and ablation benchmarks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize as l2_normalize

from spotify_classifier.config import AppConfig
from spotify_classifier.db import Database
from spotify_classifier.ml.features import (
    ACOUSTIC_COLUMNS,
    FeatureBuilder,
    TrackRecord,
    load_training_data,
)


class CentroidCosineClassifier:
    """L2-normalized playlist centroid cosine similarity with quantile sigmoid calibration."""

    def __init__(self) -> None:
        self.centroid: np.ndarray | None = None
        self.q_low: float = 0.0
        self.q_high: float = 1.0

    def fit(self, X: csr_matrix, y: np.ndarray) -> CentroidCosineClassifier:
        pos_mask = y == 1
        if not np.any(pos_mask) or X.shape[1] == 0:
            self.centroid = np.zeros((1, max(1, X.shape[1])), dtype=float)
            return self

        X_pos = l2_normalize(X[pos_mask], norm="l2", axis=1)
        centroid = np.asarray(X_pos.mean(axis=0)).reshape(1, -1)
        self.centroid = l2_normalize(centroid, norm="l2", axis=1)

        pos_sims = cosine_similarity(X_pos, self.centroid).ravel()
        neg_mask = y == 0
        if np.any(neg_mask):
            neg_sims = cosine_similarity(X[neg_mask], self.centroid).ravel()
            self.q_low = float(np.quantile(neg_sims, 0.75))
        else:
            self.q_low = float(np.quantile(pos_sims, 0.10))
        self.q_high = float(np.quantile(pos_sims, 0.75))
        if self.q_high <= self.q_low:
            self.q_high = self.q_low + 0.1
        return self

    def predict_proba(self, X: csr_matrix) -> np.ndarray:
        if self.centroid is None or X.shape[0] == 0 or X.shape[1] == 0:
            return np.column_stack(
                [np.ones(X.shape[0], dtype=float), np.zeros(X.shape[0], dtype=float)]
            )
        sims = cosine_similarity(X, self.centroid).ravel()
        mid = 0.5 * (self.q_low + self.q_high)
        scale = max(0.05, self.q_high - self.q_low)
        z = np.clip((sims - mid) / scale * 3.0, -20.0, 20.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])


@dataclass
class PlaylistModelArtifact:
    playlist_id: str
    playlist_name: str
    playlist_size: int
    model_type: str
    estimator: Any
    rec_mbids: set[str]
    art_mbids: set[str]
    artist_counts: dict[str, int]
    tag_weights: dict[str, float]
    acoustic_mean: dict[str, float]
    acoustic_std: dict[str, float]


def _fit_playlist_estimator(
    X: csr_matrix,
    y: np.ndarray,
    playlist_size: int,
    min_logreg_size: int,
) -> tuple[str, Any]:
    pos_count = int(np.sum(y == 1))
    neg_count = int(np.sum(y == 0))
    if (
        playlist_size >= min_logreg_size
        and pos_count >= 3
        and neg_count >= 3
        and X.shape[1] > 0
    ):
        base = LogisticRegression(class_weight="balanced", max_iter=1000)
        cv_folds = min(3, pos_count, neg_count)
        if cv_folds >= 2:
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=cv_folds)
            clf.fit(X, y)
            return "logreg_calibrated", clf
        base.fit(X, y)
        return "logreg", base

    clf = CentroidCosineClassifier()
    clf.fit(X, y)
    return "centroid_cosine", clf


def _build_playlist_stats(
    records: list[TrackRecord], y_col: np.ndarray
) -> tuple[
    set[str],
    set[str],
    dict[str, int],
    dict[str, float],
    dict[str, float],
    dict[str, float],
]:
    pos_records = [r for r, label in zip(records, y_col) if label == 1]
    rec_mbids = {r.recording_mbid for r in pos_records if r.recording_mbid}
    art_mbids = {r.artist_mbid for r in pos_records if r.artist_mbid}
    artist_counts = dict(Counter(r.artist_id for r in pos_records))

    tag_totals: dict[str, float] = {}
    for r in pos_records:
        for tag, w in r.namespaced_tags.items():
            tag_totals[tag] = tag_totals.get(tag, 0.0) + w
    tag_weights = (
        {t: v / len(pos_records) for t, v in tag_totals.items()} if pos_records else {}
    )

    acoustic_mat = np.array([r.acoustic_values for r in pos_records], dtype=float)
    acoustic_mean: dict[str, float] = {}
    acoustic_std: dict[str, float] = {}
    for idx, col in enumerate(ACOUSTIC_COLUMNS):
        vals = acoustic_mat[:, idx] if len(pos_records) > 0 else np.array([])
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            acoustic_mean[col] = float(np.mean(valid))
            acoustic_std[col] = float(max(1e-6, np.std(valid)))

    return rec_mbids, art_mbids, artist_counts, tag_weights, acoustic_mean, acoustic_std


def _compose_features(
    X_audio: csr_matrix,
    X_tags: csr_matrix,
    sim_mat: np.ndarray,
    prior_mat: np.ndarray,
    mode: str,
) -> csr_matrix:
    if mode == "audio_only":
        return X_audio
    if mode == "tags_only":
        return X_tags
    if mode == "graph_only":
        return csr_matrix(sim_mat)
    parts = [X_audio]
    if X_tags.shape[1] > 0:
        parts.append(X_tags)
    parts.extend([csr_matrix(sim_mat), csr_matrix(prior_mat)])
    return hstack(parts).tocsr()


def _evaluate_playlist_groupkfold(
    records: list[TrackRecord],
    X_audio: csr_matrix,
    X_tags: csr_matrix,
    y: np.ndarray,
    groups: np.ndarray,
    review_threshold: float,
    min_logreg_size: int,
    mode: str = "full_hybrid",
) -> dict[str, float]:
    n_unique_artists = len(set(groups))
    n_splits = min(5, n_unique_artists)
    oof_probs = np.zeros(len(records), dtype=float)

    if n_splits >= 2 and np.sum(y == 1) >= 2 and np.sum(y == 0) >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for train_idx, val_idx in gkf.split(X_audio, y, groups):
            y_tr = y[train_idx]
            if np.sum(y_tr == 1) == 0 or np.sum(y_tr == 0) == 0:
                oof_probs[val_idx] = float(np.mean(y_tr))
                continue

            tr_records = [records[i] for i in train_idx]
            val_records = [records[i] for i in val_idx]
            tr_rec_mbids, tr_art_mbids, tr_artists, _, _, _ = _build_playlist_stats(
                tr_records, y_tr
            )

            sim_tr = FeatureBuilder.compute_graph_similarity(
                tr_records, tr_rec_mbids, tr_art_mbids
            )
            sim_val = FeatureBuilder.compute_graph_similarity(
                val_records, tr_rec_mbids, tr_art_mbids
            )
            prior_tr = FeatureBuilder.compute_artist_prior(
                tr_records, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=True
            )
            prior_val = FeatureBuilder.compute_artist_prior(
                val_records, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=False
            )

            X_tr = _compose_features(
                X_audio[train_idx], X_tags[train_idx], sim_tr, prior_tr, mode
            )
            X_val = _compose_features(
                X_audio[val_idx], X_tags[val_idx], sim_val, prior_val, mode
            )

            if X_tr.shape[1] == 0:
                oof_probs[val_idx] = float(np.mean(y_tr))
                continue

            _, est = _fit_playlist_estimator(
                X_tr, y_tr, int(np.sum(y_tr)), min_logreg_size
            )
            oof_probs[val_idx] = est.predict_proba(X_val)[:, 1]

    preds_bin = (oof_probs >= review_threshold).astype(int)
    roc_auc = float(roc_auc_score(y, oof_probs)) if len(np.unique(y)) == 2 else 0.5
    prec = float(precision_score(y, preds_bin, zero_division=0))
    rec = float(recall_score(y, preds_bin, zero_division=0))
    f1 = float(f1_score(y, preds_bin, zero_division=0))
    macro_f1 = float(f1_score(y, preds_bin, average="macro", zero_division=0))
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
    }


def evaluate_and_train(
    config: AppConfig,
    db: Database,
    run_ablation: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train per-playlist classifiers with GroupKFold(artist_id) and optional ablation."""
    records, playlist_meta, Y = load_training_data(
        db, min_tracks_for_training=config.playlists.min_tracks_for_training
    )
    if not records or not playlist_meta:
        raise RuntimeError(
            "No target playlists with enough tracks found. Run 'sync' and check config.yaml playlists.target_ids."
        )

    fb = FeatureBuilder()
    X_audio, X_tags = fb.fit_transform_blocks(records)
    groups = np.array([r.artist_id for r in records])

    eval_reports: list[dict[str, Any]] = []
    artifacts: dict[str, PlaylistModelArtifact] = {}

    ablation_modes = [
        ("Audio Only", "audio_only"),
        ("Tags/Discogs Only", "tags_only"),
        ("Graph Similarity Only", "graph_only"),
        ("Full Hybrid", "full_hybrid"),
    ]
    ablation_accum: dict[str, list[tuple[float, float]]] = {
        label: [] for label, _ in ablation_modes
    }

    for col_idx, pmeta in enumerate(playlist_meta):
        pid = pmeta["playlist_id"]
        pname = pmeta["name"]
        psize = pmeta["count"]
        y = Y[:, col_idx]

        metrics = _evaluate_playlist_groupkfold(
            records,
            X_audio,
            X_tags,
            y,
            groups,
            config.classification.review_threshold,
            config.classification.min_playlist_size_for_logreg,
            mode="full_hybrid",
        )

        if run_ablation:
            for label, mode in ablation_modes:
                if mode == "full_hybrid":
                    m = metrics
                else:
                    m = _evaluate_playlist_groupkfold(
                        records,
                        X_audio,
                        X_tags,
                        y,
                        groups,
                        config.classification.review_threshold,
                        config.classification.min_playlist_size_for_logreg,
                        mode=mode,
                    )
                ablation_accum[label].append((m["macro_f1"], m["roc_auc"]))

        # Fit final model on all data
        rec_mbids, art_mbids, artist_counts, tag_weights, ac_mean, ac_std = (
            _build_playlist_stats(records, y)
        )
        sim_full = FeatureBuilder.compute_graph_similarity(
            records, rec_mbids, art_mbids
        )
        prior_full = FeatureBuilder.compute_artist_prior(
            records, artist_counts, psize, exclude_self_in_training=True
        )
        X_full = _compose_features(X_audio, X_tags, sim_full, prior_full, "full_hybrid")
        model_type, final_est = _fit_playlist_estimator(
            X_full, y, psize, config.classification.min_playlist_size_for_logreg
        )

        eval_reports.append(
            {
                "playlist_id": pid,
                "name": pname,
                "size": psize,
                "model_type": model_type,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "macro_f1": metrics["macro_f1"],
                "roc_auc": metrics["roc_auc"],
                "low_auc_warning": metrics["roc_auc"] < 0.70,
            }
        )

        artifacts[pid] = PlaylistModelArtifact(
            playlist_id=pid,
            playlist_name=pname,
            playlist_size=psize,
            model_type=model_type,
            estimator=final_est,
            rec_mbids=rec_mbids,
            art_mbids=art_mbids,
            artist_counts=artist_counts,
            tag_weights=tag_weights,
            acoustic_mean=ac_mean,
            acoustic_std=ac_std,
        )

    ablation_rows: list[dict[str, Any]] = []
    if run_ablation:
        for label, _ in ablation_modes:
            vals = ablation_accum[label]
            ablation_rows.append(
                {
                    "feature_set": label,
                    "macro_f1": float(np.mean([v[0] for v in vals])),
                    "roc_auc": float(np.mean([v[1] for v in vals])),
                }
            )

    bundle = {
        "feature_builder": fb,
        "playlists": artifacts,
    }
    model_path = Path(config.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle, eval_reports, ablation_rows
