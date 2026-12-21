"""Multi-label training, GroupKFold evaluation, and hybrid classifiers."""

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
    """Weighted cosine similarity to L2-normalized playlist centroid with quantile calibration."""

    def __init__(self) -> None:
        self.centroid: np.ndarray | None = None
        self.q_low: float = 0.0
        self.q_high: float = 1.0

    def fit(self, X: csr_matrix, y: np.ndarray) -> CentroidCosineClassifier:
        pos_mask = y == 1
        if not np.any(pos_mask):
            self.centroid = np.zeros((1, X.shape[1]), dtype=float)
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
        if self.centroid is None or X.shape[0] == 0:
            return np.zeros((X.shape[0], 2), dtype=float)
        sims = cosine_similarity(X, self.centroid).ravel()
        # Map cosine similarity via sigmoid centered between q_low and q_high
        mid = 0.5 * (self.q_low + self.q_high)
        scale = max(0.05, self.q_high - self.q_low)
        z = np.clip((sims - mid) / scale * 3.0, -20.0, 20.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])


@dataclass
class PlaylistModelArtifact:
    playlist_id: str
    playlist_name: str
    playlist_size: int
    model_type: str
    estimator: Any
    track_keys: set[tuple[str, str]]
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
    if playlist_size >= min_logreg_size and pos_count >= 3 and neg_count >= 3:
        base = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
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
) -> tuple[set[tuple[str, str]], dict[str, int], dict[str, float], dict[str, float], dict[str, float]]:
    pos_records = [r for r, label in zip(records, y_col) if label == 1]
    track_keys = {r.match_key for r in pos_records}
    artist_counts = dict(Counter(r.artist_id for r in pos_records))

    tag_totals: dict[str, float] = {}
    for r in pos_records:
        for tag, w in r.tags.items():
            tag_totals[tag] = tag_totals.get(tag, 0.0) + w
    if pos_records:
        tag_weights = {t: v / len(pos_records) for t, v in tag_totals.items()}
    else:
        tag_weights = {}

    acoustic_mat = np.array([r.acoustic_values for r in pos_records], dtype=float)
    acoustic_mean: dict[str, float] = {}
    acoustic_std: dict[str, float] = {}
    for idx, col in enumerate(ACOUSTIC_COLUMNS):
        vals = acoustic_mat[:, idx] if len(pos_records) > 0 else np.array([])
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            acoustic_mean[col] = float(np.mean(valid))
            acoustic_std[col] = float(max(1e-6, np.std(valid)))
    return track_keys, artist_counts, tag_weights, acoustic_mean, acoustic_std


def evaluate_and_train(
    config: AppConfig, db: Database
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train per-playlist classifiers with GroupKFold(artist_id) evaluation and save bundle."""
    stoplist = set(config.classification.tag_stoplist)
    records, playlist_meta, Y = load_training_data(
        db,
        min_tracks_for_training=config.playlists.min_tracks_for_training,
        stoplist=stoplist,
    )
    if not records or not playlist_meta:
        raise RuntimeError(
            "No target playlists with enough tracks found. Run 'sync' and check config.yaml playlists.target_ids."
        )

    fb = FeatureBuilder()
    X_base = fb.fit_transform(records)
    groups = np.array([r.artist_id for r in records])
    n_unique_artists = len(set(groups))
    n_splits = min(5, n_unique_artists)

    eval_reports: list[dict[str, Any]] = []
    artifacts: dict[str, PlaylistModelArtifact] = {}

    for col_idx, pmeta in enumerate(playlist_meta):
        pid = pmeta["playlist_id"]
        pname = pmeta["name"]
        psize = pmeta["count"]
        y = Y[:, col_idx]

        # GroupKFold evaluation without artist leakage
        oof_probs = np.zeros(len(records), dtype=float)
        if n_splits >= 2 and np.sum(y == 1) >= 2 and np.sum(y == 0) >= 2:
            gkf = GroupKFold(n_splits=n_splits)
            for train_idx, val_idx in gkf.split(X_base, y, groups):
                y_tr = y[train_idx]
                if np.sum(y_tr == 1) == 0 or np.sum(y_tr == 0) == 0:
                    oof_probs[val_idx] = float(np.mean(y_tr))
                    continue

                tr_records = [records[i] for i in train_idx]
                val_records = [records[i] for i in val_idx]
                tr_keys, tr_artists, _, _, _ = _build_playlist_stats(tr_records, y_tr)

                sig_tr = FeatureBuilder.compute_playlist_signals(
                    tr_records, tr_keys, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=True
                )
                sig_val = FeatureBuilder.compute_playlist_signals(
                    val_records, tr_keys, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=False
                )
                X_tr = hstack([X_base[train_idx], csr_matrix(sig_tr)]).tocsr()
                X_val = hstack([X_base[val_idx], csr_matrix(sig_val)]).tocsr()

                _, est = _fit_playlist_estimator(
                    X_tr, y_tr, int(np.sum(y_tr)), config.classification.min_playlist_size_for_logreg
                )
                oof_probs[val_idx] = est.predict_proba(X_val)[:, 1]

        preds_bin = (oof_probs >= config.classification.review_threshold).astype(int)
        roc_auc = float(roc_auc_score(y, oof_probs)) if len(np.unique(y)) == 2 else 0.5
        prec = float(precision_score(y, preds_bin, zero_division=0))
        rec = float(recall_score(y, preds_bin, zero_division=0))
        f1 = float(f1_score(y, preds_bin, zero_division=0))

        # Fit final model on all data
        full_keys, full_artists, tag_weights, ac_mean, ac_std = _build_playlist_stats(records, y)
        sig_full = FeatureBuilder.compute_playlist_signals(
            records, full_keys, full_artists, psize, exclude_self_in_training=True
        )
        X_full = hstack([X_base, csr_matrix(sig_full)]).tocsr()
        model_type, final_est = _fit_playlist_estimator(
            X_full, y, psize, config.classification.min_playlist_size_for_logreg
        )

        eval_reports.append(
            {
                "playlist_id": pid,
                "name": pname,
                "size": psize,
                "model_type": model_type,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "roc_auc": roc_auc,
                "low_auc_warning": roc_auc < 0.70,
            }
        )

        artifacts[pid] = PlaylistModelArtifact(
            playlist_id=pid,
            playlist_name=pname,
            playlist_size=psize,
            model_type=model_type,
            estimator=final_est,
            track_keys=full_keys,
            artist_counts=full_artists,
            tag_weights=tag_weights,
            acoustic_mean=ac_mean,
            acoustic_std=ac_std,
        )

    bundle = {
        "feature_builder": fb,
        "playlists": artifacts,
    }
    model_path = Path(config.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle, eval_reports
