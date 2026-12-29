"""Multi-label training, leakage-free GroupKFold(artist_id) evaluation, ablation, and model comparison."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize as l2_normalize

from spotify_classifier.config import AppConfig
from spotify_classifier.db import Database
from spotify_classifier.ml.features import (
    ACOUSTIC_COLUMNS,
    FeatureBuilder,
    GraphFeatureScaler,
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
    graph_scaler: GraphFeatureScaler | None = None
    optimal_threshold: float | None = None


@dataclass
class FoldCache:
    """Precomputed leakage-free feature blocks for a single GroupKFold split."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    tr_records: list[TrackRecord]
    val_records: list[TrackRecord]
    X_audio_tr: csr_matrix
    X_tags_tr: csr_matrix
    X_audio_val: csr_matrix
    X_tags_val: csr_matrix
    X_dense_audio_tr: np.ndarray
    X_dense_audio_val: np.ndarray
    X_svd_tr: np.ndarray
    X_svd_val: np.ndarray


def _fit_playlist_estimator(
    X: csr_matrix,
    y: np.ndarray,
    playlist_size: int,
    min_logreg_size: int,
    groups: np.ndarray | None = None,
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
        if groups is not None:
            unique_groups = len(set(groups))
            cv_folds = min(3, unique_groups, pos_count, neg_count)
            if cv_folds >= 2:
                splits = list(GroupKFold(n_splits=cv_folds).split(X, y, groups))
                if all(len(np.unique(y[tr])) == 2 for tr, _ in splits):
                    clf = CalibratedClassifierCV(base, method="sigmoid", cv=splits)
                    clf.fit(X, y)
                    return "logreg_calibrated", clf
        else:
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


def _find_optimal_f1_threshold(
    y_true: np.ndarray, oof_probs: np.ndarray, fallback: float
) -> float:
    if len(np.unique(y_true)) < 2:
        return fallback
    prec, rec, thresholds = precision_recall_curve(y_true, oof_probs)
    if len(thresholds) == 0:
        return fallback
    denom = prec[:-1] + rec[:-1]
    f1s = np.divide(
        2.0 * prec[:-1] * rec[:-1],
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


def _compute_metrics(
    y: np.ndarray, oof_probs: np.ndarray, threshold: float
) -> dict[str, float]:
    preds_bin = (oof_probs >= threshold).astype(int)
    has_both = len(np.unique(y)) == 2
    roc_auc = float(roc_auc_score(y, oof_probs)) if has_both else 0.5
    pr_auc = float(average_precision_score(y, oof_probs)) if has_both else 0.0
    brier = float(brier_score_loss(y, np.clip(oof_probs, 0.0, 1.0)))
    prec = float(precision_score(y, preds_bin, zero_division=0))
    rec = float(recall_score(y, preds_bin, zero_division=0))
    f1 = float(f1_score(y, preds_bin, zero_division=0))
    macro_f1 = float(f1_score(y, preds_bin, average="macro", zero_division=0))
    opt_th = _find_optimal_f1_threshold(y, oof_probs, fallback=threshold)
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "optimal_threshold": opt_th,
    }


def _build_fold_caches(
    records: list[TrackRecord],
    groups: np.ndarray,
    y_dummy: np.ndarray,
    n_splits: int,
    svd_components: int = 32,
) -> list[FoldCache]:
    gkf = GroupKFold(n_splits=n_splits)
    caches: list[FoldCache] = []
    for train_idx, val_idx in gkf.split(np.zeros(len(records)), y_dummy, groups):
        tr_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        # Fit preprocessing STRICTLY inside the training fold (no leakage)
        fb_fold = FeatureBuilder()
        X_audio_tr, X_tags_tr = fb_fold.fit_transform_blocks(tr_records)
        X_audio_val, X_tags_val = fb_fold.transform_blocks(val_records)

        # Raw acoustic matrix preserving NaNs for tree models (native NaN handling)
        X_dense_audio_tr = np.array([r.acoustic_values for r in tr_records], dtype=float)
        X_dense_audio_val = np.array([r.acoustic_values for r in val_records], dtype=float)

        n_tag_cols = X_tags_tr.shape[1]
        eff_k = min(svd_components, max(0, n_tag_cols - 1), max(0, len(tr_records) - 1))
        if eff_k >= 2:
            svd = TruncatedSVD(n_components=eff_k, random_state=42)
            X_svd_tr = svd.fit_transform(X_tags_tr)
            X_svd_val = svd.transform(X_tags_val)
        else:
            X_svd_tr = np.zeros((len(tr_records), 0), dtype=float)
            X_svd_val = np.zeros((len(val_records), 0), dtype=float)

        caches.append(
            FoldCache(
                train_idx=train_idx,
                val_idx=val_idx,
                tr_records=tr_records,
                val_records=val_records,
                X_audio_tr=X_audio_tr,
                X_tags_tr=X_tags_tr,
                X_audio_val=X_audio_val,
                X_tags_val=X_tags_val,
                X_dense_audio_tr=X_dense_audio_tr,
                X_dense_audio_val=X_dense_audio_val,
                X_svd_tr=X_svd_tr,
                X_svd_val=X_svd_val,
            )
        )
    return caches


def _evaluate_playlist_with_caches(
    fold_caches: list[FoldCache],
    y: np.ndarray,
    groups: np.ndarray,
    review_threshold: float,
    min_logreg_size: int,
    mode: str = "full_hybrid",
    model_family: str = "logreg",
) -> dict[str, float]:
    n_total = len(y)
    oof_probs = np.zeros(n_total, dtype=float)

    if not fold_caches or np.sum(y == 1) < 2 or np.sum(y == 0) < 2:
        return _compute_metrics(y, oof_probs, review_threshold)

    for fc in fold_caches:
        y_tr = y[fc.train_idx]
        groups_tr = groups[fc.train_idx]
        if np.sum(y_tr == 1) == 0 or np.sum(y_tr == 0) == 0:
            oof_probs[fc.val_idx] = float(np.mean(y_tr))
            continue

        if model_family == "dummy":
            dummy = DummyClassifier(strategy="prior")
            dummy.fit(np.zeros((len(y_tr), 1)), y_tr)
            oof_probs[fc.val_idx] = dummy.predict_proba(
                np.zeros((len(fc.val_idx), 1))
            )[:, 1]
            continue

        tr_rec_mbids, tr_art_mbids, tr_artists, _, _, _ = _build_playlist_stats(
            fc.tr_records, y_tr
        )
        raw_sim_tr = FeatureBuilder.compute_graph_similarity(
            fc.tr_records, tr_rec_mbids, tr_art_mbids
        )
        raw_sim_val = FeatureBuilder.compute_graph_similarity(
            fc.val_records, tr_rec_mbids, tr_art_mbids
        )
        graph_scaler = GraphFeatureScaler()
        sim_tr = graph_scaler.fit_transform(raw_sim_tr)
        sim_val = graph_scaler.transform(raw_sim_val)

        prior_tr = FeatureBuilder.compute_artist_prior(
            fc.tr_records, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=True
        )
        prior_val = FeatureBuilder.compute_artist_prior(
            fc.val_records,
            tr_artists,
            int(np.sum(y_tr)),
            exclude_self_in_training=False,
        )

        if model_family == "hist_gbt":
            X_tr_dense = np.hstack(
                [fc.X_dense_audio_tr, sim_tr, prior_tr, fc.X_svd_tr]
            )
            X_val_dense = np.hstack(
                [fc.X_dense_audio_val, sim_val, prior_val, fc.X_svd_val]
            )
            gbt = HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=6,
                learning_rate=0.08,
                class_weight="balanced",
                random_state=42,
            )
            gbt.fit(X_tr_dense, y_tr)
            oof_probs[fc.val_idx] = gbt.predict_proba(X_val_dense)[:, 1]
            continue

        X_tr = _compose_features(
            fc.X_audio_tr, fc.X_tags_tr, sim_tr, prior_tr, mode
        )
        X_val = _compose_features(
            fc.X_audio_val, fc.X_tags_val, sim_val, prior_val, mode
        )
        if X_tr.shape[1] == 0:
            oof_probs[fc.val_idx] = float(np.mean(y_tr))
            continue

        _, est = _fit_playlist_estimator(
            X_tr, y_tr, int(np.sum(y_tr)), min_logreg_size, groups=groups_tr
        )
        oof_probs[fc.val_idx] = est.predict_proba(X_val)[:, 1]

    return _compute_metrics(y, oof_probs, review_threshold)


def _evaluate_temporal_holdout(
    records: list[TrackRecord],
    Y: np.ndarray,
    review_threshold: float,
    min_logreg_size: int,
    cutoff_year: int = 2025,
) -> dict[str, Any] | None:
    """Train on tracks released before cutoff_year, evaluate on cutoff_year+."""
    years = np.array([r.release_year if r.release_year is not None else -1 for r in records])
    tr_idx = np.where((years > 0) & (years < cutoff_year))[0]
    val_idx = np.where(years >= cutoff_year)[0]
    if len(tr_idx) < 20 or len(val_idx) < 10:
        return None

    tr_records = [records[i] for i in tr_idx]
    val_records = [records[i] for i in val_idx]
    groups_tr = np.array([r.artist_id for r in tr_records])

    fb_t = FeatureBuilder()
    X_audio_tr, X_tags_tr = fb_t.fit_transform_blocks(tr_records)
    X_audio_val, X_tags_val = fb_t.transform_blocks(val_records)

    aucs: list[float] = []
    pr_aucs: list[float] = []
    macro_f1s: list[float] = []
    briers: list[float] = []
    evaluated_playlists = 0

    for col_idx in range(Y.shape[1]):
        y_tr = Y[tr_idx, col_idx]
        y_val = Y[val_idx, col_idx]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2:
            continue

        tr_rec_mbids, tr_art_mbids, tr_artists, _, _, _ = _build_playlist_stats(
            tr_records, y_tr
        )
        graph_scaler = GraphFeatureScaler()
        sim_tr = graph_scaler.fit_transform(
            FeatureBuilder.compute_graph_similarity(
                tr_records, tr_rec_mbids, tr_art_mbids
            )
        )
        sim_val = graph_scaler.transform(
            FeatureBuilder.compute_graph_similarity(
                val_records, tr_rec_mbids, tr_art_mbids
            )
        )
        prior_tr = FeatureBuilder.compute_artist_prior(
            tr_records, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=True
        )
        prior_val = FeatureBuilder.compute_artist_prior(
            val_records, tr_artists, int(np.sum(y_tr)), exclude_self_in_training=False
        )
        X_tr = _compose_features(X_audio_tr, X_tags_tr, sim_tr, prior_tr, "full_hybrid")
        X_val = _compose_features(
            X_audio_val, X_tags_val, sim_val, prior_val, "full_hybrid"
        )
        _, est = _fit_playlist_estimator(
            X_tr, y_tr, int(np.sum(y_tr)), min_logreg_size, groups=groups_tr
        )
        probs = est.predict_proba(X_val)[:, 1]
        m = _compute_metrics(y_val, probs, review_threshold)
        aucs.append(m["roc_auc"])
        pr_aucs.append(m["pr_auc"])
        macro_f1s.append(m["macro_f1"])
        briers.append(m["brier"])
        evaluated_playlists += 1

    if evaluated_playlists == 0:
        return None
    return {
        "cutoff_year": cutoff_year,
        "train_tracks": int(len(tr_idx)),
        "val_tracks": int(len(val_idx)),
        "playlists_evaluated": evaluated_playlists,
        "macro_f1": float(np.mean(macro_f1s)),
        "roc_auc": float(np.mean(aucs)),
        "pr_auc": float(np.mean(pr_aucs)),
        "brier": float(np.mean(briers)),
    }


def _compute_missingness_report(
    records: list[TrackRecord], cutoff_year: int = 2025
) -> dict[str, dict[str, float]]:
    """Summarize audio/tag/MBID missingness across pre-cutoff vs cutoff+ tracks."""
    buckets = {
        f"<{cutoff_year}": [
            r for r in records if r.release_year is not None and r.release_year < cutoff_year
        ],
        f"{cutoff_year}+": [
            r for r in records if r.release_year is not None and r.release_year >= cutoff_year
        ],
    }
    report: dict[str, dict[str, float]] = {}
    for label, group in buckets.items():
        if not group:
            continue
        n = float(len(group))
        report[label] = {
            "count": n,
            "audio_coverage": sum(1 for r in group if not np.isnan(r.acoustic_values[0])) / n,
            "mbid_coverage": sum(1 for r in group if r.recording_mbid) / n,
            "tag_coverage": sum(1 for r in group if r.namespaced_tags) / n,
        }
    return report


def evaluate_and_train(
    config: AppConfig,
    db: Database,
    run_ablation: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Train per-playlist classifiers with leakage-free GroupKFold(artist_id) and optional ablation."""
    records, playlist_meta, Y = load_training_data(
        db, min_tracks_for_training=config.playlists.min_tracks_for_training
    )
    if not records or not playlist_meta:
        raise RuntimeError(
            "No target playlists with enough tracks found. Run 'sync' and check config.yaml playlists.target_ids."
        )

    groups = np.array([r.artist_id for r in records])
    n_unique_artists = len(set(groups))
    n_splits = min(5, n_unique_artists)
    fold_caches = (
        _build_fold_caches(records, groups, Y[:, 0], n_splits=n_splits)
        if n_splits >= 2
        else []
    )

    # Fit final FeatureBuilder on full training set for inference bundle
    fb = FeatureBuilder()
    X_audio, X_tags = fb.fit_transform_blocks(records)

    eval_reports: list[dict[str, Any]] = []
    artifacts: dict[str, PlaylistModelArtifact] = {}

    ablation_modes = [
        ("Audio Only", "audio_only"),
        ("Tags/Discogs Only", "tags_only"),
        ("Graph Similarity Only", "graph_only"),
        ("Full Hybrid", "full_hybrid"),
    ]
    ablation_accum: dict[str, list[dict[str, float]]] = {
        label: [] for label, _ in ablation_modes
    }

    comparison_families = [
        ("Dummy (Prior)", "dummy"),
        ("LogReg (Calibrated)", "logreg"),
        ("HistGBT (Native NaN+SVD)", "hist_gbt"),
    ]
    comparison_accum: dict[str, list[dict[str, float]]] = {
        label: [] for label, _ in comparison_families
    }

    for col_idx, pmeta in enumerate(playlist_meta):
        pid = pmeta["playlist_id"]
        pname = pmeta["name"]
        psize = pmeta["count"]
        y = Y[:, col_idx]

        metrics = _evaluate_playlist_with_caches(
            fold_caches,
            y,
            groups,
            config.classification.review_threshold,
            config.classification.min_playlist_size_for_logreg,
            mode="full_hybrid",
            model_family="logreg",
        )

        if run_ablation:
            for label, mode in ablation_modes:
                m = (
                    metrics
                    if mode == "full_hybrid"
                    else _evaluate_playlist_with_caches(
                        fold_caches,
                        y,
                        groups,
                        config.classification.review_threshold,
                        config.classification.min_playlist_size_for_logreg,
                        mode=mode,
                        model_family="logreg",
                    )
                )
                ablation_accum[label].append(m)

            for label, family in comparison_families:
                m = (
                    metrics
                    if family == "logreg"
                    else _evaluate_playlist_with_caches(
                        fold_caches,
                        y,
                        groups,
                        config.classification.review_threshold,
                        config.classification.min_playlist_size_for_logreg,
                        mode="full_hybrid",
                        model_family=family,
                    )
                )
                comparison_accum[label].append(m)

        # Fit final model on all training data
        rec_mbids, art_mbids, artist_counts, tag_weights, ac_mean, ac_std = (
            _build_playlist_stats(records, y)
        )
        graph_scaler = GraphFeatureScaler()
        sim_full = graph_scaler.fit_transform(
            FeatureBuilder.compute_graph_similarity(records, rec_mbids, art_mbids)
        )
        prior_full = FeatureBuilder.compute_artist_prior(
            records, artist_counts, psize, exclude_self_in_training=True
        )
        X_full = _compose_features(
            X_audio, X_tags, sim_full, prior_full, "full_hybrid"
        )
        model_type, final_est = _fit_playlist_estimator(
            X_full,
            y,
            psize,
            config.classification.min_playlist_size_for_logreg,
            groups=groups,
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
                "pr_auc": metrics["pr_auc"],
                "brier": metrics["brier"],
                "optimal_threshold": metrics["optimal_threshold"],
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
            graph_scaler=graph_scaler,
            optimal_threshold=metrics["optimal_threshold"],
        )

    ablation_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    temporal_report: dict[str, Any] | None = None
    missingness_report: dict[str, dict[str, float]] = {}

    if run_ablation:
        for label, _ in ablation_modes:
            vals = ablation_accum[label]
            ablation_rows.append(
                {
                    "feature_set": label,
                    "macro_f1": float(np.mean([v["macro_f1"] for v in vals])),
                    "roc_auc": float(np.mean([v["roc_auc"] for v in vals])),
                    "pr_auc": float(np.mean([v["pr_auc"] for v in vals])),
                    "brier": float(np.mean([v["brier"] for v in vals])),
                }
            )
        for label, _ in comparison_families:
            vals = comparison_accum[label]
            comparison_rows.append(
                {
                    "model": label,
                    "macro_f1": float(np.mean([v["macro_f1"] for v in vals])),
                    "roc_auc": float(np.mean([v["roc_auc"] for v in vals])),
                    "pr_auc": float(np.mean([v["pr_auc"] for v in vals])),
                    "brier": float(np.mean([v["brier"] for v in vals])),
                }
            )
        temporal_report = _evaluate_temporal_holdout(
            records,
            Y,
            config.classification.review_threshold,
            config.classification.min_playlist_size_for_logreg,
            cutoff_year=2025,
        )
        missingness_report = _compute_missingness_report(records, cutoff_year=2025)

    bundle = {
        "feature_builder": fb,
        "playlists": artifacts,
        "model_comparison": comparison_rows,
        "temporal_report": temporal_report,
        "missingness_report": missingness_report,
    }
    model_path = Path(config.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle, eval_reports, ablation_rows
