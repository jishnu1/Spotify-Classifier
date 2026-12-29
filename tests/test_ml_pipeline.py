"""Tests for 4-block ML feature engineering, GroupKFold, ablation, and prediction."""

from pathlib import Path

from sklearn.model_selection import GroupKFold
from typer.testing import CliRunner

from spotify_classifier.cli import app
from spotify_classifier.config import AppConfig, ClassificationConfig, PlaylistsConfig
from spotify_classifier.db import Database
from spotify_classifier.ml.features import FeatureBuilder, load_training_data
from spotify_classifier.ml.predict import predict_unclassified
from spotify_classifier.ml.train import evaluate_and_train


def _seed_synthetic_library(db: Database) -> None:
    db.init_schema()
    db.upsert_playlists(
        [
            {"playlist_id": "pl_edm", "name": "EDM Bangers", "is_target": 1},
            {"playlist_id": "pl_ambient", "name": "Ambient Sleep", "is_target": 1},
        ]
    )

    tracks = []
    audio = []
    edm_items = []
    ambient_items = []

    # 45 EDM tracks (triggers logreg_calibrated >= 40) across 15 artists
    for i in range(45):
        sid = f"edm_{i}"
        tracks.append(
            {
                "spotify_id": sid,
                "name": f"EDM Track {i}",
                "normalized_name": f"EDM Track {i}",
                "artist_id": f"edm_art_{i % 15}",
                "artist_name": f"EDM Artist {i % 15}",
                "recording_mbid": f"rec_edm_{i}",
                "artist_mbid": f"art_mb_edm_{i % 15}",
                "record_label": "Anjunabeats",
                "duration_ms": 200000,
                "release_year": 2022,
                "is_liked": 1,
            }
        )
        # Leave some tracks missing audio features to verify imputation + indicators
        if i % 9 != 0:
            audio.append(
                {
                    "spotify_id": sid,
                    "acousticness": 0.05,
                    "danceability": 0.85,
                    "energy": 0.92,
                    "instrumentalness": 0.1,
                    "liveness": 0.15,
                    "loudness": -4.0,
                    "speechiness": 0.06,
                    "tempo": 128.0,
                    "valence": 0.75,
                }
            )
        edm_items.append({"spotify_id": sid})

    # 20 Ambient tracks (triggers centroid_cosine < 40) across 10 artists
    for i in range(20):
        sid = f"amb_{i}"
        tracks.append(
            {
                "spotify_id": sid,
                "name": f"Ambient Track {i}",
                "normalized_name": f"Ambient Track {i}",
                "artist_id": f"amb_art_{i % 10}",
                "artist_name": f"Ambient Artist {i % 10}",
                "recording_mbid": f"rec_amb_{i}",
                "artist_mbid": f"art_mb_amb_{i % 10}",
                "record_label": "Warp Records",
                "duration_ms": 360000,
                "release_year": 2019,
                "is_liked": 1,
            }
        )
        if i % 5 != 0:
            audio.append(
                {
                    "spotify_id": sid,
                    "acousticness": 0.90,
                    "danceability": 0.15,
                    "energy": 0.12,
                    "instrumentalness": 0.88,
                    "liveness": 0.08,
                    "loudness": -22.0,
                    "speechiness": 0.03,
                    "tempo": 65.0,
                    "valence": 0.20,
                }
            )
        ambient_items.append({"spotify_id": sid})

    # Unclassified liked tracks (including one missing audio features completely)
    tracks.extend(
        [
            {
                "spotify_id": "new_edm",
                "name": "New Club Song",
                "normalized_name": "New Club Song",
                "artist_id": "new_edm_art",
                "artist_name": "New Club Artist",
                "recording_mbid": "rec_new_edm",
                "artist_mbid": "art_mb_new_edm",
                "record_label": "Anjunabeats",
                "duration_ms": 205000,
                "release_year": 2024,
                "is_liked": 1,
            },
            {
                "spotify_id": "new_amb",
                "name": "New Drift",
                "normalized_name": "New Drift",
                "artist_id": "new_amb_art",
                "artist_name": "New Ambient Artist",
                "recording_mbid": "rec_new_amb",
                "artist_mbid": "art_mb_new_amb",
                "record_label": "Warp Records",
                "duration_ms": 350000,
                "release_year": 2023,
                "is_liked": 1,
            },
        ]
    )
    audio.append(
        {
            "spotify_id": "new_amb",
            "acousticness": 0.92,
            "danceability": 0.14,
            "energy": 0.10,
            "instrumentalness": 0.90,
            "liveness": 0.09,
            "loudness": -23.0,
            "speechiness": 0.03,
            "tempo": 62.0,
            "valence": 0.18,
        }
    )

    db.upsert_tracks(tracks)
    db.upsert_audio_features(audio)
    db.upsert_playlist_tracks("pl_edm", edm_items)
    db.upsert_playlist_tracks("pl_ambient", ambient_items)

    for i in range(45):
        db.upsert_track_tags(f"edm_{i}", "discogs_genre", [("electronic", 0.7)])
        db.upsert_track_tags(f"edm_{i}", "discogs_style", [("house", 1.0)])
        db.upsert_track_tags(f"edm_{i}", "lb_bulk_tag", [("club", 0.9)])
        # Link similar recordings/artists within EDM cluster
        db.upsert_similar_recordings(
            f"rec_edm_{i}", [(f"rec_edm_{(i + 1) % 45}", 0.9)]
        )
        db.upsert_similar_artists(
            f"art_mb_edm_{i % 15}", [(f"art_mb_edm_{(i + 1) % 15}", 0.8)]
        )

    for i in range(20):
        db.upsert_track_tags(f"amb_{i}", "discogs_genre", [("electronic", 0.7)])
        db.upsert_track_tags(f"amb_{i}", "discogs_style", [("ambient", 1.0)])
        db.upsert_track_tags(f"amb_{i}", "mb_isrc", [("drone", 0.85)])
        db.upsert_similar_recordings(
            f"rec_amb_{i}", [(f"rec_amb_{(i + 1) % 20}", 0.9)]
        )
        db.upsert_similar_artists(
            f"art_mb_amb_{i % 10}", [(f"art_mb_amb_{(i + 1) % 10}", 0.8)]
        )

    db.upsert_track_tags("new_edm", "discogs_genre", [("electronic", 0.7)])
    db.upsert_track_tags("new_edm", "discogs_style", [("house", 1.0)])
    db.upsert_track_tags("new_edm", "lb_bulk_tag", [("club", 0.9)])
    db.upsert_similar_recordings("rec_new_edm", [("rec_edm_1", 0.92)])
    db.upsert_similar_artists("art_mb_new_edm", [("art_mb_edm_1", 0.85)])

    db.upsert_track_tags("new_amb", "discogs_genre", [("electronic", 0.7)])
    db.upsert_track_tags("new_amb", "discogs_style", [("ambient", 1.0)])
    db.upsert_track_tags("new_amb", "mb_isrc", [("drone", 0.9)])
    db.upsert_similar_recordings("rec_new_amb", [("rec_amb_1", 0.91)])
    db.upsert_similar_artists("art_mb_new_amb", [("art_mb_amb_1", 0.82)])


def test_4_block_features_imputation_and_groupkfold_no_leakage(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    _seed_synthetic_library(db)

    records, _, Y = load_training_data(db, min_tracks_for_training=10)
    fb = FeatureBuilder()
    X_audio, X_tags = fb.fit_transform_blocks(records)

    # 11 acoustic columns + 9 missingness indicator columns (for the 9 ReccoBeats features) = 20
    assert X_audio.shape == (65, 20)

    vocab = set(fb.tag_vectorizer.get_feature_names_out())
    assert "style:house" in vocab
    assert "style:ambient" in vocab
    assert "genre:electronic" in vocab
    assert "label:warp_records" in vocab
    assert "label:anjunabeats" in vocab
    assert "tag:club" in vocab
    assert "tag:drone" in vocab

    # Verify GroupKFold strictly separates artist_ids between train and val splits
    groups = [r.artist_id for r in records]
    gkf = GroupKFold(n_splits=5)
    for tr_idx, val_idx in gkf.split(X_audio, Y[:, 0], groups):
        tr_artists = {groups[i] for i in tr_idx}
        val_artists = {groups[i] for i in val_idx}
        assert tr_artists.isdisjoint(val_artists)


def test_train_ablation_and_predict_pipeline(tmp_path: Path):
    db_path = tmp_path / "library.db"
    model_path = tmp_path / "model_bundle.joblib"
    csv_path = tmp_path / "predictions.csv"

    db = Database(db_path)
    _seed_synthetic_library(db)

    cfg = AppConfig(
        database_path=db_path,
        model_path=model_path,
        playlists=PlaylistsConfig(
            target_ids=["pl_edm", "pl_ambient"],
            min_tracks_for_training=10,
        ),
        classification=ClassificationConfig(
            min_playlist_size_for_logreg=40,
            review_threshold=0.45,
            auto_add_threshold=0.75,
        ),
    )

    _, reports, ablation_rows = evaluate_and_train(cfg, db, run_ablation=True)
    assert model_path.exists()
    assert len(reports) == 2

    by_pid = {r["playlist_id"]: r for r in reports}
    assert by_pid["pl_edm"]["model_type"] == "logreg_calibrated"
    assert by_pid["pl_ambient"]["model_type"] == "centroid_cosine"
    assert by_pid["pl_edm"]["roc_auc"] >= 0.85
    assert by_pid["pl_ambient"]["roc_auc"] >= 0.85
    assert by_pid["pl_edm"]["low_auc_warning"] is False

    ab_names = [row["feature_set"] for row in ablation_rows]
    assert ab_names == [
        "Audio Only",
        "Tags/Discogs Only",
        "Graph Similarity Only",
        "Full Hybrid",
    ]
    full_ab = ablation_rows[-1]
    assert full_ab["macro_f1"] >= 0.80
    assert full_ab["roc_auc"] >= 0.85

    run_id, preds = predict_unclassified(cfg, db, export_csv=csv_path)
    assert run_id
    assert csv_path.exists()

    pred_map = {(p["spotify_id"], p["playlist_id"]): p for p in preds}
    assert ("new_edm", "pl_edm") in pred_map
    assert ("new_amb", "pl_ambient") in pred_map

    edm_pred = pred_map[("new_edm", "pl_edm")]
    assert 0.0 <= edm_pred["probability"] <= 1.0
    assert edm_pred["bucket"] in ("auto", "review")
    assert "style:house" in edm_pred["explanation_json"]["top_tags"]
    assert "rec_edm_1" in edm_pred["explanation_json"]["similar_recording_mbids_in_playlist"]
    assert "art_mb_edm_1" in edm_pred["explanation_json"]["similar_artist_mbids_in_playlist"]

    amb_pred = pred_map[("new_amb", "pl_ambient")]
    assert len(amb_pred["explanation_json"]["closest_audio_features"]) == 2


def test_cli_train_ablation_and_predict(tmp_path: Path):
    db_path = tmp_path / "library.db"
    model_path = tmp_path / "model.joblib"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
database_path: "{db_path.as_posix()}"
model_path: "{model_path.as_posix()}"
playlists:
  target_ids: ["pl_edm", "pl_ambient"]
  min_tracks_for_training: 10
""",
        encoding="utf-8",
    )

    db = Database(db_path)
    _seed_synthetic_library(db)

    runner = CliRunner()
    res_train = runner.invoke(app, ["train", "--ablation", "--config", str(cfg_path)])
    assert res_train.exit_code == 0
    assert "Feature Ablation Study" in res_train.stdout
    assert "Audio Only" in res_train.stdout
    assert "Full Hybrid" in res_train.stdout

    res_pred = runner.invoke(app, ["predict", "--config", str(cfg_path)])
    assert res_pred.exit_code == 0
    assert "New Club Song" in res_pred.stdout
    assert "New Drift" in res_pred.stdout
