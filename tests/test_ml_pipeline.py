"""Tests for ML feature engineering, GroupKFold training, and prediction."""

from pathlib import Path

from spotify_classifier.config import AppConfig, ClassificationConfig, PlaylistsConfig
from spotify_classifier.db import Database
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

    # 45 EDM tracks (triggers logreg_calibrated >= 40) across 15 distinct artists
    for i in range(45):
        sid = f"edm_{i}"
        tracks.append(
            {
                "spotify_id": sid,
                "name": f"EDM Track {i}",
                "normalized_name": f"EDM Track {i}",
                "artist_id": f"edm_art_{i % 15}",
                "artist_name": f"EDM Artist {i % 15}",
                "duration_ms": 200000,
                "release_year": 2022,
                "is_liked": 1,
            }
        )
        # Leave 5 tracks missing audio features to test imputation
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

    # 20 Ambient tracks (triggers centroid_cosine < 40) across 10 distinct artists
    for i in range(20):
        sid = f"amb_{i}"
        tracks.append(
            {
                "spotify_id": sid,
                "name": f"Ambient Track {i}",
                "normalized_name": f"Ambient Track {i}",
                "artist_id": f"amb_art_{i % 10}",
                "artist_name": f"Ambient Artist {i % 10}",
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

    # Unclassified liked tracks (one EDM-like with missing audio, one Ambient-like)
    tracks.extend(
        [
            {
                "spotify_id": "new_edm",
                "name": "New Club Song",
                "normalized_name": "New Club Song",
                "artist_id": "edm_art_0",
                "artist_name": "EDM Artist 0",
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
        db.upsert_track_tags(f"edm_{i}", "lastfm_track", [("electronic", 0.9), ("house", 0.8)])
    for i in range(20):
        db.upsert_track_tags(f"amb_{i}", "lastfm_track", [("ambient", 0.95), ("drone", 0.8)])

    db.upsert_track_tags("new_edm", "lastfm_track", [("electronic", 0.95), ("house", 0.85)])
    db.upsert_track_tags("new_amb", "lastfm_track", [("ambient", 0.95), ("drone", 0.85)])
    db.upsert_similar_tracks(
        "new_edm",
        [{"similar_artist": "EDM Artist 1", "similar_name": "EDM Track 1", "match_score": 0.9}],
    )


def test_ml_train_groupkfold_and_predict(tmp_path: Path):
    db_path = tmp_path / "library.db"
    model_path = tmp_path / "model_bundle.joblib"
    csv_path = tmp_path / "preds.csv"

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

    _, reports = evaluate_and_train(cfg, db)
    assert model_path.exists()
    assert len(reports) == 2

    by_pid = {r["playlist_id"]: r for r in reports}
    assert by_pid["pl_edm"]["model_type"] == "logreg_calibrated"
    assert by_pid["pl_ambient"]["model_type"] == "centroid_cosine"
    assert by_pid["pl_edm"]["roc_auc"] >= 0.85
    assert by_pid["pl_ambient"]["roc_auc"] >= 0.85
    assert by_pid["pl_edm"]["low_auc_warning"] is False

    run_id, preds = predict_unclassified(cfg, db, export_csv=csv_path)
    assert run_id
    assert csv_path.exists()

    pred_map = {(p["spotify_id"], p["playlist_id"]): p for p in preds}
    assert ("new_edm", "pl_edm") in pred_map
    assert ("new_amb", "pl_ambient") in pred_map

    edm_pred = pred_map[("new_edm", "pl_edm")]
    assert 0.0 <= edm_pred["probability"] <= 1.0
    assert edm_pred["bucket"] in ("auto", "review")
    assert "electronic" in edm_pred["explanation_json"]["top_tags"]
    assert "edm artist 1 - edm track 1" in edm_pred["explanation_json"]["similar_tracks_in_playlist"]

    amb_pred = pred_map[("new_amb", "pl_ambient")]
    assert len(amb_pred["explanation_json"]["closest_audio_features"]) == 2
