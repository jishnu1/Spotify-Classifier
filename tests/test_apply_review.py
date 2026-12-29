"""Integration tests for interactive review, acceptance-rate tracking, and safe apply."""

import json
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from spotify_classifier.cli import app
from spotify_classifier.clients.spotify import SPOTIFY_API_BASE, SpotifyClient
from spotify_classifier.db import Database
from spotify_classifier.pipeline import apply_predictions


def _seed_predictions(db: Database, count: int = 121) -> str:
    db.init_schema()
    db.upsert_playlists([{"playlist_id": "pl_1", "name": "Target Mix", "is_target": 1}])
    tracks = [
        {
            "spotify_id": f"tr_{i}",
            "name": f"Song {i}",
            "normalized_name": f"Song {i}",
            "artist_id": "art_1",
            "artist_name": "Artist 1",
            "is_liked": 1,
        }
        for i in range(count)
    ]
    db.upsert_tracks(tracks)

    # Mark tr_last as ALREADY in playlist_tracks to verify duplicate protection
    db.upsert_playlist_tracks("pl_1", [{"spotify_id": f"tr_{count - 1}"}])

    run_id = "run_test_1"
    preds = [
        {
            "run_id": run_id,
            "spotify_id": f"tr_{i}",
            "playlist_id": "pl_1",
            "probability": 0.85 if i == 0 else 0.60,
            "bucket": "auto" if i == 0 else "review",
            "explanation_json": {
                "top_tags": ["style:synthwave"],
                "closest_audio_features": ["energy"],
            },
            "user_decision": "pending" if i == 0 else "approved",
        }
        for i in range(count)
    ]
    db.upsert_predictions(preds)
    return run_id


@pytest.mark.asyncio
async def test_apply_dry_run_default_duplicate_guard_and_100_chunking(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    # 121 tracks where 1 is already in playlist_tracks -> 120 eligible -> [100, 20] batches
    run_id = _seed_predictions(db, count=121)

    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps(
            {
                "access_token": "tok",
                "refresh_token": "ref",
                "expires_at": 9999999999,
            }
        ),
        encoding="utf-8",
    )

    # 1. Default dry_run=True makes 0 HTTP calls and skips already-present tr_120
    with respx.mock(assert_all_called=True):
        diff = await apply_predictions(db, spotify=None, include_auto=True, run_id=run_id)
        assert "pl_1" in diff
        assert len(diff["pl_1"]["uris"]) == 120
        assert "spotify:track:tr_120" not in diff["pl_1"]["uris"]
        assert diff["pl_1"]["uris"][0] == "spotify:track:tr_0"

    # 2. Live apply batches 120 URIs into 100 + 20 POST requests
    posted_batches: list[list[str]] = []

    def _capture_post(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posted_batches.append(body["uris"])
        return httpx.Response(201, json={"snapshot_id": "snap_new"})

    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"{SPOTIFY_API_BASE}/playlists/pl_1/items").mock(
            side_effect=_capture_post
        )
        async with SpotifyClient(client_id="cid", token_path=token_path) as sp:
            applied = await apply_predictions(
                db, spotify=sp, dry_run=False, include_auto=True, run_id=run_id
            )
            assert len(applied["pl_1"]["uris"]) == 120

            # Re-running live apply must make 0 POST calls (already applied + in playlist_tracks)
            re_applied = await apply_predictions(
                db, spotify=sp, dry_run=False, include_auto=True, run_id=run_id
            )
            assert re_applied == {}

    assert [len(b) for b in posted_batches] == [100, 20]

    stats = db.get_acceptance_stats(run_id=run_id)
    assert stats["applied"] == 120
    assert stats["approved"] == 1  # tr_120 skipped because already in playlist
    assert stats["acceptance_rate"] == 1.0


def test_cli_review_acceptance_rate_and_apply_dry_run_default(tmp_path: Path):
    db_path = tmp_path / "library.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f'database_path: "{db_path.as_posix()}"\n', encoding="utf-8")

    db = Database(db_path)
    db.init_schema()
    db.upsert_playlists([{"playlist_id": "pl_1", "name": "Indie", "is_target": 1}])
    db.upsert_tracks(
        [
            {
                "spotify_id": "s1",
                "name": "T1",
                "normalized_name": "T1",
                "artist_id": "a1",
                "artist_name": "A1",
                "is_liked": 1,
            },
            {
                "spotify_id": "s2",
                "name": "T2",
                "normalized_name": "T2",
                "artist_id": "a1",
                "artist_name": "A1",
                "is_liked": 1,
            },
            {
                "spotify_id": "s3",
                "name": "T3",
                "normalized_name": "T3",
                "artist_id": "a1",
                "artist_name": "A1",
                "is_liked": 1,
            },
        ]
    )
    db.upsert_predictions(
        [
            {
                "run_id": "r1",
                "spotify_id": "s1",
                "playlist_id": "pl_1",
                "probability": 0.65,
                "bucket": "review",
                "explanation_json": {
                    "top_tags": ["style:indie"],
                    "closest_audio_features": ["energy"],
                },
                "user_decision": "pending",
            },
            {
                "run_id": "r1",
                "spotify_id": "s2",
                "playlist_id": "pl_1",
                "probability": 0.55,
                "bucket": "review",
                "explanation_json": {
                    "top_tags": ["genre:rock"],
                    "closest_audio_features": ["tempo"],
                },
                "user_decision": "pending",
            },
            {
                "run_id": "r1",
                "spotify_id": "s3",
                "playlist_id": "pl_1",
                "probability": 0.50,
                "bucket": "review",
                "explanation_json": {
                    "top_tags": ["tag:alt"],
                    "closest_audio_features": ["valence"],
                },
                "user_decision": "pending",
            },
        ]
    )

    runner = CliRunner()
    res_review = runner.invoke(
        app, ["review", "--config", str(cfg_path)], input="y\nn\nskip\n"
    )
    assert res_review.exit_code == 0
    assert "acceptance_rate=50.0%" in res_review.stdout

    preds = {r["spotify_id"]: r["user_decision"] for r in db.get_predictions(run_id="r1")}
    assert preds == {"s1": "approved", "s2": "rejected", "s3": "pending"}

    stats = db.get_acceptance_stats(run_id="r1")
    assert stats == {
        "pending": 1,
        "approved": 1,
        "rejected": 1,
        "applied": 0,
        "reviewed": 2,
        "acceptance_rate": 0.5,
    }

    # Default `apply` (no flags) must run in DRY RUN mode
    res_apply_default = runner.invoke(app, ["apply", "--config", str(cfg_path)])
    assert res_apply_default.exit_code == 0
    assert "[DRY RUN]" in res_apply_default.stdout
    assert "T1" in res_apply_default.stdout
    assert "T2" not in res_apply_default.stdout
    assert "T3" not in res_apply_default.stdout

    # Confirm s1 is still 'approved' (not mutated by default dry-run)
    preds_after = {
        r["spotify_id"]: r["user_decision"] for r in db.get_predictions(run_id="r1")
    }
    assert preds_after["s1"] == "approved"
