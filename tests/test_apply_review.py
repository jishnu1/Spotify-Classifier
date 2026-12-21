"""Tests for interactive review and safe apply (Milestone 5)."""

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


def _seed_predictions(db: Database, count: int = 120) -> str:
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

    run_id = "run_test_1"
    preds = [
        {
            "run_id": run_id,
            "spotify_id": f"tr_{i}",
            "playlist_id": "pl_1",
            "probability": 0.85 if i == 0 else 0.60,
            "bucket": "auto" if i == 0 else "review",
            "explanation_json": {"top_tags": ["indie"], "closest_audio_features": ["energy"]},
            "user_decision": "pending" if i == 0 else "approved",
        }
        for i in range(count)
    ]
    db.upsert_predictions(preds)
    return run_id


@pytest.mark.asyncio
async def test_apply_dry_run_and_chunked_idempotent_live_apply(tmp_path: Path):
    db = Database(tmp_path / "library.db")
    run_id = _seed_predictions(db, count=120)

    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps({"access_token": "tok", "refresh_token": "ref", "expires_at": 9999999999}),
        encoding="utf-8",
    )

    # 1. Dry-run with include_auto=True: 120 tracks, 0 HTTP calls, status unchanged
    with respx.mock(assert_all_called=True):
        diff = await apply_predictions(db, spotify=None, dry_run=True, include_auto=True, run_id=run_id)
        assert "pl_1" in diff
        assert len(diff["pl_1"]["uris"]) == 120
        assert diff["pl_1"]["uris"][0] == "spotify:track:tr_0"

    # 2. Live apply: batches 120 URIs into 100 + 20 POST requests
    posted_batches: list[list[str]] = []

    def _capture_post(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posted_batches.append(body["uris"])
        return httpx.Response(201, json={"snapshot_id": "snap_new"})

    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"{SPOTIFY_API_BASE}/playlists/pl_1/items").mock(side_effect=_capture_post)
        async with SpotifyClient(client_id="cid", token_path=token_path) as sp:
            applied = await apply_predictions(
                db, spotify=sp, dry_run=False, include_auto=True, run_id=run_id
            )
            assert len(applied["pl_1"]["uris"]) == 120

            # Re-running live apply must make 0 POST calls
            re_applied = await apply_predictions(
                db, spotify=sp, dry_run=False, include_auto=True, run_id=run_id
            )
            assert re_applied == {}

    assert [len(b) for b in posted_batches] == [100, 20]

    rows = db.get_predictions(run_id=run_id)
    assert all(r["user_decision"] == "applied" for r in rows)


def test_cli_review_and_apply_dry_run(tmp_path: Path):
    db_path = tmp_path / "library.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f'database_path: "{db_path}"\n', encoding="utf-8")

    db = Database(db_path)
    db.init_schema()
    db.upsert_playlists([{"playlist_id": "pl_1", "name": "Indie", "is_target": 1}])
    db.upsert_tracks(
        [
            {"spotify_id": "s1", "name": "T1", "normalized_name": "T1", "artist_id": "a1", "artist_name": "A1", "is_liked": 1},
            {"spotify_id": "s2", "name": "T2", "normalized_name": "T2", "artist_id": "a1", "artist_name": "A1", "is_liked": 1},
        ]
    )
    db.upsert_predictions(
        [
            {
                "run_id": "r1",
                "spotify_id": "s1",
                "playlist_id": "pl_1",
                "probability": 0.60,
                "bucket": "review",
                "explanation_json": {"top_tags": ["indie"], "closest_audio_features": ["energy"]},
                "user_decision": "pending",
            },
            {
                "run_id": "r1",
                "spotify_id": "s2",
                "playlist_id": "pl_1",
                "probability": 0.55,
                "bucket": "review",
                "explanation_json": {"top_tags": ["rock"], "closest_audio_features": ["tempo"]},
                "user_decision": "pending",
            },
        ]
    )

    runner = CliRunner()
    res_review = runner.invoke(app, ["review", "--config", str(cfg_path)], input="y\nn\n")
    assert res_review.exit_code == 0

    preds = {r["spotify_id"]: r["user_decision"] for r in db.get_predictions(run_id="r1")}
    assert preds == {"s1": "approved", "s2": "rejected"}

    res_apply = runner.invoke(app, ["apply", "--dry-run", "--config", str(cfg_path)])
    assert res_apply.exit_code == 0
    assert "[DRY RUN]" in res_apply.stdout
    assert "T1" in res_apply.stdout
    assert "T2" not in res_apply.stdout
