"""Tests for Pydantic v2 configuration and environment loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from spotify_classifier.config import (
    ClassificationConfig,
    RateLimitsConfig,
    load_config,
)


def test_load_config_from_yaml_and_env(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
database_path: "data/custom.db"
model_path: "data/custom_model.joblib"
playlists:
  target_ids: ["pl1", "pl2"]
  min_tracks_for_training: 15
  fallback_playlist_id: "pl_catchall"
enrichment:
  negative_cache_ttl_days: 14
  enable_musicbrainz_isrc_fallback: true
  enable_discogs_enrichment: true
  enable_listenbrainz_similarity: false
  rate_limits:
    reccobeats_rps: 4.0
    listenbrainz_rps: 3.0
    discogs_rpm: 50
    musicbrainz_rps: 0.9
classification:
  max_playlists_per_track: 2
  auto_add_threshold: 0.80
  review_threshold: 0.50
  min_playlist_size_for_logreg: 35
""",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        """
SPOTIFY_CLIENT_ID=sp_cid_123
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback
DISCOGS_TOKEN=disc_tok_456
LISTENBRAINZ_TOKEN=lb_tok_789
APP_USER_AGENT=TestApp/0.2.0
""",
        encoding="utf-8",
    )

    cfg = load_config(config_path=cfg_file, env_file=env_file)
    assert cfg.database_path == Path("data/custom.db")
    assert cfg.model_path == Path("data/custom_model.joblib")
    assert cfg.playlists.target_ids == ["pl1", "pl2"]
    assert cfg.playlists.fallback_playlist_id == "pl_catchall"
    assert cfg.enrichment.negative_cache_ttl_days == 14
    assert cfg.enrichment.enable_listenbrainz_similarity is False
    assert cfg.enrichment.rate_limits.discogs_rpm == 50
    assert cfg.enrichment.rate_limits.musicbrainz_rps == 0.9
    assert cfg.classification.max_playlists_per_track == 2
    assert cfg.env.spotify_client_id == "sp_cid_123"
    assert cfg.env.discogs_token == "disc_tok_456"
    assert cfg.env.listenbrainz_token == "lb_tok_789"
    assert cfg.env.app_user_agent == "TestApp/0.2.0"


def test_rate_limit_and_threshold_validation():
    with pytest.raises(ValidationError):
        RateLimitsConfig(musicbrainz_rps=1.5)

    with pytest.raises(ValidationError):
        RateLimitsConfig(discogs_rpm=60)

    with pytest.raises(ValidationError):
        ClassificationConfig(review_threshold=0.8, auto_add_threshold=0.5)
