"""Configuration and environment settings loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Environment variables loaded from .env or process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    spotify_client_id: str = ""
    spotify_redirect_uri: str = "http://127.0.0.1:8888/callback"
    lastfm_api_key: str = ""
    app_user_agent: str = "SpotifyClassifier/0.1.0 (https://github.com/yourname/spotify-classifier)"


class PlaylistsConfig(BaseModel):
    target_ids: list[str] = Field(default_factory=list)
    min_tracks_for_training: int = Field(default=10, ge=1)
    fallback_playlist_id: str | None = None


class EnrichmentConfig(BaseModel):
    negative_cache_ttl_days: int = Field(default=30, ge=0)
    min_track_tags_before_artist_fallback: int = Field(default=3, ge=0)
    enable_musicbrainz_fallback: bool = True
    enable_lastfm_similar: bool = True


class RateLimitsConfig(BaseModel):
    reccobeats_rps: float = Field(default=5.0, gt=0.0)
    lastfm_rps: float = Field(default=4.0, gt=0.0)
    musicbrainz_rps: float = Field(default=1.0, gt=0.0, le=1.0)


class ClassificationConfig(BaseModel):
    max_playlists_per_track: int = Field(default=3, ge=1)
    auto_add_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    review_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    min_playlist_size_for_logreg: int = Field(default=40, ge=1)
    tag_stoplist: list[str] = Field(
        default_factory=lambda: [
            "seen live",
            "favorites",
            "favourite",
            "my music",
            "spotify",
            "albums i own",
            "under 2000 listeners",
        ]
    )

    @field_validator("auto_add_threshold")
    @classmethod
    def check_thresholds(cls, v: float, info: Any) -> float:
        return v


class AppConfig(BaseModel):
    database_path: Path = Path("data/library.db")
    model_path: Path = Path("data/model_bundle.joblib")
    playlists: PlaylistsConfig = Field(default_factory=PlaylistsConfig)
    enrichment: EnrichmentConfig = Field(default_factory=EnrichmentConfig)
    rate_limits: RateLimitsConfig = Field(default_factory=RateLimitsConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    env: EnvSettings = Field(default_factory=EnvSettings)


def load_config(
    config_path: Path | str = "config.yaml",
    env_file: Path | str | None = ".env",
) -> AppConfig:
    """Load YAML configuration and environment settings."""
    path = Path(config_path)
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                raw = loaded

    if env_file is not None:
        env = EnvSettings(_env_file=env_file)
    else:
        env = EnvSettings(_env_file=None)

    raw["env"] = env
    return AppConfig.model_validate(raw)
