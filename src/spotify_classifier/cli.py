"""Typer CLI entrypoints for Spotify Classifier."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from spotify_classifier.clients.lastfm import LastFmClient
from spotify_classifier.clients.musicbrainz import MusicBrainzClient
from spotify_classifier.clients.reccobeats import ReccoBeatsClient
from spotify_classifier.clients.spotify import SpotifyClient
from spotify_classifier.config import load_config
from spotify_classifier.db import Database
from spotify_classifier.ml.predict import predict_unclassified
from spotify_classifier.ml.train import evaluate_and_train
from spotify_classifier.pipeline import apply_predictions, enrich_tracks, sync_library

app = typer.Typer(
    name="spotify-classifier",
    help="Classify unplaylisted Spotify Liked Songs into user-owned playlists.",
    no_args_is_help=True,
)
console = Console()


def _load(config_path: Path, env_file: Path | None):
    cfg = load_config(config_path=config_path, env_file=env_file)
    db = Database(cfg.database_path)
    db.init_schema()
    return cfg, db


@app.command()
def sync(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Authenticate with Spotify and sync Liked Songs + playlists into SQLite."""
    cfg, db = _load(config_path, env_file if env_file and env_file.exists() else None)

    async def _run() -> dict[str, int]:
        async with SpotifyClient(
            client_id=cfg.env.spotify_client_id,
            redirect_uri=cfg.env.spotify_redirect_uri,
            user_agent=cfg.env.app_user_agent,
        ) as sp:
            return await sync_library(cfg, db, sp)

    stats = asyncio.run(_run())
    console.print(
        f"[green]Sync complete:[/green] {stats['liked_tracks']} liked tracks, "
        f"{stats['playlists']} playlists, {stats['playlist_tracks']} playlist entries."
    )


@app.command("list-playlists")
def list_playlists(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """List synced user playlists with track counts."""
    _, db = _load(config_path, env_file if env_file and env_file.exists() else None)
    playlists = db.get_playlists()
    table = Table(title="Synced Spotify Playlists")
    table.add_column("Playlist ID", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Tracks", justify="right")
    table.add_column("Target", justify="center")
    for p in playlists:
        table.add_row(
            p["playlist_id"],
            p["name"],
            str(p["track_count"]),
            "yes" if p["is_target"] else "no",
        )
    console.print(table)


@app.command()
def enrich(
    retry_errors: bool = typer.Option(False, "--retry-errors", help="Retry tracks with previous 'error' status."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Enrich uncached tracks via ReccoBeats, Last.fm, and MusicBrainz fallback."""
    cfg, db = _load(config_path, env_file if env_file and env_file.exists() else None)

    async def _run() -> dict[str, int]:
        async with (
            ReccoBeatsClient(rps=cfg.rate_limits.reccobeats_rps, user_agent=cfg.env.app_user_agent) as rb,
            LastFmClient(api_key=cfg.env.lastfm_api_key, user_agent=cfg.env.app_user_agent, rps=cfg.rate_limits.lastfm_rps) as lfm,
            MusicBrainzClient(user_agent=cfg.env.app_user_agent, rps=cfg.rate_limits.musicbrainz_rps) as mb,
        ):
            return await enrich_tracks(cfg, db, reccobeats=rb, lastfm=lfm, musicbrainz=mb, retry_errors=retry_errors)

    stats = asyncio.run(_run())
    console.print(f"[green]Enrichment complete:[/green] {stats}")


@app.command()
def train(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Train classifiers and print GroupKFold evaluation report per playlist."""
    cfg, db = _load(config_path, env_file if env_file and env_file.exists() else None)
    _, reports = evaluate_and_train(cfg, db)

    table = Table(title="GroupKFold(artist_id) Evaluation Report")
    table.add_column("Playlist", style="bold")
    table.add_column("Size", justify="right")
    table.add_column("Model")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("ROC-AUC", justify="right")
    table.add_column("Status")

    for r in reports:
        status = "[yellow]LOW AUC (<0.70)[/yellow]" if r["low_auc_warning"] else "[green]OK[/green]"
        table.add_row(
            r["name"],
            str(r["size"]),
            r["model_type"],
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['f1']:.3f}",
            f"{r['roc_auc']:.3f}",
            status,
        )
    console.print(table)


@app.command()
def predict(
    export_csv: Path | None = typer.Option(None, "--export-csv", help="Optional CSV export path."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Predict playlists for unclassified Liked Songs (dry-run)."""
    cfg, db = _load(config_path, env_file if env_file and env_file.exists() else None)
    run_id, preds = predict_unclassified(cfg, db, export_csv=export_csv)

    table = Table(title=f"Predictions (run_id={run_id})")
    table.add_column("Track", style="bold")
    table.add_column("Artist")
    table.add_column("Target Playlist", style="cyan")
    table.add_column("Prob", justify="right")
    table.add_column("Bucket")
    for p in preds:
        table.add_row(
            p["track_name"],
            p["artist_name"],
            p["playlist_name"],
            f"{p['probability']:.2f}",
            p["bucket"],
        )
    console.print(table)


@app.command()
def review(
    include_auto: bool = typer.Option(False, "--include-auto", help="Also review 'auto' bucket predictions."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Interactive CLI review (y/n/skip) for predicted playlist assignments."""
    _, db = _load(config_path, env_file if env_file and env_file.exists() else None)
    buckets = ["review", "auto"] if include_auto else ["review"]
    rows = db.get_predictions(buckets=buckets, decisions=["pending"])
    if not rows:
        console.print("[yellow]No pending predictions to review.[/yellow]")
        return

    for idx, r in enumerate(rows, 1):
        expl = json.loads(r["explanation_json"]) if r["explanation_json"] else {}
        console.print(
            f"\n[bold][{idx}/{len(rows)}][/bold] {r['artist_name']} - [cyan]{r['track_name']}[/cyan] "
            f"-> [green]{r['playlist_name']}[/green] (p={r['probability']:.2f}, {r['bucket']})"
        )
        if expl.get("top_tags"):
            console.print(f"  Tags: {', '.join(expl['top_tags'])}")
        if expl.get("closest_audio_features"):
            console.print(f"  Audio match: {', '.join(expl['closest_audio_features'])}")
        if expl.get("similar_tracks_in_playlist"):
            console.print(f"  Similar in playlist: {', '.join(expl['similar_tracks_in_playlist'])}")

        choice = Prompt.ask("Add to playlist?", choices=["y", "n", "skip", "q"], default="skip")
        if choice == "q":
            break
        if choice == "y":
            db.update_prediction_decision(r["run_id"], r["spotify_id"], r["playlist_id"], "approved")
        elif choice == "n":
            db.update_prediction_decision(r["run_id"], r["spotify_id"], r["playlist_id"], "rejected")


@app.command()
def apply(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print playlist diffs without calling Spotify."),
    include_auto: bool = typer.Option(False, "--include-auto", help="Include pending 'auto' bucket predictions."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Write approved/auto predictions to Spotify via POST /v1/playlists/{id}/items."""
    cfg, db = _load(config_path, env_file if env_file and env_file.exists() else None)

    async def _run() -> dict[str, dict]:
        if dry_run:
            return await apply_predictions(db, spotify=None, dry_run=True, include_auto=include_auto)
        async with SpotifyClient(
            client_id=cfg.env.spotify_client_id,
            redirect_uri=cfg.env.spotify_redirect_uri,
            user_agent=cfg.env.app_user_agent,
        ) as sp:
            return await apply_predictions(db, spotify=sp, dry_run=False, include_auto=include_auto)

    diff = asyncio.run(_run())
    if not diff:
        console.print("[yellow]Nothing to apply.[/yellow]")
        return

    prefix = "[DRY RUN] " if dry_run else ""
    for pid, info in diff.items():
        table = Table(title=f"{prefix}{info['playlist_name']} ({pid}) — +{len(info['uris'])} tracks")
        table.add_column("Track", style="bold")
        table.add_column("Artist")
        table.add_column("Prob", justify="right")
        for t in info["tracks"]:
            table.add_row(t["track_name"], t["artist_name"], f"{t['probability']:.2f}")
        console.print(table)
