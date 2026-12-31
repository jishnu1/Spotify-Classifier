"""Typer CLI entrypoints for Spotify Classifier."""

from __future__ import annotations

import asyncio
import json
import re
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from spotify_classifier.clients.discogs import DiscogsClient
from spotify_classifier.clients.listenbrainz import ListenBrainzClient
from spotify_classifier.clients.musicbrainz import MusicBrainzClient
from spotify_classifier.clients.reccobeats import ReccoBeatsClient
from spotify_classifier.clients.spotify import SpotifyClient
from spotify_classifier.config import AppConfig, load_config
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


def _load(config_path: Path, env_file: Path | None) -> tuple[AppConfig, Database]:
    resolved_env = env_file if env_file and env_file.exists() else None
    cfg = load_config(config_path=config_path, env_file=resolved_env)
    db = Database(cfg.database_path)
    db.init_schema()
    return cfg, db


@app.command()
def sync(
    playlists_only: bool = typer.Option(
        False,
        "--playlists-only",
        help="Only sync playlist metadata (IDs and names), skipping liked tracks and playlist items.",
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Authenticate with Spotify (OAuth 2.0 PKCE) and sync Liked Songs + target playlists."""
    cfg, db = _load(config_path, env_file)

    def _log(msg: str) -> None:
        print(msg, flush=True)

    async def _run() -> dict[str, int]:
        async with SpotifyClient(
            client_id=cfg.env.spotify_client_id,
            redirect_uri=cfg.env.spotify_redirect_uri,
            user_agent=cfg.env.app_user_agent,
            on_progress=_log,
        ) as sp:
            return await sync_library(
                cfg, db, sp, playlists_only=playlists_only, on_progress=_log
            )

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
    _, db = _load(config_path, env_file)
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
    retry_errors: bool = typer.Option(
        False, "--retry-errors", help="Retry tracks with previous 'error' status."
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        "-n",
        min=1,
        help="Only enrich the N most recently added tracks (useful for testing).",
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Enrich uncached tracks via ReccoBeats, ListenBrainz, Discogs, and MusicBrainz."""
    cfg, db = _load(config_path, env_file)
    rl = cfg.enrichment.rate_limits

    def _log(msg: str) -> None:
        print(msg, flush=True)

    async def _run() -> dict[str, int]:
        async with (
            ReccoBeatsClient(
                rps=rl.reccobeats_rps, user_agent=cfg.env.app_user_agent
            ) as rb,
            ListenBrainzClient(
                user_agent=cfg.env.app_user_agent,
                token=cfg.env.listenbrainz_token,
                rps=rl.listenbrainz_rps,
            ) as lb,
            MusicBrainzClient(
                user_agent=cfg.env.app_user_agent, rps=rl.musicbrainz_rps
            ) as mb,
            DiscogsClient(
                token=cfg.env.discogs_token,
                user_agent=cfg.env.app_user_agent,
                rpm=rl.discogs_rpm,
            ) as dc,
        ):
            return await enrich_tracks(
                cfg,
                db,
                reccobeats=rb,
                listenbrainz=lb,
                musicbrainz=mb,
                discogs=dc,
                retry_errors=retry_errors,
                limit=limit,
                on_progress=_log,
            )

    stats = asyncio.run(_run())

    table = Table(title="Enrichment Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right")
    for k, v in stats.items():
        table.add_row(k, str(v))
    console.print(table)


@app.command()
def train(
    ablation: bool = typer.Option(
        False,
        "--ablation",
        help="Run GroupKFold ablation study across Audio, Tags/Discogs, Graph Sim, and Full Hybrid.",
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Train per-playlist classifiers and print leakage-free GroupKFold(artist_id) metrics."""
    cfg, db = _load(config_path, env_file)
    bundle, reports, ablation_rows = evaluate_and_train(cfg, db, run_ablation=ablation)

    table = Table(title="GroupKFold(artist_id) Evaluation Report (Leakage-Free)")
    table.add_column("Playlist", style="bold")
    table.add_column("Size", justify="right")
    table.add_column("Model")
    table.add_column("Prec", justify="right")
    table.add_column("Rec", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("ROC-AUC", justify="right")
    table.add_column("PR-AUC", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("Opt Th", justify="right")
    table.add_column("Status")

    for r in reports:
        status = (
            "[yellow]LOW AUC (<0.70)[/yellow]"
            if r["low_auc_warning"]
            else "[green]OK[/green]"
        )
        table.add_row(
            r["name"],
            str(r["size"]),
            r["model_type"],
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['macro_f1']:.3f}",
            f"{r['roc_auc']:.3f}",
            f"{r['pr_auc']:.3f}",
            f"{r['brier']:.3f}",
            f"{r['optimal_threshold']:.2f}",
            status,
        )
    console.print(table)

    if ablation and ablation_rows:
        ab_table = Table(title="Feature Ablation Study (GroupKFold Mean)")
        ab_table.add_column("Feature Subset", style="cyan")
        ab_table.add_column("Macro-F1", justify="right")
        ab_table.add_column("ROC-AUC", justify="right")
        ab_table.add_column("PR-AUC", justify="right")
        ab_table.add_column("Brier", justify="right")
        for row in ablation_rows:
            ab_table.add_row(
                row["feature_set"],
                f"{row['macro_f1']:.3f}",
                f"{row['roc_auc']:.3f}",
                f"{row['pr_auc']:.3f}",
                f"{row['brier']:.3f}",
            )
        console.print(ab_table)

        cmp_rows = bundle.get("model_comparison") or []
        if cmp_rows:
            cmp_table = Table(title="Model Comparison (GroupKFold Mean)")
            cmp_table.add_column("Model Family", style="cyan")
            cmp_table.add_column("Macro-F1", justify="right")
            cmp_table.add_column("ROC-AUC", justify="right")
            cmp_table.add_column("PR-AUC", justify="right")
            cmp_table.add_column("Brier", justify="right")
            for row in cmp_rows:
                cmp_table.add_row(
                    row["model"],
                    f"{row['macro_f1']:.3f}",
                    f"{row['roc_auc']:.3f}",
                    f"{row['pr_auc']:.3f}",
                    f"{row['brier']:.3f}",
                )
            console.print(cmp_table)

        temp = bundle.get("temporal_report")
        if temp:
            t_table = Table(
                title=f"Temporal Holdout (Train <{temp['cutoff_year']} -> Test {temp['cutoff_year']}+)"
            )
            t_table.add_column("Train Tracks", justify="right")
            t_table.add_column("Val Tracks", justify="right")
            t_table.add_column("Playlists", justify="right")
            t_table.add_column("Macro-F1", justify="right")
            t_table.add_column("ROC-AUC", justify="right")
            t_table.add_column("PR-AUC", justify="right")
            t_table.add_column("Brier", justify="right")
            t_table.add_row(
                str(temp["train_tracks"]),
                str(temp["val_tracks"]),
                str(temp["playlists_evaluated"]),
                f"{temp['macro_f1']:.3f}",
                f"{temp['roc_auc']:.3f}",
                f"{temp['pr_auc']:.3f}",
                f"{temp['brier']:.3f}",
            )
            console.print(t_table)

        miss = bundle.get("missingness_report") or {}
        if miss:
            m_table = Table(title="Enrichment Coverage Drift (MNAR Check)")
            m_table.add_column("Release Era", style="cyan")
            m_table.add_column("Tracks", justify="right")
            m_table.add_column("Audio Cov.", justify="right")
            m_table.add_column("MBID Cov.", justify="right")
            m_table.add_column("Tag Cov.", justify="right")
            for era, vals in miss.items():
                m_table.add_row(
                    era,
                    str(int(vals["count"])),
                    f"{vals['audio_coverage'] * 100:.1f}%",
                    f"{vals['mbid_coverage'] * 100:.1f}%",
                    f"{vals['tag_coverage'] * 100:.1f}%",
                )
            console.print(m_table)


@app.command()
def predict(
    export_csv: Path | None = typer.Option(
        None, "--export-csv", help="Optional CSV export path."
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Predict playlists for unclassified Liked Songs (dry-run)."""
    cfg, db = _load(config_path, env_file)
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
    include_auto: bool = typer.Option(
        False, "--include-auto", help="Also review 'auto' bucket predictions."
    ),
    playlist: str | None = typer.Option(
        None,
        "--playlist",
        "-p",
        help="Filter to a target playlist name (case-insensitive substring match).",
    ),
    auto_open: bool = typer.Option(
        False,
        "--auto-open",
        help="Automatically open each track in Spotify/browser when shown.",
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Interactive CLI review (o/y/n/skip/u/q) with Spotify links and acceptance-rate tracking."""
    _, db = _load(config_path, env_file)
    buckets = ["review", "auto"] if include_auto else ["review"]
    rows = db.get_predictions(buckets=buckets, decisions=["pending"])
    if playlist:
        needle = playlist.strip().lower()
        def _norm_name(s: str) -> str:
            return re.sub(r"[^\w\s&+-]", "", s).strip().lower()
        exact = [r for r in rows if _norm_name(str(r["playlist_name"])) == needle]
        if exact:
            rows = exact
        else:
            pat = re.compile(rf"\b{re.escape(needle)}\b")
            rows = [r for r in rows if pat.search(str(r["playlist_name"]).lower())]
    if not rows:
        console.print("[yellow]No pending predictions to review.[/yellow]")
        return

    if playlist:
        profiles = db.get_playlist_profiles(playlist_filter=playlist)
        if profiles:
            pf = profiles[0]
            a = pf["audio"]
            artist_str = ", ".join(f"{n} ({c})" for n, c in pf["top_artists"][:4]) or "-"
            tag_str = ", ".join(t for t, _ in pf["top_tags"][:5]) or "-"
            console.print(
                f"\n[bold underline]Playlist Guide: {pf['name']} ({pf['size']} tracks)[/bold underline]"
            )
            console.print(f"  Top artists: {artist_str}")
            console.print(f"  Top tags:    {tag_str}")
            if a and a.get("audio_n"):
                console.print(
                    f"  Avg audio:   tempo={a['tempo']:.0f} BPM, energy={a['energy']:.2f}, "
                    f"dance={a['danceability']:.2f}, valence={a['valence']:.2f}, "
                    f"acoustic={a['acousticness']:.2f}"
                )
            if pf["overlaps"]:
                ov = ", ".join(
                    f"{nm} ({pct * 100:.0f}%)" for nm, _, pct in pf["overlaps"]
                )
                console.print(f"  Overlaps:    {ov}")

    run_id = rows[0]["run_id"]
    history: list[int] = []
    i = 0
    while i < len(rows):
        r = rows[i]
        idx = i + 1
        sid = r["spotify_id"]
        spotify_url = f"https://open.spotify.com/track/{sid}"
        spotify_uri = f"spotify:track:{sid}"
        expl = json.loads(r["explanation_json"]) if r["explanation_json"] else {}
        console.print(
            f"\n[bold][{idx}/{len(rows)}][/bold] {r['artist_name']} - [cyan]{r['track_name']}[/cyan] "
            f"-> [green]{r['playlist_name']}[/green] (p={r['probability']:.2f}, {r['bucket']})"
        )
        console.print(f"  Listen: {spotify_url}  ([dim]{spotify_uri}[/dim])")
        has_signal = False
        if expl.get("top_tags"):
            console.print(f"  Tags/Taxonomy: {', '.join(expl['top_tags'])}")
            has_signal = True
        if expl.get("closest_audio_features"):
            console.print(
                f"  Audio match: {', '.join(expl['closest_audio_features'])}"
            )
            has_signal = True
        if expl.get("similar_recording_mbids_in_playlist"):
            console.print(
                f"  Similar recordings in playlist: {len(expl['similar_recording_mbids_in_playlist'])}"
            )
            has_signal = True
        if expl.get("similar_artist_mbids_in_playlist"):
            console.print(
                f"  Similar artists in playlist: {len(expl['similar_artist_mbids_in_playlist'])}"
            )
            has_signal = True
        if not has_signal:
            console.print(
                "  [yellow]Note: No tags/audio/similarity (prediction relies on basic track metadata / artist prior)[/yellow]"
            )

        if auto_open:
            webbrowser.open(spotify_url)

        undone = False
        while True:
            choice = Prompt.ask(
                "Add to playlist? (o=open, u=undo)",
                choices=["o", "y", "n", "skip", "u", "q"],
                default="skip",
            )
            if choice == "o":
                webbrowser.open(spotify_url)
                continue
            if choice == "u":
                if not history:
                    console.print("  [yellow]Nothing to undo yet.[/yellow]")
                    continue
                prev_i = history.pop()
                prev_r = rows[prev_i]
                db.update_prediction_decision(
                    run_id, prev_r["spotify_id"], prev_r["playlist_id"], "pending"
                )
                console.print(
                    f"  [yellow]Undid:[/yellow] {prev_r['artist_name']} - "
                    f"{prev_r['track_name']} (reset to pending)."
                )
                i = prev_i
                undone = True
                break
            break

        if undone:
            continue
        if choice == "q":
            break
        if choice == "y":
            db.update_prediction_decision(
                run_id, sid, r["playlist_id"], "approved"
            )
        elif choice == "n":
            db.update_prediction_decision(
                run_id, sid, r["playlist_id"], "rejected"
            )
        history.append(i)
        i += 1

    stats = db.get_acceptance_stats(run_id=run_id)
    rate_str = (
        f"{stats['acceptance_rate'] * 100:.1f}%"
        if stats["acceptance_rate"] is not None
        else "N/A"
    )
    console.print(
        f"\n[bold]Review summary (run_id={run_id}):[/bold] "
        f"approved={stats['approved']}, rejected={stats['rejected']}, "
        f"pending={stats['pending']}, acceptance_rate={rate_str}"
    )


@app.command()
def apply(
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--no-dry-run",
        help="Default dry-run previews playlist diffs; pass --no-dry-run to write to Spotify.",
    ),
    include_auto: bool = typer.Option(
        False, "--include-auto", help="Include pending 'auto' bucket predictions."
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Safely apply approved/auto predictions to Spotify via POST /v1/playlists/{id}/items."""
    cfg, db = _load(config_path, env_file)

    async def _run() -> dict[str, dict]:
        if dry_run:
            return await apply_predictions(
                db, spotify=None, dry_run=True, include_auto=include_auto
            )
        async with SpotifyClient(
            client_id=cfg.env.spotify_client_id,
            redirect_uri=cfg.env.spotify_redirect_uri,
            user_agent=cfg.env.app_user_agent,
        ) as sp:
            return await apply_predictions(
                db, spotify=sp, dry_run=False, include_auto=include_auto
            )

    diff = asyncio.run(_run())
    if not diff:
        console.print("[yellow]Nothing to apply.[/yellow]")
        return

    prefix = "[DRY RUN] " if dry_run else "[APPLIED] "
    for pid, info in diff.items():
        table = Table(
            title=f"{prefix}{info['playlist_name']} ({pid}) — +{len(info['uris'])} tracks"
        )
        table.add_column("Track", style="bold")
        table.add_column("Artist")
        table.add_column("Prob", justify="right")
        for t in info["tracks"]:
            table.add_row(t["track_name"], t["artist_name"], f"{t['probability']:.2f}")
        console.print(table)


@app.command()
def stats(
    run_id: str | None = typer.Option(
        None, "--run-id", help="Show stats for a specific prediction run_id."
    ),
    all_runs: bool = typer.Option(
        False, "--all-runs", help="Aggregate review stats across all saved runs."
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Show saved review and acceptance-rate stats by playlist and confidence bucket."""
    _, db = _load(config_path, env_file)
    label, rows = db.get_review_stats_by_playlist(run_id=run_id, all_runs=all_runs)
    if not rows:
        console.print("[yellow]No prediction runs found in database.[/yellow]")
        return

    def _fmt_rate(acc: int, rej: int) -> str:
        tot = acc + rej
        if tot == 0:
            return "-"
        return f"{acc}/{tot} ({acc / tot * 100:.1f}%)"

    table = Table(title=f"Review & Acceptance Stats ({label})")
    table.add_column("Playlist", style="bold")
    table.add_column("Auto Acc.", justify="right")
    table.add_column("Review Acc.", justify="right")
    table.add_column("Total Acc.", justify="right")
    table.add_column("Approved", justify="right")
    table.add_column("Applied", justify="right")
    table.add_column("Pending", justify="right")

    totals = {
        "auto_accepted": 0,
        "auto_rejected": 0,
        "review_accepted": 0,
        "review_rejected": 0,
        "approved": 0,
        "applied": 0,
        "rejected": 0,
        "pending": 0,
    }
    for r in rows:
        for k in totals:
            totals[k] += r[k]
        tot_acc = r["approved"] + r["applied"]
        table.add_row(
            r["playlist_name"],
            _fmt_rate(r["auto_accepted"], r["auto_rejected"]),
            _fmt_rate(r["review_accepted"], r["review_rejected"]),
            _fmt_rate(tot_acc, r["rejected"]),
            str(r["approved"]),
            str(r["applied"]),
            str(r["pending"]),
        )

    table.add_section()
    grand_acc = totals["approved"] + totals["applied"]
    table.add_row(
        "[bold]Combined[/bold]",
        f"[bold]{_fmt_rate(totals['auto_accepted'], totals['auto_rejected'])}[/bold]",
        f"[bold]{_fmt_rate(totals['review_accepted'], totals['review_rejected'])}[/bold]",
        f"[bold]{_fmt_rate(grand_acc, totals['rejected'])}[/bold]",
        f"[bold]{totals['approved']}[/bold]",
        f"[bold]{totals['applied']}[/bold]",
        f"[bold]{totals['pending']}[/bold]",
    )
    console.print(table)


@app.command()
def describe(
    playlist: str | None = typer.Option(
        None,
        "--playlist",
        "-p",
        help="Filter to a target playlist name (case-insensitive substring; comma-separate to compare several).",
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    env_file: Path | None = typer.Option(Path(".env"), "--env"),
) -> None:
    """Describe target playlists (top artists, tags, audio vibe, and playlist overlap)."""
    _, db = _load(config_path, env_file)
    if playlist and "," in playlist:
        profiles = []
        seen: set[str] = set()
        for part in playlist.split(","):
            term = part.strip()
            if not term:
                continue
            for pf in db.get_playlist_profiles(playlist_filter=term):
                if pf["playlist_id"] not in seen:
                    seen.add(pf["playlist_id"])
                    profiles.append(pf)
    else:
        profiles = db.get_playlist_profiles(playlist_filter=playlist)

    if not profiles:
        console.print("[yellow]No matching target playlists found.[/yellow]")
        return

    table = Table(title="Target Playlist Profiles")
    table.add_column("Playlist", style="bold")
    table.add_column("Size", justify="right")
    table.add_column("BPM", justify="right")
    table.add_column("Energy", justify="right")
    table.add_column("Dance", justify="right")
    table.add_column("Valence", justify="right")
    table.add_column("Acoustic", justify="right")
    table.add_column("Avg Yr", justify="right")
    for pf in profiles:
        a = pf["audio"]
        has_a = bool(a and a.get("audio_n"))
        table.add_row(
            pf["name"],
            str(pf["size"]),
            f"{a['tempo']:.0f}" if has_a else "-",
            f"{a['energy']:.2f}" if has_a else "-",
            f"{a['danceability']:.2f}" if has_a else "-",
            f"{a['valence']:.2f}" if has_a else "-",
            f"{a['acousticness']:.2f}" if has_a else "-",
            f"{a['avg_year']:.0f}" if a and a.get("avg_year") else "-",
        )
    console.print(table)

    for pf in profiles:
        console.print(f"\n[bold cyan]{pf['name']}[/bold cyan] ({pf['size']} tracks)")
        artists = ", ".join(f"{n} ({c})" for n, c in pf["top_artists"]) or "-"
        tags = ", ".join(f"{t} ({c})" for t, c in pf["top_tags"]) or "-"
        console.print(f"  Top artists: {artists}")
        console.print(f"  Top tags:    {tags}")
        if pf["overlaps"]:
            ov = ", ".join(
                f"{nm}: {cnt} shared ({pct * 100:.0f}%)"
                for nm, cnt, pct in pf["overlaps"]
            )
            console.print(f"  Most similar (overlap): {ov}")
        else:
            console.print("  Most similar (overlap): none")
