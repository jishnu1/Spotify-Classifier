"""Pipeline orchestration for sync and 4-stage free API enrichment."""

from __future__ import annotations

import json
from typing import Callable

from spotify_classifier.clients.discogs import DiscogsClient
from spotify_classifier.clients.listenbrainz import ListenBrainzClient
from spotify_classifier.clients.musicbrainz import MusicBrainzClient
from spotify_classifier.clients.reccobeats import ReccoBeatsClient
from spotify_classifier.clients.spotify import SpotifyClient
from spotify_classifier.config import AppConfig
from spotify_classifier.db import Database
from spotify_classifier.normalize import (
    normalize_album,
    normalize_artist,
    normalize_for_cache_key,
    normalize_tag,
)


async def sync_library(
    config: AppConfig,
    db: Database,
    spotify: SpotifyClient,
    *,
    playlists_only: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Sync Liked Songs, user playlists, and target playlist items into SQLite."""
    db.init_schema()

    def _log(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    if not spotify.has_valid_token():
        _log("Opening browser for Spotify OAuth login...")
        await spotify.authenticate_interactive()

    liked_tracks: list[dict] = []
    if not playlists_only:
        _log("Fetching Liked Songs...")
        liked_tracks = await spotify.get_liked_tracks()
        db.upsert_tracks(liked_tracks)
        _log(f"Saved {len(liked_tracks)} liked tracks.")

    target_set = set(config.playlists.target_ids)
    _log("Fetching playlists...")
    playlists = await spotify.get_user_playlists()
    for p in playlists:
        p["is_target"] = 1 if p["playlist_id"] in target_set else 0
    db.upsert_playlists(playlists)
    _log(f"Saved {len(playlists)} playlists ({len(target_set)} targeted).")

    total_playlist_tracks = 0
    if not playlists_only:
        targets = [p for p in playlists if p["playlist_id"] in target_set]
        for idx, p in enumerate(targets, 1):
            pid = p["playlist_id"]
            _log(f"[{idx}/{len(targets)}] Syncing playlist: {p['name']} ({pid})")
            items = await spotify.get_playlist_items(pid)
            if items:
                db.upsert_tracks(items)
                db.upsert_playlist_tracks(pid, items)
                total_playlist_tracks += len(items)
            _log(f"  Saved {len(items)} tracks from {p['name']}.")

    return {
        "liked_tracks": len(liked_tracks),
        "playlists": len(playlists),
        "playlist_tracks": total_playlist_tracks,
    }


async def enrich_tracks(
    config: AppConfig,
    db: Database,
    reccobeats: ReccoBeatsClient | None = None,
    listenbrainz: ListenBrainzClient | None = None,
    musicbrainz: MusicBrainzClient | None = None,
    discogs: DiscogsClient | None = None,
    retry_errors: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    """Run deterministic 4-stage enrichment waterfall with SQLite caching."""
    db.init_schema()
    ttl = config.enrichment.negative_cache_ttl_days

    allowed_ids: set[str] | None = None
    if limit is not None:
        with db.session() as conn:
            rows = conn.execute(
                "SELECT spotify_id FROM tracks ORDER BY added_at DESC, spotify_id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            allowed_ids = {str(r["spotify_id"]) for r in rows}

    def _filter_limit(rows: list) -> list:
        if allowed_ids is None:
            return rows
        return [r for r in rows if r["spotify_id"] in allowed_ids]
    stats: dict[str, int] = {
        "reccobeats_found": 0,
        "reccobeats_missed": 0,
        "listenbrainz_mbid_found": 0,
        "listenbrainz_mbid_missed": 0,
        "musicbrainz_found": 0,
        "musicbrainz_missed": 0,
        "listenbrainz_tags_found": 0,
        "listenbrainz_sim_found": 0,
        "discogs_found": 0,
        "discogs_missed": 0,
        "discogs_api_calls": 0,
    }

    # Stage 1: ReccoBeats Acoustic Features
    if reccobeats is not None:
        rb_tracks = _filter_limit(
            db.get_tracks_needing_enrichment("reccobeats", ttl, retry_errors)
        )
        if rb_tracks:
            sp_ids = [r["spotify_id"] for r in rb_tracks]
            batch_failed = False
            try:
                id_map = await reccobeats.map_tracks_batch(sp_ids)
            except Exception:
                batch_failed = True
                for sid in sp_ids:
                    db.upsert_enrichment_status(sid, "reccobeats", "error")
                id_map = {}

            if not batch_failed:
                for sid in sp_ids:
                    rb_id = id_map.get(sid)
                    if not rb_id:
                        db.upsert_enrichment_status(sid, "reccobeats", "not_found")
                        stats["reccobeats_missed"] += 1
                        continue
                    try:
                        feats = await reccobeats.get_audio_features(rb_id)
                        if feats:
                            db.upsert_audio_features([{"spotify_id": sid, **feats}])
                            db.upsert_enrichment_status(sid, "reccobeats", "found")
                            stats["reccobeats_found"] += 1
                        else:
                            db.upsert_enrichment_status(sid, "reccobeats", "not_found")
                            stats["reccobeats_missed"] += 1
                    except Exception:
                        db.upsert_enrichment_status(sid, "reccobeats", "error")

    # Stage 2A: ListenBrainz Labs MBID Resolution (acrr-lookup -> acr-lookup)
    if listenbrainz is not None:
        lb_mbid_tracks = [
            r
            for r in _filter_limit(
                db.get_tracks_needing_enrichment(
                    "listenbrainz_mbid", ttl, retry_errors
                )
            )
            if not r["recording_mbid"]
        ]
        if lb_mbid_tracks:
            queries = [
                {
                    "artist_credit_name": normalize_artist(r["artist_name"]),
                    "recording_name": r["normalized_name"] or r["name"],
                    "release_name": normalize_album(r["album_name"] or ""),
                }
                for r in lb_mbid_tracks
            ]
            try:
                mbid_hits = await listenbrainz.lookup_mbids_batch(queries)
                for idx, row in enumerate(lb_mbid_tracks):
                    sid = row["spotify_id"]
                    hit = mbid_hits.get(idx)
                    if hit and hit[0]:
                        db.update_track_mbids(sid, hit[0], hit[1])
                        db.upsert_enrichment_status(sid, "listenbrainz_mbid", "found")
                        stats["listenbrainz_mbid_found"] += 1
                    else:
                        db.upsert_enrichment_status(
                            sid, "listenbrainz_mbid", "not_found"
                        )
                        stats["listenbrainz_mbid_missed"] += 1
            except Exception:
                for row in lb_mbid_tracks:
                    db.upsert_enrichment_status(
                        row["spotify_id"], "listenbrainz_mbid", "error"
                    )

    # Stage 2B: MusicBrainz ISRC Fallback (only when recording_mbid IS NULL and isrc IS NOT NULL)
    if (
        musicbrainz is not None
        and config.enrichment.enable_musicbrainz_isrc_fallback
    ):
        mb_candidates = [
            r
            for r in _filter_limit(
                db.get_tracks_needing_enrichment("musicbrainz", ttl, retry_errors)
            )
            if not r["recording_mbid"] and r["isrc"]
        ]
        for row in mb_candidates:
            sid = row["spotify_id"]
            isrc = str(row["isrc"])
            try:
                res = await musicbrainz.lookup_by_isrc(isrc)
                if res and (res.recording_mbid or res.tags):
                    db.update_track_mbids(sid, res.recording_mbid, res.artist_mbid)
                    if res.tags:
                        db.upsert_track_tags(sid, "mb_isrc", res.tags)
                    db.upsert_enrichment_status(sid, "musicbrainz", "found")
                    stats["musicbrainz_found"] += 1
                else:
                    db.upsert_enrichment_status(sid, "musicbrainz", "not_found")
                    stats["musicbrainz_missed"] += 1
            except Exception:
                db.upsert_enrichment_status(sid, "musicbrainz", "error")

    # Stage 3: ListenBrainz Labs Bulk Tags & Similarity Graph
    if listenbrainz is not None:
        tag_tracks = [
            r
            for r in _filter_limit(
                db.get_tracks_needing_enrichment(
                    "listenbrainz_tags", ttl, retry_errors
                )
            )
            if r["recording_mbid"]
        ]
        if tag_tracks:
            mbids = list({str(r["recording_mbid"]) for r in tag_tracks})
            try:
                tags_by_mbid = await listenbrainz.bulk_tag_lookup(mbids)
                for row in tag_tracks:
                    sid = row["spotify_id"]
                    rec_mbid = str(row["recording_mbid"])
                    tags = tags_by_mbid.get(rec_mbid, [])
                    if tags:
                        db.upsert_track_tags(sid, "lb_bulk_tag", tags)
                        db.upsert_enrichment_status(sid, "listenbrainz_tags", "found")
                        stats["listenbrainz_tags_found"] += 1
                    else:
                        db.upsert_enrichment_status(
                            sid, "listenbrainz_tags", "not_found"
                        )
            except Exception:
                for row in tag_tracks:
                    db.upsert_enrichment_status(
                        row["spotify_id"], "listenbrainz_tags", "error"
                    )

        if config.enrichment.enable_listenbrainz_similarity:
            sim_tracks = [
                r
                for r in _filter_limit(
                    db.get_tracks_needing_enrichment(
                        "listenbrainz_sim", ttl, retry_errors
                    )
                )
                if r["recording_mbid"] or r["artist_mbid"]
            ]
            seen_rec_mbids: dict[str, list[tuple[str, float]]] = {}
            seen_art_mbids: dict[str, list[tuple[str, float]]] = {}
            for row in sim_tracks:
                sid = row["spotify_id"]
                rec_mbid = row["recording_mbid"]
                art_mbid = row["artist_mbid"]
                try:
                    found_any = False
                    if rec_mbid:
                        rec_key = str(rec_mbid)
                        if rec_key not in seen_rec_mbids:
                            seen_rec_mbids[rec_key] = (
                                await listenbrainz.get_similar_recordings(rec_key)
                            )
                        rec_sims = seen_rec_mbids[rec_key]
                        if rec_sims:
                            db.upsert_similar_recordings(rec_key, rec_sims)
                            found_any = True

                    if art_mbid:
                        art_key = str(art_mbid)
                        if art_key not in seen_art_mbids:
                            seen_art_mbids[art_key] = (
                                await listenbrainz.get_similar_artists(art_key)
                            )
                        art_sims = seen_art_mbids[art_key]
                        if art_sims:
                            db.upsert_similar_artists(art_key, art_sims)
                            found_any = True

                    if found_any:
                        db.upsert_enrichment_status(sid, "listenbrainz_sim", "found")
                        stats["listenbrainz_sim_found"] += 1
                    else:
                        db.upsert_enrichment_status(
                            sid, "listenbrainz_sim", "not_found"
                        )
                except Exception:
                    db.upsert_enrichment_status(sid, "listenbrainz_sim", "error")

    # Stage 4: Discogs Genres, Styles & Label (deduplicated per album)
    if (
        discogs is not None
        and config.enrichment.enable_discogs_enrichment
        and config.env.discogs_token
    ):
        discogs_tracks = _filter_limit(
            db.get_tracks_needing_enrichment("discogs", ttl, retry_errors)
        )
        for row in discogs_tracks:
            sid = row["spotify_id"]
            artist_clean = normalize_artist(row["artist_name"])
            album_clean = (
                normalize_album(row["album_name"]) if row["album_name"] else ""
            )
            artist_norm = normalize_for_cache_key(artist_clean)
            album_norm = normalize_for_cache_key(
                album_clean or row["normalized_name"] or row["name"]
            )

            cached = db.get_discogs_album_cache(
                artist_norm, album_norm, negative_cache_ttl_days=ttl
            )
            if cached is None:
                try:
                    stats["discogs_api_calls"] += 1
                    meta = await discogs.search_release(
                        artist=artist_clean,
                        album=album_clean or None,
                        track_name=row["normalized_name"] or row["name"],
                    )
                    if meta:
                        db.upsert_discogs_album_cache(
                            artist_norm=artist_norm,
                            album_norm=album_norm,
                            discogs_id=meta.discogs_id,
                            genres=meta.genres,
                            styles=meta.styles,
                            label=meta.label,
                            status="found",
                        )
                    else:
                        db.upsert_discogs_album_cache(
                            artist_norm=artist_norm,
                            album_norm=album_norm,
                            discogs_id=None,
                            genres=[],
                            styles=[],
                            label=None,
                            status="not_found",
                        )
                    cached = db.get_discogs_album_cache(
                        artist_norm, album_norm, negative_cache_ttl_days=ttl
                    )
                except Exception:
                    db.upsert_enrichment_status(sid, "discogs", "error")
                    continue

            if cached is not None and cached["status"] == "found":
                genres = json.loads(cached["genres_json"] or "[]")
                styles = json.loads(cached["styles_json"] or "[]")
                label = cached["label"]

                genre_tags = [
                    (normalize_tag(g), 0.7) for g in genres if normalize_tag(g)
                ]
                style_tags = [
                    (normalize_tag(s), 1.0) for s in styles if normalize_tag(s)
                ]
                if genre_tags:
                    db.upsert_track_tags(sid, "discogs_genre", genre_tags)
                if style_tags:
                    db.upsert_track_tags(sid, "discogs_style", style_tags)
                if label:
                    db.update_track_label(sid, label)

                db.upsert_enrichment_status(sid, "discogs", "found")
                stats["discogs_found"] += 1
            else:
                db.upsert_enrichment_status(sid, "discogs", "not_found")
                stats["discogs_missed"] += 1

    return stats


async def apply_predictions(
    db: Database,
    spotify: SpotifyClient | None = None,
    dry_run: bool = True,
    include_auto: bool = False,
    run_id: str | None = None,
) -> dict[str, dict]:
    """Apply approved (and optionally auto) predictions to Spotify in chunks of 100.

    Defaults to dry_run=True and filters out tracks already present in playlist_tracks
    to guarantee no duplicate tracks are ever added to a playlist.
    """
    target_run = run_id or db.get_latest_run_id()
    if not target_run:
        return {}

    rows = db.get_predictions(run_id=target_run)
    existing_by_playlist: dict[str, set[str]] = {}
    seen_in_batch: dict[str, set[str]] = {}
    grouped: dict[str, dict] = {}

    for r in rows:
        decision = r["user_decision"]
        bucket = r["bucket"]
        eligible = (decision == "approved") or (
            include_auto and bucket == "auto" and decision == "pending"
        )
        if not eligible:
            continue

        pid = r["playlist_id"]
        sid = r["spotify_id"]
        if pid not in existing_by_playlist:
            existing_by_playlist[pid] = db.get_playlist_track_ids(pid)
            seen_in_batch[pid] = set()

        if sid in existing_by_playlist[pid] or sid in seen_in_batch[pid]:
            continue
        seen_in_batch[pid].add(sid)

        if pid not in grouped:
            grouped[pid] = {
                "playlist_id": pid,
                "playlist_name": r["playlist_name"],
                "spotify_ids": [],
                "uris": [],
                "tracks": [],
            }
        grouped[pid]["spotify_ids"].append(sid)
        grouped[pid]["uris"].append(f"spotify:track:{sid}")
        grouped[pid]["tracks"].append(
            {
                "spotify_id": sid,
                "track_name": r["track_name"],
                "artist_name": r["artist_name"],
                "probability": r["probability"],
                "bucket": bucket,
            }
        )

    if dry_run or not grouped:
        return grouped

    if spotify is None:
        raise ValueError("SpotifyClient is required for live apply (--no-dry-run).")
    if not spotify.has_valid_token():
        await spotify.authenticate_interactive()

    for pid, info in grouped.items():
        await spotify.add_items_to_playlist(pid, info["uris"])
        for sid in info["spotify_ids"]:
            db.update_prediction_decision(target_run, sid, pid, "applied")
        db.upsert_playlist_tracks(
            pid, [{"spotify_id": sid} for sid in info["spotify_ids"]]
        )

    return grouped
