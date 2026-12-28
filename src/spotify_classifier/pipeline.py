"""Pipeline orchestration for sync and 4-stage free API enrichment."""

from __future__ import annotations

import asyncio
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
    on_progress: Callable[[str], None] | None = None,
    allowed_ids: set[str] | None = None,
) -> dict[str, int]:
    """Run deterministic 4-stage enrichment waterfall with SQLite caching."""
    db.init_schema()
    ttl = config.enrichment.negative_cache_ttl_days

    def _log(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    if allowed_ids is None and limit is not None:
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

    async def _run_reccobeats() -> None:
        if reccobeats is None:
            return
        rb_tracks = _filter_limit(
            db.get_tracks_needing_enrichment("reccobeats", ttl, retry_errors)
        )
        if not rb_tracks:
            return
        _log(f"[Stage 1/4] ReccoBeats: checking {len(rb_tracks)} tracks...")
        sp_ids = [r["spotify_id"] for r in rb_tracks]
        batch_size = 30
        processed = 0
        for start in range(0, len(sp_ids), batch_size):
            chunk = sp_ids[start : start + batch_size]
            try:
                id_map = await reccobeats.map_tracks_batch(chunk, batch_size=batch_size)
            except Exception as exc:
                _log(
                    f"  ReccoBeats batch {start // batch_size + 1} error: "
                    f"{type(exc).__name__}: {exc}"
                )
                for sid in chunk:
                    db.upsert_enrichment_status(sid, "reccobeats", "error")
                processed += len(chunk)
                continue

            for sid in chunk:
                rb_id = id_map.get(sid)
                if not rb_id:
                    db.upsert_enrichment_status(sid, "reccobeats", "not_found")
                    stats["reccobeats_missed"] += 1
                else:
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
                processed += 1
            if processed % 150 == 0 or processed == len(sp_ids) or len(sp_ids) <= 150:
                _log(
                    f"  ReccoBeats: {processed}/{len(sp_ids)} "
                    f"(found={stats['reccobeats_found']}, missed={stats['reccobeats_missed']})"
                )

    async def _run_mbid_chain() -> None:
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
                _log(
                    f"[Stage 2A/4] ListenBrainz MBID lookup: {len(lb_mbid_tracks)} tracks..."
                )
                mbid_batch_size = 50
                for start in range(0, len(lb_mbid_tracks), mbid_batch_size):
                    chunk_rows = lb_mbid_tracks[start : start + mbid_batch_size]
                    chunk_queries = [
                        {
                            "artist_credit_name": normalize_artist(r["artist_name"]),
                            "recording_name": r["normalized_name"] or r["name"],
                            "release_name": normalize_album(r["album_name"] or ""),
                        }
                        for r in chunk_rows
                    ]
                    try:
                        mbid_hits = await listenbrainz.lookup_mbids_batch(
                            chunk_queries, batch_size=mbid_batch_size
                        )
                        for idx, row in enumerate(chunk_rows):
                            sid = row["spotify_id"]
                            hit = mbid_hits.get(idx)
                            if hit and hit[0]:
                                db.update_track_mbids(sid, hit[0], hit[1])
                                db.upsert_enrichment_status(
                                    sid, "listenbrainz_mbid", "found"
                                )
                                stats["listenbrainz_mbid_found"] += 1
                            else:
                                db.upsert_enrichment_status(
                                    sid, "listenbrainz_mbid", "not_found"
                                )
                                stats["listenbrainz_mbid_missed"] += 1
                    except Exception as exc:
                        _log(
                            f"  ListenBrainz MBID batch {start // mbid_batch_size + 1} error: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        for row in chunk_rows:
                            db.upsert_enrichment_status(
                                row["spotify_id"], "listenbrainz_mbid", "error"
                            )
                    done_count = min(start + mbid_batch_size, len(lb_mbid_tracks))
                    if (
                        done_count % 250 == 0
                        or done_count == len(lb_mbid_tracks)
                        or len(lb_mbid_tracks) <= 250
                    ):
                        _log(
                            f"  ListenBrainz MBID: {done_count}/{len(lb_mbid_tracks)} "
                            f"(found={stats['listenbrainz_mbid_found']}, "
                            f"missed={stats['listenbrainz_mbid_missed']})"
                        )

        async def _run_musicbrainz() -> int:
            # Stage 2B: MusicBrainz ISRC Fallback (only when recording_mbid IS NULL and isrc IS NOT NULL)
            if not (
                musicbrainz is not None
                and config.enrichment.enable_musicbrainz_isrc_fallback
            ):
                return 0
            mb_candidates = [
                r
                for r in _filter_limit(
                    db.get_tracks_needing_enrichment("musicbrainz", ttl, retry_errors)
                )
                if not r["recording_mbid"] and r["isrc"]
            ]
            if mb_candidates:
                _log(
                    f"[Stage 2B/4] MusicBrainz ISRC fallback: {len(mb_candidates)} tracks (~1 req/sec)..."
                )
            found_this_run = 0
            for idx, row in enumerate(mb_candidates, 1):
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
                        found_this_run += 1
                    else:
                        db.upsert_enrichment_status(sid, "musicbrainz", "not_found")
                        stats["musicbrainz_missed"] += 1
                except Exception:
                    db.upsert_enrichment_status(sid, "musicbrainz", "error")
                if idx % 20 == 0 or idx == len(mb_candidates):
                    _log(
                        f"  MusicBrainz: {idx}/{len(mb_candidates)} "
                        f"(found={stats['musicbrainz_found']}, missed={stats['musicbrainz_missed']})"
                    )
            return found_this_run

        async def _run_tags_and_sim() -> None:
            # Stage 3: ListenBrainz Labs Bulk Tags & Similarity Graph
            if listenbrainz is None:
                return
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
                _log(f"[Stage 3A/4] ListenBrainz bulk tags: {len(tag_tracks)} tracks...")
                rows_by_mbid: dict[str, list] = {}
                for row in tag_tracks:
                    rows_by_mbid.setdefault(str(row["recording_mbid"]), []).append(row)
                mbids = list(rows_by_mbid.keys())
                tag_batch_size = 100
                for start in range(0, len(mbids), tag_batch_size):
                    chunk_mbids = mbids[start : start + tag_batch_size]
                    try:
                        tags_by_mbid = await listenbrainz.bulk_tag_lookup(
                            chunk_mbids, batch_size=tag_batch_size
                        )
                        for rec_mbid in chunk_mbids:
                            tags = tags_by_mbid.get(rec_mbid, [])
                            for row in rows_by_mbid[rec_mbid]:
                                sid = row["spotify_id"]
                                if tags:
                                    db.upsert_track_tags(sid, "lb_bulk_tag", tags)
                                    db.upsert_enrichment_status(
                                        sid, "listenbrainz_tags", "found"
                                    )
                                    stats["listenbrainz_tags_found"] += 1
                                else:
                                    db.upsert_enrichment_status(
                                        sid, "listenbrainz_tags", "not_found"
                                    )
                    except Exception as exc:
                        _log(
                            f"  ListenBrainz tags batch {start // tag_batch_size + 1} error: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        for rec_mbid in chunk_mbids:
                            for row in rows_by_mbid[rec_mbid]:
                                db.upsert_enrichment_status(
                                    row["spotify_id"], "listenbrainz_tags", "error"
                                )
                    done_mbids = min(start + tag_batch_size, len(mbids))
                    if (
                        done_mbids % 500 == 0
                        or done_mbids == len(mbids)
                        or len(mbids) <= 500
                    ):
                        _log(
                            f"  ListenBrainz tags: {done_mbids}/{len(mbids)} MBIDs "
                            f"(tracks_found={stats['listenbrainz_tags_found']})"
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
                if sim_tracks:
                    _log(
                        f"[Stage 3B/4] ListenBrainz similarity: {len(sim_tracks)} tracks..."
                    )
                seen_rec_mbids: dict[str, bool] = {}
                seen_art_mbids: dict[str, bool] = {}
                for idx, row in enumerate(sim_tracks, 1):
                    sid = row["spotify_id"]
                    rec_mbid = row["recording_mbid"]
                    art_mbid = row["artist_mbid"]
                    try:
                        found_any = False
                        if rec_mbid:
                            rec_key = str(rec_mbid)
                            if rec_key not in seen_rec_mbids:
                                if db.has_similar_recording(rec_key):
                                    seen_rec_mbids[rec_key] = True
                                else:
                                    rec_sims = (
                                        await listenbrainz.get_similar_recordings(
                                            rec_key
                                        )
                                    )
                                    if rec_sims:
                                        db.upsert_similar_recordings(rec_key, rec_sims)
                                    seen_rec_mbids[rec_key] = bool(rec_sims)
                            if seen_rec_mbids[rec_key]:
                                found_any = True

                        if art_mbid:
                            art_key = str(art_mbid)
                            if art_key not in seen_art_mbids:
                                if db.has_similar_artist(art_key):
                                    seen_art_mbids[art_key] = True
                                else:
                                    art_sims = await listenbrainz.get_similar_artists(
                                        art_key
                                    )
                                    if art_sims:
                                        db.upsert_similar_artists(art_key, art_sims)
                                    seen_art_mbids[art_key] = bool(art_sims)
                            if seen_art_mbids[art_key]:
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
                    if idx % 20 == 0 or idx == len(sim_tracks):
                        _log(
                            f"  ListenBrainz sim: {idx}/{len(sim_tracks)} "
                            f"(found={stats['listenbrainz_sim_found']})"
                        )

        mb_new_found, _ = await asyncio.gather(_run_musicbrainz(), _run_tags_and_sim())
        if mb_new_found > 0:
            _log(
                f"[Stage 3 follow-up] Checking ListenBrainz tags & sim for {mb_new_found} newly resolved MBIDs..."
            )
            await _run_tags_and_sim()

    async def _run_discogs() -> None:
        if not (
            discogs is not None
            and config.enrichment.enable_discogs_enrichment
            and config.env.discogs_token
        ):
            return
        discogs_tracks = _filter_limit(
            db.get_tracks_needing_enrichment("discogs", ttl, retry_errors)
        )
        if discogs_tracks:
            _log(
                f"[Stage 4/4] Discogs enrichment: {len(discogs_tracks)} tracks (~55 req/min)..."
            )
        for idx, row in enumerate(discogs_tracks, 1):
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
            if idx % 20 == 0 or idx == len(discogs_tracks):
                _log(
                    f"  Discogs: {idx}/{len(discogs_tracks)} "
                    f"(found={stats['discogs_found']}, missed={stats['discogs_missed']}, "
                    f"api_calls={stats['discogs_api_calls']})"
                )

    await asyncio.gather(_run_reccobeats(), _run_mbid_chain(), _run_discogs())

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
