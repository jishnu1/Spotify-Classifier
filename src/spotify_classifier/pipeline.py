"""Pipeline orchestration for sync, enrich, train, predict, and apply."""

from __future__ import annotations

from spotify_classifier.clients.lastfm import LastFmClient
from spotify_classifier.clients.musicbrainz import MusicBrainzClient
from spotify_classifier.clients.reccobeats import ReccoBeatsClient
from spotify_classifier.clients.spotify import SpotifyClient
from spotify_classifier.config import AppConfig
from spotify_classifier.db import Database
from spotify_classifier.normalize import normalize_tag


async def sync_library(
    config: AppConfig, db: Database, spotify: SpotifyClient
) -> dict[str, int]:
    """Sync Liked Songs, user playlists, and playlist tracks into SQLite."""
    db.init_schema()

    if not spotify.has_valid_token():
        await spotify.authenticate_interactive()

    liked_tracks = await spotify.get_liked_tracks()
    db.upsert_tracks(liked_tracks)

    target_set = set(config.playlists.target_ids)
    playlists = await spotify.get_user_playlists()
    for p in playlists:
        p["is_target"] = 1 if p["playlist_id"] in target_set else 0
    db.upsert_playlists(playlists)

    total_playlist_tracks = 0
    for p in playlists:
        pid = p["playlist_id"]
        items = await spotify.get_playlist_items(pid)
        if items:
            db.upsert_tracks(items)
            db.upsert_playlist_tracks(pid, items)
            total_playlist_tracks += len(items)

    return {
        "liked_tracks": len(liked_tracks),
        "playlists": len(playlists),
        "playlist_tracks": total_playlist_tracks,
    }


async def enrich_tracks(
    config: AppConfig,
    db: Database,
    reccobeats: ReccoBeatsClient | None = None,
    lastfm: LastFmClient | None = None,
    musicbrainz: MusicBrainzClient | None = None,
    retry_errors: bool = False,
) -> dict[str, int]:
    """Enrich uncached tracks via ReccoBeats, Last.fm, and MusicBrainz fallback."""
    db.init_schema()
    ttl = config.enrichment.negative_cache_ttl_days
    stoplist = {normalize_tag(s) for s in config.classification.tag_stoplist}
    stats = {
        "reccobeats_found": 0,
        "reccobeats_missed": 0,
        "lastfm_found": 0,
        "lastfm_missed": 0,
        "musicbrainz_found": 0,
        "musicbrainz_missed": 0,
    }

    # 1. ReccoBeats Audio Features
    if reccobeats is not None:
        rb_tracks = db.get_tracks_needing_enrichment("reccobeats", ttl, retry_errors)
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

    # 2. Last.fm Tags + Similar Tracks
    if lastfm is not None and config.env.lastfm_api_key:
        lfm_tracks = db.get_tracks_needing_enrichment("lastfm", ttl, retry_errors)
        for row in lfm_tracks:
            sid = row["spotify_id"]
            artist = row["artist_name"]
            norm_name = row["normalized_name"]
            raw_name = row["name"]
            try:
                tags = await lastfm.get_track_top_tags(artist, norm_name, stoplist)
                if not tags and norm_name != raw_name:
                    tags = await lastfm.get_track_top_tags(artist, raw_name, stoplist)
                if tags:
                    db.upsert_track_tags(sid, "lastfm_track", tags)

                if len(tags) < config.enrichment.min_track_tags_before_artist_fallback:
                    artist_tags = await lastfm.get_artist_top_tags(artist, stoplist)
                    if artist_tags:
                        db.upsert_track_tags(sid, "lastfm_artist", artist_tags)
                else:
                    artist_tags = []

                similar: list[dict] = []
                if config.enrichment.enable_lastfm_similar:
                    similar = await lastfm.get_similar_tracks(artist, norm_name, limit=15)
                    if similar:
                        db.upsert_similar_tracks(sid, similar)

                if tags or artist_tags or similar:
                    db.upsert_enrichment_status(sid, "lastfm", "found")
                    stats["lastfm_found"] += 1
                else:
                    db.upsert_enrichment_status(sid, "lastfm", "not_found")
                    stats["lastfm_missed"] += 1
            except Exception:
                db.upsert_enrichment_status(sid, "lastfm", "error")

    # 3. MusicBrainz ISRC Fallback (only when 0 usable tags AND ISRC is present)
    if musicbrainz is not None and config.enrichment.enable_musicbrainz_fallback:
        mb_candidates = db.get_tracks_needing_enrichment("musicbrainz", ttl, retry_errors)
        for row in mb_candidates:
            sid = row["spotify_id"]
            isrc = row["isrc"]
            if not isrc:
                continue
            with db.session() as conn:
                tag_count = conn.execute(
                    "SELECT COUNT(*) FROM track_tags WHERE spotify_id = ?;", (sid,)
                ).fetchone()[0]
            if tag_count > 0:
                continue
            try:
                mb_tags = await musicbrainz.lookup_by_isrc(isrc, stoplist)
                if mb_tags:
                    db.upsert_track_tags(sid, "musicbrainz", mb_tags)
                    db.upsert_enrichment_status(sid, "musicbrainz", "found")
                    stats["musicbrainz_found"] += 1
                else:
                    db.upsert_enrichment_status(sid, "musicbrainz", "not_found")
                    stats["musicbrainz_missed"] += 1
            except Exception:
                db.upsert_enrichment_status(sid, "musicbrainz", "error")

    return stats


async def apply_predictions(
    db: Database,
    spotify: SpotifyClient | None = None,
    dry_run: bool = False,
    include_auto: bool = False,
    run_id: str | None = None,
) -> dict[str, dict]:
    """Apply approved (and optionally auto) predictions to Spotify playlists in chunks of 100."""
    target_run = run_id or db.get_latest_run_id()
    if not target_run:
        return {}

    rows = db.get_predictions(run_id=target_run)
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
        if pid not in grouped:
            grouped[pid] = {
                "playlist_id": pid,
                "playlist_name": r["playlist_name"],
                "spotify_ids": [],
                "uris": [],
                "tracks": [],
            }
        sid = r["spotify_id"]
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
        raise ValueError("SpotifyClient is required for live apply (non-dry-run).")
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
