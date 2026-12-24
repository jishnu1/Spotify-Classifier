Spotify Classifier — Technical Design Specification (v2: 100% Free APIs)

1. Free API Stack & Roles

Provider	What It Gives You	Join Key	Auth & Cost	Rate Limit
Spotify Web API	Liked songs, playlists, ISRC, release year, duration, playlist write-back	spotify_id	OAuth 2.0 PKCE (Spotify Premium)	Standard Spotify limits
ReccoBeats API	9 audio features (danceability, energy, valence, tempo, acousticness, loudness, speechiness, instrumentalness, liveness)	spotify_id	Free, no key	Batch IDs; backoff on 429
ListenBrainz + Labs API	Fast MBID mapping, bulk MusicBrainz tags/popularity (bulk-tag-lookup), similar recordings (similar-recordings / mlhd-similar-recordings), similar artists (similar-artists)	artist + track → recording_mbid	Free (optional free user token)	Respect X-RateLimit-* headers
Discogs API	Structured genres (broad), styles (granular subgenres), label (record label), release year	artist + album/track	Free Personal Access Token	60 req/min authenticated (25 unauth) (C# Discogs Guide (https://www.parksq.co.uk/dotnet-core/discogs-csharp), php-discogs-api (https://packagist.org/packages/calliostro/php-discogs-api))
MusicBrainz API	Exact ISRC → recording_mbid + genres/tags fallback when ListenBrainz mapper misses	ISRC	Free, no key (needs User-Agent)	Strict 1 req/sec hard cap

2. Entity Resolution Flow (The MBID Backbone)

Every track goes through a deterministic 4-stage enrichment waterfall, with all results (and misses) cached in SQLite:

1. Acoustic Features (ReccoBeats): Batch Spotify Track IDs (20–40 per call) → store 9 audio features.
2. MBID Resolution (ListenBrainz → MusicBrainz Fallback):
   Fast Path: Query ListenBrainz Labs acrr-lookup / acr-lookup (using normalized artist, track, album) to obtain recording_mbid and artist_mbid (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
   Exact Fallback: If the fast path misses and Spotify provided an ISRC, query MusicBrainz GET /ws/2/isrc/{ISRC}?inc=genres+tags+artist-credits&fmt=json at max 1 req/sec (MusicBrainz API (https://musicbrainz.org/doc/MusicBrainz_API)).
3. Tags & Similarity Graph (ListenBrainz Labs):
   Batch all resolved recording_mbids into bulk-tag-lookup for MusicBrainz community tags + popularity (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
   Query similar-recordings (or mlhd-similar-recordings) and similar-artists to build the track/artist similarity graph (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
4. Structured Genres, Styles & Label (Discogs):
   Query Discogs Database Search (GET /database/search?artist={artist}&release_title={album}&type=master) using a Personal Access Token (up to 60 req/min) to extract genre, style, and label (VinylKit Auth Guide (https://www.vinylkit.app/docs/auth), C# Discogs Guide (https://www.parksq.co.uk/dotnet-core/discogs-csharp)).
   Cache optimization: Deduplicate Discogs calls by (artist_name, album_name) so 12 songs from the same album only use 1 API call.

3. Repository Layout & Configuration

Repository Layout

spotify-classifier/
├── pyproject.toml
├── .env.example
├── config.yaml
├── data/
│   ├── library.db
│   └── model_bundle.joblib
├── src/spotify_classifier/
│   ├── cli.py
│   ├── config.py
│   ├── db.py
│   ├── normalize.py
│   ├── clients/
│   │   ├── spotify.py          # OAuth PKCE + Feb 2026 /items schema
│   │   ├── reccobeats.py       # Batch Spotify ID -> 9 audio features
│   │   ├── listenbrainz.py     # Labs API: acrr-lookup, bulk-tag-lookup, similar-recordings, similar-artists
│   │   ├── discogs.py          # Album/track search -> genres, styles, label (deduped by album)
│   │   └── musicbrainz.py      # ISRC fallback (strict 1 req/sec)
│   ├── ml/
│   │   ├── features.py
│   │   ├── train.py
│   │   └── predict.py
│   └── pipeline.py
└── tests/

.env.example

SPOTIFY_CLIENT_ID=your_spotify_client_id
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback
DISCOGS_TOKEN=your_free_discogs_personal_access_token
LISTENBRAINZ_TOKEN=optional_free_listenbrainz_token
APP_USER_AGENT=SpotifyClassifier/0.2.0 (https://github.com/yourname/spotify-classifier)

config.yaml (Key Additions)

database_path: "data/library.db"
model_path: "data/model_bundle.joblib"

playlists:
  target_ids: []
  min_tracks_for_training: 10
  fallback_playlist_id: null

enrichment:
  negative_cache_ttl_days: 30
  enable_musicbrainz_isrc_fallback: true
  enable_discogs_enrichment: true
  enable_listenbrainz_similarity: true
  rate_limits:
    reccobeats_rps: 5.0
    listenbrainz_rps: 5.0
    discogs_rpm: 55       # Stay safely under 60 req/min authenticated cap
    musicbrainz_rps: 0.95 # Stay safely under 1 req/sec hard cap

classification:
  max_playlists_per_track: 3
  auto_add_threshold: 0.75
  review_threshold: 0.45
  min_playlist_size_for_logreg: 40

4. Updated SQLite Schema (db.py)

Keep playlists, playlist_tracks, audio_features, enrichment_status, and predictions from v1, and update the entity/tag/similarity tables to use MBIDs and Discogs metadata:

CREATE TABLE IF NOT EXISTS tracks (
    spotify_id      TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    artist_id       TEXT NOT NULL,
    artist_name     TEXT NOT NULL,
    album_name      TEXT,
    release_year    INTEGER,
    duration_ms     INTEGER,
    isrc            TEXT,
    recording_mbid  TEXT,        -- Resolved via ListenBrainz Labs or MusicBrainz ISRC
    artist_mbid     TEXT,
    record_label    TEXT,        -- From Discogs master/release
    is_liked        INTEGER NOT NULL DEFAULT 0,
    added_at        TEXT,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS track_tags (
    spotify_id      TEXT NOT NULL,
    source          TEXT NOT NULL, -- 'lb_bulk_tag' | 'mb_isrc' | 'discogs_genre' | 'discogs_style'
    tag             TEXT NOT NULL,
    weight          REAL NOT NULL, -- Normalized 0.0 to 1.0
    PRIMARY KEY (spotify_id, source, tag),
    FOREIGN KEY (spotify_id) REFERENCES tracks(spotify_id)
);

CREATE TABLE IF NOT EXISTS similar_recordings (
    recording_mbid          TEXT NOT NULL,
    similar_recording_mbid  TEXT NOT NULL,
    score                   REAL NOT NULL,
    PRIMARY KEY (recording_mbid, similar_recording_mbid)
);

CREATE TABLE IF NOT EXISTS similar_artists (
    artist_mbid          TEXT NOT NULL,
    similar_artist_mbid  TEXT NOT NULL,
    score                REAL NOT NULL,
    PRIMARY KEY (artist_mbid, similar_artist_mbid)
);

-- Album-level Discogs cache to avoid duplicate API calls for tracks on the same album
CREATE TABLE IF NOT EXISTS discogs_album_cache (
    artist_norm     TEXT NOT NULL,
    album_norm      TEXT NOT NULL,
    discogs_id      INTEGER,
    genres_json     TEXT,
    styles_json     TEXT,
    label           TEXT,
    status          TEXT NOT NULL, -- 'found' | 'not_found'
    fetched_at      TEXT NOT NULL,
    PRIMARY KEY (artist_norm, album_norm)
);

5. Exact API Integration Contracts

5.1 ListenBrainz Labs Client (clients/listenbrainz.py)

Base URL: https://labs.api.listenbrainz.org (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
Headers: User-Agent: <APP_USER_AGENT> (optional Authorization: Token <LISTENBRAINZ_TOKEN> for core endpoints) (ListenBrainz Recommendations API (https://listenbrainz.readthedocs.io/en/latest/users/api/recommendation.html)).
Endpoints to Implement:
  1. MBID Lookup: POST /acrr-lookup/json (or POST /acr-lookup/json when album doesn't match) with batches of [{"artist_credit_name": ..., "recording_name": ..., "release_name": ...}] to resolve recording_mbid and artist_mbid (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
  2. Bulk Tags: POST /bulk-tag-lookup/json with batches of [{"recording_mbid": ...}] to retrieve MusicBrainz recording/artist tags and counts in bulk (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
  3. Similar Recordings: POST /similar-recordings/json (fallback: mlhd-similar-recordings/json) to fetch top similar recording_mbids and similarity scores (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).
  4. Similar Artists: POST /similar-artists/json to fetch top similar artist_mbids (great fallback when a brand-new track has no recording-level listens yet) (ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)).

5.2 Discogs Client (clients/discogs.py)

Base URL: https://api.discogs.com
Headers:
  Authorization: Discogs token=<DISCOGS_TOKEN> (VinylKit Auth Guide (https://www.vinylkit.app/docs/auth))
  User-Agent: <APP_USER_AGENT>
Endpoint: GET /database/search?artist={artist}&release_title={album}&type=master&per_page=3 (fallback to track={normalized_name}&type=release if no master match).
Extract: results[0].genre (weight 0.7), results[0].style (weight 1.0 — more specific than broad genre), and results[0].label[0] (stored in tracks.record_label).
Rate Limiting: Read X-Discogs-Ratelimit-Remaining response header; sleep proactively when remaining <= 2, and backoff on 429 (discogs-client (https://github.com/lionralfs/discogs-client), php-discogs-api (https://packagist.org/packages/calliostro/php-discogs-api)).

5.3 ReccoBeats & MusicBrainz Clients

ReccoBeats (clients/reccobeats.py): Same as v1 (GET /v1/track?ids=... → GET /v1/track/{id}/audio-features).
MusicBrainz (clients/musicbrainz.py): Only invoked when recording_mbid IS NULL and isrc IS NOT NULL via GET https://musicbrainz.org/ws/2/isrc/{ISRC}?inc=genres+tags+artist-credits&fmt=json with a hard 1 req/sec rate limiter (MusicBrainz API (https://musicbrainz.org/doc/MusicBrainz_API)).

6. Updated ML Feature Matrix (ml/features.py)

This 4-block feature set is ideal for an ablation study (great for your resume):

1. Block A — Acoustic Features (11 dense + missingness indicators):
   9 ReccoBeats features + duration_ms + release_year → SimpleImputer(strategy="median", add_indicator=True) → StandardScaler().
2. Block B — Structured Taxonomy & Tags (sparse TF-IDF):
   Prefix tokens by namespace so the model distinguishes granularity:
     style:synthwave, genre:electronic, label:warp_records (from Discogs)
     tag:dream_pop, tag:melancholic (from ListenBrainz bulk-tag-lookup / MusicBrainz)
   Pipeline: TfidfVectorizer(ngram_range=(1, 1), min_df=2, max_features=3000, sublinear_tf=True).
3. Block C — Collaborative Graph Similarity (per target playlist p):
   sim_rec_score(track, p): Sum of ListenBrainz similar_recordings scores whose similar_recording_mbid already appears in playlist p.
   sim_artist_score(track, p): Sum of ListenBrainz similar_artists scores whose similar_artist_mbid already appears in playlist p.
4. Block D — Capped Artist Prior (per target playlist p):
   Smoothed proportion of tracks by the same artist_id in playlist p.

Model, Validation & Safety Rules (Unchanged from v1):

Hybrid estimator per playlist (CalibratedClassifierCV(LogisticRegression) for playlists >= 40 tracks; L2-normalized Centroid Cosine Similarity for smaller playlists).
GroupKFold(n_splits=5) grouped by artist_id to prevent artist leakage, plus a CLI --ablation flag that prints Macro-F1 and ROC-AUC for Audio Only, Tags/Discogs Only, Graph Similarity Only, and Full Hybrid.
Confidence buckets (>= 0.75 auto, 0.45–0.74 review, < 0.45 low) and dry-run default before POST /v1/playlists/{id}/items.

7. Implementation Milestones (For Your AI Coding Model)

1. Milestone 1 — Core Skeleton, Config, Normalization & SQLite (config.py, db.py, normalize.py)
2. Milestone 2 — Spotify OAuth PKCE & Library Sync (clients/spotify.py, sync, list-playlists)
3. Milestone 3 — 4-API Free Enrichment (reccobeats.py, listenbrainz.py, discogs.py, musicbrainz.py, enrich) with respx tests for batching, album-level Discogs deduping, and 429 backoff.
4. Milestone 4 — ML Pipeline & Ablation Study (features.py, train.py, predict.py) with GroupKFold(artist_id) evaluation and --ablation benchmark table.
5. Milestone 5 — Interactive Review & Safe Apply (review, apply) with --dry-run default and acceptance-rate tracking stored in SQLite.

References

ListenBrainz Labs Dataset Hoster (https://labs.api.listenbrainz.org/)
ListenBrainz API Documentation (https://listenbrainz.readthedocs.io/en/latest/users/api/index.html)
ListenBrainz Recommendations API Documentation (https://listenbrainz.readthedocs.io/en/latest/users/api/recommendation.html)
MusicBrainz API Documentation (https://musicbrainz.org/doc/MusicBrainz_API)
Discogs API Overview | APIs.io (https://apis.io/providers/discogs/)
Authentication Guide: Discogs API | VinylKit Docs (https://www.vinylkit.app/docs/auth)
C# Query Discogs Music Database & Artwork (https://www.parksq.co.uk/dotnet-core/discogs-csharp)
discogs-client Rate Limiting | GitHub (https://github.com/lionralfs/discogs-client)
calliostro/php-discogs-api | Packagist (https://packagist.org/packages/calliostro/php-discogs-api)
