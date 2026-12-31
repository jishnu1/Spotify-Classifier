# Spotify Classifier

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)
![APIs](https://img.shields.io/badge/APIs-100%25%20free-1db954)

An end-to-end **multi-label machine learning pipeline** that classifies unplaylisted Spotify Liked Songs into your own playlists using **100% free music APIs** (ReccoBeats, ListenBrainz Labs, MusicBrainz, and Discogs), leakage-free cross-validation, calibrated probabilities, and a human-in-the-loop review workflow.

---

## Why This Project Exists

After Spotify restricted its audio-features endpoint, most hobby playlist classifiers broke. This project replaces it with a **resumable, multi-source entity-resolution pipeline** backed by SQLite, then trains and rigorously evaluates per-playlist classifiers across **~19k real tracks**.

### Key Engineering & ML Highlights
- **Real, messy data (not a clean CSV):** Built an async 4-API enrichment waterfall with rate limiting, album-level Discogs caching, negative caching (30-day TTL), and per-batch SQLite checkpointing.
- **Leakage-free validation:** Fits all preprocessing (`SimpleImputer`, `StandardScaler`, `TfidfVectorizer`, `TruncatedSVD`, `GraphFeatureScaler`) and calibration (`CalibratedClassifierCV`) **strictly inside each `GroupKFold(artist_id)` fold** so test folds only contain unseen artists.
- **Multi-modal ablation & model comparison:** Empirically measures the lift of every data source and compares calibrated `LogisticRegression` against a `Dummy` prior baseline and `HistGradientBoostingClassifier`.
- **Production-drift & MNAR analysis:** Uses a temporal holdout (`<2025` → `2025+`) to show how external API indexing lag causes missing-not-at-random (MNAR) feature drift on brand-new releases.
- **Safe human-in-the-loop workflow:** Confidence bucketing (`auto` / `review` / `low`), per-prediction explanations, interactive CLI review with acceptance-rate tracking, and `--dry-run` default before modifying Spotify playlists.

---

## System Architecture

```mermaid
flowchart LR
    SP["Spotify Web API<br/>(OAuth 2.0 PKCE)"] -->|Liked Songs +<br/>Target Playlists| DB[("SQLite<br/>data/library.db")]

    subgraph Enrich["Async 4-API Enrichment Waterfall (Per-Batch Cached)"]
        direction TB
        RB["1. ReccoBeats<br/>9 audio features"]
        LB1["2A. ListenBrainz Labs<br/>MBID resolution"]
        MB["2B. MusicBrainz ISRC<br/>fallback (0.95 req/s)"]
        LB2["3. ListenBrainz Labs<br/>bulk tags + similarity graph"]
        DC["4. Discogs API<br/>genres, styles, label (55 req/m)"]
        LB1 -->|miss + ISRC| MB
        LB1 --> LB2
        MB --> LB2
    end

    DB --> Enrich --> DB

    DB --> FE["4-Block Feature Builder<br/>(Fit Inside Each Fold)"]
    FE --> ML["Per-Playlist Models<br/>Calibrated LogReg / Centroid"]
    ML --> EV["Evaluation<br/>GroupKFold + Ablation +<br/>Temporal Holdout"]
    ML --> PR["Predict → Review → Apply<br/>(dry-run default)"]
    PR -->|POST /playlists/id/items| SP
```

### The 4 Feature Blocks
Every track is represented using four complementary signals:

| Block | Source | Features | Preprocessing |
| --- | --- | --- | --- |
| **A. Acoustic** | ReccoBeats + Spotify | 9 audio features (`energy`, `tempo`, `danceability`, `valence`, `acousticness`, `loudness`, `speechiness`, `instrumentalness`, `liveness`) + `duration_ms` + `release_year` | `SimpleImputer(strategy="median", add_indicator=True)` → `StandardScaler` |
| **B. Structured Taxonomy** | Discogs + ListenBrainz + MusicBrainz | Namespaced tokens: `style:*`, `genre:*`, `label:*`, `tag:*` | `TfidfVectorizer(min_df=2, max_features=3000, sublinear_tf=True)` |
| **C. Graph Similarity** | ListenBrainz Labs | `sim_rec_score` (similar recordings already in playlist *p*) and `sim_artist_score` (similar artists already in playlist *p*) | `log1p` → `StandardScaler` (fit per fold) |
| **D. Artist Prior** | Spotify playlists | Smoothed, capped proportion of playlist *p* by the same `artist_id` | Excluded self during training to prevent leakage |

*(For playlists with fewer than `min_playlist_size_for_logreg` tracks, the model falls back to an L2-normalized centroid cosine classifier with quantile sigmoid calibration.)*

---

## Real-World Dataset & Enrichment Coverage

Evaluated on a personal Spotify library of **18,744 unique tracks** across **16 target playlists** (sizes ranging from **177** to **2,344** tracks):
- **Training set:** `11,705` tracks already sorted into target playlists
- **Unclassified candidates:** `7,039` Liked Songs not yet in any target playlist

| Dataset | Count | Coverage |
| --- | ---: | ---: |
| Audio features (ReccoBeats) | `12,215` | **65.2%** of library |
| Resolved MBIDs (ListenBrainz + MusicBrainz) | `12,066` | **64.4%** of library (`7,569` LB + `4,497` MB) |
| Discogs metadata (genres, styles, label) | `9,346` | **49.9%** of library (`13,758` albums cached) |
| ListenBrainz community tags | `6,999` | **58.0%** of resolved MBIDs |
| ListenBrainz similarity graph | `10,096` | **83.7%** of resolved MBIDs |
| Total `track_tags` rows | `129,681` | — |
| `similar_recordings` / `similar_artists` edges | `178,287` / `156,483` | — |

---

## Evaluation Results (Leakage-Free)

All offline scores below use **5-fold `GroupKFold(artist_id)`** — meaning every validation fold contains **only artists the model has never seen during training**.

### 1. Feature Ablation Study (Mean Across 16 Playlists)

Tests how much each data source contributes on its own vs. combined:

![Feature Ablation Study](docs/ablation_metrics.png)

| Feature Subset | Macro-F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Audio Only | `0.550` | `0.811` | `0.250` | `0.047` |
| Tags/Discogs Only | `0.714` | `0.871` | `0.500` | `0.037` |
| Graph Similarity Only | `0.547` | `0.696` | `0.223` | `0.051` |
| **Full Hybrid** | **`0.741`** | **`0.918`** | **`0.572`** | **`0.032`** |

**Takeaway:** Combining all four blocks outperforms every individual source on every metric (**+0.072 PR-AUC** and **+0.047 ROC-AUC** over `Tags/Discogs Only`; **2.3× the PR-AUC** of `Audio Only`).

### 2. Model Comparison (Mean Across 16 Playlists)

| Model Family | Macro-F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Dummy (Prior) | `0.483` | `0.435` | `0.057` | `0.056` |
| **LogReg (Calibrated)** | `0.741` | **`0.918`** | **`0.572`** | **`0.032`** |
| HistGBT (Native NaN + SVD) | **`0.748`** | `0.905` | `0.541` | `0.037` |

**Takeaway:** Both models deliver **~10× the PR-AUC** of the baseline. Calibrated `LogisticRegression` outperforms `HistGradientBoostingClassifier` on ranking (`ROC-AUC`, `PR-AUC`) and probability calibration (`Brier`) because high-dimensional sparse TF-IDF tags carry strong linear signal.

### 3. Temporal Holdout & MNAR Coverage Drift

Training on tracks released **before 2025** and testing on **2025+ releases** simulates real production drift when newly Liked Songs arrive:

| Evaluation | Tracks | Macro-F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen-Artist CV (`GroupKFold`) | `11,705` | `0.741` | **`0.918`** | **`0.572`** | `0.032` |
| Temporal Holdout (`<2025 → 2025+`) | `10,704 → 1,000` | `0.625` | **`0.743`** | **`0.353`** | `0.039` |

Why the drop? Check **missing-not-at-random (MNAR)** enrichment coverage by release era:

| Release Era | Tracks | Audio Cov. | MBID Cov. | Tag Cov. |
| --- | ---: | ---: | ---: | ---: |
| `<2025` | `10,705` | **75.1%** | **73.3%** | **68.0%** |
| `2025+` | `1,000` | **27.1%** | **49.2%** | **27.2%** |

**Takeaway:** The model generalizes strongly to unseen artists (`0.918` ROC-AUC), and the performance drop on brand-new releases is primarily driven by **free API indexing lag** rather than model overfitting.

### 4. Real-World Human-in-the-Loop Acceptance Rate

Evaluated directly by listening to and reviewing **389 predictions across 8 playlists** via `spotify-classifier review` (`360` approved tracks applied straight back to Spotify):

![Real-World Human Acceptance Rates](docs/acceptance_rates.png)

| Playlist | `auto` (`p ≥ 0.75`) | `review` (`0.45–0.74`) | Total |
| --- | ---: | ---: | ---: |
| Foreign | `9 / 9` (100.0%) | `11 / 11` (100.0%) | **20 / 20 (100.0%)** |
| Trap | `6 / 6` (100.0%) | `26 / 26` (100.0%) | **32 / 32 (100.0%)** |
| Rap | `3 / 3` (100.0%) | `15 / 15` (100.0%) | **18 / 18 (100.0%)** |
| Synthwave | `64 / 64` (100.0%) | `29 / 32` (90.6%) | **93 / 96 (96.9%)** |
| K-Pop | `115 / 117` (98.3%) | `17 / 30` (56.7%) | **132 / 147 (89.8%)** |
| Rock | `20 / 22` (90.9%) | `6 / 7` (85.7%) | **26 / 29 (89.7%)** |
| Indie Pop | `15 / 16` (93.8%) | `10 / 12` (83.3%) | **25 / 28 (89.3%)** |
| Drumstep | `9 / 10` (90.0%) | `5 / 9` (55.6%) | **14 / 19 (73.7%)** |
| **Combined** | **`241 / 247` (97.6%)** | **`119 / 142` (83.8%)** | **`360 / 389` (92.5%)** |

**Takeaway:** High-confidence `auto` predictions achieved **`97.6%` acceptance** vs. **`83.8%` for `review`** (+13.8 percentage points), confirming that the calibrated probabilities cleanly separate safe auto-additions from uncertain edge cases.

### Reading the Metrics (Quick Glossary)
- **ROC-AUC** (`0.5` = random, `1.0` = perfect): How well the model ranks true playlist tracks above non-playlist tracks.
- **PR-AUC** (baseline = playlist share, e.g. `0.057`): Stricter ranking metric for rare playlists (like `Drumstep` at 177 tracks).
- **Macro-F1** (`0.0` to `1.0`): Average F1 across positive and negative classes, giving equal weight to both despite class imbalance.
- **Brier Score** (lower is better): Measures how honest/calibrated the predicted probabilities are (`0.032` = very well calibrated).
- **Opt Th (Optimal Threshold):** Per-playlist F1-optimal probability cutoff from out-of-fold predictions (ranges from `~0.09` for broad mood playlists up to `~0.44` for well-defined genres).

---

## Quickstart

### 1. Install
Requires **Python 3.11+**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configure API Credentials
Copy `.env.example` to `.env` and fill in your values:

```env
SPOTIFY_CLIENT_ID=your_spotify_client_id
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback
DISCOGS_TOKEN=your_free_discogs_personal_access_token
LISTENBRAINZ_TOKEN=optional_free_listenbrainz_token
APP_USER_AGENT=SpotifyClassifier/0.2.0 (https://github.com/<you>/Spotify-Classifier)
```

- **Spotify:** Create an app in the Spotify Developer Dashboard (Premium required) and add `http://127.0.0.1:8888/callback` as a Redirect URI. Uses OAuth 2.0 PKCE (no client secret needed).
- **Discogs:** Generate a free Personal Access Token under Settings → Developers.
- **User-Agent:** Replace the placeholder with your real repo URL or email (required by MusicBrainz policy).

### 3. Select Target Playlists & Sync
```powershell
# Step 1: Fetch only playlist IDs and names (fast, no tracks downloaded yet)
spotify-classifier sync --playlists-only
spotify-classifier list-playlists

# Step 2: Add your chosen playlist IDs to playlists.target_ids in config.yaml

# Step 3: Pull all Liked Songs + tracks ONLY from your target playlists
spotify-classifier sync
```

### 4. Enrich Metadata (Resumable & Cached)
```powershell
# Test on a small batch first
spotify-classifier enrich --limit 10

# Run full enrichment (safe to Ctrl+C and resume anytime)
spotify-classifier enrich

# Optional: retry any transient HTTP/network errors afterward
spotify-classifier enrich --retry-errors
```

### 5. Train, Evaluate & Classify
```powershell
# Train models + run ablation, model comparison, temporal holdout & MNAR check
spotify-classifier train --ablation

# Inspect playlist profiles & overlap before reviewing
spotify-classifier describe --playlist "Trap,Rap,Hip-Hop"

# Predict playlists for unclassified Liked Songs (saves to SQLite; optional CSV export)
spotify-classifier predict --export-csv predictions.csv

# Interactively review one playlist at a time (o=open in Spotify, y/n/skip/u=undo/q)
spotify-classifier review --playlist "Synthwave" --include-auto

# View saved acceptance-rate stats across playlists and confidence buckets
spotify-classifier stats

# Preview playlist diffs (default is --dry-run)
spotify-classifier apply

# Write approved predictions to Spotify
spotify-classifier apply --no-dry-run
```

### Sample Interactive Review Output
```text
[1/96] Essenger - Downfall - Instrumental -> Synthwave (p=0.98, auto)
  Listen: https://open.spotify.com/track/0oOG7S6AEoai5aFRhqHX7Z  (spotify:track:0oOG7S6AEoai5aFRhqHX7Z)
  Tags/Taxonomy: tag:electronic, style:synthwave, tag:synthwave
  Audio match: liveness, speechiness
  Similar artists in playlist: 5
Add to playlist? (o=open, u=undo) [o/y/n/skip/u/q] (skip): y
```

---

## Project Layout

```text
├── config.yaml                 # Target playlists, rate limits, thresholds
├── .env.example                # API credential template
├── DESIGN.md                   # Original v2 technical specification
├── docs/
│   ├── ablation_metrics.png    # Feature ablation chart embedded in README
│   └── acceptance_rates.png    # Real-world human acceptance rate chart
├── data/
│   ├── library.db              # SQLite cache (tracks, features, tags, graphs, predictions)
│   └── model_bundle.joblib     # Saved FeatureBuilder, scalers, and per-playlist models
├── src/spotify_classifier/
│   ├── cli.py                  # Typer CLI commands (sync, enrich, train, predict, describe, review, stats, apply)
│   ├── config.py               # Pydantic settings & YAML config loader
│   ├── db.py                   # SQLite schema & repository helpers
│   ├── normalize.py            # Artist/album/title/tag normalization
│   ├── pipeline.py             # Async enrichment waterfall & safe apply logic
│   ├── clients/
│   │   ├── spotify.py          # OAuth 2.0 PKCE + Feb 2026 /items schema
│   │   ├── reccobeats.py       # Batch track ID → 9 audio features
│   │   ├── listenbrainz.py     # Labs API: MBID lookup, bulk tags, similarity
│   │   ├── musicbrainz.py      # ISRC fallback (strict <= 1 req/sec)
│   │   ├── discogs.py          # Album/track search (genres, styles, label)
│   │   └── rate_limit.py       # Async rate limiter & retry backoff
│   └── ml/
│       ├── features.py         # 4-block FeatureBuilder + GraphFeatureScaler
│       ├── train.py            # Leakage-free GroupKFold, calibration, ablation, temporal eval
│       └── predict.py          # Inference, confidence buckets, and explanations
└── tests/                      # Unit & CLI tests (25/25 passing)
```

---

## Testing

```powershell
pytest
```

Uses `respx` to mock all external HTTP APIs (Spotify, ReccoBeats, ListenBrainz, MusicBrainz, Discogs) plus synthetic multi-label datasets for end-to-end ML and CLI testing. All **25 tests pass** with no live API calls required.

---

## Known Limitations & Future Work
- **Cold-start for brand-new releases:** As shown in the temporal holdout, `2025+` tracks have ~27% audio and tag coverage on free APIs. An artist-level tag/genre fallback cached by `artist_id` would improve cold-start recall at low API cost.
- **Overlapping playlist consolidation:** Some playlists share very similar artists, tags, and audio vibes (e.g., `Rap` and `Hip-Hop R&B`). Merging overlapping playlists into cleaner categories should reduce boundary ambiguity and boost multi-label precision/recall.
- **Label-noise cleanup:** Auditing training playlists for mislabeled entries and unintended multi-playlist duplicates (using high-confidence model disagreements) will improve both training quality and downstream predictions.
- **Per-playlist inference thresholds:** `train` computes and saves each playlist's F1-optimal threshold (`optimal_threshold`), while `predict` currently filters using the global `review_threshold` from `config.yaml`.
- **Automated CI (GitHub Actions):** Adding a workflow to run `pytest` automatically on every push and pull request.
- **Audio embeddings:** Adding spectrogram/audio-embedding models (e.g., CLAP or MERT) on 30-second previews (where available) could eliminate dependence on external audio-feature catalogs.
- **Full-library human evaluation:** Extending the interactive review beyond the initial 8 playlists (389 reviewed tracks) to cover the remaining larger playlists (`Dance`, `Trance`, `Pop`, `Hindi Punjabi`, etc.).
