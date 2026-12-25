"""Track, artist, album, and tag normalization utilities."""

from __future__ import annotations

import re
import unicodedata

# Parenthetical or bracketed metadata suffixes commonly appended on Spotify
_PAREN_BRACKET_SUFFIX_RE = re.compile(
    r"\s*[\(\[]"
    r"(?:"
    r"feat\.?[^)\]]*"
    r"|ft\.?[^)\]]*"
    r"|with\s+[^)\]]*"
    r"|[^)\]]*\b(?:remaster(?:ed)?|deluxe|edition|version|edit|live|acoustic|"
    r"instrumental|demo|mono|stereo|mix|remix|bonus(?:\s+track)?|explicit|"
    r"anniversary|expanded|special|radio|single|album|clean|dirty|session)\b[^)\]]*"
    r"|\d{4}\s*(?:remaster(?:ed)?|version|mix)?"
    r")"
    r"[\)\]]",
    re.IGNORECASE,
)

# Trailing dash suffixes like " - Radio Edit", " - 2020 Remaster", " - Live"
_DASH_SUFFIX_RE = re.compile(
    r"\s+-\s+"
    r"(?:(?:\d{4}\s+)?(?:remaster(?:ed)?|radio\s+edit|single\s+version|"
    r"album\s+version|live(?:\s+at\s+.*|\s+version)?|acoustic(?:\s+version)?|"
    r"instrumental|demo|mono|stereo|edit|remix|bonus\s+track|"
    r"deluxe\s+edition|explicit|clean|version|ep).*)$",
    re.IGNORECASE,
)

# Album edition suffixes inside parentheses/brackets or after a dash
_ALBUM_SUFFIX_RE = re.compile(
    r"\s*[\(\[]"
    r"[^)\]]*\b(?:deluxe|remaster(?:ed)?|edition|expanded|anniversary|"
    r"special|bonus|explicit|clean|reissue|mono|stereo)\b[^)\]]*"
    r"[\)\]]",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_FOR_MATCH_RE = re.compile(r"[^\w\s]", re.UNICODE)
_NON_TOKEN_CHAR_RE = re.compile(r"[^\w]+", re.UNICODE)


def normalize_title(title: str) -> str:
    """Strip common Spotify title suffixes for ListenBrainz/Discogs matching.

    Falls back to the whitespace-normalized original title if stripping removes everything.
    """
    original = _WHITESPACE_RE.sub(" ", title).strip()
    if not original:
        return ""

    cleaned = original
    for _ in range(3):
        prev = cleaned
        cleaned = _PAREN_BRACKET_SUFFIX_RE.sub("", cleaned)
        cleaned = _DASH_SUFFIX_RE.sub("", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" -")
        if cleaned == prev:
            break

    return cleaned if cleaned else original


def normalize_album(album: str) -> str:
    """Strip deluxe/remaster/edition suffixes from an album title."""
    original = _WHITESPACE_RE.sub(" ", album).strip()
    if not original:
        return ""

    cleaned = original
    for _ in range(3):
        prev = cleaned
        cleaned = _ALBUM_SUFFIX_RE.sub("", cleaned)
        cleaned = _DASH_SUFFIX_RE.sub("", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" -")
        if cleaned == prev:
            break

    return cleaned if cleaned else original


def normalize_artist(artist: str) -> str:
    """Normalize an artist display string for API lookups."""
    return _WHITESPACE_RE.sub(" ", artist).strip()


def normalize_for_cache_key(text: str) -> str:
    """Canonical lowercase key normalization for Discogs album cache deduping."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_ish.lower().strip()
    no_punct = _PUNCT_FOR_MATCH_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def normalize_tag(tag: str) -> str:
    """Normalize a genre, style, or community tag into clean lowercase words."""
    cleaned = tag.lower().strip()
    cleaned = cleaned.replace("-", " ").replace("_", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def format_namespaced_tag(namespace: str, value: str) -> str:
    """Format a namespaced ML token such as 'style:synthwave' or 'label:warp_records'."""
    ns = namespace.strip().lower()
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    slug = _NON_TOKEN_CHAR_RE.sub("_", normalized.lower()).strip("_")
    if not slug:
        return ""
    return f"{ns}:{slug}"
