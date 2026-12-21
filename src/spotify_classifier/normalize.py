"""Track, artist, and tag string normalization utilities."""

from __future__ import annotations

import re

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
    r"deluxe\s+edition|explicit|clean|version).*)$",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_FOR_MATCH_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_title(title: str) -> str:
    """Strip common Spotify title suffixes for better Last.fm matching.

    Falls back to the stripped original title if normalization removes everything.
    """
    original = _WHITESPACE_RE.sub(" ", title).strip()
    if not original:
        return ""

    cleaned = original
    # Iteratively strip parenthetical/bracketed suffixes and trailing dash suffixes
    # in case multiple are stacked, e.g. "Song (feat. X) - 2020 Remaster"
    for _ in range(3):
        prev = cleaned
        cleaned = _PAREN_BRACKET_SUFFIX_RE.sub("", cleaned)
        cleaned = _DASH_SUFFIX_RE.sub("", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" -")
        if cleaned == prev:
            break

    return cleaned if cleaned else original


def normalize_tag(tag: str) -> str:
    """Normalize a genre/mood tag for TF-IDF and stoplist matching."""
    cleaned = tag.lower().strip()
    cleaned = cleaned.replace("-", " ").replace("_", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_for_matching(text: str) -> str:
    """Normalize track or artist name for fuzzy-exact comparison."""
    lowered = text.lower().strip()
    no_punct = _PUNCT_FOR_MATCH_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()
