"""Tests for track/artist/tag normalization."""

from spotify_classifier.normalize import (
    normalize_for_matching,
    normalize_tag,
    normalize_title,
)


def test_normalize_title_strips_remaster_and_deluxe():
    assert normalize_title("Bohemian Rhapsody (Remastered 2011)") == "Bohemian Rhapsody"
    assert normalize_title("Dreams - 2004 Remaster") == "Dreams"
    assert normalize_title("Starlight [Deluxe Edition]") == "Starlight"
    assert normalize_title("Blinding Lights - Radio Edit") == "Blinding Lights"


def test_normalize_title_strips_featured_artists_and_stacked_suffixes():
    assert normalize_title("Numb (feat. Jay-Z)") == "Numb"
    assert normalize_title("Take On Me (Live) - 2015 Remaster") == "Take On Me"
    assert normalize_title("Track Name (feat. Someone) [Bonus Track]") == "Track Name"


def test_normalize_title_preserves_meaningful_parentheses_and_fallback():
    assert normalize_title("(Don't Fear) The Reaper") == "(Don't Fear) The Reaper"
    assert normalize_title("   ") == ""
    assert normalize_title("Live") == "Live"


def test_normalize_tag_and_matching():
    assert normalize_tag("  Post-Rock_Ambient ") == "post rock ambient"
    assert normalize_for_matching("Daft Punk - Harder, Better, Faster!") == (
        "daft punk harder better faster"
    )
