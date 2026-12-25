"""Tests for track, artist, album, and tag normalization."""

from spotify_classifier.normalize import (
    format_namespaced_tag,
    normalize_album,
    normalize_artist,
    normalize_for_cache_key,
    normalize_tag,
    normalize_title,
)


def test_normalize_title_strips_spotify_suffixes():
    assert normalize_title("Bohemian Rhapsody (Remastered 2011)") == "Bohemian Rhapsody"
    assert normalize_title("Dreams - 2004 Remaster") == "Dreams"
    assert normalize_title("Starlight [Deluxe Edition]") == "Starlight"
    assert normalize_title("Blinding Lights - Radio Edit") == "Blinding Lights"
    assert normalize_title("Numb (feat. Jay-Z)") == "Numb"
    assert normalize_title("Take On Me (Live) - 2015 Remaster") == "Take On Me"


def test_normalize_title_preserves_meaningful_parens_and_empty():
    assert normalize_title("(Don't Fear) The Reaper") == "(Don't Fear) The Reaper"
    assert normalize_title("   ") == ""
    assert normalize_title("Live") == "Live"


def test_normalize_album_and_cache_key():
    assert normalize_album("Discovery (Deluxe Edition)") == "Discovery"
    assert normalize_album("Kid A [20th Anniversary]") == "Kid A"
    assert normalize_artist("  Boards   of Canada  ") == "Boards of Canada"
    assert normalize_for_cache_key("Sigur Rós - Ágætis byrjun!") == "sigur ros agætis byrjun"


def test_normalize_tag_and_namespaced_formatting():
    assert normalize_tag("  Post-Rock_Ambient ") == "post rock ambient"
    assert format_namespaced_tag("style", "Synth-Wave") == "style:synth_wave"
    assert format_namespaced_tag("genre", "Electronic") == "genre:electronic"
    assert format_namespaced_tag("label", "Warp Records") == "label:warp_records"
    assert format_namespaced_tag("tag", "dream pop") == "tag:dream_pop"
    assert format_namespaced_tag("tag", "!!!") == ""
