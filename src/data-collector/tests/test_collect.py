"""Tests for pure helpers in collect.py (no network, no filesystem writes)."""
import sys
from pathlib import Path

# Make the service dir importable so `import collect` works.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collect  # noqa: E402


# --- slugify ---------------------------------------------------------------

def test_slugify_basic_species_name():
    assert collect.slugify("Cocos nucifera") == "cocos_nucifera"


def test_slugify_punctuation_collapses_to_single_underscore():
    assert collect.slugify("Acai (Euterpe oleracea)") == "acai_euterpe_oleracea"


def test_slugify_hybrid_times_sign():
    # "×" is non-alphanumeric and becomes a separator (collapsed, stripped).
    assert collect.slugify("Butia × Syagrus") == "butia_syagrus"


def test_slugify_extra_spaces_and_trailing_punct():
    assert collect.slugify("  Phoenix   dactylifera!  ") == "phoenix_dactylifera"


# --- photo_url -------------------------------------------------------------

def test_photo_url_default_size():
    url = "https://x/photos/123/square.jpg"
    assert collect.photo_url(url) == "https://x/photos/123/large.jpg"


def test_photo_url_explicit_size():
    url = "https://x/photos/123/square.jpg"
    assert collect.photo_url(url, size="medium") == "https://x/photos/123/medium.jpg"
