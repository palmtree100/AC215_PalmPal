"""The app's colours: a full palette for both Streamlit themes, and none hard-coded in app.py.

Colours set with CSS in app.py apply in light and dark mode alike, so in dark mode the text
turned light while the background stayed light. The palettes live in .streamlit/config.toml.
"""
import tomllib
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((APP_DIR / ".streamlit" / "config.toml").read_text())


def luminance(hex_colour):
    channels = [int(hex_colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_each_theme_has_a_full_palette(mode):
    palette = CONFIG["theme"][mode]
    assert {"primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"} <= set(palette)


@pytest.mark.parametrize("mode", ["light", "dark"])
@pytest.mark.parametrize("background", ["backgroundColor", "secondaryBackgroundColor"])
def test_text_is_readable_on_every_background(mode, background):
    palette = CONFIG["theme"][mode]
    assert contrast(palette["textColor"], palette[background]) >= 4.5      # WCAG AA


def test_dark_theme_background_is_dark():
    dark, light = CONFIG["theme"]["dark"], CONFIG["theme"]["light"]
    assert luminance(dark["backgroundColor"]) < luminance(dark["textColor"])
    assert luminance(light["backgroundColor"]) > luminance(light["textColor"])


def test_app_sets_no_colours_of_its_own():
    source = (APP_DIR / "app.py").read_text()
    assert "background-color" not in source and "<style>" not in source
