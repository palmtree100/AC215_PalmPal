"""Unit tests for extend.py: growing a dataset version without moving the frozen split.

The rules under test (from extend.py's docstring):
  * frozen photos keep their split, and a version that would drop one is refused
  * new photos of a frozen observation join that observation's split (or are excluded if full)
  * new observations fill val, then test, up to the targets; the rest go to train
  * verify() fails loudly on any duplicate, moved photo, leak, or short val/test
"""
from pathlib import Path

import pytest

import extend


def P(name):
    return Path(f"/raw/sabal_palmetto/{name}.jpg")


@pytest.fixture
def targets(monkeypatch):
    monkeypatch.setattr(extend, "TARGET", {"val": 2, "test": 2})


def split_of(parts):
    """{photo name: split} for easy assertions."""
    return {p.stem: s for s, items in parts.items() for p, _ in items}


# --- assign_species --------------------------------------------------------

def test_frozen_photos_keep_their_split(targets):
    frozen = {"1.jpg": ("val", "o1"), "2.jpg": ("test", "o2"), "3.jpg": ("train", "o3")}
    imgs = [P(1), P(2), P(3)]
    obs_map = {"1": "o1", "2": "o2", "3": "o3"}

    parts, excluded = extend.assign_species("sabal_palmetto", imgs, frozen, obs_map)

    assert split_of(parts) == {"1": "val", "2": "test", "3": "train"}
    assert excluded == []


def test_refuses_to_drop_frozen_photos(targets):
    frozen = {"1.jpg": ("val", "o1"), "2.jpg": ("test", "o2")}
    with pytest.raises(SystemExit, match="frozen photos missing"):
        extend.assign_species("sabal_palmetto", [P(1)], frozen, {"1": "o1"})


@pytest.mark.parametrize("frozen_split, val_full, expected", [
    ("train", True, "train"),      # train never fills up
    ("val", False, "val"),         # room left -> joins its observation's split
    ("val", True, "excluded"),     # split full -> excluded (never moved to another split)
])
def test_new_photo_of_frozen_observation(targets, frozen_split, val_full, expected):
    frozen = {"1.jpg": (frozen_split, "o1")}
    imgs, obs_map = [P(1), P(2)], {"1": "o1", "2": "o1"}       # photo 2: new, same observation
    if val_full:
        frozen.update({"8.jpg": ("val", "o8"), "9.jpg": ("val", "o9")})
        imgs += [P(8), P(9)]
        obs_map.update({"8": "o8", "9": "o9"})

    parts, excluded = extend.assign_species("sabal_palmetto", imgs, frozen, obs_map)

    if expected == "excluded":
        assert [p.stem for p, _, _ in excluded] == ["2"]
        assert "2" not in split_of(parts)
    else:
        assert split_of(parts)["2"] == expected


def test_new_observations_fill_val_then_test_then_train(targets):
    imgs = [P(i) for i in range(1, 7)]
    obs_map = {str(i): f"n{i}" for i in range(1, 7)}           # 6 new single-photo observations

    parts, excluded = extend.assign_species("sabal_palmetto", imgs, {}, obs_map)

    assert [len(parts[s]) for s in ("train", "val", "test")] == [2, 2, 2]
    assert excluded == []


def test_observation_overshooting_val_drops_extra_photos_not_into_train(targets):
    imgs = [P(1), P(2), P(3)]
    obs_map = {"1": "big", "2": "big", "3": "big"}               # one observation, 3 photos, val target 2

    parts, excluded = extend.assign_species("sabal_palmetto", imgs, {}, obs_map)

    assert len(parts["val"]) == 2 and parts["train"] == []
    assert len(excluded) == 1 and "rest of observation dropped" in excluded[0][2]


def test_assignment_is_deterministic(targets):
    imgs = [P(i) for i in range(1, 30)]
    obs_map = {str(i): f"n{i}" for i in range(1, 30)}
    first = extend.assign_species("sabal_palmetto", imgs, {}, obs_map)
    assert extend.assign_species("sabal_palmetto", imgs, {}, obs_map) == first


# --- verify ----------------------------------------------------------------

def row(name, split, obs, slug="sabal_palmetto"):
    return {"slug": slug, "split": split, "observation_id": obs, "path": f"/out/{split}/{slug}/{name}"}


GOOD_ROWS = [row("1.jpg", "val", "o1"), row("2.jpg", "val", "o2"),
             row("3.jpg", "test", "o3"), row("4.jpg", "test", "o4"),
             row("5.jpg", "train", "o5"), row("6.jpg", "train", "o6"), row("7.jpg", "train", "o7")]
FROZEN = {"sabal_palmetto": {"1.jpg": ("val", "o1"), "3.jpg": ("test", "o3")}}


def test_verify_accepts_a_clean_extension_and_returns_train_counts(targets):
    assert extend.verify(FROZEN, GOOD_ROWS) == [3]


@pytest.mark.parametrize("rows, message", [
    (GOOD_ROWS + [row("5.jpg", "val", "o5")], "appears in two splits"),
    ([row("1.jpg", "train", "o1")] + GOOD_ROWS[1:], "moved or dropped"),            # frozen val photo moved
    (GOOD_ROWS[1:], "moved or dropped"),                                            # frozen photo dropped
    (GOOD_ROWS + [row("8.jpg", "train", "o1")], "observations in >1 split"),        # leakage
    ([r for r in GOOD_ROWS if r["path"].split("/")[-1] != "4.jpg"], "test=1 < target 2"),
])
def test_verify_fails_loudly(targets, rows, message):
    with pytest.raises(SystemExit, match=message):
        extend.verify(FROZEN, rows)


# --- main(): immutability guard ---------------------------------------------

def test_main_refuses_to_overwrite_an_existing_version(dataset):
    extend.OUT_DIR.mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        extend.main()
