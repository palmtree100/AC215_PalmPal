"""Unit tests for split_by_observation in process.py (no real images, no filesystem)."""
from pathlib import Path

import pytest

import process


def make_fixture(n_obs=20, photos_per_obs=3):
    """Build fake image paths + a photo_id->observation_id map.

    photo ids are unique integers; each observation gets `photos_per_obs` photos.
    Returns (files, obs_map).
    """
    files, obs_map = [], {}
    pid = 1
    for obs in range(n_obs):
        obs_id = f"obs{obs}"
        for _ in range(photos_per_obs):
            files.append(Path(f"{pid}.jpg"))
            obs_map[str(pid)] = obs_id
            pid += 1
    return files, obs_map


def observations(parts, split):
    return {oid for _, oid in parts[split]}


# Every property below must hold for small, medium and odd-sized datasets.
SIZES = pytest.mark.parametrize("n_obs, photos_per_obs", [(20, 1), (20, 3), (37, 2), (101, 4)])


@SIZES
def test_no_observation_leaks_across_splits(n_obs, photos_per_obs):
    parts = process.split_by_observation(*make_fixture(n_obs, photos_per_obs))

    assert observations(parts, "train").isdisjoint(observations(parts, "val"))
    assert observations(parts, "train").isdisjoint(observations(parts, "test"))
    assert observations(parts, "val").isdisjoint(observations(parts, "test"))


@SIZES
def test_every_file_in_exactly_one_split(n_obs, photos_per_obs):
    files, obs_map = make_fixture(n_obs, photos_per_obs)
    parts = process.split_by_observation(files, obs_map)

    all_paths = [p for items in parts.values() for p, _ in items]
    assert len(all_paths) == len(set(all_paths)) == len(files)  # no path twice, none lost
    assert set(all_paths) == set(files)


@SIZES
def test_photos_of_same_observation_stay_together(n_obs, photos_per_obs):
    parts = process.split_by_observation(*make_fixture(n_obs, photos_per_obs))

    for items in parts.values():
        counts = {}
        for _, oid in items:
            counts[oid] = counts.get(oid, 0) + 1
        assert all(c == photos_per_obs for c in counts.values())


@pytest.mark.parametrize("n_obs", [20, 37, 100])
def test_observation_count_matches_configured_fractions(n_obs):
    parts = process.split_by_observation(*make_fixture(n_obs, photos_per_obs=1))

    assert len(observations(parts, "train")) == int(n_obs * process.TRAIN_FRAC)
    assert len(observations(parts, "val")) == int(n_obs * process.VAL_FRAC)
    assert sum(len(observations(parts, s)) for s in parts) == n_obs


def test_split_is_nontrivial_all_three_nonempty():
    parts = process.split_by_observation(*make_fixture(n_obs=20, photos_per_obs=2))
    assert all(len(parts[s]) > 0 for s in ("train", "val", "test"))


def test_deterministic_same_seed_same_split():
    files, obs_map = make_fixture()
    assert process.split_by_observation(files, obs_map) == process.split_by_observation(files, obs_map)


@pytest.mark.parametrize("other_seed", [1, 7, 2026])
def test_different_seed_gives_a_different_split(monkeypatch, other_seed):
    files, obs_map = make_fixture(n_obs=50, photos_per_obs=1)
    default = process.split_by_observation(files, obs_map)

    monkeypatch.setattr(process, "SEED", other_seed)

    assert process.split_by_observation(files, obs_map) != default


def test_photo_missing_from_manifest_is_its_own_group():
    # a photo with no manifest entry falls back to its own photo id as the "observation"
    parts = process.split_by_observation([Path("999.jpg")], obs_map={})
    assert [oid for items in parts.values() for _, oid in items] == ["999"]
