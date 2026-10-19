"""Tests for split_by_observation in process.py (no real images, no filesystem)."""
import sys
from pathlib import Path

# Make the service dir importable so `import process` works.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import process  # noqa: E402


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


def test_no_observation_leaks_across_splits():
    files, obs_map = make_fixture()
    parts = process.split_by_observation(files, obs_map)

    obs_in_split = {
        s: {oid for _, oid in items} for s, items in parts.items()
    }
    assert obs_in_split["train"].isdisjoint(obs_in_split["val"])
    assert obs_in_split["train"].isdisjoint(obs_in_split["test"])
    assert obs_in_split["val"].isdisjoint(obs_in_split["test"])


def test_every_file_in_exactly_one_split():
    files, obs_map = make_fixture()
    parts = process.split_by_observation(files, obs_map)

    all_paths = [p for items in parts.values() for p, _ in items]
    # No path appears twice.
    assert len(all_paths) == len(set(all_paths))
    # Every input file is present exactly once.
    assert set(all_paths) == set(files)
    assert len(all_paths) == len(files)


def test_deterministic_same_seed_same_split():
    files, obs_map = make_fixture()
    a = process.split_by_observation(files, obs_map)
    b = process.split_by_observation(files, obs_map)
    assert a == b


def test_split_is_nontrivial_all_three_nonempty():
    files, obs_map = make_fixture(n_obs=20, photos_per_obs=2)
    parts = process.split_by_observation(files, obs_map)
    assert len(parts["train"]) > 0
    assert len(parts["val"]) > 0
    assert len(parts["test"]) > 0


def test_observation_count_matches_configured_fractions():
    files, obs_map = make_fixture(n_obs=20, photos_per_obs=1)
    parts = process.split_by_observation(files, obs_map)
    # 20 observations: floor(20*0.70)=14 train, floor(20*0.15)=3 val, rest=3 test.
    n_train = len({oid for _, oid in parts["train"]})
    n_val = len({oid for _, oid in parts["val"]})
    n_test = len({oid for _, oid in parts["test"]})
    assert n_train == int(20 * process.TRAIN_FRAC)
    assert n_val == int(20 * process.VAL_FRAC)
    assert n_train + n_val + n_test == 20


def test_photos_of_same_observation_stay_together():
    files, obs_map = make_fixture(n_obs=20, photos_per_obs=3)
    parts = process.split_by_observation(files, obs_map)
    # For each split, group photos by observation; assert every observation present
    # in a split has ALL its photos there (3 each).
    for items in parts.values():
        counts = {}
        for _, oid in items:
            counts[oid] = counts.get(oid, 0) + 1
        for oid, c in counts.items():
            assert c == 3, f"{oid} only had {c} photos in a split"
