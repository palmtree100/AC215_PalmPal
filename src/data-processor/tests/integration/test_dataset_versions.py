"""Integration test: build dataset v1 with process.py, then grow it into v2 with extend.py.

Uses real (tiny) JPEG files on disk, the real manifest/species CSVs, and runs both
scripts' main() unchanged. Then it checks the promises the MS3 benchmark relied on:
v1's val/test photos are still in the same split in v2, no observation is in two
splits, val/test reach their targets, and corrupt/duplicate photos are dropped.
"""
import csv

import pytest

import extend
import process
from tests.conftest import jpeg_bytes

pytestmark = pytest.mark.integration

SLUGS = ["cocos_nucifera", "sabal_palmetto"]


def read_splits(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def by_name(rows):
    return {(r["slug"], r["path"].rsplit("/", 1)[-1]): (r["split"], r["observation_id"]) for r in rows}


def test_v1_then_v2_keeps_frozen_split_and_has_no_leakage(dataset, monkeypatch):
    # ---- v1: 20 observations per species (some with 2 photos), plus a corrupt file and a duplicate
    for slug in SLUGS:
        next_pid = dataset.add_observations(slug, n_obs=20, photos_per_obs=2, start_pid=1)
        dataset.add_photo(slug, next_pid, "obs_corrupt", content=b"broken")
        dataset.add_photo(slug, next_pid + 1, "obs_dup", content=jpeg_bytes(1))   # same bytes as photo 1
    dataset.write_manifest()
    dataset.write_species(SLUGS)

    process.main()

    v1 = read_splits(process.PROCESSED_DIR / "splits.csv")
    assert {r["slug"] for r in v1} == set(SLUGS)
    assert all("obs_corrupt" != r["observation_id"] and "obs_dup" != r["observation_id"] for r in v1)
    for r in v1:                                            # every row points at a copied file
        assert (process.PROCESSED_DIR / r["split"] / r["slug"] / r["path"].rsplit("/", 1)[-1]).is_file()

    # ---- collect more: 15 new observations per species + a new photo of an existing observation
    for slug in SLUGS:
        dataset.add_observations(slug, n_obs=15, photos_per_obs=1, start_pid=500, start_obs=100)
        dataset.add_photo(slug, 900, "obs1")                # boundary photo: obs1 is already in v1
    dataset.write_manifest()

    # ---- v2: grow val/test to 6 per species, keep v1's split frozen
    monkeypatch.setattr(extend, "TARGET", {"val": 6, "test": 6})
    extend.main()

    v2 = read_splits(extend.OUT_DIR / "splits.csv")
    v1_map, v2_map = by_name(v1), by_name(v2)

    # 1) every v1 photo is still there, in the same split
    for key, (split, _) in v1_map.items():
        assert v2_map[key][0] == split

    # 2) no observation in more than one split
    obs_splits = {}
    for (slug, _), (split, obs) in v2_map.items():
        obs_splits.setdefault((slug, obs), set()).add(split)
    assert all(len(s) == 1 for s in obs_splits.values())

    # 3) val/test reach the targets for every species; the rest went to train
    for slug in SLUGS:
        counts = {s: sum(1 for (sl, _), (sp, _) in v2_map.items() if sl == slug and sp == s)
                  for s in ("train", "val", "test")}
        assert counts["val"] >= 6 and counts["test"] >= 6
        assert counts["train"] > 0

    # 4) the version folder is complete and the temp folder is gone
    assert (extend.OUT_DIR / "excluded.csv").exists()
    assert not extend.OUT_DIR.with_name(extend.OUT_DIR.name + ".tmp").exists()

    # 5) versions are immutable: building v2 again is refused
    with pytest.raises(SystemExit, match="already exists"):
        extend.main()
