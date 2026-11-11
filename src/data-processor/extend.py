"""PalmPal data-processor — build a NEW dataset version by EXTENDING a frozen split.

Why: re-running process.py after collecting more photos would reshuffle every observation
and produce a brand-new test set, making old and new results incomparable. A seed alone
can't prevent that (a longer list shuffles differently); the recorded split can. So this
script treats an existing splits.csv as FROZEN and only ever adds photos:

  - photos in the frozen split           -> keep their split (never moved, never dropped)
  - new photos of a frozen observation   -> same split as that observation (no leakage);
                                            dropped if that split is already full
  - photos of NEW observations           -> fill val, then test, up to VAL/TEST_PER_CLASS
                                            (whole observations; if one overshoots, its extra
                                            photos are DROPPED, not put in train), rest -> train

The result is written to a fresh OUT_DIR with its own splits.csv (+ excluded.csv), then
verified; the script fails loudly if any check does not hold.

  # dataset v2: grow v1's val/test to 100/class, everything else -> train
  FROZEN_SPLITS=data/processed/splits.csv OUT_DIR=data/processed_v2 python extend.py
  # dataset v3: v2's val/test unchanged, new photos -> train only
  FROZEN_SPLITS=data/processed_v2/splits.csv OUT_DIR=data/processed_v3 python extend.py
"""
import csv
import os
import random
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

from process import RAW_DIR, SEED, clean_images, load_observation_map, species_slugs

FROZEN_SPLITS = Path(os.environ.get("FROZEN_SPLITS", "data/processed/splits.csv"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "data/processed_v2"))
TARGET = {
    "val": int(os.environ.get("VAL_PER_CLASS", "100")),
    "test": int(os.environ.get("TEST_PER_CLASS", "100")),
}
SPLITS = ("train", "val", "test")


def load_frozen():
    """slug -> {filename: (split, observation_id)} from an existing splits.csv."""
    frozen = defaultdict(dict)
    with open(FROZEN_SPLITS) as f:
        for row in csv.DictReader(f):
            frozen[row["slug"]][Path(row["path"]).name] = (row["split"], row["observation_id"])
    return frozen


def assign_species(slug, imgs, frozen_rows, obs_map):
    """Return ({split: [(path, obs)]}, [(path, obs, reason)]) for one species."""
    parts = {s: [] for s in SPLITS}
    excluded = []
    obs_split = {obs: split for split, obs in frozen_rows.values()}
    on_disk = {p.name for p in imgs}
    missing = set(frozen_rows) - on_disk
    if missing:
        raise SystemExit(f"ERROR [{slug}]: {len(missing)} frozen photos missing from {RAW_DIR / slug}, "
                         f"e.g. {sorted(missing)[:3]} — refusing to build a version that drops them.")

    boundary, new_obs = [], defaultdict(list)
    for p in imgs:
        oid = obs_map.get(p.stem, p.stem)
        if p.name in frozen_rows:                       # 1) frozen photo: keep its split
            parts[frozen_rows[p.name][0]].append((p, oid))
        elif oid in obs_split:                          # 2) new photo of a frozen observation
            boundary.append((p, oid))
        else:                                           # 3) photo of a new observation
            new_obs[oid].append(p)

    for p, oid in boundary:
        split = obs_split[oid]
        if split == "train" or len(parts[split]) < TARGET[split]:
            parts[split].append((p, oid))
        else:
            excluded.append((p, oid, f"{split} full; observation already in {split}"))

    order = sorted(new_obs)
    random.Random(f"{SEED}-{slug}").shuffle(order)      # deterministic per species
    for oid in order:
        photos = sorted(new_obs[oid])
        for split in ("val", "test"):
            need = TARGET[split] - len(parts[split])
            if need > 0:
                parts[split] += [(p, oid) for p in photos[:need]]
                excluded += [(p, oid, f"{split} filled; rest of observation dropped") for p in photos[need:]]
                break
        else:
            parts["train"] += [(p, oid) for p in photos]
    return parts, excluded


def verify(frozen, rows):
    """Fail loudly unless the new version is a strict, leak-free extension of the frozen one."""
    new = defaultdict(dict)                              # slug -> {filename: (split, obs)}
    for r in rows:
        name = Path(r["path"]).name
        if name in new[r["slug"]]:
            raise SystemExit(f"VERIFY FAILED [{r['slug']}]: {name} appears in two splits")
        new[r["slug"]][name] = (r["split"], r["observation_id"])
    train_counts = []
    for slug, files in new.items():
        for name, (split, _) in frozen[slug].items():   # frozen photos kept, same split
            if files.get(name, (None,))[0] != split:
                raise SystemExit(f"VERIFY FAILED [{slug}]: frozen photo {name} ({split}) moved or dropped")
        obs_splits = defaultdict(set)
        for split, obs in files.values():
            obs_splits[obs].add(split)
        leaks = [o for o, s in obs_splits.items() if len(s) > 1]
        if leaks:
            raise SystemExit(f"VERIFY FAILED [{slug}]: observations in >1 split: {leaks[:3]}")
        counts = {s: sum(1 for sp, _ in files.values() if sp == s) for s in SPLITS}
        for s in ("val", "test"):
            if counts[s] < TARGET[s]:
                raise SystemExit(f"VERIFY FAILED [{slug}]: {s}={counts[s]} < target {TARGET[s]} "
                                 "(not enough new observations — collect more)")
        train_counts.append(counts["train"])
    return train_counts


def main():
    if OUT_DIR.exists():
        raise SystemExit(f"ERROR: {OUT_DIR} already exists. Dataset versions are immutable — "
                         "pick a new OUT_DIR (or delete it yourself if you really mean to rebuild).")
    frozen = load_frozen()
    obs_map = load_observation_map()
    tmp = OUT_DIR.with_name(OUT_DIR.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)

    rows, excl_rows = [], []
    for slug in species_slugs():
        imgs = clean_images(RAW_DIR / slug)
        parts, excluded = assign_species(slug, imgs, frozen[slug], obs_map)
        for split, items in parts.items():
            dest = tmp / split / slug
            dest.mkdir(parents=True, exist_ok=True)
            for p, oid in items:
                shutil.copy2(p, dest / p.name)
                rows.append({"slug": slug, "split": split, "observation_id": oid,
                             "path": str(OUT_DIR / split / slug / p.name)})
        excl_rows += [{"slug": slug, "observation_id": oid, "photo": p.name, "reason": why}
                      for p, oid, why in excluded]
        print(f"{slug:<32} train={len(parts['train']):>4} val={len(parts['val']):>4} "
              f"test={len(parts['test']):>4} excluded={len(excluded):>3}")

    train_counts = verify(frozen, rows)
    with open(tmp / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "split", "observation_id", "path"])
        w.writeheader()
        w.writerows(rows)
    with open(tmp / "excluded.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "observation_id", "photo", "reason"])
        w.writeheader()
        w.writerows(excl_rows)
    tmp.rename(OUT_DIR)                                  # only appears once fully built + verified

    totals = {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS}
    print("-" * 72)
    print(f"VERIFIED: frozen photos kept in place; no observation in >1 split; "
          f"val/test = {TARGET['val']}/{TARGET['test']} per class")
    print(f"TOTAL train={totals['train']} val={totals['val']} test={totals['test']} "
          f"excluded={len(excl_rows)}")
    print(f"train per class: min={min(train_counts)} median={statistics.median(train_counts)} "
          f"max={max(train_counts)}")
    print(f"Wrote {OUT_DIR} (splits.csv + excluded.csv)")


if __name__ == "__main__":
    main()
