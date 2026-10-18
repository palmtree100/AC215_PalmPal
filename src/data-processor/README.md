# data-processor

Turns the raw images from `data-collector` into clean, reproducible **train / val / test** splits.

## What it does (per species)
1. **Validate** — opens every image and drops corrupt/truncated files.
2. **Dedupe** — drops exact duplicates (md5 of file bytes).
3. **Split** — stratified (per-class) random split, **seeded** so it's reproducible.
4. **Write** — copies files into `data/processed/<split>/<slug>/` and records `data/processed/splits.csv`.

The per-class directory layout is directly consumable by Keras `image_dataset_from_directory`, and
`splits.csv` lets the training step subsample N-per-class for the MS3 benchmark without re-splitting.

## Run (containerized, from repo root)
```bash
./src/data-processor/docker-shell.sh
```
Or: `docker compose run --rm data-processor`

## Configuration (environment variables)
| Var | Default | Meaning |
|---|---|---|
| `RAW_DIR` | `data/raw` | input images (from data-collector) |
| `PROCESSED_DIR` | `data/processed` | output root |
| `SPECIES_CSV` | `data/species.csv` | species list (falls back to dirs under raw/) |
| `TRAIN_FRAC` | `0.70` | train fraction |
| `VAL_FRAC` | `0.15` | val fraction (test = remainder) |
| `SEED` | `42` | split RNG seed (reproducible) |
| `CLEAN` | `true` | wipe `PROCESSED_DIR` before writing |
| `PROCESS_LIMIT` | `0` | only process the first N species (`0` = all; >0 for smoke tests) |

## Notes
- Run this **after** the dataset is final (collector done + species reconciled).
- Outputs under `data/` are gitignored; the split is regenerable from `data/raw/` + the fixed seed.
