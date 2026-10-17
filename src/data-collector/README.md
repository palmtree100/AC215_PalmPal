# data-collector

Downloads palm (Arecaceae) images from the **iNaturalist API** for the PalmPal vision model.

## What it does
1. **Discover** — finds the top `NUM_SPECIES` palm species by research-grade observation count and
   writes `data/species.csv` (rank, taxon_id, scientific_name, common_name, slug, observation_count).
   Freezing the list here makes the dataset **reproducible**.
2. **Download** — for each species, pages through research-grade observations, downloads up to
   `MAX_PER_SPECIES` **CC-licensed** photos, resizes them to `IMAGE_SIZE` (longest side, aspect
   preserved), and saves them to `data/raw/<slug>/<photo_id>.jpg`.
3. Records every image in `data/manifest.csv` — the **dataset snapshot** for versioning.

Re-runs are **idempotent/resumable**: photos already in the manifest or on disk are skipped.

## Run (containerized, from repo root)
```bash
./src/data-collector/docker-shell.sh --all        # discover + download
./src/data-collector/docker-shell.sh --discover   # just the species list
./src/data-collector/docker-shell.sh --download    # just images (uses species.csv)
```
Or directly: `docker compose run --rm data-collector --all`

## Configuration (environment variables)
| Var | Default | Meaning |
|---|---|---|
| `NUM_SPECIES` | `32` | how many top species to collect |
| `MAX_PER_SPECIES` | `200` | images per species (`0` = all photos) |
| `IMAGE_SIZE` | `512` | longest-side pixels after resize |
| `PHOTO_SIZE` | `large` | iNat source size fetched before resize (`medium`/`large`/`original`) |
| `QUALITY_GRADE` | `research` | iNat quality filter |
| `LICENSED_ONLY` | `true` | skip all-rights-reserved photos (license respect) |
| `RATE_DELAY` | `1.0` | seconds between API pages (be polite) |
| `DATA_DIR` | `data` | output root |

## Notes
- **Observations ≠ photos:** an observation can have several photos; the license filter also trims
  the count — so images-per-species differs from the observation counts in `species.csv`.
- **Benchmarking (MS3):** download a generous pool once with a high `MAX_PER_SPECIES`; vary the
  *training* sample size downstream rather than re-downloading.
- Outputs (`data/raw/`, `manifest.csv`) are gitignored; `species.csv` is small and safe to keep.
