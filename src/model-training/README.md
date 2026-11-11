# model-training

PyTorch + [timm](https://github.com/huggingface/pytorch-image-models) training, evaluation and the MS3
benchmark for PalmPal's palm-species classifier.

`train.py` reads the splits from `<PROCESSED_DIR>/{train,val,test}/<species>/` (from `data-processor`),
fine-tunes a pretrained backbone with a new 32-class head, scores the held-out test set, and writes
`model.pt` (weights + timm name + species list + input size + mean/std — everything needed to rebuild the
model), `metrics.json` (top-1, top-5, macro-F1, per-class report, full config) and `history.json`
(per-epoch curves) to `OUTPUT_DIR`.

## Files
| File | Does |
|---|---|
| `train.py` | train + test one configuration (all settings are environment variables, below) |
| `evaluate.py` | score a saved `model.pt` on a split, rebuilding the model from the checkpoint alone; optional quality gate (`--min-macro-f1`) |
| `benchmark.sh` | the benchmark on this machine (sections `arch`, `finetune`, `datascale`, `repro`) |
| `vertex/` | the same benchmark as **Vertex AI custom jobs** on T4 GPUs — see [`vertex/README.md`](vertex/README.md) |
| `summarize_benchmark.py` | Markdown/CSV table of all runs under a folder; flags runs still improving at the epoch limit |
| `plot_benchmark.py` | the four MS3 figures → `docs/ms3/figures/` (needs the `plots` extra) |
| `pipeline_train.py`, `pipeline_evaluate.py`, `gcs_utils.py`, `Dockerfile.gpu` | the Vertex AI **pipeline** steps and their GPU image — see [`../ml-workflow/`](../ml-workflow/README.md) |
| `Dockerfile` | CPU image for docker compose / `run-pipeline.sh` |

## Local training (Apple Silicon GPU)
PyTorch uses the Mac's GPU (**MPS**) automatically. From the repo root:
```bash
uv sync --project src/model-training --extra wandb      # once: PyTorch env (+ W&B)
PROCESSED_DIR=data/processed_v2 MODEL=efficientnet_b0.ra_in1k SAMPLES_PER_CLASS=400 EPOCHS=25 \
  uv run --project src/model-training python src/model-training/train.py
```
The device (MPS / CUDA / CPU) is auto-selected and printed at startup.

## The MS3 benchmark (dataset v2)
Three experiments, each changing **one** thing, all scored on the same 100 val + 100 test images/species:

| Experiment | Runs |
|---|---|
| `arch` | EfficientNet-B0 / B3, DenseNet-121, ConvNeXt-Tiny, ResNet-50 — frozen, ImageNet-1k weights, 400 train imgs/species |
| `finetune` | EfficientNet-B0 with the top 4 / 8 / 16 layers unfrozen, 400 train imgs/species |
| `datascale` | EfficientNet-B0 frozen, 100 / 200 / 800 train imgs/species |

The B0 / frozen / 400 run is shared by all three (head-only point; 400 point). Results and plots are in
the [root README](../../README.md#ms3-benchmark-results).

```bash
wandb login                                          # once
./src/model-training/vertex/run_benchmark.sh         # on Vertex AI (how the reported results were made)
./src/model-training/benchmark.sh arch               # or locally, one experiment at a time
uv run --project src/model-training python src/model-training/summarize_benchmark.py --models-dir models/v2
uv run --project src/model-training --extra plots python src/model-training/plot_benchmark.py
```

**Run names:** `<platform>_<experiment>_<model>_[uf<layers unfrozen>_]n<train imgs/species>_<dataset>`,
e.g. `vertex_ft_efficientnet_b0_uf8_n400_v2`. In W&B (project `palmpal`) the **group** is the dataset
(`v1-dataset`, `v2-dataset`) and the **tags** are dataset + experiment(s), so each experiment can be
filtered on its own.

## Settings (environment variables)
| Var | Default | Meaning |
|---|---|---|
| `MODEL` | `efficientnetb0` | short names (`efficientnetb0`, `efficientnetb3`, `densenet121`, `convnext_tiny`, `mobilenetv2`, `resnet50`) or any timm name with a pinned weights tag (e.g. `convnext_tiny.fb_in1k`) |
| `PROCESSED_DIR` | `data/processed` | dataset version to train on (`data/processed_v2` for v2) |
| `SAMPLES_PER_CLASS` | `0` | training images per species, randomly sampled with `SEED` (`0` = all); val/test are never subsampled |
| `UNFREEZE` | `0` | fine-tuning depth: top-N backbone layers to train (`0` = head only). Norm layers stay frozen |
| `EPOCHS` / `PATIENCE` | 15 / 3 | max epochs / early stopping on val loss (best epoch restored). The benchmark uses 25 |
| `LR` / `FT_LR` | 1e-3 / 1e-5 | learning rate of the **head** / of **unfrozen backbone layers** |
| `BATCH_SIZE` / `DROPOUT` / `SEED` / `NUM_WORKERS` / `INPUT_SIZE` | 32 / 0.2 / 42 / 4 / model default | other training settings |
| `USE_WANDB`, `WANDB_PROJECT`, `WANDB_GROUP`, `WANDB_TAGS` | `false`, `palmpal`, –, – | W&B logging; tags are `,`- or `+`-separated |
| `RUN_NAME`, `OUTPUT_DIR` | derived | run name; where `model.pt` + metrics go |
| `DATA_VERSION`, `PLATFORM` | `v1`, `local` | recorded in W&B and `metrics.json` |

## Notes
- **Two learning rates:** the new head always trains at `LR` (it starts random); unfrozen backbone layers
  train at the much lower `FT_LR`, so pretrained features are adjusted gently instead of overwritten
  (catastrophic forgetting).
- **Train/serve parity:** evaluation (and future serving) use one preprocessing recipe — resize to the
  model's input size, then normalize with its mean/std — and those values are stored in `model.pt`.
  `evaluate.py` reproduces `train.py`'s test scores exactly from the checkpoint alone.
- **Pretraining:** all benchmark backbones use **ImageNet-1k** weights. iNaturalist-pretrained models were
  excluded on purpose: 11 of our 32 species are iNaturalist 2021 classes and our photos come from
  iNaturalist, so those models may have seen our test photos.
- The container (`Dockerfile`) is **CPU-only** — fine for a smoke test, slow for real runs; use MPS or Vertex AI.
- Outputs under `models/` are gitignored.
