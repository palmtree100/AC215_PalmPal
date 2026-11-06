# model-training

Transfer-learning baseline **and** the MS3 benchmark harness for PalmPal (**PyTorch + timm**).

Reads the splits from `data/processed/{train,val,test}/<class>/` (from `data-processor`), trains a
pretrained backbone (via [`timm`](https://github.com/huggingface/pytorch-image-models)) with a new
classification head, evaluates on the held-out test set, and writes the model (`model.pt`) +
`metrics.json` (top-1, top-5, macro-F1, per-class report) + `history.json` (per-epoch curves) to
`OUTPUT_DIR`.

## Fast path: local GPU (Apple Silicon)
PyTorch uses the Mac's GPU (**MPS**) automatically — no extra plugin needed. Set up the env once, then
run `train.py` from the repo root:
```bash
cd src/model-training && uv sync            # build the PyTorch env (.venv)
cd src/model-training && uv sync --extra wandb   # ...or include W&B
# then from the repo ROOT:
PROCESSED_DIR=data/processed MODEL=efficientnetb0 EPOCHS=15 \
  uv run --project src/model-training python src/model-training/train.py
```
The device (MPS / CUDA / CPU) is auto-selected and printed at startup.

## Benchmark sweep
```bash
wandb login                                  # once, paste your W&B API key
./src/model-training/benchmark.sh            # all sections (arch / finetune / datascale)
./src/model-training/benchmark.sh arch       # just the architecture comparison
BEST_MODEL=densenet121 ./src/model-training/benchmark.sh finetune
```
Each run logs to the W&B project `palmpal` (override with `WANDB_PROJECT`).

## Benchmark knobs (environment variables)
| Var | Default | Meaning |
|---|---|---|
| `MODEL` | `efficientnetb0` | `efficientnetb0`,`efficientnetb3`,`densenet121`,`convnext_tiny`,`mobilenetv2`,`resnet50` — or any raw timm name (e.g. `efficientnet_b0.ra_in1k`) |
| `WEIGHTS` | `imagenet` | pretraining source (`imagenet` = timm pretrained, or `none`) |
| `SAMPLES_PER_CLASS` | `0` | learning-curve control (`0` = all train imgs; e.g. `150`) |
| `UNFREEZE` | `0` | fine-tune depth: top-N backbone **leaf layers** to unfreeze (`0` = head only) |
| `INPUT_SIZE` | `0` | `0` = model default (e.g. 224, B3=300) |
| `EPOCHS` / `BATCH_SIZE` / `LR` / `FT_LR` / `DROPOUT` / `PATIENCE` / `NUM_WORKERS` | 15 / 32 / 1e-3 / 1e-5 / 0.2 / 3 / 4 | training hyperparameters |
| `USE_WANDB` | `false` | log to Weights & Biases (install the `wandb` extra) |
| `OUTPUT_DIR` | `models/<run_name>` | where `model.pt` + metrics go |

The **MS3 sweep** varies one axis at a time (`MODEL`, then `UNFREEZE`, then `SAMPLES_PER_CLASS`), each
run writing its own `metrics.json` — see `benchmark.sh`.

## Container (CPU-only)
```bash
./src/model-training/docker-shell.sh            # EfficientNetB0 / ImageNet baseline
```
> ⚠️ The container is **CPU-only** (Docker on Mac/Linux has no GPU) — fine for a smoke test, slow for a
> real run. Use the local MPS path above, or **Vertex AI** training (MS3).

## Notes
- **Train/serve parity:** eval and serving share one preprocessing recipe — resize to `input_size` then
  normalize with the model's timm `mean`/`std`. Those values + the timm model name are recorded in both
  `metrics.json` and the `model.pt` checkpoint, so the api-service can rebuild the exact model.
- Fine-tuning keeps norm layers (BatchNorm/LayerNorm) frozen and in eval mode so pretrained statistics
  aren't disturbed, and uses the lower `FT_LR` to avoid wrecking pretrained weights.
- **iNaturalist / BioCLIP pretraining** is now first-class: pass the appropriate timm model name as
  `MODEL` (a planned MS3 pretraining-axis experiment).
- Outputs under `models/` are gitignored.
