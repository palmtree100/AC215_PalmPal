# model-training

Transfer-learning baseline **and** the MS3 benchmark harness for PalmPal (TensorFlow/Keras).

Reads the splits from `data/processed/{train,val,test}/<class>/` (from `data-processor`), trains a
pretrained backbone with a new classification head, evaluates on the held-out test set, and writes the
model + `metrics.json` (top-1, top-5, macro-F1, per-class report) to `OUTPUT_DIR`.

## Run (containerized, from repo root)
```bash
./src/model-training/docker-shell.sh            # EfficientNetB0 / ImageNet baseline
```
> ⚠️ The container is **CPU-only** (Docker on Mac/Linux has no GPU). That's fine for a quick baseline
> but slow for the full benchmark — for real runs use a GPU host: local **tensorflow-metal** on Apple
> Silicon, or **Vertex AI** training in MS3.

## Benchmark knobs (environment variables)
| Var | Default | Meaning |
|---|---|---|
| `MODEL` | `efficientnetb0` | `efficientnetb0`,`efficientnetb3`,`densenet121`,`convnext_tiny`,`mobilenetv2`,`resnet50` |
| `WEIGHTS` | `imagenet` | pretraining source (`imagenet` or `none`) |
| `SAMPLES_PER_CLASS` | `0` | learning-curve control (`0` = all train imgs; e.g. `150`) |
| `UNFREEZE` | `0` | fine-tune depth: top-N base layers to unfreeze (`0` = head only) |
| `INPUT_SIZE` | `0` | `0` = model default (e.g. 224, B3=300) |
| `EPOCHS` / `BATCH_SIZE` / `LR` / `FT_LR` / `DROPOUT` / `PATIENCE` | 15 / 32 / 1e-3 / 1e-5 / 0.2 / 3 | training hyperparameters |
| `USE_WANDB` | `false` | log to Weights & Biases (install the `wandb` extra) |
| `OUTPUT_DIR` | `models/<run_name>` | where the model + metrics go |

The **MS3 sweep** is just a loop over these — e.g. `MODEL × WEIGHTS × SAMPLES_PER_CLASS × UNFREEZE` —
each run writing its own `metrics.json`.

## Examples
```bash
# baseline
MODEL=efficientnetb0 WEIGHTS=imagenet EPOCHS=15 ./src/model-training/docker-shell.sh
# learning-curve point
MODEL=efficientnetb0 SAMPLES_PER_CLASS=150 ./src/model-training/docker-shell.sh
# architecture + light fine-tuning
MODEL=convnext_tiny UNFREEZE=20 FT_LR=1e-5 ./src/model-training/docker-shell.sh
```

## Local GPU (Apple Silicon)
The container is CPU-only. For a fast local run on a Mac's GPU, install the **macOS-only** extra and run
`train.py` directly (outside Docker):
```bash
cd src/model-training && uv pip install tensorflow-metal   # macOS only
# then from repo root:
PROCESSED_DIR=data/processed MODEL=efficientnetb0 EPOCHS=15 \
  src/model-training/.venv/bin/python src/model-training/train.py
```
Do NOT add `tensorflow-metal` to the core deps or the container — it only exists for Apple Silicon.

## Notes
- Augmentation (flip/rotate/zoom) happens in the data pipeline; the model's `preprocess_input` must be
  applied by the caller at inference (the input size + model name are recorded in `metrics.json`).
- ViT and iNaturalist/BioCLIP pretrained backbones aren't in `keras.applications`; add them via
  `keras_hub` (TF) or as a PyTorch/`timm` sidecar (planned MS3 experiment).
- Outputs under `models/` are gitignored.
