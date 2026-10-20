"""PalmPal model-training — transfer-learning baseline + benchmark harness (TF/Keras).

Everything that varies across the MS3 benchmark is an environment-variable knob:
  MODEL              architecture (efficientnetb0|efficientnetb3|densenet121|convnext_tiny|mobilenetv2|resnet50)
  WEIGHTS           pretraining source ("imagenet" or "none")
  SAMPLES_PER_CLASS learning-curve control (0 = all train images; >0 = subsample per class)
  UNFREEZE          fine-tune depth (top-N base layers to unfreeze; 0 = frozen backbone / head only)

Reads data/processed/{train,val,test}/<class>/*.jpg (from data-processor).
Writes the trained model + metrics.json to OUTPUT_DIR.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

# ---------------- config ----------------
PROCESSED_DIR = Path(os.environ.get("PROCESSED_DIR", "data/processed"))
MODEL = os.environ.get("MODEL", "efficientnetb0").lower()
WEIGHTS = os.environ.get("WEIGHTS", "imagenet")                      # "imagenet" | "none"
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "0"))                  # 0 = model default
SAMPLES_PER_CLASS = int(os.environ.get("SAMPLES_PER_CLASS", "0"))    # 0 = all train imgs
UNFREEZE = int(os.environ.get("UNFREEZE", "0"))                      # top-N base layers to unfreeze
EPOCHS = int(os.environ.get("EPOCHS", "15"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
LR = float(os.environ.get("LR", "1e-3"))
FT_LR = float(os.environ.get("FT_LR", "1e-5"))                       # lower LR when unfreezing
DROPOUT = float(os.environ.get("DROPOUT", "0.2"))
PATIENCE = int(os.environ.get("PATIENCE", "3"))
SEED = int(os.environ.get("SEED", "42"))
RUN_NAME = os.environ.get("RUN_NAME", f"{MODEL}_{WEIGHTS}_n{SAMPLES_PER_CLASS}_uf{UNFREEZE}")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", f"models/{RUN_NAME}"))
USE_WANDB = os.environ.get("USE_WANDB", "false").lower() == "true"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def model_registry():
    A = tf.keras.applications
    return {
        "efficientnetb0": (A.EfficientNetB0, A.efficientnet.preprocess_input, 224),
        "efficientnetb3": (A.EfficientNetB3, A.efficientnet.preprocess_input, 300),
        "densenet121":    (A.DenseNet121,    A.densenet.preprocess_input,     224),
        "convnext_tiny":  (A.ConvNeXtTiny,   A.convnext.preprocess_input,     224),
        "mobilenetv2":    (A.MobileNetV2,    A.mobilenet_v2.preprocess_input, 224),
        "resnet50":       (A.ResNet50,       A.resnet.preprocess_input,       224),
    }


def list_split(split_dir, samples_per_class=0):
    classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
    rnd = random.Random(SEED)
    paths, labels = [], []
    for idx, cls in enumerate(classes):
        files = sorted(str(f) for f in (split_dir / cls).glob("*.jpg"))
        if samples_per_class and len(files) > samples_per_class:
            files = rnd.sample(files, samples_per_class)
        paths += files
        labels += [idx] * len(files)
    return classes, paths, labels


def make_dataset(paths, labels, size, preprocess, training):
    AUTOTUNE = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (size, size))
        return tf.cast(img, tf.float32), label  # raw [0,255]

    ds = ds.map(load, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE)
    if training:  # augment on raw pixels (fill=black), then preprocess
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def build_model(num_classes, constructor, size):
    # Backbone + new head only (standard serializable layers — no Lambda), so the
    # api-service can reload it. Serving must resize to `size` + apply the model's
    # preprocess_input (recorded in metrics.json) before predict.
    base = constructor(include_top=False, weights=(None if WEIGHTS == "none" else WEIGHTS),
                       input_shape=(size, size, 3))
    base.trainable = False
    if UNFREEZE > 0:
        for layer in base.layers[-UNFREEZE:]:
            if not isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(DROPOUT)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(base.input, outputs, name=RUN_NAME)


class ValMacroF1(tf.keras.callbacks.Callback):
    """Per-epoch macro-F1 on the validation set (one predict/epoch).

    Keras history already tracks train/val loss + accuracy; this adds the
    per-epoch val macro-F1 needed for the learning-curve figure. Values are
    kept in `self.scores` and also injected into `logs` so the History
    callback records them under "val_macro_f1".
    """

    def __init__(self, val_ds):
        super().__init__()
        self.val_ds = val_ds
        # val_ds is not shuffled, so the label order is stable — grab it once.
        self.y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
        self.scores = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        try:
            from sklearn.metrics import f1_score
        except ImportError:
            return
        y_pred = np.argmax(self.model.predict(self.val_ds, verbose=0), axis=1)
        f1 = float(f1_score(self.y_true, y_pred, average="macro", zero_division=0))
        self.scores.append(f1)
        logs["val_macro_f1"] = f1


def main():
    reg = model_registry()
    if MODEL not in reg:
        raise SystemExit(f"Unknown MODEL '{MODEL}'. Choices: {', '.join(reg)}")
    constructor, preprocess, default_size = reg[MODEL]
    size = INPUT_SIZE or default_size

    classes, tr_paths, tr_labels = list_split(PROCESSED_DIR / "train", SAMPLES_PER_CLASS)
    _, va_paths, va_labels = list_split(PROCESSED_DIR / "val")
    _, te_paths, te_labels = list_split(PROCESSED_DIR / "test")
    num_classes = len(classes)
    print(f"[{RUN_NAME}] {num_classes} classes | train={len(tr_paths)} val={len(va_paths)} test={len(te_paths)} | size={size}")

    train_ds = make_dataset(tr_paths, tr_labels, size, preprocess, training=True)
    val_ds = make_dataset(va_paths, va_labels, size, preprocess, training=False)
    test_ds = make_dataset(te_paths, te_labels, size, preprocess, training=False)

    wandb = None
    if USE_WANDB:
        try:
            import wandb as _wandb
            wandb = _wandb
            wandb.init(project=os.environ.get("WANDB_PROJECT", "palmpal"), name=RUN_NAME, config={
                "model": MODEL, "weights": WEIGHTS, "samples_per_class": SAMPLES_PER_CLASS,
                "unfreeze": UNFREEZE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                "lr": LR, "ft_lr": FT_LR, "input_size": size, "num_classes": num_classes,
            })
        except ImportError:
            print("USE_WANDB set but wandb not installed; continuing without it.")

    model = build_model(num_classes, constructor, size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(FT_LR if UNFREEZE > 0 else LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")],
    )

    val_macro_f1_cb = ValMacroF1(val_ds)
    callbacks = [
        val_macro_f1_cb,
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
    ]
    if wandb:
        try:
            from wandb.integration.keras import WandbMetricsLogger
            callbacks.append(WandbMetricsLogger())
        except Exception:
            pass

    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    # ---- evaluate on the held-out test set ----
    test_eval = model.evaluate(test_ds, return_dict=True)
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_pred = np.argmax(model.predict(test_ds), axis=1)
    try:
        from sklearn.metrics import classification_report, f1_score
        per_class = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except ImportError:
        per_class, macro_f1 = {}, None

    metrics = {
        "run_name": RUN_NAME,
        "config": {
            "model": MODEL, "weights": WEIGHTS, "samples_per_class": SAMPLES_PER_CLASS,
            "unfreeze": UNFREEZE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "lr": LR, "ft_lr": FT_LR, "input_size": size, "seed": SEED,
        },
        "num_classes": num_classes,
        "test_top1": float(test_eval.get("accuracy", 0.0)),
        "test_top5": float(test_eval.get("top5", 0.0)),
        "test_loss": float(test_eval.get("loss", 0.0)),
        "test_macro_f1": macro_f1,
        "per_class": per_class,
        "classes": classes,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT_DIR / "model.keras")
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---- per-epoch learning-curve history (train/val loss + accuracy + val macro-F1) ----
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    hist.setdefault("val_macro_f1", [float(v) for v in val_macro_f1_cb.scores])
    with open(OUTPUT_DIR / "history.json", "w") as f:
        json.dump(hist, f)

    print(f"\n[{RUN_NAME}] test top-1={metrics['test_top1']:.3f} top-5={metrics['test_top5']:.3f} macro-F1={macro_f1}")
    print(f"Saved model + metrics to {OUTPUT_DIR}")
    if wandb:
        wandb.log({"test_top1": metrics["test_top1"], "test_top5": metrics["test_top5"], "test_macro_f1": macro_f1})
        wandb.finish()


if __name__ == "__main__":
    main()
