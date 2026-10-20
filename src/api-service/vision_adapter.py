
"""PalmPal Vision inference adapter.

Loads a trained Keras model and its metrics.json metadata.
Receives image bytes and returns a species prediction.
"""

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/efficientnetb0_imagenet_n0_uf0"))


@lru_cache(maxsize=1)
def load_vision_model():
    import tensorflow as tf

    model_path = MODEL_DIR / "model.keras"
    metrics_path = MODEL_DIR / "metrics.json"

    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    if not metrics_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metrics_path}")

    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    architecture = metrics["config"]["model"].lower()
    classes = metrics["classes"]

    preprocessors = {
        "efficientnetb0": tf.keras.applications.efficientnet.preprocess_input,
        "efficientnetb3": tf.keras.applications.efficientnet.preprocess_input,
        "densenet121": tf.keras.applications.densenet.preprocess_input,
        "convnext_tiny": tf.keras.applications.convnext.preprocess_input,
        "mobilenetv2": tf.keras.applications.mobilenet_v2.preprocess_input,
        "resnet50": tf.keras.applications.resnet.preprocess_input,
    }

    if architecture not in preprocessors:
        raise ValueError(f"Unsupported model architecture: {architecture}")

    model = tf.keras.models.load_model(model_path, compile=False)

    input_size = metrics["config"]["input_size"]
    if not input_size:
        input_size = int(model.input_shape[1])

    if len(classes) != int(model.output_shape[-1]):
        raise ValueError("Class labels do not match model output dimensions.")

    return model, preprocessors[architecture], classes, int(input_size)


def predict_palm(image_bytes: bytes):
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    model, preprocess, classes, input_size = load_vision_model()

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = image.convert("RGB")
            image = image.resize((input_size, input_size))
            image_array = np.asarray(image, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    batch = np.expand_dims(image_array, axis=0)
    batch = preprocess(batch)

    probabilities = model.predict(batch, verbose=0)[0]

    # Top-5 candidates, highest probability first (palms look alike -> top-5 is far more
    # likely to contain the right species than top-1; the UI shows them as a shortlist).
    top_k = min(5, len(classes))
    top_indices = np.argsort(probabilities)[::-1][:top_k]
    top5 = [
        {"species": classes[int(i)], "confidence": float(probabilities[int(i)])}
        for i in top_indices
    ]

    return {
        "species": top5[0]["species"],       # top-1 (kept for backward compatibility)
        "confidence": top5[0]["confidence"],
        "top5": top5,
        "mock": False,
    }
