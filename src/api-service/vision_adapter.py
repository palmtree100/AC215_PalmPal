
"""PalmPal Vision inference adapter.

Loads a trained PyTorch checkpoint and its preprocessing metadata.
Receives image bytes and returns a species prediction.
"""

import io
import os
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image, UnidentifiedImageError


# MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/efficientnetb0_imagenet_n0_uf0"))
# MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/v2/vertex_ft_efficientnet_b0_uf16_n400_v2"))
# MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/v2/vertex_arch_convnext_tiny_n400_v2"))
SELECTION_FILE = Path("selected_model") / "selected_model_name.txt"


def _selected_model_dir(start: Path = Path(__file__).resolve().parent) -> Path:
    """models/<run>/ of the checkpoint named in selected_model/selected_model_name.txt.

    Looks upward from this file for the repo checkout. Images set MODEL_DIR instead. Where
    neither exists (the CI test image keeps the code in /app), returns a folder with no model,
    so the API still starts and /api/identify answers 503 until a model is configured.
    """
    for folder in (start, *start.parents):
        selection_file = folder / SELECTION_FILE
        if selection_file.is_file():
            selected_model = selection_file.read_text(encoding="utf-8").strip()
            if not re.fullmatch(r"v2/[A-Za-z0-9._-]+/model\.pt", selected_model):
                raise ValueError(f"Invalid selected model path: {selected_model}")
            return folder / "models" / Path(selected_model).parent
    return Path("models")


MODEL_DIR = Path(os.environ["MODEL_DIR"]) if "MODEL_DIR" in os.environ else _selected_model_dir()


@lru_cache(maxsize=1)
def load_vision_model():
    import timm
    import torch
    from torchvision import transforms

    # model_path = MODEL_DIR / "model.keras"
    model_path = MODEL_DIR / "model.pt"

    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    if not classes or len(classes) != checkpoint["num_classes"]:
        raise ValueError("Class labels do not match model output dimensions.")

    model = timm.create_model(
        checkpoint["timm_name"], pretrained=False, num_classes=checkpoint["num_classes"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    preprocess = transforms.Compose([
        transforms.Resize((checkpoint["input_size"], checkpoint["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
    ])
    return model, preprocess, classes


def predict_palm(image_bytes: bytes):
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Please upload a JPG or PNG image.")
            image.load()
            image = image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    import torch

    model, preprocess, classes = load_vision_model()
    batch = preprocess(image).unsqueeze(0)

    with torch.inference_mode():
        probabilities = model(batch).softmax(dim=1)[0]

    # Top-5 candidates, highest probability first (palms look alike -> top-5 is far more
    # likely to contain the right species than top-1; the UI shows them as a shortlist).
    top_k = min(5, len(classes))
    top_indices = probabilities.topk(top_k).indices.tolist()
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
