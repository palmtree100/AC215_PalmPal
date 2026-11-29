"""Build a tiny real PyTorch checkpoint in the same format model-training produces.

The production checkpoint (models/v2/.../model.pt, ~16 MB) is not stored in git,
so tests use this stand-in instead: a real ``model.pt`` with the same keys
(state_dict, timm_name, classes, num_classes, input_size, mean, std) that loads
through the real ``vision_adapter`` code. It uses timm's ``test_efficientnet``,
a real EfficientNet built for testing (~100K parameters vs ~4M), so it builds
in well under a second on a CPU.

Its prediction is known in advance: the classifier weights are zero and the bias
favours the last class, so any image is classified as ``CLASSES[-1]``.

Used by the unit/integration tests (imported) and by CI's system test (run as a
script to create a model folder that is mounted into the API container):

    python tests/tiny_model.py /path/to/output-dir
"""
import sys
from pathlib import Path

CLASSES = ["Cocos nucifera", "Sabal palmetto", "Serenoa repens"]
EXPECTED_ORDER = ["Serenoa repens", "Sabal palmetto", "Cocos nucifera"]
INPUT_SIZE = 64
TIMM_NAME = "test_efficientnet"


def make_checkpoint(classes=CLASSES, num_classes=None, input_size=INPUT_SIZE) -> dict:
    import timm
    import torch

    num_classes = len(classes) if num_classes is None else num_classes
    model = timm.create_model(TIMM_NAME, pretrained=False, num_classes=num_classes)
    head = model.get_classifier()
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.linspace(0.0, 3.0, num_classes))  # favours the last class
    return {
        "state_dict": model.state_dict(),
        "timm_name": TIMM_NAME,
        "model": TIMM_NAME,
        "classes": list(classes),
        "num_classes": num_classes,
        "input_size": input_size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }


def build_tiny_model(out_dir, **overrides) -> Path:
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(make_checkpoint(**overrides), out_dir / "model.pt")
    return out_dir


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python tests/tiny_model.py OUTPUT_DIR")
    print(f"Tiny model written to {build_tiny_model(sys.argv[1])}")
