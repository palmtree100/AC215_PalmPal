import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from torchvision import transforms

import vision_adapter


class VisionAdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(return_value=torch.tensor([[0.0, 2.0, 1.0]]))
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.loader = patch.object(
            vision_adapter, "load_vision_model",
            return_value=(self.model, preprocess, ["a", "b", "c"]),
        )

    def test_prediction_preserves_response_and_preprocessing(self):
        image_bytes = io.BytesIO()
        Image.new("L", (32, 48), color=255).save(image_bytes, format="PNG")
        with self.loader:
            result = vision_adapter.predict_palm(image_bytes.getvalue())

        self.assertEqual(set(result), {"species", "confidence", "top5", "mock"})
        self.assertEqual(result["species"], "b")
        self.assertEqual([item["species"] for item in result["top5"]], ["b", "c", "a"])
        self.assertAlmostEqual(result["confidence"], 0.66524096, places=6)
        self.assertAlmostEqual(sum(item["confidence"] for item in result["top5"]), 1.0, places=6)
        self.assertFalse(result["mock"])
        batch = self.model.call_args.args[0]
        self.assertEqual(tuple(batch.shape), (1, 3, 224, 224))
        torch.testing.assert_close(batch[0, :, 0, 0], torch.tensor([
            (1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225,
        ]))

    def test_empty_image(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            vision_adapter.predict_palm(b"")

    def test_invalid_image(self):
        with self.loader, self.assertRaisesRegex(ValueError, "not a valid image"):
            vision_adapter.predict_palm(b"not an image")

    def test_unsupported_image_format(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (32, 48), color="green").save(image_bytes, format="GIF")
        with self.assertRaisesRegex(ValueError, "JPG or PNG"):
            vision_adapter.predict_palm(image_bytes.getvalue())

    def test_missing_checkpoint(self):
        vision_adapter.load_vision_model.cache_clear()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(vision_adapter, "MODEL_DIR", Path(directory)):
                with self.assertRaisesRegex(FileNotFoundError, "model.pt"):
                    vision_adapter.load_vision_model()
