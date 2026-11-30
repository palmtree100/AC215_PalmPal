import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["GCP_PROJECT"] = "palmpal-unit-tests"

from google import genai  # noqa: E402

mock_genai_client = Mock()
mock_genai_client.models.embed_content = Mock()
mock_genai_client.models.generate_content = Mock()
with patch.object(genai, "Client", return_value=mock_genai_client):
    importlib.import_module("cli")
    importlib.import_module("api")

    image_cli_spec = importlib.util.spec_from_file_location(
        "cli_images", PROJECT_ROOT / "cli-images.py"
    )
    cli_images = importlib.util.module_from_spec(image_cli_spec)
    sys.modules["cli_images"] = cli_images
    image_cli_spec.loader.exec_module(cli_images)
