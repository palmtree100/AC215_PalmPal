"""Shared fixtures for ml-workflow tests.

pipeline.py reads its settings (project, bucket, images, ...) from environment variables when
it is imported, so tests import a fresh copy of the module with a controlled environment.
Nothing here talks to Google Cloud: compiling the pipeline is local, and the Vertex AI SDK
and Cloud Storage client are replaced with fakes where a test needs them.
"""
import importlib
import sys

import pytest
import yaml

# Every setting pipeline.py reads from the environment.
SETTINGS = ["GCP_PROJECT", "GCP_REGION", "GCS_BUCKET_URI", "GCP_SERVICE_ACCOUNT",
            "GOOGLE_APPLICATION_CREDENTIALS", "IMAGE_REPO", "IMAGE_TAG"]


@pytest.fixture
def load_pipeline(monkeypatch):
    """Import pipeline.py fresh, with only the given settings in the environment."""
    def _load(**env):
        for name in SETTINGS:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        sys.modules.pop("pipeline", None)
        return importlib.import_module("pipeline")

    yield _load
    sys.modules.pop("pipeline", None)


@pytest.fixture
def pipeline(load_pipeline):
    """pipeline.py with its default settings (as in CI, where none are set)."""
    return load_pipeline()


@pytest.fixture
def compile_to(pipeline, monkeypatch):
    """Compile the pipeline to a given path (never over the committed YAML); return the spec."""
    def _compile(path):
        monkeypatch.setattr(pipeline, "TEMPLATE", path)
        pipeline.compile_pipeline()
        return yaml.safe_load(path.read_text())

    return _compile


@pytest.fixture
def spec(compile_to, tmp_path):
    """The compiled pipeline spec (the YAML that Vertex AI runs), as a dict."""
    return compile_to(tmp_path / "pipeline.yaml")
