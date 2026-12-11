"""Integration tests: the real KFP compiler and loader together, and the committed YAML.

`pipeline.py compile` writes palmpal_pipeline.yaml, the file Vertex AI runs. These tests check
that KFP can load what it compiled, that the command line works end to end, and that the
committed YAML has not drifted from the code.
"""
import subprocess
import sys
from pathlib import Path

import yaml
from kfp import components

HERE = Path(__file__).resolve().parents[2]
COMMITTED = HERE / "palmpal_pipeline.yaml"


def without_version(spec):
    """Drop the KFP version stamp, which changes with every KFP release."""
    return {key: value for key, value in spec.items() if key != "sdkVersion"}


def test_kfp_loads_the_compiled_pipeline(compile_to, tmp_path):
    compile_to(tmp_path / "pipeline.yaml")
    loaded = components.load_component_from_file(str(tmp_path / "pipeline.yaml"))
    assert loaded.name == "palmpal-vision-pipeline"
    inputs = loaded.component_spec.inputs
    assert {"min_macro_f1", "model_name", "epochs", "unfreeze", "samples_per_class"} <= set(inputs)


def test_kfp_loads_the_committed_pipeline():
    loaded = components.load_component_from_file(str(COMMITTED))
    assert loaded.name == "palmpal-vision-pipeline"


def test_committed_yaml_matches_the_code(spec):
    """If this fails, run `python pipeline.py compile` and commit palmpal_pipeline.yaml."""
    committed = yaml.safe_load(COMMITTED.read_text())
    assert without_version(spec) == without_version(committed)


def test_compile_command_line(tmp_path):
    """Run `python pipeline.py compile` in a subprocess, writing to a copy of the folder."""
    work = tmp_path / "ml-workflow"
    work.mkdir()
    (work / "pipeline.py").write_text((HERE / "pipeline.py").read_text())
    result = subprocess.run([sys.executable, "pipeline.py", "compile"], cwd=work,
                            capture_output=True, text=True, timeout=120,
                            env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert "Compiled ->" in result.stdout
    compiled = yaml.safe_load((work / "palmpal_pipeline.yaml").read_text())
    assert sorted(compiled["root"]["dag"]["tasks"]) == ["evaluate", "preprocess", "report-metrics", "train"]
