"""Unit tests for pipeline.py: the compiled pipeline's structure, its settings, and the
submit / command-line code, with the Vertex AI SDK and Cloud Storage replaced by fakes."""
import argparse
import json
import os
import sys
import types

import google.cloud
import pytest

STEPS = ["preprocess", "train", "evaluate", "report-metrics"]


# ------------------------------------------------------------------ compiled pipeline
def test_compiles_to_the_four_steps_in_order(spec):
    tasks = spec["root"]["dag"]["tasks"]
    assert sorted(tasks) == sorted(STEPS)
    assert "dependentTasks" not in tasks["preprocess"]
    assert tasks["train"]["dependentTasks"] == ["preprocess"]
    assert sorted(tasks["evaluate"]["dependentTasks"]) == ["preprocess", "train"]
    assert tasks["report-metrics"]["dependentTasks"] == ["evaluate"]


def test_evaluate_scores_the_trained_model_on_the_preprocessed_dataset(spec):
    artifacts = spec["root"]["dag"]["tasks"]["evaluate"]["inputs"]["artifacts"]
    assert artifacts["dataset"]["taskOutputArtifact"]["producerTask"] == "preprocess"
    assert artifacts["model"]["taskOutputArtifact"]["producerTask"] == "train"


def test_quality_gate_threshold_reaches_the_evaluate_step(spec):
    params = spec["root"]["inputDefinitions"]["parameters"]
    assert params["min_macro_f1"]["defaultValue"] == 0.2
    evaluate = spec["root"]["dag"]["tasks"]["evaluate"]["inputs"]["parameters"]
    assert evaluate["min_macro_f1"] == {"componentInputParameter": "min_macro_f1"}
    args = spec["deploymentSpec"]["executors"]["exec-evaluate"]["container"]["args"]
    flag = args.index("--min-macro-f1")
    assert args[flag + 1] == "{{$.inputs.parameters['min_macro_f1']}}"


def test_only_the_train_step_requests_a_t4_gpu(spec):
    executors = spec["deploymentSpec"]["executors"]
    accelerator = executors["exec-train"]["container"]["resources"]["accelerator"]
    assert accelerator["resourceType"] == "NVIDIA_TESLA_T4"
    assert accelerator["resourceCount"] == "1"
    for step in ("exec-preprocess", "exec-evaluate", "exec-report-metrics"):
        assert "accelerator" not in executors[step]["container"].get("resources", {})


def test_steps_run_the_configured_images(spec, pipeline):
    executors = spec["deploymentSpec"]["executors"]
    assert executors["exec-preprocess"]["container"]["image"] == pipeline.PROCESSOR_IMAGE
    assert executors["exec-train"]["container"]["image"] == pipeline.TRAINING_IMAGE
    assert executors["exec-evaluate"]["container"]["image"] == pipeline.TRAINING_IMAGE


def test_default_run_is_the_quick_test(spec):
    params = spec["root"]["inputDefinitions"]["parameters"]
    assert params["model_name"]["defaultValue"] == "efficientnet_b0.ra_in1k"
    assert params["samples_per_class"]["defaultValue"] == 100
    assert params["epochs"]["defaultValue"] == 5
    assert params["unfreeze"]["defaultValue"] == 0


# ------------------------------------------------------------------ settings
def test_default_settings(pipeline):
    assert pipeline.PROJECT == "palmpal"
    assert pipeline.PIPELINE_ROOT == "gs://palmpal-image-classifier/pipeline_root"
    assert pipeline.PROCESSOR_IMAGE == (
        "us-central1-docker.pkg.dev/palmpal/palmpal-classifier-pipeline/data-processor:ms3-v1")
    assert pipeline.SERVICE_ACCOUNT == "llm-service-account@palmpal.iam.gserviceaccount.com"


def test_settings_follow_the_environment(load_pipeline):
    p = load_pipeline(GCP_PROJECT="other-project", GCS_BUCKET_URI="gs://other-bucket", IMAGE_TAG="v9")
    assert p.PROJECT == "other-project"
    assert p.PIPELINE_ROOT == "gs://other-bucket/pipeline_root"
    assert p.TRAINING_IMAGE == (
        "us-central1-docker.pkg.dev/other-project/palmpal-classifier-pipeline/model-training-gpu:v9")
    assert p.SERVICE_ACCOUNT == "llm-service-account@other-project.iam.gserviceaccount.com"


def test_bucket_setting_changes_the_data_locations(load_pipeline, monkeypatch, tmp_path):
    p = load_pipeline(GCS_BUCKET_URI="gs://other-bucket")
    monkeypatch.setattr(p, "TEMPLATE", tmp_path / "pipeline.yaml")
    p.compile_pipeline()
    text = (tmp_path / "pipeline.yaml").read_text()
    assert "gs://other-bucket/data/manifest.csv" in text
    assert "palmpal-image-classifier" not in text


# ------------------------------------------------------------------ W&B key
def write_netrc(home, text):
    netrc_file = home / ".netrc"
    netrc_file.write_text(text)
    netrc_file.chmod(0o600)


def test_wandb_key_comes_from_netrc(pipeline, monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    write_netrc(tmp_path, "machine api.wandb.ai\n  login user\n  password fake-wandb-key\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NETRC", raising=False)
    assert pipeline.wandb_key() == "fake-wandb-key"


def test_wandb_key_is_empty_without_a_netrc_entry(pipeline, monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NETRC", raising=False)
    assert pipeline.wandb_key() == ""
    write_netrc(tmp_path, "machine example.com\n  login user\n  password other\n")
    assert pipeline.wandb_key() == ""


def test_wandb_key_environment_variable_wins(pipeline, monkeypatch, tmp_path):
    write_netrc(tmp_path, "machine api.wandb.ai\n  login user\n  password from-netrc\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WANDB_API_KEY", "from-ci-secret")
    assert pipeline.wandb_key() == "from-ci-secret"


# ------------------------------------------------------------------ submitting a run
class FakeAiplatform(types.ModuleType):
    """Records what pipeline.py asks the Vertex AI SDK to do."""

    def __init__(self):
        super().__init__("google.cloud.aiplatform")
        self.init_kwargs = None
        self.jobs = []
        self.task_details = []
        self.fail_with = None     # set to make the run fail (e.g. the quality gate)
        sdk = self

        class PipelineJob:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.submitted_with = None
                self.waited = False
                self.task_details = sdk.task_details
                sdk.jobs.append(self)

            def submit(self, **kwargs):
                self.submitted_with = kwargs

            def wait(self):
                self.waited = True
                if sdk.fail_with:
                    raise RuntimeError(sdk.fail_with)

        self.PipelineJob = PipelineJob

    def init(self, **kwargs):
        self.init_kwargs = kwargs


@pytest.fixture
def fake_aiplatform(monkeypatch):
    sdk = FakeAiplatform()
    monkeypatch.setitem(sys.modules, "google.cloud.aiplatform", sdk)
    monkeypatch.setattr(google.cloud, "aiplatform", sdk, raising=False)
    return sdk


def run_args(**overrides):
    values = dict(model="efficientnet_b0.ra_in1k", samples_per_class=400, epochs=25, unfreeze=16,
                  min_macro_f1=0.5, run_name="", manifest_uri="", species_uri="", wait=False,
                  outputs_json="")
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.fixture
def submit(pipeline, fake_aiplatform, monkeypatch, tmp_path):
    """Run run_pipeline() against the fake SDK; return the job it submitted."""
    monkeypatch.setattr(pipeline, "TEMPLATE", tmp_path / "pipeline.yaml")
    monkeypatch.setattr(pipeline, "wandb_key", lambda: "fake-wandb-key")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/fake/key.json")

    def _submit(**overrides):
        pipeline.run_pipeline(run_args(**overrides))
        assert len(fake_aiplatform.jobs) == 1
        return fake_aiplatform.jobs[0]

    return _submit


def test_run_compiles_and_submits_with_the_chosen_settings(submit, pipeline, fake_aiplatform, tmp_path):
    job = submit()
    assert (tmp_path / "pipeline.yaml").exists()
    assert fake_aiplatform.init_kwargs == {"project": "palmpal", "location": "us-central1",
                                           "staging_bucket": "gs://palmpal-image-classifier"}
    assert job.kwargs["template_path"] == str(tmp_path / "pipeline.yaml")
    assert job.kwargs["pipeline_root"] == pipeline.PIPELINE_ROOT
    assert job.kwargs["enable_caching"] is False
    assert job.kwargs["parameter_values"] == {
        "model_name": "efficientnet_b0.ra_in1k", "epochs": 25, "unfreeze": 16,
        "samples_per_class": 400, "run_name": "vertex_pipeline_efficientnet_b0_uf16_n400_v2",
        "min_macro_f1": 0.5, "wandb_key": "fake-wandb-key"}
    assert job.submitted_with == {"service_account": pipeline.SERVICE_ACCOUNT}


def test_run_name_omits_unfreeze_for_a_frozen_backbone(submit):
    job = submit(unfreeze=0, samples_per_class=100, model="convnext_tiny.fb_in1k")
    assert job.kwargs["parameter_values"]["run_name"] == "vertex_pipeline_convnext_tiny_n100_v2"
    assert job.kwargs["display_name"] == "vertex-pipeline-convnext-tiny-n100-v2"


def test_explicit_run_name_is_kept(submit):
    job = submit(run_name="my_retrain_run")
    assert job.kwargs["parameter_values"]["run_name"] == "my_retrain_run"


def test_run_does_not_override_existing_credentials(submit):
    submit()
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == "/fake/key.json"


def test_run_without_wait_returns_after_submitting(submit):
    job = submit()
    assert job.waited is False


def test_run_can_use_another_manifest(submit):
    job = submit(manifest_uri="gs://b/data/manifests/abc/manifest.csv",
                 species_uri="gs://b/data/manifests/abc/species.csv")
    params = job.kwargs["parameter_values"]
    assert params["manifest_uri"] == "gs://b/data/manifests/abc/manifest.csv"
    assert params["species_uri"] == "gs://b/data/manifests/abc/species.csv"


def task(name, output, uri):
    """A finished pipeline task, shaped like the Vertex AI SDK's PipelineTaskDetail."""
    artifacts = types.SimpleNamespace(artifacts=[types.SimpleNamespace(uri=uri)])
    return types.SimpleNamespace(task_name=name, outputs={output: artifacts})


FINISHED_TASKS = [
    task("preprocess", "dataset", "gs://b/root/preprocess/dataset"),
    task("train", "model", "gs://b/root/train/model"),
    task("evaluate", "evaluation", "gs://b/root/evaluate/evaluation"),
]


def test_wait_writes_the_results_of_a_passing_run(submit, fake_aiplatform, tmp_path, capsys):
    fake_aiplatform.task_details = FINISHED_TASKS
    out = tmp_path / "result.json"
    job = submit(wait=True, outputs_json=str(out), run_name="ci_abc1234")
    assert job.waited is True
    assert json.loads(out.read_text()) == {
        "run_name": "ci_abc1234", "succeeded": True,
        "model_uri": "gs://b/root/train/model", "evaluation_uri": "gs://b/root/evaluate/evaluation"}
    assert "passed the quality gate" in capsys.readouterr().out


def test_wait_fails_when_the_run_fails_and_still_writes_results(submit, fake_aiplatform, tmp_path):
    fake_aiplatform.task_details = FINISHED_TASKS
    fake_aiplatform.fail_with = "Job failed: task evaluate failed"
    out = tmp_path / "result.json"
    with pytest.raises(SystemExit, match="quality gate"):
        submit(wait=True, outputs_json=str(out), run_name="ci_abc1234")
    result = json.loads(out.read_text())
    assert result["succeeded"] is False
    assert result["evaluation_uri"] == "gs://b/root/evaluate/evaluation"


def test_step_outputs_skips_steps_that_produced_nothing(pipeline):
    job = types.SimpleNamespace(task_details=[
        task("train", "model", "gs://b/root/train/model"),
        types.SimpleNamespace(task_name="evaluate", outputs={}),
    ])
    assert pipeline.step_outputs(job) == {"model_uri": "gs://b/root/train/model"}


# ------------------------------------------------------------------ command line
@pytest.fixture
def calls(pipeline, monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "compile_pipeline", lambda: seen.append(("compile", None)))
    monkeypatch.setattr(pipeline, "run_pipeline", lambda args: seen.append(("run", args)))
    return seen


def test_cli_compile(pipeline, calls, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "compile"])
    pipeline.main()
    assert calls == [("compile", None)]


def test_cli_run_parses_options(pipeline, calls, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "run", "--samples-per-class", "400",
                                      "--epochs", "25", "--unfreeze", "16", "--min-macro-f1", "0.55"])
    pipeline.main()
    (cmd, args), = calls
    assert cmd == "run"
    assert (args.samples_per_class, args.epochs, args.unfreeze, args.min_macro_f1) == (400, 25, 16, 0.55)
    assert args.model == "efficientnet_b0.ra_in1k" and args.run_name == ""
    assert args.wait is False and args.outputs_json == ""


def test_cli_run_wait_options(pipeline, calls, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "run", "--wait", "--outputs-json", "out.json",
                                      "--manifest-uri", "gs://b/m.csv", "--species-uri", "gs://b/s.csv"])
    pipeline.main()
    (_, args), = calls
    assert args.wait is True and args.outputs_json == "out.json"
    assert (args.manifest_uri, args.species_uri) == ("gs://b/m.csv", "gs://b/s.csv")


def test_cli_requires_a_command(pipeline, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline.py"])
    with pytest.raises(SystemExit):
        pipeline.main()


# ------------------------------------------------------------------ report-metrics step
class FakeMetrics:
    def __init__(self):
        self.logged = {}

    def log_metric(self, name, value):
        self.logged[name] = value


def test_report_metrics_copies_the_scores_from_the_evaluation(pipeline, monkeypatch):
    read = []

    class Blob:
        def __init__(self, path):
            self.path = path

        def download_as_text(self):
            read.append(self.path)
            return json.dumps({"top1": 0.615, "top5": 0.892, "macro_f1": 0.614, "n_images": 3201})

    class Bucket:
        def __init__(self, name):
            self.name = name

        def blob(self, path):
            return Blob(f"{self.name}/{path}")

    fake_storage = types.ModuleType("google.cloud.storage")
    fake_storage.Client = lambda: types.SimpleNamespace(bucket=Bucket)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", fake_storage)
    monkeypatch.setattr(google.cloud, "storage", fake_storage, raising=False)

    metrics = FakeMetrics()
    evaluation = types.SimpleNamespace(uri="gs://bucket/pipeline_root/run/evaluate/evaluation/")
    pipeline.report_metrics.python_func(evaluation=evaluation, metrics=metrics)

    assert read == ["bucket/pipeline_root/run/evaluate/evaluation/eval_metrics.json"]
    assert metrics.logged == {"test_top1": 0.615, "test_top5": 0.892, "test_macro_f1": 0.614,
                              "test_n_images": 3201}
