"""PalmPal ML workflow on Vertex AI Pipelines (now "Gemini Enterprise Agent Platform").

    [1] preprocess  ──▶  [2] train  ──▶  [3] evaluate  ──▶  [4] report-metrics
    data-processor      model-training     model-training     (shows the scores
    container           container, T4      container          in the Vertex UI)

Following Lecture 15: each step is a callable container image in Artifact Registry; the
Kubeflow Pipelines (KFP) DSL describes the steps and how outputs feed inputs; the KFP
compiler writes the pipeline as YAML; the Vertex AI SDK submits it to run in the cloud.

  [1] preprocess  builds the dataset from the raw photos in the bucket, keeping the frozen
                  val/test split (data-processor/extend.py) — fails on any leakage
  [2] train       runs the same train.py as everywhere else, on a T4, logging to W&B
  [3] evaluate    scores model.pt on the test set; FAILS the run if macro-F1 < min_macro_f1
  [4] report      records top-1 / top-5 / macro-F1 as pipeline metrics

Data collection is deliberately NOT a step: it calls the iNaturalist API (slow, and new photos
appear daily), so each run would see a different dataset. Collection runs separately; the
committed manifest is the snapshot this pipeline starts from.

Usage (from the repo root):
  uv run --project src/ml-workflow python src/ml-workflow/pipeline.py compile
  uv run --project src/ml-workflow python src/ml-workflow/pipeline.py run                # quick test
  uv run --project src/ml-workflow python src/ml-workflow/pipeline.py run --samples-per-class 400 --epochs 25
  ... run --wait --outputs-json result.json   # CI (.github/workflows/ml-pipeline.yml): wait, fail if it fails
Settings below can be overridden with environment variables (e.g. to use another project).
"""
import argparse
import json
import netrc
import os
from pathlib import Path

from kfp import compiler, dsl

ROOT = Path(__file__).resolve().parents[2]
PROJECT = os.environ.get("GCP_PROJECT", "palmpal")
REGION = os.environ.get("GCP_REGION", "us-central1")
BUCKET = os.environ.get("GCS_BUCKET_URI", "gs://palmpal-image-classifier")
SERVICE_ACCOUNT = os.environ.get("GCP_SERVICE_ACCOUNT", f"llm-service-account@{PROJECT}.iam.gserviceaccount.com")
KEY_FILE = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(ROOT / "secrets" / "palmpal-40a94a40505a.json"))
IMAGE_REPO = os.environ.get("IMAGE_REPO", f"{REGION}-docker.pkg.dev/{PROJECT}/palmpal-classifier-pipeline")
IMAGE_TAG = os.environ.get("IMAGE_TAG", "ms3-v1")
PROCESSOR_IMAGE = f"{IMAGE_REPO}/data-processor:{IMAGE_TAG}"
TRAINING_IMAGE = f"{IMAGE_REPO}/model-training-gpu:{IMAGE_TAG}"
PIPELINE_ROOT = f"{BUCKET}/pipeline_root"
TEMPLATE = Path(__file__).resolve().parent / "palmpal_pipeline.yaml"


# ---------------------------------------------------------------- components (the steps)
@dsl.container_component
def preprocess(raw_uri: str, manifest_uri: str, species_uri: str, frozen_splits_uri: str,
               val_per_class: int, test_per_class: int, dataset: dsl.Output[dsl.Dataset]):
    return dsl.ContainerSpec(
        image=PROCESSOR_IMAGE,
        command=["/app/docker-entrypoint.sh"],
        args=["pipeline_preprocess.py", "--raw-uri", raw_uri, "--manifest-uri", manifest_uri,
              "--species-uri", species_uri, "--frozen-splits-uri", frozen_splits_uri,
              "--val-per-class", val_per_class, "--test-per-class", test_per_class,
              "--output-uri", dataset.uri],
    )


@dsl.container_component
def train(dataset: dsl.Input[dsl.Dataset], model_name: str, epochs: int, unfreeze: int,
          samples_per_class: int, seed: int, run_name: str, data_version: str, wandb_key: str,
          wandb_group: str, wandb_tags: str, model: dsl.Output[dsl.Model]):
    return dsl.ContainerSpec(
        image=TRAINING_IMAGE,
        command=["/app/docker-entrypoint.gpu.sh"],
        args=["pipeline_train.py", "--dataset-uri", dataset.uri, "--model-uri", model.uri,
              "--model", model_name, "--epochs", epochs, "--unfreeze", unfreeze,
              "--samples-per-class", samples_per_class, "--seed", seed, "--run-name", run_name,
              "--data-version", data_version, "--wandb-key", wandb_key,
              "--wandb-group", wandb_group, "--wandb-tags", wandb_tags],
    )


@dsl.container_component
def evaluate(dataset: dsl.Input[dsl.Dataset], model: dsl.Input[dsl.Model], min_macro_f1: float,
             evaluation: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=TRAINING_IMAGE,
        command=["/app/docker-entrypoint.gpu.sh"],
        args=["pipeline_evaluate.py", "--dataset-uri", dataset.uri, "--model-uri", model.uri,
              "--evaluation-uri", evaluation.uri, "--min-macro-f1", min_macro_f1],
    )


@dsl.component(base_image="python:3.12-slim", packages_to_install=["google-cloud-storage>=2.14,<4"])
def report_metrics(evaluation: dsl.Input[dsl.Artifact], metrics: dsl.Output[dsl.Metrics]):
    """Copy the evaluation scores into a Metrics artifact so Vertex shows them in the run view."""
    import json
    from google.cloud import storage
    bucket, _, prefix = evaluation.uri[len("gs://"):].partition("/")
    blob = storage.Client().bucket(bucket).blob(prefix.rstrip("/") + "/eval_metrics.json")
    scores = json.loads(blob.download_as_text())
    for key in ("top1", "top5", "macro_f1", "n_images"):
        metrics.log_metric(f"test_{key}", scores[key])


# ---------------------------------------------------------------- the pipeline
@dsl.pipeline(name="palmpal-vision-pipeline",
              description="PalmPal palm classifier: preprocess -> train (T4) -> evaluate -> report")
def palmpal_pipeline(
    raw_uri: str = f"{BUCKET}/data/raw",
    manifest_uri: str = f"{BUCKET}/data/manifest.csv",
    species_uri: str = f"{BUCKET}/data/species.csv",
    frozen_splits_uri: str = f"{BUCKET}/data/v1/processed/splits.csv",
    val_per_class: int = 100,
    test_per_class: int = 100,
    model_name: str = "efficientnet_b0.ra_in1k",
    epochs: int = 5,
    unfreeze: int = 0,
    samples_per_class: int = 100,
    seed: int = 42,
    run_name: str = "vertex_pipeline_efficientnet_b0_n100_v2",
    data_version: str = "v2",
    wandb_key: str = "",
    wandb_group: str = "v2-dataset",
    wandb_tags: str = "v2+pipeline",
    min_macro_f1: float = 0.2,
):
    pre = (preprocess(raw_uri=raw_uri, manifest_uri=manifest_uri, species_uri=species_uri,
                      frozen_splits_uri=frozen_splits_uri, val_per_class=val_per_class,
                      test_per_class=test_per_class)
           .set_display_name("preprocess").set_cpu_limit("8").set_memory_limit("32G"))
    tr = (train(dataset=pre.outputs["dataset"], model_name=model_name, epochs=epochs,
                unfreeze=unfreeze, samples_per_class=samples_per_class, seed=seed,
                run_name=run_name, data_version=data_version, wandb_key=wandb_key,
                wandb_group=wandb_group, wandb_tags=wandb_tags)
          .set_display_name("train").set_cpu_limit("8").set_memory_limit("30G")
          .set_accelerator_type("NVIDIA_TESLA_T4").set_accelerator_limit(1))
    ev = (evaluate(dataset=pre.outputs["dataset"], model=tr.outputs["model"],
                   min_macro_f1=min_macro_f1)
          .set_display_name("evaluate").set_cpu_limit("8").set_memory_limit("30G"))
    report_metrics(evaluation=ev.outputs["evaluation"]).set_display_name("report-metrics")


# ---------------------------------------------------------------- compile / submit
def compile_pipeline():
    compiler.Compiler().compile(palmpal_pipeline, package_path=str(TEMPLATE))
    print(f"Compiled -> {TEMPLATE}")
    print(f"  images: {PROCESSOR_IMAGE}\n          {TRAINING_IMAGE}")


def wandb_key():
    """The W&B key: $WANDB_API_KEY (CI), else ~/.netrc (laptop). Empty means no W&B logging."""
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"]
    try:
        return netrc.netrc().authenticators("api.wandb.ai")[2]
    except Exception:
        return ""


def step_outputs(job):
    """Where the finished run put its model and its evaluation: {"model_uri", "evaluation_uri"}."""
    wanted = {"train": ("model", "model_uri"), "evaluate": ("evaluation", "evaluation_uri")}
    found = {}
    for task in job.task_details:
        if task.task_name in wanted:
            output, key = wanted[task.task_name]
            if output in task.outputs and task.outputs[output].artifacts:
                found[key] = task.outputs[output].artifacts[0].uri
    return found


def run_pipeline(args):
    os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", KEY_FILE)
    from google.cloud import aiplatform as aip   # imported here so `compile` needs no GCP login

    compile_pipeline()
    n, uf = args.samples_per_class, args.unfreeze
    run_name = args.run_name or (f"vertex_pipeline_{args.model.split('.')[0]}_"
                                 f"{'uf%d_' % uf if uf else ''}n{n}_v2")
    params = {
        "model_name": args.model, "epochs": args.epochs, "unfreeze": uf,
        "samples_per_class": n, "run_name": run_name, "min_macro_f1": args.min_macro_f1,
        "wandb_key": wandb_key(),
    }
    if args.manifest_uri:
        params["manifest_uri"] = args.manifest_uri
    if args.species_uri:
        params["species_uri"] = args.species_uri
    aip.init(project=PROJECT, location=REGION, staging_bucket=BUCKET)
    job = aip.PipelineJob(
        display_name=run_name.replace("_", "-"),
        template_path=str(TEMPLATE),
        pipeline_root=PIPELINE_ROOT,
        parameter_values=params,
        enable_caching=False,
    )
    job.submit(service_account=SERVICE_ACCOUNT)
    print(f"Submitted pipeline run '{run_name}'.")
    print(f"Watch it: https://console.cloud.google.com/vertex-ai/pipelines/runs?project={PROJECT}")
    if not args.wait:
        return

    # --wait (CI): block until the run ends. A failed step, including the evaluate step's
    # quality gate, makes the run fail, and then this command fails too.
    succeeded, error = True, None
    try:
        job.wait()
    except RuntimeError as exc:
        succeeded, error = False, exc
    if args.outputs_json:
        result = {"run_name": run_name, "succeeded": succeeded, **step_outputs(job)}
        Path(args.outputs_json).write_text(json.dumps(result, indent=2))
    if not succeeded:
        raise SystemExit(f"Pipeline run '{run_name}' failed. If the evaluate step failed, the model "
                         f"did not reach macro-F1 {args.min_macro_f1} (quality gate).\n{error}")
    print(f"Pipeline run '{run_name}' succeeded: the model passed the quality gate.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("compile", help="write the pipeline YAML only")
    r = sub.add_parser("run", help="compile + submit a pipeline run to Vertex AI")
    r.add_argument("--model", default="efficientnet_b0.ra_in1k")
    r.add_argument("--samples-per-class", type=int, default=100)
    r.add_argument("--epochs", type=int, default=5)
    r.add_argument("--unfreeze", type=int, default=0)
    r.add_argument("--min-macro-f1", type=float, default=0.2)
    r.add_argument("--run-name", default="")
    r.add_argument("--manifest-uri", default="", help="use this manifest instead of the bucket's")
    r.add_argument("--species-uri", default="", help="use this species list instead of the bucket's")
    r.add_argument("--wait", action="store_true", help="wait for the run; fail if it fails")
    r.add_argument("--outputs-json", default="", help="with --wait: write the run's results here")
    args = ap.parse_args()
    compile_pipeline() if args.cmd == "compile" else run_pipeline(args)


if __name__ == "__main__":
    main()
