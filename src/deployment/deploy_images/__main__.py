import hashlib
import os
import subprocess
from pathlib import Path

import pulumi
import pulumi_docker_build as docker_build
from pulumi import CustomTimeouts

# The registry comes from the long-lived base stack
base = pulumi.StackReference(f"organization/palmpal-app-base/{pulumi.get_stack()}")
registry_url = base.require_output("registry")

# The vision image packages the selected local checkpoint. Fail before starting a
# build if the selected model is not present.
prepare_model = Path(__file__).parent.parent / "scripts" / "prepare-model.sh"
subprocess.run(["bash", str(prepare_model)], check=True, env=os.environ.copy())
repo_root = Path("/repo")
selected_model = Path(
    (repo_root / "selected_model" / "selected_model_name.txt").read_text().strip()
)
selected_model_dir = selected_model.parent

# PalmPal's deployable services. Chroma packages the persisted local vector database.
SERVICES = {
    "api_service": (
        repo_root,
        Path("src/api-service/Dockerfile.cloud_run"),
        "palmpal-api-service",
        [Path("models") / selected_model],
    ),
    "rag_api": (
        Path("/repo/src/rag-service"),
        Path("Dockerfile.api"),
        "palmpal-rag-api",
        [],
    ),
    "frontend_app": (
        Path("/repo/src/frontend-app"),
        Path("Dockerfile"),
        "palmpal-frontend-app",
        [],
    ),
    "chroma": (
        Path("/repo/src/rag-service"),
        Path("Dockerfile.chroma"),
        "palmpal-chromadb",
        [Path("docker-volumes/chromadb")],
    ),
}
# Never part of an image (and the same as the services' .dockerignore files)
SKIP = {
    ".git",
    ".venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".DS_Store",
    "docker-volumes",
    "secrets",
    ".local",
    "docker-config",
    "pulumi-plugins",
    "models",
    "outputs",
    "outputs_palm_info",
    "inputs_palm_info",
    "inputs_palm_images",
    "tests",
    "docs",
    "data",
    "datasets",
}


def content_tag(context: Path, included_files: list[Path]) -> str:
    """A tag from the service's files: unchanged code keeps its tag (and running pods), any change gets a
    new one. A timestamp would roll every pod on every `pulumi up`, a git commit would miss local edits."""
    digest = hashlib.sha256()
    for path in sorted(context.rglob("*")):
        if path.is_file() and not SKIP.intersection(path.relative_to(context).parts):
            digest.update(str(path.relative_to(context)).encode() + b"\0" + path.read_bytes() + b"\0")
    for relative_path in included_files:
        path = context / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Image input not found: {path}")
        input_files = (
            sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
            if path.is_dir()
            else [path]
        )
        if not input_files:
            raise FileNotFoundError(f"Image input directory is empty: {path}")
        for input_file in input_files:
            relative_file = input_file.relative_to(context)
            digest.update(str(relative_file).encode() + b"\0" + input_file.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


for key, (context_path, dockerfile_path, name, included_files) in SERVICES.items():
    build_args = (
        {
            "MODEL_PATH": selected_model.as_posix(),
            "MODEL_DIR": selected_model_dir.as_posix(),
        }
        if key == "api_service"
        else None
    )
    image = docker_build.Image(
        f"build-{name}",
        tags=[
            pulumi.Output.concat(
                registry_url, "/", name, ":", content_tag(context_path, included_files)
            )
        ],
        context=docker_build.BuildContextArgs(location=str(context_path)),
        dockerfile=docker_build.DockerfileArgs(location=str(context_path / dockerfile_path)),
        build_args=build_args,
        platforms=[docker_build.Platform.LINUX_AMD64],  # our VMs and GKE nodes are amd64
        push=True,
        opts=pulumi.ResourceOptions(custom_timeouts=CustomTimeouts(create="30m"), retain_on_delete=True),
    )
    # Export references to stack: the digest-pinned ref is what the workloads deploy
    pulumi.export(f"{key}_ref", image.ref)
