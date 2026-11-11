"""Small Cloud Storage helpers for running a step inside a Vertex AI pipeline container.

Each pipeline step copies its inputs from the bucket to local disk, works locally, and
uploads its outputs back (many small image files are much faster from local disk).
Credentials come from the environment (the pipeline's service account on Vertex).
"""
from pathlib import Path

from google.cloud import storage
from google.cloud.storage import transfer_manager


def split_uri(uri):
    """gs://bucket/some/prefix -> ("bucket", "some/prefix")."""
    if not uri.startswith("gs://"):
        raise ValueError(f"not a gs:// URI: {uri}")
    bucket, _, prefix = uri[len("gs://"):].partition("/")
    return bucket, prefix.rstrip("/")


def download_file(uri, dest):
    bucket, name = split_uri(uri)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    storage.Client().bucket(bucket).blob(name).download_to_filename(str(dest))


def download_prefix(uri, dest_dir, workers=32):
    """Download every object under gs://bucket/prefix/ into dest_dir (keeping sub-paths)."""
    bucket_name, prefix = split_uri(uri)
    client = storage.Client()
    names = [b.name[len(prefix) + 1:] for b in client.list_blobs(bucket_name, prefix=prefix + "/")
             if not b.name.endswith("/")]
    if not names:
        raise SystemExit(f"ERROR: nothing found under {uri}")
    results = transfer_manager.download_many_to_path(
        client.bucket(bucket_name), names, destination_directory=str(dest_dir),
        blob_name_prefix=prefix + "/", max_workers=workers, worker_type=transfer_manager.THREAD)
    errors = [r for r in results if isinstance(r, Exception)]
    if errors:
        raise errors[0]
    return len(names)


def upload_dir(src_dir, uri, workers=32):
    """Upload every file under src_dir to gs://bucket/prefix/ (keeping sub-paths)."""
    bucket_name, prefix = split_uri(uri)
    src = Path(src_dir)
    files = [str(p.relative_to(src)) for p in sorted(src.rglob("*")) if p.is_file()]
    results = transfer_manager.upload_many_from_filenames(
        storage.Client().bucket(bucket_name), files, source_directory=str(src),
        blob_name_prefix=prefix + "/", max_workers=workers, worker_type=transfer_manager.THREAD)
    errors = [r for r in results if isinstance(r, Exception)]
    if errors:
        raise errors[0]
    return len(files)
