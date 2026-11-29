"""Unit tests for gcs_utils.py with a fake Cloud Storage client (no GCP credentials needed)."""
from types import SimpleNamespace

import pytest

import gcs_utils


# --- split_uri -------------------------------------------------------------

@pytest.mark.parametrize("uri, expected", [
    ("gs://palmpal-bucket/data/raw", ("palmpal-bucket", "data/raw")),
    ("gs://palmpal-bucket/data/raw/", ("palmpal-bucket", "data/raw")),       # trailing slash dropped
    ("gs://palmpal-bucket/manifest.csv", ("palmpal-bucket", "manifest.csv")),
    ("gs://palmpal-bucket", ("palmpal-bucket", "")),
])
def test_split_uri(uri, expected):
    assert gcs_utils.split_uri(uri) == expected


@pytest.mark.parametrize("uri", ["s3://bucket/x", "/local/path", "palmpal-bucket/data", ""])
def test_split_uri_rejects_non_gcs(uri):
    with pytest.raises(ValueError, match="not a gs:// URI"):
        gcs_utils.split_uri(uri)


# --- fake storage ----------------------------------------------------------

class FakeBlob:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def download_to_filename(self, dest):
        self.log.append(("download", self.name, dest))


class FakeBucket:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def blob(self, name):
        return FakeBlob(name, self.log)


class FakeClient:
    def __init__(self, objects=(), log=None):
        self.objects, self.log = list(objects), log if log is not None else []

    def bucket(self, name):
        return FakeBucket(name, self.log)

    def list_blobs(self, bucket, prefix):
        return [SimpleNamespace(name=o) for o in self.objects if o.startswith(prefix)]


@pytest.fixture
def fake_gcs(monkeypatch):
    state = SimpleNamespace(objects=[], log=[], results=None, calls=[])
    monkeypatch.setattr(gcs_utils.storage, "Client", lambda: FakeClient(state.objects, state.log))

    def many(kind):
        def run(bucket, names, **kw):
            state.calls.append((kind, bucket.name, list(names), kw))
            return state.results if state.results is not None else [None] * len(names)
        return run

    monkeypatch.setattr(gcs_utils.transfer_manager, "download_many_to_path", many("download"))
    monkeypatch.setattr(gcs_utils.transfer_manager, "upload_many_from_filenames", many("upload"))
    return state


# --- download / upload -----------------------------------------------------

def test_download_file_creates_parent_folder(fake_gcs, tmp_path):
    dest = tmp_path / "nested" / "manifest.csv"

    gcs_utils.download_file("gs://b/data/manifest.csv", dest)

    assert dest.parent.is_dir()
    assert fake_gcs.log == [("download", "data/manifest.csv", str(dest))]


def test_download_prefix_keeps_subpaths_and_skips_folder_markers(fake_gcs, tmp_path):
    fake_gcs.objects = ["data/raw/", "data/raw/sabal/1.jpg", "data/raw/cocos/2.jpg", "other/x.jpg"]

    n = gcs_utils.download_prefix("gs://b/data/raw", tmp_path)

    kind, bucket, names, kw = fake_gcs.calls[0]
    assert n == 2 and (kind, bucket) == ("download", "b")
    assert names == ["sabal/1.jpg", "cocos/2.jpg"]
    assert kw["blob_name_prefix"] == "data/raw/"


def test_download_prefix_fails_when_nothing_found(fake_gcs, tmp_path):
    with pytest.raises(SystemExit, match="nothing found"):
        gcs_utils.download_prefix("gs://b/empty", tmp_path)


def test_upload_dir_uploads_every_file_with_relative_names(fake_gcs, tmp_path):
    (tmp_path / "train" / "sabal").mkdir(parents=True)
    (tmp_path / "train" / "sabal" / "1.jpg").write_bytes(b"x")
    (tmp_path / "splits.csv").write_text("slug\n")

    n = gcs_utils.upload_dir(tmp_path, "gs://b/out/processed")

    kind, bucket, names, kw = fake_gcs.calls[0]
    assert n == 2 and kind == "upload"
    assert sorted(names) == ["splits.csv", "train/sabal/1.jpg"]
    assert kw["blob_name_prefix"] == "out/processed/"


@pytest.mark.parametrize("transfer", [
    lambda local: gcs_utils.download_prefix("gs://b/p", local),   # (uri, dest_dir)
    lambda local: gcs_utils.upload_dir(local, "gs://b/p"),        # (src_dir, uri)
], ids=["download_prefix", "upload_dir"])
def test_transfer_errors_are_raised(fake_gcs, tmp_path, transfer):
    fake_gcs.objects = ["p/a.jpg"]
    (tmp_path / "a.jpg").write_bytes(b"x")
    fake_gcs.results = [PermissionError("403 forbidden")]

    with pytest.raises(PermissionError, match="403"):
        transfer(tmp_path)
