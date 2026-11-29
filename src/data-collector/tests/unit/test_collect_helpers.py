"""Unit tests for the small helpers in collect.py (no network, no real data folder)."""
import pytest
import requests

import collect


# --- slugify ---------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("Cocos nucifera", "cocos_nucifera"),                     # basic species name
    ("Acai (Euterpe oleracea)", "acai_euterpe_oleracea"),     # punctuation -> one underscore
    ("Butia × Syagrus", "butia_syagrus"),                     # hybrid sign is a separator
    ("  Phoenix   dactylifera!  ", "phoenix_dactylifera"),    # extra spaces, trailing punct
    ("Sabal palmetto var. 2", "sabal_palmetto_var_2"),        # digits are kept
])
def test_slugify(name, expected):
    assert collect.slugify(name) == expected


# --- photo_url -------------------------------------------------------------

@pytest.mark.parametrize("size, expected_file", [
    (None, "large.jpg"),      # default PHOTO_SIZE
    ("medium", "medium.jpg"),
    ("original", "original.jpg"),
])
def test_photo_url_swaps_square_for_requested_size(size, expected_file):
    url = "https://x/photos/123/square.jpg"
    result = collect.photo_url(url) if size is None else collect.photo_url(url, size=size)
    assert result == f"https://x/photos/123/{expected_file}"


# --- file_md5 --------------------------------------------------------------

@pytest.mark.parametrize("a, b, same", [
    (b"palm", b"palm", True),
    (b"palm", b"palms", False),
])
def test_file_md5_matches_only_identical_content(tmp_path, a, b, same):
    (tmp_path / "a.jpg").write_bytes(a)
    (tmp_path / "b.jpg").write_bytes(b)
    assert (collect.file_md5(tmp_path / "a.jpg") == collect.file_md5(tmp_path / "b.jpg")) is same


# --- api_get ---------------------------------------------------------------

class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} error")

    def json(self):
        return self.payload


def test_api_get_builds_request_with_user_agent(monkeypatch):
    calls = []
    monkeypatch.setattr(collect.requests, "get",
                        lambda url, **kw: calls.append((url, kw)) or FakeResponse({"ok": 1}))

    assert collect.api_get("taxa", q="Arecaceae") == {"ok": 1}

    url, kw = calls[0]
    assert url == f"{collect.BASE}/taxa"
    assert kw["params"] == {"q": "Arecaceae"}
    assert "User-Agent" in kw["headers"]
    assert kw["timeout"] == 60


@pytest.mark.parametrize("status", [404, 429, 500])
def test_api_get_raises_on_http_errors(monkeypatch, status):
    monkeypatch.setattr(collect.requests, "get", lambda url, **kw: FakeResponse({}, status))
    with pytest.raises(requests.HTTPError):
        collect.api_get("taxa")


# --- cc_observation_count --------------------------------------------------

@pytest.mark.parametrize("payload, expected", [
    ({"total_results": 1234}, 1234),
    ({}, 0),                          # missing field -> 0, not a crash
])
def test_cc_observation_count(monkeypatch, payload, expected):
    seen = {}
    monkeypatch.setattr(collect, "api_get", lambda path, **p: seen.update(p) or payload)

    assert collect.cc_observation_count(42) == expected
    assert seen["taxon_id"] == 42
    assert seen["photo_license"] == collect.CC_LICENSES  # only CC-licensed photos count


# --- discover --------------------------------------------------------------

def fake_inat_for_discover(species_counts, cc_counts):
    def api_get(path, **params):
        if path == "taxa":
            return {"results": [{"id": 7}]}
        if path == "observations/species_counts":
            return {"results": [{"taxon": {"id": tid, "name": name}, "count": obs}
                                for tid, name, obs in species_counts]}
        if path == "observations":
            return {"total_results": cc_counts[params["taxon_id"]]}
        raise AssertionError(f"unexpected API path {path}")
    return api_get


def test_discover_ranks_by_cc_licensed_count_and_keeps_top_n(monkeypatch, data_dir, fast):
    monkeypatch.setattr(collect, "NUM_SPECIES", 2)
    monkeypatch.setattr(collect, "POOL_SIZE", 3)
    monkeypatch.setattr(collect, "api_get", fake_inat_for_discover(
        species_counts=[(1, "Sabal palmetto", 900), (2, "Cocos nucifera", 800), (3, "Serenoa repens", 700)],
        cc_counts={1: 10, 2: 500, 3: 300},
    ))

    rows = collect.discover()

    # most observations != most CC photos: ranking is by cc_observations
    assert [r["scientific_name"] for r in rows] == ["Cocos nucifera", "Serenoa repens"]
    assert [r["rank"] for r in rows] == [1, 2]
    saved = collect.load_species()
    assert [r["slug"] for r in saved] == ["cocos_nucifera", "serenoa_repens"]
    assert saved[0]["cc_observations"] == "500"


# --- seen_photo_ids --------------------------------------------------------

@pytest.mark.parametrize("manifest_rows, expected", [
    (None, set()),                                  # no manifest yet
    ([], set()),                                    # header only
    (["11", "12", "11"], {"11", "12"}),
])
def test_seen_photo_ids(data_dir, manifest_rows, expected):
    if manifest_rows is not None:
        lines = [",".join(collect.MANIFEST_FIELDS)]
        lines += [f"1,Sabal palmetto,sabal_palmetto,9,{pid},cc-by,u,p" for pid in manifest_rows]
        collect.MANIFEST_CSV.write_text("\n".join(lines) + "\n")

    assert collect.seen_photo_ids() == expected
