"""Unit tests for download_species / download_all / main in collect.py.

The iNaturalist API (api_get) and photo downloads (requests.get) are replaced by
fakes, so each test controls exactly which photos "exist" online.
"""
from types import SimpleNamespace

import pytest
from PIL import Image

import collect
from tests.conftest import make_jpeg

SPECIES = {"slug": "sabal_palmetto", "taxon_id": "1", "scientific_name": "Sabal palmetto"}


def fake_inat(monkeypatch, photos, total_results=None, page_log=None):
    """Serve `photos` [(photo_id, license, jpeg_bytes_or_None)] as one observation each.

    Returns nothing; patches collect.api_get (observation pages, 50 per page) and
    collect.requests.get (photo downloads; None bytes = a broken download).
    """
    observations = [
        {"id": 5000 + i, "photos": [{"id": pid, "license_code": lic,
                                     "url": f"https://inat.test/photos/{pid}/square.jpg"}]}
        for i, (pid, lic, _) in enumerate(photos)
    ]
    content = {f"https://inat.test/photos/{pid}/large.jpg": data for pid, _, data in photos}

    def api_get(path, **params):
        assert path == "observations"
        page = params["page"]
        if page_log is not None:
            page_log.append(page)
        return {"results": observations[(page - 1) * 50: page * 50],
                "total_results": len(observations) if total_results is None else total_results}

    def get(url, headers=None, timeout=None):
        data = content[url]
        return SimpleNamespace(content=data if data is not None else b"not an image")

    monkeypatch.setattr(collect, "api_get", api_get)
    monkeypatch.setattr(collect.requests, "get", get)


def colors(n):
    """n distinct JPEGs (different colours -> different bytes)."""
    return [make_jpeg((10 * i, 100, 200 - 10 * i)) for i in range(n)]


# --- download_species ------------------------------------------------------

def test_downloads_resizes_and_records_each_photo(monkeypatch, data_dir, fast):
    monkeypatch.setattr(collect, "IMAGE_SIZE", 256)
    imgs = colors(3)
    fake_inat(monkeypatch, [(101, "cc-by", imgs[0]), (102, "cc0", imgs[1]), (103, "cc-by-nc", imgs[2])])

    rows, got, existing = collect.download_species(SPECIES, seen=set())

    assert (got, existing) == (3, 0)
    assert [r["photo_id"] for r in rows] == ["101", "102", "103"]
    assert rows[0]["source_url"].endswith("/101/large.jpg")
    for r in rows:
        with Image.open(r["local_path"]) as im:
            assert max(im.size) <= 256          # thumbnail keeps aspect ratio within IMAGE_SIZE


@pytest.mark.parametrize("licensed_only, expected_ids", [
    (True, ["201"]),            # unlicensed (all-rights-reserved) photos are skipped
    (False, ["201", "202"]),
])
def test_license_filter(monkeypatch, data_dir, fast, licensed_only, expected_ids):
    monkeypatch.setattr(collect, "LICENSED_ONLY", licensed_only)
    imgs = colors(2)
    fake_inat(monkeypatch, [(201, "cc-by", imgs[0]), (202, None, imgs[1])])

    rows, _, _ = collect.download_species(SPECIES, seen=set())

    assert [r["photo_id"] for r in rows] == expected_ids


@pytest.mark.parametrize("cap, expected", [(0, 5), (2, 2), (5, 5), (9, 5)])
def test_max_per_species_cap(monkeypatch, data_dir, fast, cap, expected):
    monkeypatch.setattr(collect, "MAX_PER_SPECIES", cap)     # 0 = no cap
    fake_inat(monkeypatch, [(300 + i, "cc-by", img) for i, img in enumerate(colors(5))])

    _, got, _ = collect.download_species(SPECIES, seen=set())

    assert got == expected


def test_skips_photos_already_in_manifest(monkeypatch, data_dir, fast):
    imgs = colors(2)
    fake_inat(monkeypatch, [(401, "cc-by", imgs[0]), (402, "cc-by", imgs[1])])

    rows, _, _ = collect.download_species(SPECIES, seen={"401"})

    assert [r["photo_id"] for r in rows] == ["402"]


def test_drops_exact_content_duplicates(monkeypatch, data_dir, fast):
    same = make_jpeg((1, 2, 3))
    seen = set()
    fake_inat(monkeypatch, [(501, "cc-by", same), (502, "cc-by", same)])

    rows, got, _ = collect.download_species(SPECIES, seen=seen)

    assert got == 1 and [r["photo_id"] for r in rows] == ["501"]
    assert not (collect.RAW_DIR / "sabal_palmetto" / "502.jpg").exists()
    assert "502" in seen                      # remembered, so it is not re-downloaded next time


def test_broken_download_is_skipped_not_fatal(monkeypatch, data_dir, fast):
    fake_inat(monkeypatch, [(601, "cc-by", None), (602, "cc-by", make_jpeg())])

    rows, _, _ = collect.download_species(SPECIES, seen=set())

    assert [r["photo_id"] for r in rows] == ["602"]


def test_photo_already_on_disk_is_not_downloaded_again(monkeypatch, data_dir, fast):
    out = collect.RAW_DIR / "sabal_palmetto"
    out.mkdir(parents=True)
    (out / "701.jpg").write_bytes(make_jpeg((9, 9, 9)))
    fake_inat(monkeypatch, [(701, "cc-by", make_jpeg()), (702, "cc-by", make_jpeg((50, 50, 50)))])

    rows, got, existing = collect.download_species(SPECIES, seen=set())

    assert existing == 1 and got == 1
    assert [r["photo_id"] for r in rows] == ["702"]


def test_enough_images_on_disk_means_no_api_calls(monkeypatch, data_dir, fast):
    monkeypatch.setattr(collect, "MAX_PER_SPECIES", 2)
    out = collect.RAW_DIR / "sabal_palmetto"
    out.mkdir(parents=True)
    for i, img in enumerate(colors(2)):
        (out / f"{800 + i}.jpg").write_bytes(img)
    monkeypatch.setattr(collect, "api_get", lambda *a, **k: pytest.fail("API should not be called"))

    assert collect.download_species(SPECIES, seen=set()) == ([], 0, 2)


def test_duplicate_files_already_on_disk_are_removed(monkeypatch, data_dir, fast):
    out = collect.RAW_DIR / "sabal_palmetto"
    out.mkdir(parents=True)
    dup = make_jpeg((7, 7, 7))
    (out / "901.jpg").write_bytes(dup)
    (out / "902.jpg").write_bytes(dup)
    fake_inat(monkeypatch, [])

    _, _, existing = collect.download_species(SPECIES, seen=set())

    assert existing == 1
    assert sorted(p.name for p in out.glob("*.jpg")) == ["901.jpg"]


@pytest.mark.parametrize("total_results, expected_pages", [
    (10, [1]),
    (50, [1]),
    (51, [1, 2]),
    (120, [1, 2, 3]),
])
def test_pagination_stops_after_last_page(monkeypatch, data_dir, fast, total_results, expected_pages):
    pages = []
    # unlicensed photos: pages are walked but nothing is downloaded
    fake_inat(monkeypatch, [(1000 + i, None, None) for i in range(total_results)],
              page_log=pages)

    collect.download_species(SPECIES, seen=set())

    assert pages == expected_pages


# --- download_all ----------------------------------------------------------

def write_species_csv(slugs):
    lines = ["rank,taxon_id,scientific_name,common_name,slug,observation_count,cc_observations"]
    lines += [f"{i},{i},{s.replace('_', ' ').title()},,{s},1,1" for i, s in enumerate(slugs, 1)]
    collect.SPECIES_CSV.write_text("\n".join(lines) + "\n")


def test_download_all_writes_one_manifest_header_across_runs(monkeypatch, data_dir, fast):
    write_species_csv(["sabal_palmetto", "cocos_nucifera"])
    counter = iter(range(10_000))

    def fake_download(sp, seen):
        pid = str(next(counter))
        return [{"taxon_id": sp["taxon_id"], "scientific_name": sp["scientific_name"], "slug": sp["slug"],
                 "observation_id": "1", "photo_id": pid, "license_code": "cc-by",
                 "source_url": "u", "local_path": "p"}], 1, 0

    monkeypatch.setattr(collect, "download_species", fake_download)

    collect.download_all()
    collect.download_all()            # a re-run appends rows, never a second header

    lines = collect.MANIFEST_CSV.read_text().splitlines()
    assert lines[0].startswith("taxon_id,")
    assert sum(1 for line in lines if line.startswith("taxon_id,")) == 1
    assert len(lines) == 1 + 4        # header + 2 species x 2 runs


@pytest.mark.parametrize("limit, expected", [(0, 3), (1, 1), (2, 2)])
def test_download_all_limit(monkeypatch, data_dir, fast, limit, expected):
    write_species_csv(["a_a", "b_b", "c_c"])
    called = []
    monkeypatch.setattr(collect, "download_species", lambda sp, seen: called.append(sp["slug"]) or ([], 0, 0))

    collect.download_all(limit=limit)

    assert len(called) == expected


# --- main (command-line flags) ---------------------------------------------

@pytest.mark.parametrize("argv, species_csv_exists, expected", [
    (["--discover"], False, ["discover"]),
    (["--download"], True, ["download_all"]),
    (["--download"], False, ["discover", "download_all"]),   # no species list yet -> discover first
    (["--all"], True, ["discover", "download_all"]),
    ([], True, []),                                          # no flags -> help only
])
def test_main_runs_the_requested_stages(monkeypatch, data_dir, capsys, argv, species_csv_exists, expected):
    calls = []
    monkeypatch.setattr(collect, "discover", lambda: calls.append("discover"))
    monkeypatch.setattr(collect, "download_all", lambda limit=0: calls.append("download_all"))
    monkeypatch.setattr("sys.argv", ["collect.py", *argv])
    if species_csv_exists:
        collect.SPECIES_CSV.write_text("rank\n")

    collect.main()

    assert calls == expected
    if not argv:
        assert "usage" in capsys.readouterr().out
