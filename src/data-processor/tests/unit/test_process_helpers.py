"""Unit tests for process.py helpers: species list, manifest map, image cleaning, main()'s guards."""
import pytest

import process
from tests.conftest import jpeg_bytes


# --- species_slugs ---------------------------------------------------------

@pytest.mark.parametrize("limit, expected", [
    (0, ["sabal_palmetto", "cocos_nucifera", "serenoa_repens"]),   # 0 = all, in species.csv order
    (2, ["sabal_palmetto", "cocos_nucifera"]),                     # PROCESS_LIMIT for smoke tests
])
def test_species_slugs_reads_species_csv(dataset, monkeypatch, limit, expected):
    dataset.write_species(["sabal_palmetto", "cocos_nucifera", "serenoa_repens"])
    monkeypatch.setattr(process, "PROCESS_LIMIT", limit)

    assert process.species_slugs() == expected


def test_species_slugs_falls_back_to_raw_folders_sorted(dataset):
    for slug in ["sabal_palmetto", "cocos_nucifera"]:
        dataset.add_photo(slug, 1, "obs1")
    (dataset.raw / "notes.txt").write_text("not a species folder")

    assert process.species_slugs() == ["cocos_nucifera", "sabal_palmetto"]


# --- load_observation_map --------------------------------------------------

def test_load_observation_map_reads_manifest(dataset):
    dataset.add_photo("sabal_palmetto", 11, "obs7")
    dataset.add_photo("sabal_palmetto", 12, "obs7")
    dataset.write_manifest()

    assert process.load_observation_map() == {"11": "obs7", "12": "obs7"}


def test_load_observation_map_empty_without_manifest(dataset):
    assert process.load_observation_map() == {}


# --- clean_images ----------------------------------------------------------

@pytest.mark.parametrize("files, expected_kept", [
    ({"1": jpeg_bytes(1), "2": jpeg_bytes(2)}, ["1.jpg", "2.jpg"]),                 # all good
    ({"1": jpeg_bytes(1), "2": b"truncated junk"}, ["1.jpg"]),                      # corrupt dropped
    ({"1": jpeg_bytes(1), "2": jpeg_bytes(1)}, ["1.jpg"]),                          # exact duplicate dropped
    ({"1": b"junk", "2": jpeg_bytes(5), "3": jpeg_bytes(5), "4": jpeg_bytes(6)}, ["2.jpg", "4.jpg"]),
])
def test_clean_images(dataset, files, expected_kept):
    for pid, content in files.items():
        dataset.add_photo("sabal_palmetto", pid, f"obs{pid}", content=content)

    kept = process.clean_images(dataset.raw / "sabal_palmetto")

    assert [p.name for p in kept] == expected_kept


# --- main(): leakage guard --------------------------------------------------

@pytest.mark.parametrize("allow_photo_split, should_fail", [
    (None, True),        # default: refuse to split without the manifest (leakage risk)
    ("false", True),
    ("true", False),     # explicit opt-in: per-photo split with a warning
])
def test_main_requires_manifest_unless_explicitly_allowed(dataset, monkeypatch, capsys,
                                                          allow_photo_split, should_fail):
    dataset.add_observations("sabal_palmetto", n_obs=4)
    dataset.write_species(["sabal_palmetto"])          # note: no manifest written
    if allow_photo_split is not None:
        monkeypatch.setenv("ALLOW_PHOTO_SPLIT", allow_photo_split)

    if should_fail:
        with pytest.raises(SystemExit, match="manifest not found"):
            process.main()
    else:
        process.main()
        assert "LEAKAGE POSSIBLE" in capsys.readouterr().out
        assert (process.PROCESSED_DIR / "splits.csv").exists()


def test_main_skips_species_with_no_raw_folder(dataset, capsys):
    dataset.add_observations("sabal_palmetto", n_obs=4)
    dataset.write_manifest()
    dataset.write_species(["sabal_palmetto", "missing_palm"])

    process.main()

    assert "missing raw dir for missing_palm" in capsys.readouterr().out
