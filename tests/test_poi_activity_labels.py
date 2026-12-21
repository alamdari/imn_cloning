"""Final-format POI activity_label + enrich / offline wiring tests."""

from __future__ import annotations

import gzip
import json
import tempfile
from pathlib import Path

import pytest

from src.spatial.osm_context import write_poi_vectors
from src.synthetic.enrich import EnrichError, enrich_imn_with_poi
from src.synthetic.offline_model import labeled_imn_record
from src.synthetic.online_generation import load_labeled_imns


def _imn(*, uid=1, locs=None):
    if locs is None:
        locs = {
            "0": {"coordinates": [9.1, 45.4], "frequency": 10.0},
            "1": {"coordinates": [9.2, 45.5], "frequency": 8.0},
            "2": {"coordinates": [9.15, 45.45], "frequency": 3.0},
        }
    return {
        "uid": uid,
        "locations": locs,
        "trips": [("0", "1", 1_000, 1_100), ("1", "2", 2_000, 2_100)],
        "home": "0",
        "work": "1",
    }


def _poi(*, uid=1, labels=None):
    if labels is None:
        labels = {"0": "home", "1": "work", "2": "shop"}
    classes = ["other", "shop", "work"]
    return {
        "uid": uid,
        "poi_classes": classes,
        "poi_freq": {k: [0.0, 1.0, 0.0] for k in labels},
        "activity_label": dict(labels),
    }


def test_write_poi_vectors_requires_activity_label(tmp_path: Path):
    bad = {
        "uid": 1,
        "poi_classes": ["other", "shop"],
        "poi_freq": {"0": [0.0, 1.0]},
    }
    with pytest.raises(ValueError, match="activity_label"):
        write_poi_vectors([bad], tmp_path / "poi.json.gz")


def test_write_poi_vectors_includes_activity_label(tmp_path: Path):
    rec = _poi()
    out = write_poi_vectors([rec], tmp_path / "poi.json.gz")
    with gzip.open(out, "rt", encoding="utf-8") as f:
        row = json.loads(f.readline())
    assert row["uid"] == 1
    assert "poi_classes" in row and "poi_freq" in row
    assert row["activity_label"] == {"0": "home", "1": "work", "2": "shop"}


def test_enrich_requires_activity_label():
    imn = _imn()
    poi = _poi()
    del poi["activity_label"]
    with pytest.raises(EnrichError, match="activity_label"):
        enrich_imn_with_poi(imn, poi)


def test_enrich_raises_if_location_label_missing():
    imn = _imn()
    poi = _poi(labels={"0": "home", "1": "work"})  # missing loc 2
    with pytest.raises(EnrichError, match="missing from POI activity_label"):
        enrich_imn_with_poi(imn, poi)


def test_enrich_enforces_home_work_labels():
    imn = _imn()
    poi = _poi(labels={"0": "shop", "1": "work", "2": "shop"})
    with pytest.raises(EnrichError, match="home location"):
        enrich_imn_with_poi(imn, poi)

    poi2 = _poi(labels={"0": "home", "1": "shop", "2": "shop"})
    with pytest.raises(EnrichError, match="work location"):
        enrich_imn_with_poi(imn, poi2)


def test_enrich_copies_precomputed_labels():
    imn = _imn()
    poi = _poi(labels={"0": "home", "1": "work", "2": "shop"})
    out = enrich_imn_with_poi(imn, poi)
    assert out["locations"]["0"]["activity_label"] == "home"
    assert out["locations"]["1"]["activity_label"] == "work"
    assert out["locations"]["2"]["activity_label"] == "shop"


def test_offline_labeled_imn_matches_poi_labels():
    imn = _imn(uid=7)
    poi = _poi(uid=7, labels={"0": "home", "1": "work", "2": "leisure"})
    enriched = enrich_imn_with_poi(imn, poi)
    rec = labeled_imn_record(7, enriched)
    for loc_id, loc in rec["locations"].items():
        assert loc["activity_label"] == poi["activity_label"][str(loc_id)]


def test_online_loads_labeled_imns_without_poi(tmp_path: Path):
    imn = _imn(uid=3)
    poi = _poi(uid=3)
    enriched = enrich_imn_with_poi(imn, poi)
    rec = labeled_imn_record(3, enriched)
    path = tmp_path / "labeled_imns.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    loaded = load_labeled_imns(path)
    assert 3 in loaded
    assert loaded[3]["locations"]["2"]["activity_label"] == "shop"
    # No POI path involved — loader only needs labeled IMN artifact.
    assert path.name == "labeled_imns.json.gz"


def test_offline_rejects_mismatched_imn_poi_uids(tmp_path: Path):
    from src.synthetic.offline_model import build_offline_source_model

    # Minimal raw IMN line (builder format)
    imn_row = {
        "uid": 10,
        "location_prototype": {
            "0": [9.1, 45.4],
            "1": [9.2, 45.5],
        },
        "location_features": {
            "0": {"loc_support": 5.0},
            "1": {"loc_support": 4.0},
        },
        "traj_location_from_to": {"t0": [0, 1]},
        "tid_se_times": {"t0": [1_000, 1_100]},
    }
    poi_other = _poi(uid=99, labels={"0": "home", "1": "work"})
    imn_path = tmp_path / "imn.json.gz"
    poi_path = tmp_path / "poi.json.gz"
    with gzip.open(imn_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(imn_row) + "\n")
    with gzip.open(poi_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(poi_other) + "\n")
    with pytest.raises(ValueError, match="must match exactly"):
        build_offline_source_model(
            imn_file=imn_path,
            poi_file=poi_path,
            output_dir=tmp_path / "offline",
            area_name="milan",
        )
