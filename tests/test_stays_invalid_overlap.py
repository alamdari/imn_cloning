"""Overlapping-trip negative stays: drop before modeling/timelines; no partial offline dirs."""

from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import pytz

from src.synthetic.offline_model import (
    METADATA_FILENAME,
    TIMELINES_FILENAME,
    build_offline_source_model,
    materialize_stays_by_day,
)
from src.synthetic.stays import extract_stays_by_day, read_stays_from_trips
from src.synthetic.timelines import build_stay_distributions


def _locs(*ids: str) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for i, loc_id in enumerate(ids):
        if loc_id == "0":
            label = "home"
        elif loc_id == "1":
            label = "work"
        else:
            label = "unknown"
        out[loc_id] = {"activity_label": label}
    return out


def test_valid_trips_produce_positive_duration_stays():
    # Non-overlapping: home -> work -> home
    t0 = 1_700_000_000
    trips: List[Tuple] = [
        ("0", "1", t0, t0 + 600),
        ("1", "0", t0 + 3600, t0 + 4200),
    ]
    invalid: List[Dict[str, Any]] = []
    stays = read_stays_from_trips(trips, _locs("0", "1"), invalid_stays=invalid)
    assert invalid == []
    assert stays
    assert all(
        s.start_time is not None
        and s.end_time is not None
        and s.end_time > s.start_time
        for s in stays
    )
    # First origin: [first_st-3600, first_st]; dest of trip0 until next arrival; last +1h
    assert stays[0].location_id == "0"
    assert stays[0].start_time == t0 - 3600
    assert stays[0].end_time == t0
    assert stays[1].location_id == "1"
    assert stays[1].start_time == t0 + 600
    assert stays[1].end_time == t0 + 4200  # next dest arrival
    assert stays[2].location_id == "0"
    assert stays[2].start_time == t0 + 4200
    assert stays[2].end_time == t0 + 4200 + 3600


def test_overlapping_trips_drop_negative_duration_stay_with_trip_context():
    """Shenzhen-style overlap: trip A ends after trip B arrives/ends.

    trip[0] 1->4 arrives 21:24; trip[1] 4->4 arrives 21:22:01 (same st as A, shorter).
    Intermediate stay at loc 4 would be start=21:24 end=21:22:01 → dropped.
    """
    base = int(
        pytz.timezone("Asia/Shanghai")
        .localize(datetime(2024, 5, 7, 21, 22, 0))
        .timestamp()
    )
    # Synthetic overlap: two trips share a start and the later arrival is earlier.
    trip_a = ("4", "4", base, base + 120)  # 21:22 -> 21:24
    trip_b = ("4", "4", base, base + 1)  # 21:22 -> 21:22:01
    trip_c = ("4", "5", base + 120, base + 780)  # 21:24 -> 21:35
    # Lead-in so first origin is well-defined
    lead = ("1", "4", base - 480, base - 60)  # arrives 21:21
    trips = [lead, trip_a, trip_b, trip_c]

    invalid: List[Dict[str, Any]] = []
    stays = read_stays_from_trips(
        trips, _locs("1", "4", "5"), invalid_stays=invalid
    )
    assert len(invalid) == 1
    rec = invalid[0]
    assert rec["reason"] == "non_positive_stay_duration"
    assert str(rec["location_id"]) == "4"
    assert rec["duration"] < 0
    assert rec["dest_trip_index"] == 1  # trip_a
    assert rec["next_dest_trip_index"] == 2  # trip_b
    assert rec["dest_trip"]["et"] == base + 120
    assert rec["next_dest_trip"]["et"] == base + 1
    assert rec["arrival_order_inversion_s"] == 119
    # No invalid stay remains in the modeling stream
    assert all(s.end_time > s.start_time for s in stays)
    assert not any(
        str(s.location_id) == "4"
        and s.start_time == base + 120
        and s.end_time == base + 1
        for s in stays
    )

    tz = pytz.timezone("Asia/Shanghai")
    by_day = extract_stays_by_day(stays, tz)
    day_stays = [s for day in by_day.values() for s in day]
    assert all(s.end_time > s.start_time for s in day_stays)
    # Duration models must not see negative samples
    duration_probs, transition_probs, _ = build_stay_distributions(
        by_day, include_trip_durations=False
    )
    assert duration_probs or transition_probs
    for act, (hist, bins) in duration_probs.items():
        assert bins[0] >= 0, act


def _write_raw_imn_poi(
    tmp: Path,
    *,
    uid: Any,
    trips_ft: List[List[Any]],
    tid_times: List[List[int]],
    loc_ids: List[str],
) -> tuple[Path, Path]:
    prototypes = {lid: [114.0 + i * 0.01, 22.5] for i, lid in enumerate(loc_ids)}
    features = {lid: {"loc_support": float(10 - i)} for i, lid in enumerate(loc_ids)}
    traj = {f"t{i}": trips_ft[i] for i in range(len(trips_ft))}
    times = {f"t{i}": tid_times[i] for i in range(len(tid_times))}
    imn_row = {
        "uid": uid,
        "location_prototype": prototypes,
        "location_features": features,
        "traj_location_from_to": traj,
        "tid_se_times": times,
    }
    labels = {
        lid: ("home" if lid == "0" else "work" if lid == "1" else "unknown")
        for lid in loc_ids
    }
    poi_row = {
        "uid": uid,
        "activity_label": labels,
        "poi_classes": {lid: [] for lid in loc_ids},
        "poi_freq": {lid: {} for lid in loc_ids},
    }
    imn_path = tmp / "imn.json.gz"
    poi_path = tmp / "poi.json.gz"
    with gzip.open(imn_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(imn_row) + "\n")
    with gzip.open(poi_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(poi_row) + "\n")
    return imn_path, poi_path


def test_offline_artifacts_drop_overlap_and_report_invalid_stays(tmp_path: Path):
    tz = pytz.timezone("Asia/Shanghai")
    base = int(tz.localize(datetime(2024, 5, 7, 21, 22, 0)).timestamp())
    # Valid lead + overlapping pair + continuation (same pattern as Shenzhen)
    trips_ft = [[1, 4], [4, 4], [4, 4], [4, 5], [5, 0]]
    tid_times = [
        [base - 480, base - 60],
        [base, base + 120],
        [base, base + 1],
        [base + 120, base + 780],
        [base + 900, base + 1500],
    ]
    loc_ids = ["0", "1", "4", "5"]
    imn_path, poi_path = _write_raw_imn_poi(
        tmp_path,
        uid=200402074,
        trips_ft=trips_ft,
        tid_times=tid_times,
        loc_ids=loc_ids,
    )
    out_root = tmp_path / "offline_models"
    result = build_offline_source_model(
        imn_file=imn_path,
        poi_file=poi_path,
        output_dir=out_root,
        area_name="shenzhen",
        timezone_name="Asia/Shanghai",
    )
    out_dir = Path(result["output_dir"])
    assert out_dir.is_dir()
    assert (out_dir / METADATA_FILENAME).is_file()
    assert (out_dir / TIMELINES_FILENAME).is_file()
    # No leftover staging
    assert not any(out_root.glob(".tmp_shenzhen_*"))

    meta = json.loads((out_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    inv = meta["invalid_stays"]
    assert inv["n_invalid_stays"] >= 1
    assert inv["n_users_with_invalid_stays"] == 1
    assert inv["by_reason"].get("non_positive_stay_duration", 0) >= 1
    sample = inv["sample"][0]
    assert sample["uid"] == 200402074
    assert sample["dest_trip_index"] is not None

    # Timelines: every stay has positive civil duration
    with gzip.open(out_dir / TIMELINES_FILENAME, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 1
    for day in rows[0]["days"]:
        for s in day["stays"]:
            assert s["end_s"] > s["start_s"]
            assert s["duration_s"] > 0
    # Materialize without civil end < start
    mat = materialize_stays_by_day(rows[0]["days"], "2024-05-01", tz)
    assert mat
    for day_stays in mat.values():
        for s in day_stays:
            assert s.end_time > s.start_time


def test_failed_offline_build_leaves_no_partial_city_dir(tmp_path: Path, monkeypatch):
    """If timeline serialization raises, city out_dir must not appear / staging cleaned."""
    base = 1_700_000_000
    imn_path, poi_path = _write_raw_imn_poi(
        tmp_path,
        uid=1,
        trips_ft=[[0, 1]],
        tid_times=[[base, base + 100]],
        loc_ids=["0", "1"],
    )
    out_root = tmp_path / "offline_models"

    import src.synthetic.offline_model as om

    def boom(*_a, **_k):
        raise RuntimeError("forced timeline failure")

    monkeypatch.setattr(om, "timeline_record", boom)

    with pytest.raises(RuntimeError, match="forced timeline failure"):
        build_offline_source_model(
            imn_file=imn_path,
            poi_file=poi_path,
            output_dir=out_root,
            area_name="shenzhen",
            timezone_name="Asia/Shanghai",
        )
    assert not (out_root / "shenzhen").exists()
    assert not any(out_root.glob(".tmp_shenzhen_*"))


def test_failed_publish_preserves_previous_complete_dir(tmp_path: Path, monkeypatch):
    base = 1_700_000_000
    imn_path, poi_path = _write_raw_imn_poi(
        tmp_path,
        uid=1,
        trips_ft=[[0, 1]],
        tid_times=[[base, base + 100]],
        loc_ids=["0", "1"],
    )
    out_root = tmp_path / "offline_models"
    result = build_offline_source_model(
        imn_file=imn_path,
        poi_file=poi_path,
        output_dir=out_root,
        area_name="shenzhen",
        timezone_name="Asia/Shanghai",
    )
    out_dir = Path(result["output_dir"])
    sentinel = out_dir / "sentinel_prev.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    import src.synthetic.offline_model as om

    def boom_publish(staging_dir, out_dir_arg):
        raise RuntimeError("forced publish failure")

    monkeypatch.setattr(om, "_publish_offline_dir", boom_publish)
    with pytest.raises(RuntimeError, match="forced publish failure"):
        build_offline_source_model(
            imn_file=imn_path,
            poi_file=poi_path,
            output_dir=out_root,
            area_name="shenzhen",
            timezone_name="Asia/Shanghai",
        )
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    assert not any(out_root.glob(".tmp_shenzhen_*"))
