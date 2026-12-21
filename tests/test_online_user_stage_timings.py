"""Silent per-user stage timings for offline-to-online generation."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from src.config.cities import city_bbox_lonlat
from src.io.paths import PathsConfig
from src.synthetic import online_generation as og
from src.synthetic.pipeline import _write_user_stage_timings

def load_job_totals(collection_root: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    """Sum ok-user stage seconds from online timing records."""
    rows: List[Dict[str, Any]] = []
    for rec in manifest.itertuples(index=False):
        run_dir = collection_root / str(rec.local_dirname)
        for jsonl in sorted(run_dir.rglob("user_stage_timings.jsonl")):
            users = [
                json.loads(line)
                for line in jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            ok = [user for user in users if user.get("status") == "ok"]
            if not ok:
                continue

            def _sum(key: str) -> float:
                return float(sum(float(user.get(key) or 0.0) for user in ok))

            map_s = _sum("map_imn_to_osm_s")
            assign_s = _sum("assign_stays_s")
            route_s = _sum("precompute_routes_s") + _sum("simulate_trips_s")
            rows.append(
                {
                    "n_users": len(ok),
                    "location_transfer_s": map_s,
                    "imn_timeline_alignment_s": assign_s,
                    "routing_s": route_s,
                    "stack_total_s": map_s + assign_s + route_s,
                }
            )
    return pd.DataFrame(rows)


REQUIRED_OK_KEYS = (
    "user_id",
    "source_city",
    "target_city",
    "status",
    "map_imn_to_osm_s",
    "assign_stays_s",
    "precompute_routes_s",
    "simulate_trips_s",
    "total_user_s",
)

DISPLAY_STAGE_KEYS = (
    "map_imn_to_osm_s",
    "assign_stays_s",
    "precompute_routes_s",
    "simulate_trips_s",
)


def _bundle(uids: List[Any]) -> Dict[str, Any]:
    labeled = {
        uid: {"home": "1", "work": "2", "locations": {"1": {}, "2": {}}, "trips": []}
        for uid in uids
    }
    return {
        "model_dir": Path("/tmp/offline-model"),
        "metadata": {"area_name": "milan", "timezone": "Europe/Rome"},
        "labeled_imns": labeled,
        "timelines": {uid: {"days": []} for uid in uids},
        "user_duration_probs": {str(uid): {} for uid in uids},
        "user_transition_probs": {str(uid): {} for uid in uids},
        "population_transition_probs": {},
        "population_duration_probs": {},
    }


def _install_fakes(monkeypatch: pytest.MonkeyPatch, outcomes: Dict[Any, str]) -> None:
    uids = list(outcomes)
    monkeypatch.setattr(og, "load_offline_model_bundle", lambda _path: _bundle(uids))
    monkeypatch.setattr(
        og,
        "select_generation_users",
        lambda available, num_users, seed: list(uids),
    )
    monkeypatch.setattr(
        og,
        "ensure_spatial_resources",
        lambda *args, **kwargs: (object(), object(), {}, {}),
    )
    monkeypatch.setattr(og, "build_mapping_context", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        og,
        "materialize_stays_by_day",
        lambda *args, **kwargs: {"2007-04-01": []},
    )
    monkeypatch.setattr(
        og,
        "prepare_temporal_from_offline",
        lambda **kwargs: (
            kwargs["enriched"],
            kwargs["stays_by_day"],
            {"2007-04-01": {"synthetic": []}},
        ),
    )

    def _map(uid, temporal, paths, *args, timing=None, **kwargs):
        t0 = time.perf_counter()
        time.sleep(0.001)
        if outcomes[uid] == "map_error":
            raise RuntimeError(f"map failed for {uid}")
        if timing is not None:
            timing["map_imn_to_osm_s"] = round(time.perf_counter() - t0, 6)
            timing["map_rmse"] = 0.2
        return {"1": 10, "2": 20}, 0.2, 10, 20

    def _generate(uid, temporal, mapping, paths, *args, timing=None, **kwargs):
        t_assign = time.perf_counter()
        time.sleep(0.001)
        if timing is not None:
            timing["assign_stays_s"] = round(time.perf_counter() - t_assign, 6)
        if outcomes[uid] == "route_error":
            raise RuntimeError(f"route failed for {uid}")
        t_route = time.perf_counter()
        time.sleep(0.001)
        if timing is not None:
            timing["precompute_routes_s"] = round(time.perf_counter() - t_route, 6)
        t_sim = time.perf_counter()
        time.sleep(0.001)
        if timing is not None:
            timing["simulate_trips_s"] = round(time.perf_counter() - t_sim, 6)
            timing["generate_trajectories_s"] = round(
                float(timing["assign_stays_s"])
                + float(timing["precompute_routes_s"])
                + float(timing["simulate_trips_s"]),
                6,
            )
        if outcomes[uid] == "no_trajectory":
            return [], None, False
        traj = [(1, 45.0, 9.0, 3600, "2007-04-01")]
        return traj, None, True

    monkeypatch.setattr(og, "_map_user_locations", _map)
    monkeypatch.setattr(og, "_generate_user_trajectories", _generate)


def _run(tmp_path: Path, outcomes: Dict[Any, str]) -> Path:
    out = tmp_path / "cell"
    og.generate_from_offline_model(
        offline_model_dir=tmp_path / "offline",
        target_city="milan",
        target_bbox=city_bbox_lonlat("milan"),
        output_dir=tmp_path,
        start_date="2007-04-01",
        num_users=len(outcomes),
        seed=7,
        source_city="milan",
        results_dir=out,
        trajectory_output_mode=og.TRAJECTORY_OUTPUT_PER_USER,
    )
    return out


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_successful_users_write_required_stage_keys(tmp_path, monkeypatch) -> None:
    _install_fakes(monkeypatch, {"u1": "ok", "u2": "ok"})
    out = _run(tmp_path, {"u1": "ok", "u2": "ok"})
    rows = _read_rows(out / "user_stage_timings.jsonl")
    assert len(rows) == 2
    assert [row["user_id"] for row in rows] == ["u1", "u2"]
    for row in rows:
        assert row["status"] == "ok"
        for key in REQUIRED_OK_KEYS:
            assert key in row
        for key in DISPLAY_STAGE_KEYS + ("prepare_inputs_s", "total_user_s"):
            assert math.isfinite(float(row[key]))
            assert float(row[key]) >= 0.0
        assert float(row["prepare_inputs_s"]) == pytest.approx(
            float(row["materialize_stays_s"]) + float(row["prepare_temporal_s"])
        )
        assert float(row["generate_trajectories_s"]) == pytest.approx(
            float(row["assign_stays_s"])
            + float(row["precompute_routes_s"])
            + float(row["simulate_trips_s"])
        )
        displayed = sum(float(row[key]) for key in DISPLAY_STAGE_KEYS)
        assert displayed > 0.0
        assert float(row["total_user_s"]) + 1e-9 >= displayed

    phase = json.loads((out / "pipeline_phase_timings.json").read_text(encoding="utf-8"))
    assert "spatial_resources_s" in phase
    assert "process_users_s" in phase
    assert "trajectory_export_s" in phase
    assert phase["trajectory_export_s"] >= 0.0
    summary = json.loads(
        (out / "user_stage_timings_summary.json").read_text(encoding="utf-8")
    )
    assert summary["n_users"] == 2
    assert summary["n_ok"] == 2
    assert summary["stages"]["map_imn_to_osm_s"]["sum_s"] == pytest.approx(
        sum(float(row["map_imn_to_osm_s"]) for row in rows), abs=1e-4
    )


def test_failed_users_keep_partial_timings_and_match_counts(
    tmp_path, monkeypatch
) -> None:
    outcomes = {
        "ok_user": "ok",
        "no_traj": "no_trajectory",
        "map_fail": "map_error",
        "route_fail": "route_error",
    }
    _install_fakes(monkeypatch, outcomes)
    out = _run(tmp_path, outcomes)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    rows = _read_rows(out / "user_stage_timings.jsonl")
    assert len(rows) == meta["n_selected_users"] == 4
    by_id = {row["user_id"]: row for row in rows}
    assert meta["n_users_generated"] == 1
    assert meta["n_failed_users"] == 3
    assert sum(1 for row in rows if row["status"] == "ok") == meta["n_users_generated"]

    assert by_id["ok_user"]["status"] == "ok"
    assert by_id["no_traj"]["status"] == "no_trajectory"
    assert "simulate_trips_s" in by_id["no_traj"]
    assert by_id["map_fail"]["status"] == "error:RuntimeError"
    assert "map_imn_to_osm_s" not in by_id["map_fail"]
    assert "assign_stays_s" not in by_id["map_fail"]
    assert "prepare_inputs_s" in by_id["map_fail"]
    assert by_id["route_fail"]["status"] == "error:RuntimeError"
    assert "map_imn_to_osm_s" in by_id["route_fail"]
    assert "assign_stays_s" in by_id["route_fail"]
    assert "simulate_trips_s" not in by_id["route_fail"]
    for row in rows:
        assert math.isfinite(float(row["total_user_s"]))
        assert float(row["total_user_s"]) >= 0.0


def test_all_failed_users_still_write_timing_files(tmp_path, monkeypatch) -> None:
    outcomes = {"a": "no_trajectory", "b": "map_error"}
    _install_fakes(monkeypatch, outcomes)
    with pytest.raises(RuntimeError, match="All 2 selected"):
        _run(tmp_path, outcomes)
    out = tmp_path / "cell"
    rows = _read_rows(out / "user_stage_timings.jsonl")
    assert len(rows) == 2
    assert all(row["status"] != "ok" for row in rows)
    summary = json.loads(
        (out / "user_stage_timings_summary.json").read_text(encoding="utf-8")
    )
    assert summary["n_users"] == 2
    assert summary["n_ok"] == 0
    assert not (out / "metadata.json").exists()


def test_summary_writer_matches_existing_schema(tmp_path) -> None:
    paths = PathsConfig(
        imn_path="unused",
        target_city="milan",
        source_city="zurich",
        results_dir=str(tmp_path),
    )
    rows = [
        {
            "user_id": "a",
            "source_city": "zurich",
            "target_city": "milan",
            "status": "ok",
            "map_imn_to_osm_s": 1.0,
            "assign_stays_s": 2.0,
            "precompute_routes_s": 3.0,
            "simulate_trips_s": 4.0,
            "total_user_s": 11.0,
        },
        {
            "user_id": "b",
            "source_city": "zurich",
            "target_city": "milan",
            "status": "ok",
            "map_imn_to_osm_s": 3.0,
            "assign_stays_s": 4.0,
            "precompute_routes_s": 5.0,
            "simulate_trips_s": 6.0,
            "total_user_s": 19.0,
        },
    ]
    _write_user_stage_timings(paths, rows)
    summary = json.loads(
        (tmp_path / "user_stage_timings_summary.json").read_text(encoding="utf-8")
    )
    assert summary["source_city"] == "zurich"
    assert summary["target_city"] == "milan"
    assert summary["n_users"] == 2
    assert summary["n_ok"] == 2
    stage = summary["stages"]["simulate_trips_s"]
    assert set(stage) == {"sum_s", "mean_s", "p50_s", "p90_s", "max_s"}
    assert stage["sum_s"] == pytest.approx(10.0)
    assert stage["mean_s"] == pytest.approx(5.0)
    assert stage["max_s"] == pytest.approx(6.0)


def test_plot_loader_accepts_online_timing_records(tmp_path) -> None:
    run_dir = tmp_path / "run"
    cell = run_dir / "exp1_local_mobility" / "milan"
    cell.mkdir(parents=True)
    rows = [
        {
            "user_id": "a",
            "source_city": "milan",
            "target_city": "milan",
            "status": "ok",
            "map_imn_to_osm_s": 0.5,
            "assign_stays_s": 1.5,
            "precompute_routes_s": 2.0,
            "simulate_trips_s": 3.0,
            "prepare_inputs_s": 0.2,
            "total_user_s": 7.4,
        },
        {
            "user_id": "b",
            "source_city": "milan",
            "target_city": "milan",
            "status": "no_trajectory",
            "map_imn_to_osm_s": 9.0,
            "assign_stays_s": 9.0,
            "precompute_routes_s": 9.0,
            "simulate_trips_s": 9.0,
            "total_user_s": 36.0,
        },
    ]
    (cell / "user_stage_timings.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = pd.DataFrame(
        [{"server": "local", "seed": 1, "run_id": "run", "local_dirname": "run"}]
    )
    jobs = load_job_totals(tmp_path, manifest)
    assert len(jobs) == 1
    job = jobs.iloc[0]
    assert job["n_users"] == 1
    assert job["location_transfer_s"] == pytest.approx(0.5)
    assert job["imn_timeline_alignment_s"] == pytest.approx(1.5)
    assert job["routing_s"] == pytest.approx(5.0)
    assert job["stack_total_s"] == pytest.approx(7.0)
