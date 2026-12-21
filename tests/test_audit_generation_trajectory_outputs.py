"""Focused tests for the read-only generation trajectory audit script."""

from __future__ import annotations

import csv
import gzip
import json
from datetime import date
from pathlib import Path

import yaml

from scripts.audit_generation_trajectory_outputs import (
    REQUIRED_COLUMNS,
    audit_csv_file,
    audit_run_root,
    expected_jobs,
    parse_trajectory_filename,
    relcal_horizon,
)
from src.config.evaluation_calendars import intended_evaluation_period
from src.synthetic.exp3_relative_calendar import MIX_POLICIES, output_horizon


def _write_csv(path: Path, rows: list[dict], columns=REQUIRED_COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _row(day: str, lat: float = 45.46, lon: float = 9.18, tid: str = "0") -> dict:
    return {
        "trajectory_id": tid,
        "lat": lat,
        "lon": lon,
        "time": 1175400000,
        "day_date": day,
    }


def _calendar_day(spec) -> str:
    if spec.experiment == "exp3":
        lo, _hi, _sources, _tgt = relcal_horizon(str(spec.mix_id))
        return lo.isoformat()
    start, _end = intended_evaluation_period(spec.target_city)
    return start.isoformat()


def _write_source_timelines(model_dir: Path, uid_offsets: dict[str, list[int]]) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(model_dir / "timelines.json.gz", "wt", encoding="utf-8") as fh:
        for uid, offsets in uid_offsets.items():
            fh.write(
                json.dumps(
                    {
                        "uid": uid,
                        "days": [
                            {
                                "day_offset": int(offset),
                                "stays": [
                                    {
                                        "location_id": "0",
                                        "activity_label": "home",
                                        "start_s": 0,
                                        "end_s": 60,
                                        "duration_s": 60,
                                    }
                                ],
                            }
                            for offset in offsets
                        ],
                    }
                )
                + "\n"
            )


def _write_job(run_root: Path, spec, uids: list[str], *, failed: list[dict] | None = None) -> None:
    failed = list(failed or [])
    failed_ids = {str(f["uid"]) for f in failed}
    gen_uids = [u for u in uids if u not in failed_ids]
    job_dir = run_root / spec.rel_dir
    gen_dir = job_dir / "generation" if spec.experiment == "exp3" else job_dir
    traj_dir = gen_dir / "synthetic_trajectories"
    if traj_dir.is_dir():
        for old in traj_dir.glob("user_*_*_trajectory.csv"):
            old.unlink()
    traj_dir.mkdir(parents=True, exist_ok=True)
    day = _calendar_day(spec)
    for uid in gen_uids:
        _write_csv(
            traj_dir / f"user_{uid}_{spec.target_city}_trajectory.csv",
            [_row(day)],
        )
    meta = {
        "n_selected_users": len(uids),
        "n_users_generated": len(gen_uids),
        "n_failed_users": len(failed),
        "failed_users": failed,
        "selected_user_ids": uids,
        "seed": 42,
        "source_city": spec.source_key if spec.experiment != "exp3" else spec.target_city,
        "target_city": spec.target_city,
    }
    if spec.experiment != "exp3":
        model_dir = job_dir / "source_offline_model"
        _write_source_timelines(model_dir, {uid: [0] for uid in gen_uids})
        meta["start_date"] = day
        meta["offline_model_dir"] = str(model_dir)
    (gen_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (gen_dir / "job_meta.json").write_text(
        json.dumps(
            {
                "job_id": spec.job_id,
                "seed": 42,
                "n_selected_users": len(uids),
                "n_users_generated": len(gen_uids),
                "n_failed_users": len(failed),
                "failed_users": failed,
                "exit_code": 0,
                "start_date": day if spec.experiment != "exp3" else None,
                "offline_model_dir": (
                    str(job_dir / "source_offline_model")
                    if spec.experiment != "exp3"
                    else None
                ),
            }
        ),
        encoding="utf-8",
    )
    if spec.experiment == "exp3":
        mix_id = spec.mix_id
        _lo, _hi, sources, _tgt = relcal_horizon(str(mix_id))
        per = len(uids) // 2
        selection = {}
        originals = []
        for i, sk in enumerate(sources):
            selection[sk] = [f"o{i}_{j}" for j in range(per)]
            originals.extend(selection[sk])
        (job_dir / "mix_manifest.json").write_text(
            json.dumps(
                {
                    "mix_id": mix_id,
                    "seed": 42,
                    "composition": {sk: per for sk in sources},
                    "selection": selection,
                    "n_merged_users": len(uids),
                    "output_horizon": [_lo.isoformat(), _hi.isoformat()],
                    "online_start_date": _lo.isoformat(),
                    "timeline_day_zero": _lo.isoformat(),
                    "remap_horizon": [_lo.isoformat(), _hi.isoformat()],
                    "offline_model_dir": str(job_dir / "offline_models" / mix_id),
                }
            ),
            encoding="utf-8",
        )
        model_dir = job_dir / "offline_models" / str(mix_id)
        model_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(model_dir / "timelines.json.gz", "wt", encoding="utf-8") as fh:
            for uid in gen_uids:
                fh.write(
                    json.dumps(
                        {
                            "uid": uid,
                            "days": [
                                {
                                    "day_offset": 0,
                                    "stays": [
                                        {
                                            "location_id": "0",
                                            "activity_label": "home",
                                            "start_s": 0,
                                            "end_s": 60,
                                            "duration_s": 60,
                                        }
                                    ],
                                }
                            ],
                        }
                    )
                    + "\n"
                )


def _relcal_uids(mix_id: str, n_per_source: int = 1) -> list[str]:
    _lo, _hi, sources, _tgt = relcal_horizon(mix_id)
    out = []
    for i, sk in enumerate(sources):
        for j in range(n_per_source):
            out.append(f"{mix_id}__{sk}__o{i}_{j}")
    return out


def _write_run(tmp: Path, *, n_per_job: int = 2) -> Path:
    run = tmp / "online_generation" / "fixture_run"
    run.mkdir(parents=True)
    specs = expected_jobs()
    mix_ids = [s.mix_id for s in specs if s.mix_id]
    cfg = {
        "defaults": {"seed": 42, "num_users": n_per_job},
        "run_id_effective": "fixture_run",
        "generation_path": "offline_to_online",
        "cohort": {"dataset_keys": ["milan", "zurich", "shenzhen"]},
        "datasets": {
            "milan": {"enabled": True},
            "zurich": {"enabled": True},
            "shenzhen": {"enabled": True},
        },
        "experiment_1_local": {"enabled": True},
        "experiment_2_remote": {"enabled": True},
        "experiment_3_multi_source": {
            "enabled": True,
            "mixes": [{"id": mid} for mid in mix_ids],
        },
    }
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "source_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for spec in specs:
        if spec.experiment == "exp3":
            uids = _relcal_uids(str(spec.mix_id), n_per_job // 2)
        else:
            uids = [f"u{i}" for i in range(n_per_job)]
        _write_job(run, spec, uids)
    return run


def test_expected_jobs_are_3_plus_6_plus_3():
    jobs = expected_jobs()
    assert len(jobs) == 12
    assert sum(j.experiment == "exp1" for j in jobs) == 3
    assert sum(j.experiment == "exp2" for j in jobs) == 6
    assert sum(j.experiment == "exp3" for j in jobs) == 3
    assert [j.mix_id for j in jobs if j.mix_id] == list(MIX_POLICIES)


def test_relcal_horizons_match_mix_policy():
    for mix_id, policy in MIX_POLICIES.items():
        lo, hi, sources, target = relcal_horizon(mix_id)
        plo, phi = output_horizon(policy.horizon_days, policy.target_city)
        assert (lo, hi) == (plo, phi)
        assert sources == policy.source_keys
        assert target == policy.target_city


def test_parse_trajectory_filename_numeric_and_relcal():
    assert parse_trajectory_filename("user_306825_milan_trajectory.csv") == (
        "306825",
        "milan",
    )
    assert parse_trajectory_filename(
        "user_relcal_milan_shenzhen_to_zurich__shenzhen__204329133_zurich_trajectory.csv"
    ) == (
        "relcal_milan_shenzhen_to_zurich__shenzhen__204329133",
        "zurich",
    )
    assert parse_trajectory_filename("notes.csv") is None


def test_audit_csv_flags_missing_columns_nan_and_outside_dates(tmp_path: Path):
    lo, hi = date(2007, 4, 1), date(2007, 4, 7)
    good = tmp_path / "user_1_milan_trajectory.csv"
    _write_csv(good, [_row("2007-04-01")])
    report = audit_csv_file(good, calendar_lo=lo, calendar_hi=hi, expected_city="milan")
    assert report["ok"] is True

    bad_cols = tmp_path / "user_2_milan_trajectory.csv"
    _write_csv(bad_cols, [{"lat": 1, "lon": 2}], columns=["lat", "lon"])
    report = audit_csv_file(bad_cols, calendar_lo=lo, calendar_hi=hi, expected_city="milan")
    assert report["ok"] is False
    assert any("missing_columns" in x for x in report["issues"])

    nan_path = tmp_path / "user_3_milan_trajectory.csv"
    _write_csv(nan_path, [_row("2007-04-01", lat=float("nan"))])
    report = audit_csv_file(nan_path, calendar_lo=lo, calendar_hi=hi, expected_city="milan")
    assert report["ok"] is False

    outside = tmp_path / "user_4_milan_trajectory.csv"
    _write_csv(outside, [_row("2019-11-01")])
    report = audit_csv_file(outside, calendar_lo=lo, calendar_hi=hi, expected_city="milan")
    assert report["ok"] is False
    assert any("day_outside_calendar" in x for x in report["issues"])

    empty = tmp_path / "user_5_milan_trajectory.csv"
    empty.write_text("", encoding="utf-8")
    report = audit_csv_file(empty, calendar_lo=lo, calendar_hi=hi, expected_city="milan")
    assert report["ok"] is False
    assert "empty_file" in report["issues"]


def test_full_fixture_run_passes(tmp_path: Path):
    run = _write_run(tmp_path, n_per_job=2)
    report = audit_run_root(run, expected_n_selected=2, host_tag="fixture")
    assert report["ok"] is True
    assert report["n_jobs_ok"] == 12
    assert report["failed_job_ids"] == []
    assert "recovery" not in report


def test_recorded_failure_is_not_treated_as_corrupt(tmp_path: Path):
    run = _write_run(tmp_path, n_per_job=2)
    spec = next(s for s in expected_jobs() if s.job_id == "exp1_milan__milan")
    uids = ["u0", "u1"]
    _write_job(
        run,
        spec,
        uids,
        failed=[{"uid": "u1", "reason": "no successful routed days"}],
    )
    report = audit_run_root(run, expected_n_selected=2)
    job = next(j for j in report["jobs"] if j["job_id"] == spec.job_id)
    assert job["n_users_generated"] == 1
    assert job["n_failed_users"] == 1
    assert job["n_csv"] == 1
    assert job["shortfall_explained_by_recorded_failures"] is True
    assert job["ok"] is True
    names = {c["name"]: c["ok"] for c in job["checks"]}
    assert names["not_unexplained_shortfall_of_1000"] is True


def test_unrecorded_shortfall_fails(tmp_path: Path):
    run = _write_run(tmp_path, n_per_job=2)
    spec = next(s for s in expected_jobs() if s.job_id == "exp1_zurich__zurich")
    _write_job(run, spec, ["u0", "u1"], failed=[])
    traj = run / spec.rel_dir / "synthetic_trajectories" / "user_u1_zurich_trajectory.csv"
    traj.unlink()
    meta_path = run / spec.rel_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["n_users_generated"] = 1
    meta["n_failed_users"] = 0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    report = audit_run_root(run, expected_n_selected=2)
    job = next(j for j in report["jobs"] if j["job_id"] == spec.job_id)
    assert job["ok"] is False
    names = {c["name"]: c["ok"] for c in job["checks"]}
    assert names["counts_reconcile_selected_generated_failed_csv"] is False


def test_exp3_unbalanced_composition_fails(tmp_path: Path):
    run = _write_run(tmp_path, n_per_job=2)
    spec = next(
        s for s in expected_jobs() if s.mix_id == "relcal_milan_shenzhen_to_zurich"
    )
    man_path = run / spec.rel_dir / "mix_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["composition"] = {"milan": 2, "shenzhen": 0}
    man_path.write_text(json.dumps(man), encoding="utf-8")
    report = audit_run_root(run, expected_n_selected=2)
    job = next(j for j in report["jobs"] if j["job_id"] == spec.job_id)
    assert job["ok"] is False
    names = {c["name"]: c["ok"] for c in job["checks"]}
    assert names["exp3_composition_500_500"] is False


def test_control_original_week_users_not_applicable_here_exp3_uids_must_match_manifest(
    tmp_path: Path,
):
    run = _write_run(tmp_path, n_per_job=2)
    spec = next(
        s for s in expected_jobs() if s.mix_id == "relcal_zurich_shenzhen_to_milan"
    )
    traj_dir = run / spec.rel_dir / "generation" / "synthetic_trajectories"
    stray = traj_dir / f"user_not_in_manifest_{spec.target_city}_trajectory.csv"
    _write_csv(stray, [_row("2007-04-01")])
    report = audit_run_root(run, expected_n_selected=2)
    job = next(j for j in report["jobs"] if j["job_id"] == spec.job_id)
    assert job["ok"] is False
    names = {c["name"]: c["ok"] for c in job["checks"]}
    assert names["exp3_generated_users_correspond_to_manifest"] is False


def test_audit_uses_enabled_experiments_from_run_config(tmp_path: Path):
    run = tmp_path / "milan_only"
    run.mkdir()
    (run / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "cohort": {"dataset_keys": ["milan"]},
                "datasets": {"milan": {"enabled": True}},
                "experiment_1_local": {"enabled": True},
                "experiment_2_remote": {"enabled": False},
                "experiment_3_multi_source": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    spec = next(s for s in expected_jobs() if s.job_id == "exp1_milan__milan")
    _write_job(run, spec, ["u0", "u1"])
    report = audit_run_root(run, expected_n_selected=2)
    assert report["n_jobs"] == 1
    assert report["ok"] is True
    assert report["jobs"][0]["job_id"] == "exp1_milan__milan"
    assert report["jobs"][0]["calendar_plan"] == "source_timeline_offsets_on_online_start"
    assert report["jobs"][0]["online_start_date"] == "2007-04-01"


def test_exp2_accepts_source_offsets_beyond_target_evaluation_period(tmp_path: Path):
    run = _write_run(tmp_path, n_per_job=2)
    spec = next(s for s in expected_jobs() if s.job_id == "exp2_zurich__milan")
    job_dir = run / spec.rel_dir
    traj_dir = job_dir / "synthetic_trajectories"
    _write_csv(traj_dir / "user_u0_milan_trajectory.csv", [_row("2007-04-01"), _row("2007-04-28")])
    _write_csv(traj_dir / "user_u1_milan_trajectory.csv", [_row("2007-04-01")])
    _write_source_timelines(job_dir / "source_offline_model", {"u0": [0, 27], "u1": [0]})
    report = audit_run_root(run, expected_n_selected=2)
    job = next(j for j in report["jobs"] if j["job_id"] == spec.job_id)
    assert job["ok"] is True
    assert job["calendar_hi"] == "2007-04-28"
    names = {c["name"]: c["ok"] for c in job["checks"]}
    assert names["day_dates_match_source_timeline_offsets"] is True
    assert names["day_dates_within_calendar"] is True


def test_exp1_rejects_day_inside_evaluation_period_but_absent_from_source_offsets(
    tmp_path: Path,
):
    run = _write_run(tmp_path, n_per_job=2)
    spec = next(s for s in expected_jobs() if s.job_id == "exp1_milan__milan")
    traj = run / spec.rel_dir / "synthetic_trajectories" / "user_u0_milan_trajectory.csv"
    _write_csv(traj, [_row("2007-04-01"), _row("2007-04-02")])
    report = audit_run_root(run, expected_n_selected=2)
    job = next(j for j in report["jobs"] if j["job_id"] == spec.job_id)
    assert job["ok"] is False
    names = {c["name"]: c["ok"] for c in job["checks"]}
    assert names["day_dates_match_source_timeline_offsets"] is False
    issues = [
        issue
        for csv_report in job["csv_reports"]
        for issue in csv_report["issues"]
        if "day_outside_source_offsets" in issue
    ]
    assert issues
