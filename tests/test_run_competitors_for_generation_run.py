"""Focused tests for the single-run competitor orchestrator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import run_competitors_for_generation_run as runner  # noqa: E402
import run_urban_epr_for_generation_run as urban_runner  # noqa: E402

CITIES = ("milan", "zurich", "shenzhen")
EXP3_MIXES = (
    ("relcal_milan_shenzhen_to_zurich", "zurich"),
    ("relcal_milan_zurich_to_shenzhen", "shenzhen"),
    ("relcal_zurich_shenzhen_to_milan", "milan"),
)


def _expected_job_ids(cities: Sequence[str] = CITIES) -> List[str]:
    ids: List[str] = []
    for city in cities:
        ids.append(f"exp1_{city}__{city}")
    for src in cities:
        for tgt in cities:
            if src == tgt:
                continue
            ids.append(f"exp2_{src}__{tgt}")
    for mix_id, target in EXP3_MIXES:
        ids.append(f"exp3_{mix_id}__{target}")
    return ids


def _write_completed_summary(
    run_root: Path,
    *,
    exit_code: int = 0,
    statuses: Optional[Dict[str, str]] = None,
    omit_job_id: Optional[str] = None,
) -> None:
    ids = list(_expected_job_ids())
    if omit_job_id is not None:
        ids = [j for j in ids if j != omit_job_id]
    status_map = dict(statuses or {})
    jobs = []
    n_ok = 0
    n_drops = 0
    n_failed = 0
    for jid in ids:
        st = status_map.get(jid, "completed" if exit_code == 0 else "failed")
        jobs.append(
            {"job_id": jid, "status": st, "exit_code": 0 if st != "failed" else 1}
        )
        if st == "completed":
            n_ok += 1
        elif st == "completed_with_user_drops":
            n_drops += 1
        elif st == "failed":
            n_failed += 1
    failed_ids = [j["job_id"] for j in jobs if j["status"] == "failed"]
    n_failed_header = len(set(failed_ids)) if exit_code != 0 or n_failed else 0
    if exit_code != 0 and n_failed_header == 0:
        n_failed_header = 1
    payload = {
        "created_at_utc": "2026-01-01T00:00:00Z",
        "run_root": str(run_root),
        "exit_code": int(exit_code),
        "n_jobs_recorded": len(jobs),
        "n_completed": n_ok,
        "n_completed_with_user_drops": n_drops,
        "n_failed_jobs_or_mixes": n_failed_header if exit_code != 0 else n_failed,
        "failed_job_or_mix_ids": failed_ids,
        "jobs": jobs,
        "skipped_or_failed_records": [],
        "exp3_mix_failure_markers": [],
    }
    (run_root / "run_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _write_resolved_config(run_root: Path, *, config_seed: int) -> None:
    # Config seed deliberately differs from the explicit CLI seed in tests.
    datasets = {
        city: {
            "enabled": True,
            "original_trajectories_dir": f"missing_legacy_{city}_trajectories",
        }
        for city in CITIES
    }
    payload = {
        "defaults": {"seed": int(config_seed), "num_users": 1000},
        "cohort": {"dataset_keys": list(CITIES)},
        "cohort_keys_runnable_effective": list(CITIES),
        "datasets": datasets,
        "experiment_1_local": {"enabled": True},
        "experiment_2_remote": {"enabled": True},
        "experiment_3_multi_source": {
            "enabled": True,
            "mixes": [
                {"id": mix_id, "target_city": target, "enabled": True, "sources": []}
                for mix_id, target in EXP3_MIXES
            ],
        },
    }
    (run_root / "resolved_config.yaml").write_text(
        yaml.safe_dump(payload), encoding="utf-8"
    )


def _make_traj_dir(path: Path, n: int = 2) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (path / f"user_{i}_trajectories.json").write_text("{}", encoding="utf-8")
    return path


def _make_gpw(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    tiff = data_dir / urban_runner.adapter.GPW_TIFF_BASENAME
    tiff.write_bytes(b"fake-gpw")
    return tiff


def _make_imn_run_dir(
    tmp_path: Path,
    *,
    name: str = "imn_run",
    empty_city: Optional[str] = None,
    omit_city: Optional[str] = None,
) -> Path:
    imn_run = tmp_path / name
    imn_run.mkdir(parents=True, exist_ok=True)
    for city in CITIES:
        if omit_city is not None and city == omit_city:
            continue
        traj = imn_run / city / "trajectories"
        if empty_city is not None and city == empty_city:
            traj.mkdir(parents=True, exist_ok=True)
        else:
            _make_traj_dir(traj)
    return imn_run


def _fixture_root(
    tmp_path: Path,
    *,
    name: str,
    config_seed: int,
    data_dir: Path,
    exit_code: int = 0,
) -> Path:
    run_root = tmp_path / "runs" / name
    run_root.mkdir(parents=True)
    _write_resolved_config(run_root, config_seed=config_seed)
    _write_completed_summary(run_root, exit_code=exit_code)
    _make_gpw(data_dir)
    return run_root


class RecordingExecutor:
    def __init__(self, fail_on: Sequence[str] = ()) -> None:
        self.fail_on = list(fail_on)
        self.calls: List[Tuple[List[str], Path]] = []

    def __call__(self, cmd: Sequence[str], log_path: Path):
        self.calls.append((list(cmd), Path(log_path)))
        log_path.write_text("stub ok\n", encoding="utf-8")
        cmd_list = list(cmd)
        script = Path(cmd_list[1]).name if len(cmd_list) > 1 else ""
        competitor = (
            "urban_epr"
            if "urban_epr" in script
            else "smolak"
            if "smolak" in script
            else script
        )
        rc = 1 if competitor in self.fail_on else 0
        return subprocess.CompletedProcess(
            args=cmd_list, returncode=rc, stdout="", stderr=""
        )


def test_cli_requires_run_root_seed_and_imn_run_dir():
    with pytest.raises(SystemExit) as missing_all:
        runner.main([])
    assert missing_all.value.code == 2

    with pytest.raises(SystemExit) as missing_seed:
        runner.main(
            ["--run-root", "/tmp/online", "--imn-run-dir", "/tmp/imn"]
        )
    assert missing_seed.value.code == 2

    with pytest.raises(SystemExit) as missing_imn:
        runner.main(["--run-root", "/tmp/online", "--seed", "41"])
    assert missing_imn.value.code == 2

    with pytest.raises(SystemExit) as missing_root:
        runner.main(["--seed", "41", "--imn-run-dir", "/tmp/imn"])
    assert missing_root.value.code == 2


def test_cli_rejects_duplicate_run_root():
    rc = runner.main(
        [
            "--run-root",
            "/tmp/online_a",
            "--run-root",
            "/tmp/online_b",
            "--seed",
            "41",
            "--imn-run-dir",
            "/tmp/imn",
            "--dry-run",
        ]
    )
    assert rc == 2


def test_cli_rejects_duplicate_seed():
    rc = runner.main(
        [
            "--run-root",
            "/tmp/online",
            "--seed",
            "41",
            "--seed",
            "42",
            "--imn-run-dir",
            "/tmp/imn",
            "--dry-run",
        ]
    )
    assert rc == 2


def test_cli_rejects_duplicate_imn_run_dir():
    rc = runner.main(
        [
            "--run-root",
            "/tmp/online",
            "--seed",
            "41",
            "--imn-run-dir",
            "/tmp/imn_a",
            "--imn-run-dir",
            "/tmp/imn_b",
            "--dry-run",
        ]
    )
    assert rc == 2


def test_cli_rejects_duplicate_equals_form():
    assert (
        runner.reject_duplicate_singleton_options(
            ["--seed=41", "--seed=42", "--run-root", "/tmp/a", "--imn-run-dir", "/tmp/i"]
        )
        is not None
    )
    assert (
        runner.reject_duplicate_singleton_options(
            ["--run-root=/tmp/a", "--run-root=/tmp/b", "--seed", "1", "--imn-run-dir", "/tmp/i"]
        )
        is not None
    )
    assert (
        runner.reject_duplicate_singleton_options(
            [
                "--imn-run-dir=/tmp/a",
                "--imn-run-dir=/tmp/b",
                "--seed",
                "1",
                "--run-root",
                "/tmp/r",
            ]
        )
        is not None
    )
    assert (
        runner.reject_duplicate_singleton_options(
            ["--run-root", "/tmp/a", "--seed", "1", "--imn-run-dir", "/tmp/i"]
        )
        is None
    )


def test_explicit_seed_passed_not_config_seed(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(
        tmp_path, name="seed_explicit", config_seed=999, data_dir=data_dir
    )
    executor = RecordingExecutor()
    rc, summary = runner.run_one(
        run_root=root,
        seed=41,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=tmp_path / "run_logs",
        dry_run=False,
        execute=executor,
    )
    assert rc == 0
    assert summary["seed"] == 41
    assert len(executor.calls) == 2
    for cmd, _ in executor.calls:
        assert cmd[cmd.index("--seed") + 1] == "41"
        assert "999" not in cmd


def test_urban_then_smolak_order_and_imn_traj_flags(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(tmp_path, name="order", config_seed=1, data_dir=data_dir)
    executor = RecordingExecutor()
    rc, _summary = runner.run_one(
        run_root=root,
        seed=42,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=tmp_path / "run_logs_order",
        dry_run=False,
        execute=executor,
    )
    assert rc == 0
    assert Path(executor.calls[0][0][1]).name == "run_urban_epr_for_generation_run.py"
    assert Path(executor.calls[1][0][1]).name == "run_smolak_for_generation_run.py"
    smolak = executor.calls[1][0]
    imn_abs = urban_runner.absolutize_without_follow(imn_run, base=_REPO)
    for city in CITIES:
        flag = runner.SMOLAK_TRAJ_FOLDER_FLAGS[city]
        assert smolak[smolak.index(flag) + 1] == str(imn_abs / city / "trajectories")


def _make_online_leaf_trajectories(run_root: Path) -> None:
    for jid in _expected_job_ids():
        traj_dir = runner.trajectory_dir_for_leaf_job_id(run_root, jid)
        traj_dir.mkdir(parents=True, exist_ok=True)
        (traj_dir / "user_1_trajectory.csv").write_text(
            "trajectory_id,lat,lon,time,day_date\n1,45.0,9.0,0,2007-04-01\n",
            encoding="utf-8",
        )


def test_preflight_failure_before_competitors(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(
        tmp_path, name="bad", config_seed=1, data_dir=data_dir, exit_code=1
    )
    executor = RecordingExecutor()
    log_dir = tmp_path / "run_logs_bad"
    rc, summary = runner.run_one(
        run_root=root,
        seed=7,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=log_dir,
        dry_run=False,
        execute=executor,
    )
    assert rc == 2
    assert summary["status"] == "preflight_failed"
    assert executor.calls == []
    on_disk = json.loads((log_dir / "run_summary.json").read_text())
    assert on_disk["status"] == "preflight_failed"
    assert on_disk["seed"] == 7


def test_allow_nonzero_generation_exit_when_leaf_trajs_exist(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(
        tmp_path, name="nonzero_ok", config_seed=1, data_dir=data_dir, exit_code=1
    )
    # Simulate Exp3 mix hard-fail: leaf missing from summary but trajs present.
    _write_completed_summary(
        root,
        exit_code=1,
        omit_job_id="exp3_relcal_zurich_shenzhen_to_milan__milan",
    )
    _make_online_leaf_trajectories(root)
    online = runner.assert_completed_online_run(
        root, allow_nonzero_generation_exit=True
    )
    assert online["exit_code"] == 1
    assert online["allow_nonzero_generation_exit"] is True

    executor = RecordingExecutor()
    log_dir = tmp_path / "run_logs_nonzero_ok"
    rc, summary = runner.run_one(
        run_root=root,
        seed=9,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=log_dir,
        dry_run=False,
        allow_nonzero_generation_exit=True,
        execute=executor,
    )
    assert rc == 0
    assert summary["status"] == "ok"
    assert len(executor.calls) == 2


def test_missing_imn_traj_fails_preflight(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path, omit_city="zurich")
    root = _fixture_root(tmp_path, name="miss", config_seed=1, data_dir=data_dir)
    rc, summary = runner.run_one(
        run_root=root,
        seed=8,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=tmp_path / "run_logs_miss",
        dry_run=False,
        execute=RecordingExecutor(),
    )
    assert rc == 2
    assert "Missing IMN-generation trajectories for zurich" in summary["error"]


def test_empty_imn_traj_fails_preflight(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path, empty_city="milan")
    root = _fixture_root(tmp_path, name="empty", config_seed=1, data_dir=data_dir)
    rc, summary = runner.run_one(
        run_root=root,
        seed=9,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=tmp_path / "run_logs_empty",
        dry_run=False,
        execute=RecordingExecutor(),
    )
    assert rc == 2
    assert "Empty IMN-generation trajectories for milan" in summary["error"]


def test_continue_after_urban_failure_truthful_status(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(tmp_path, name="cont", config_seed=1, data_dir=data_dir)
    executor = RecordingExecutor(fail_on=["urban_epr"])
    rc, summary = runner.run_one(
        run_root=root,
        seed=10,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=tmp_path / "run_logs_cont",
        dry_run=False,
        execute=executor,
    )
    assert rc == 1
    assert summary["status"] == "failed"
    assert summary["competitors"]["urban_epr"]["status"] == "failed"
    assert summary["competitors"]["smolak"]["status"] == "ok"
    assert len(executor.calls) == 2


def test_smolak_failure_truthful_status(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(tmp_path, name="smolak_fail", config_seed=1, data_dir=data_dir)
    executor = RecordingExecutor(fail_on=["smolak"])
    rc, summary = runner.run_one(
        run_root=root,
        seed=11,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=tmp_path / "run_logs_smolak_fail",
        dry_run=False,
        execute=executor,
    )
    assert rc == 1
    assert summary["status"] == "failed"
    assert summary["competitors"]["urban_epr"]["status"] == "ok"
    assert summary["competitors"]["smolak"]["status"] == "failed"


def test_dry_run_no_writes(tmp_path: Path, capsys):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(tmp_path, name="dry", config_seed=1, data_dir=data_dir)
    log_dir = tmp_path / "should_not_exist"
    rc, summary = runner.run_one(
        run_root=root,
        seed=41,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=log_dir,
        dry_run=True,
        execute=RecordingExecutor(),
    )
    assert rc == 0
    assert summary["status"] == "dry_run_ok"
    assert not log_dir.exists()
    out = capsys.readouterr().out
    assert "command[urban_epr]=" in out
    assert "command[smolak]=" in out
    assert "seed=41" in out
    assert "--traj-folder-milan" in out


def test_run_log_dir_collision_refused(tmp_path: Path):
    data_dir = tmp_path / "spatial"
    imn_run = _make_imn_run_dir(tmp_path)
    root = _fixture_root(tmp_path, name="collision", config_seed=1, data_dir=data_dir)
    log_dir = tmp_path / "existing_logs"
    log_dir.mkdir()
    (log_dir / "run_summary.json").write_text('{"status":"prior"}\n', encoding="utf-8")
    prior = (log_dir / "run_summary.json").read_text(encoding="utf-8")
    executor = RecordingExecutor()
    rc, summary = runner.run_one(
        run_root=root,
        seed=12,
        data_dir=data_dir,
        n_users=3,
        cities=list(CITIES),
        imn_run_dir=imn_run,
        run_log_dir=log_dir,
        dry_run=False,
        execute=executor,
    )
    assert rc == 2
    assert summary["status"] == "run_log_dir_refused"
    assert executor.calls == []
    assert (log_dir / "run_summary.json").read_text(encoding="utf-8") == prior
