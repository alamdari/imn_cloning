#!/usr/bin/env python3
"""Run UrbanEPR then Smolak for one completed online-generation run.

Requires exactly one ``--run-root``, one explicit ``--seed``, and one
``--imn-run-dir``. The supplied seed is passed through to both competitors
unchanged (never inferred from the online run). Smolak trajectory inputs
come from::

    <imn-run-dir>/<city>/trajectories/

not from legacy ``original_trajectories_dir`` paths in the online run config.

Competitor CSVs/sidecars stay under the online run root. This script only
writes a timestamped run summary and per-competitor logs under a separate
log directory.

Does not download GPW, overwrite competitor outputs, remove caches, create
symlinks, or write to stable ``data/`` aliases.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import yaml

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import run_smolak_for_generation_run as smolak_runner  # noqa: E402
import run_urban_epr_for_generation_run as urban_runner  # noqa: E402

URBAN_SCRIPT = _SCRIPTS / "run_urban_epr_for_generation_run.py"
SMOLAK_SCRIPT = _SCRIPTS / "run_smolak_for_generation_run.py"
COMPETITOR_ORDER: Tuple[str, ...] = ("urban_epr", "smolak")
SUCCESSFUL_LEAF_STATUSES: Set[str] = {"completed", "completed_with_user_drops"}
SMOLAK_TRAJ_FOLDER_FLAGS: Dict[str, str] = {
    "milan": "--traj-folder-milan",
    "zurich": "--traj-folder-zurich",
    "shenzhen": "--traj-folder-shenzhen",
}

ExecuteFn = Callable[[Sequence[str], Path], "subprocess.CompletedProcess[str]"]


class RunnerError(RuntimeError):
    """Preflight / configuration failure (no competitor started)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _utc_stamp_for_dirname() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_run_log_parent() -> Path:
    return _REPO / "logs" / "competitor_runs"


def run_root_slug(run_root: Path) -> str:
    parts = [p for p in run_root.parts[-2:] if p not in ("/", "")]
    if not parts:
        parts = [run_root.name or "run"]
    slug = "__".join(parts)
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in slug)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def allocate_run_log_dir(run_log_dir: Optional[Path]) -> Path:
    """Create a fresh log directory; refuse any existing path/symlink."""
    if run_log_dir is None:
        target = default_run_log_parent() / _utc_stamp_for_dirname()
    else:
        target = urban_runner.absolutize_without_follow(run_log_dir, base=_REPO)

    if target.exists() or target.is_symlink():
        kind = "symlink" if target.is_symlink() else "path"
        raise RunnerError(
            f"Refusing existing run log {kind}: {target}. "
            "Choose a new --run-log-dir (never overwrite prior logs)."
        )
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RunnerError(
            f"Refusing existing run log path (race/collision): {target}"
        ) from exc
    if target.is_symlink():
        raise RunnerError(f"Refusing symlink run log directory: {target}")
    return target


def load_run_summary(run_root: Path) -> Dict[str, Any]:
    path = run_root / "run_summary.json"
    if not path.is_file():
        raise RunnerError(f"Missing run_summary.json under {run_root}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RunnerError(f"Unreadable run_summary.json at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RunnerError(f"run_summary.json is not an object: {path}")
    return payload


def load_run_config(run_root: Path) -> Dict[str, Any]:
    for name in ("resolved_config.yaml", "source_config.yaml"):
        path = run_root / name
        if not path.is_file():
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            raise RunnerError(f"Failed reading {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise RunnerError(f"Config is not a mapping: {path}")
        return raw
    raise RunnerError(
        f"Missing resolved_config.yaml / source_config.yaml under {run_root}"
    )


def resolve_active_cohort_keys(config: Dict[str, Any]) -> List[str]:
    effective = config.get("cohort_keys_runnable_effective")
    if isinstance(effective, list) and effective:
        return [str(k) for k in effective]

    wanted = list((config.get("cohort") or {}).get("dataset_keys") or [])
    datasets = config.get("datasets") or {}
    if not isinstance(datasets, dict):
        datasets = {}
    keys: List[str] = []
    for key in wanted:
        entry = datasets.get(key)
        if not isinstance(entry, dict):
            continue
        if not entry.get("enabled", True):
            continue
        keys.append(str(key))
    if keys:
        return keys

    for key in ("milan", "zurich", "shenzhen"):
        entry = datasets.get(key)
        if isinstance(entry, dict) and entry.get("enabled", True):
            keys.append(key)
    return keys


def expected_active_leaf_job_ids(config: Dict[str, Any]) -> List[str]:
    """Derive Exp1–Exp3 job_ids matching ``run_generation_experiments``."""
    cohort = resolve_active_cohort_keys(config)
    if not cohort:
        raise RunnerError(
            "Could not derive active cohort keys from run config "
            "(need cohort_keys_runnable_effective or cohort.dataset_keys)."
        )

    expected: List[str] = []
    exp1 = config.get("experiment_1_local") or {}
    if bool(exp1.get("enabled", False)):
        for city in cohort:
            expected.append(f"exp1_{city}__{city}")

    exp2 = config.get("experiment_2_remote") or {}
    if bool(exp2.get("enabled", False)):
        for src in cohort:
            for tgt in cohort:
                if src == tgt:
                    continue
                expected.append(f"exp2_{src}__{tgt}")

    exp3 = config.get("experiment_3_multi_source") or {}
    if bool(exp3.get("enabled", False)):
        for mix in exp3.get("mixes") or []:
            if not isinstance(mix, dict):
                continue
            if not mix.get("enabled", True):
                continue
            mix_id = mix.get("id")
            target = mix.get("target_city")
            if not mix_id or not target:
                raise RunnerError(
                    f"Exp3 mix missing id/target_city in run config: {mix!r}"
                )
            expected.append(f"exp3_{mix_id}__{target}")

    if not expected:
        raise RunnerError(
            "No active Exp1–Exp3 leaves in run config "
            "(all experiment_* blocks disabled?)."
        )
    return expected


def trajectory_dir_for_leaf_job_id(run_root: Path, job_id: str) -> Path:
    """Map an Exp1–Exp3 leaf job_id to its synthetic_trajectories directory."""
    root = Path(run_root)
    jid = str(job_id)
    if jid.startswith("exp1_") and "__" in jid:
        city = jid.split("__", 1)[1]
        return root / "exp1_local_mobility" / city / "synthetic_trajectories"
    if jid.startswith("exp2_") and "__" in jid:
        cell = jid[len("exp2_") :]
        return root / "exp2_remote_mobility" / cell / "synthetic_trajectories"
    if jid.startswith("exp3_") and "__" in jid:
        # exp3_<mix_id>__<target>
        body = jid[len("exp3_") :]
        mix_id, _target = body.rsplit("__", 1)
        return (
            root
            / "exp3_multi_source"
            / mix_id
            / "generation"
            / "synthetic_trajectories"
        )
    raise RunnerError(f"Unrecognized leaf job_id for trajectory lookup: {job_id!r}")


def leaf_has_usable_trajectories(run_root: Path, job_id: str) -> bool:
    traj_dir = trajectory_dir_for_leaf_job_id(run_root, job_id)
    if not traj_dir.is_dir():
        return False
    return any(traj_dir.glob("*.csv"))


def assert_completed_online_run(
    run_root: Path,
    *,
    allow_nonzero_generation_exit: bool = False,
) -> Dict[str, Any]:
    """Validate online-run completion independently of competitor seed selection.

    By default requires ``exit_code==0`` and no failed mixes/leaves.

    With ``allow_nonzero_generation_exit=True``, nonzero generation exit and
    failed/missing leaves are accepted only when each affected leaf still has
    a usable ``synthetic_trajectories/`` CSV directory on disk. This covers
    the known Exp3 calendar hard-fail that still writes trajectories.
    """
    if not run_root.is_dir():
        raise RunnerError(f"--run-root is not a directory: {run_root}")

    config = load_run_config(run_root)
    expected_ids = expected_active_leaf_job_ids(config)
    expected_set = set(expected_ids)
    if len(expected_set) != len(expected_ids):
        raise RunnerError(
            f"{run_root}: run config produces duplicate expected leaf ids: "
            f"{expected_ids}"
        )

    summary = load_run_summary(run_root)

    exit_code = summary.get("exit_code")
    if exit_code is None:
        raise RunnerError(f"{run_root}: run_summary.json missing exit_code")
    try:
        exit_i = int(exit_code)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            f"{run_root}: run_summary.json exit_code is not an int: {exit_code!r}"
        ) from exc
    if exit_i != 0 and not allow_nonzero_generation_exit:
        raise RunnerError(
            f"{run_root}: online generation exit_code={exit_i} (required 0)"
        )

    n_failed = summary.get("n_failed_jobs_or_mixes")
    if n_failed is None:
        raise RunnerError(
            f"{run_root}: run_summary.json missing n_failed_jobs_or_mixes"
        )
    try:
        n_failed_i = int(n_failed)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            f"{run_root}: n_failed_jobs_or_mixes is not an int: {n_failed!r}"
        ) from exc
    if n_failed_i != 0 and not allow_nonzero_generation_exit:
        failed_ids = summary.get("failed_job_or_mix_ids") or []
        raise RunnerError(
            f"{run_root}: online run has {n_failed_i} failed job(s)/mix(es): "
            f"{failed_ids}"
        )

    jobs = summary.get("jobs")
    if not isinstance(jobs, list):
        raise RunnerError(f"{run_root}: run_summary.json missing jobs list")

    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for job in jobs:
        if not isinstance(job, dict):
            raise RunnerError(f"{run_root}: run_summary jobs entry is not an object")
        jid = job.get("job_id")
        if not jid:
            raise RunnerError(f"{run_root}: run_summary job missing job_id: {job!r}")
        by_id.setdefault(str(jid), []).append(job)

    duplicates = sorted(jid for jid, rows in by_id.items() if len(rows) > 1)
    if duplicates:
        raise RunnerError(
            f"{run_root}: duplicate job_id(s) in run_summary.json: {duplicates}"
        )

    missing = sorted(expected_set - set(by_id))
    if missing and not allow_nonzero_generation_exit:
        raise RunnerError(
            f"{run_root}: run_summary.json missing expected leaf job_id(s): "
            f"{missing}"
        )

    failed_expected: List[str] = []
    bad_status: List[str] = []
    n_ok = 0
    n_drops = 0
    for jid in expected_ids:
        if jid not in by_id:
            continue
        status = by_id[jid][0].get("status")
        if status == "failed":
            failed_expected.append(jid)
        elif status == "completed":
            n_ok += 1
        elif status == "completed_with_user_drops":
            n_drops += 1
        else:
            bad_status.append(f"{jid}:{status!r}")

    if failed_expected and not allow_nonzero_generation_exit:
        raise RunnerError(
            f"{run_root}: expected leaf job(s) failed: {failed_expected}"
        )
    if bad_status:
        raise RunnerError(
            f"{run_root}: expected leaf job(s) have non-success status: "
            f"{bad_status} (allowed: {sorted(SUCCESSFUL_LEAF_STATUSES)})"
        )

    try:
        reported_ok = int(summary.get("n_completed") or 0)
        reported_drops = int(summary.get("n_completed_with_user_drops") or 0)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            f"{run_root}: invalid n_completed / n_completed_with_user_drops"
        ) from exc

    n_jobs_recorded = summary.get("n_jobs_recorded")
    if n_jobs_recorded is None:
        raise RunnerError(f"{run_root}: run_summary.json missing n_jobs_recorded")
    try:
        n_jobs_recorded_i = int(n_jobs_recorded)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            f"{run_root}: n_jobs_recorded is not an int: {n_jobs_recorded!r}"
        ) from exc

    if allow_nonzero_generation_exit:
        # Competitors only need the online run root + usable leaf trajectories.
        # Accept nonzero exit / incomplete summary when every expected leaf has
        # CSVs on disk (covers Exp3 calendar hard-fails that still wrote trajs).
        traj_gaps = [
            jid
            for jid in expected_ids
            if not leaf_has_usable_trajectories(run_root, jid)
        ]
        if traj_gaps:
            raise RunnerError(
                f"{run_root}: allow-nonzero-generation-exit requires usable "
                f"synthetic_trajectories for every expected leaf; missing "
                f"for: {traj_gaps}"
            )
    else:
        unexpected = sorted(set(by_id) - expected_set)
        if unexpected:
            raise RunnerError(
                f"{run_root}: run_summary.json has unexpected job_id(s) not in "
                f"expected active leaves: {unexpected}"
            )
        if set(by_id) != expected_set:
            raise RunnerError(
                f"{run_root}: run_summary job_id set does not exactly match "
                f"expected active leaves"
            )

        observed_success = n_ok + n_drops
        if observed_success != len(expected_ids):
            raise RunnerError(
                f"{run_root}: internal inconsistency counting successful expected "
                f"leaves ({observed_success} != {len(expected_ids)})"
            )

        if reported_ok != n_ok or reported_drops != n_drops:
            raise RunnerError(
                f"{run_root}: run_summary header counts "
                f"(n_completed={reported_ok}, n_completed_with_user_drops="
                f"{reported_drops}) do not exactly match expected-leaf statuses "
                f"(completed={n_ok}, completed_with_user_drops={n_drops})"
            )

        if n_jobs_recorded_i != len(expected_ids) or n_jobs_recorded_i != len(jobs):
            raise RunnerError(
                f"{run_root}: n_jobs_recorded={n_jobs_recorded_i} is inconsistent "
                f"with expected leaves ({len(expected_ids)}) / jobs list "
                f"({len(jobs)})"
            )

    return {
        "run_root": str(run_root),
        "exit_code": exit_i,
        "n_completed": reported_ok,
        "n_completed_with_user_drops": reported_drops,
        "n_failed_jobs_or_mixes": n_failed_i,
        "n_jobs_recorded": n_jobs_recorded_i,
        "expected_leaf_job_ids": list(expected_ids),
        "n_expected_leaves": len(expected_ids),
        "n_expected_completed": n_ok,
        "n_expected_completed_with_user_drops": n_drops,
        "allow_nonzero_generation_exit": bool(allow_nonzero_generation_exit),
    }


def imn_city_trajectories_dir(imn_run_dir: Path, public_city: str) -> Path:
    city = urban_runner.adapter.public_city_label(public_city)
    return imn_run_dir / city / "trajectories"


def resolve_imn_traj_folders(
    imn_run_dir: Path, cities: Sequence[str]
) -> Dict[str, Path]:
    imn_root = urban_runner.absolutize_without_follow(imn_run_dir, base=_REPO)
    if not imn_root.is_dir():
        raise RunnerError(f"--imn-run-dir is not a directory: {imn_root}")
    if imn_root.is_symlink():
        raise RunnerError(f"Refusing symlink --imn-run-dir: {imn_root}")

    folders: Dict[str, Path] = {}
    for raw_city in cities:
        city = urban_runner.adapter.public_city_label(raw_city)
        traj_dir = imn_city_trajectories_dir(imn_root, city)
        if not traj_dir.is_dir():
            raise RunnerError(
                f"Missing IMN-generation trajectories for {city}: {traj_dir}"
            )
        json_count = sum(1 for p in traj_dir.iterdir() if p.suffix == ".json")
        if json_count <= 0:
            raise RunnerError(
                f"Empty IMN-generation trajectories for {city} "
                f"(no .json files): {traj_dir}"
            )
        folders[city] = traj_dir
    return folders


def build_urban_command(
    *,
    run_root: Path,
    seed: int,
    n_users: int,
    data_dir: Path,
    cities: Sequence[str],
) -> List[str]:
    return [
        sys.executable,
        str(URBAN_SCRIPT),
        "--run-root",
        str(run_root),
        "--seed",
        str(int(seed)),
        "--n-users",
        str(int(n_users)),
        "--data-dir",
        str(data_dir),
        "--cities",
        ",".join(cities),
    ]


def build_smolak_command(
    *,
    run_root: Path,
    seed: int,
    n_users: int,
    cities: Sequence[str],
    traj_folders: Dict[str, Path],
) -> List[str]:
    cmd = [
        sys.executable,
        str(SMOLAK_SCRIPT),
        "--run-root",
        str(run_root),
        "--seed",
        str(int(seed)),
        "--n-users",
        str(int(n_users)),
        "--cities",
        ",".join(cities),
    ]
    for city in cities:
        flag = SMOLAK_TRAJ_FOLDER_FLAGS.get(city)
        if flag:
            cmd.extend([flag, str(traj_folders[city])])
        else:
            cmd.extend(["--traj-folder", f"{city}={traj_folders[city]}"])
    return cmd


def default_execute(
    cmd: Sequence[str], log_path: Path
) -> subprocess.CompletedProcess[str]:
    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write(f"# cmd: {' '.join(cmd)}\n")
        log_f.write(f"# started_at_utc: {_utc_now()}\n")
        log_f.flush()
        proc = subprocess.run(
            list(cmd),
            cwd=str(_REPO),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log_f.write(f"\n# finished_at_utc: {_utc_now()}\n")
        log_f.write(f"# returncode: {proc.returncode}\n")
    return subprocess.CompletedProcess(
        args=list(cmd), returncode=int(proc.returncode), stdout="", stderr=""
    )


def preflight(
    *,
    run_root: Path,
    seed: int,
    data_dir: Path,
    n_users: int,
    cities: Sequence[str],
    imn_run_dir: Path,
    allow_nonzero_generation_exit: bool = False,
) -> Dict[str, Any]:
    """Validate online completion + UrbanEPR/Smolak inputs; no writes.

    Uses the caller-supplied ``seed`` directly (does not read/replace seed from
    the online run config or summary).
    """
    root = urban_runner.absolutize_without_follow(run_root, base=_REPO)
    urban_runner.assert_no_symlink_path_components(root, what="--run-root")
    online = assert_completed_online_run(
        root,
        allow_nonzero_generation_exit=allow_nonzero_generation_exit,
    )
    traj_folders = resolve_imn_traj_folders(imn_run_dir, cities)
    urban_reports = urban_runner.preflight_all(
        run_root=root,
        data_dir=data_dir,
        cities=cities,
        allow_existing=False,
        n_users=int(n_users),
    )
    smolak_reports = smolak_runner.preflight_all(
        run_root=root,
        cities=cities,
        datasets={},
        allow_existing=False,
        n_users=int(n_users),
        traj_overrides=traj_folders,
    )
    seed_i = int(seed)
    return {
        "run_root": str(root),
        "seed": seed_i,
        "online_summary": online,
        "urban_epr_preflight": urban_reports,
        "smolak_preflight": smolak_reports,
        "smolak_traj_folders": {c: str(traj_folders[c]) for c in cities},
        "commands": {
            "urban_epr": build_urban_command(
                run_root=root,
                seed=seed_i,
                n_users=n_users,
                data_dir=data_dir,
                cities=cities,
            ),
            "smolak": build_smolak_command(
                run_root=root,
                seed=seed_i,
                n_users=n_users,
                cities=cities,
                traj_folders=traj_folders,
            ),
        },
    }


def _persist_summary(summary: Dict[str, Any], summary_path: Optional[Path]) -> None:
    if summary_path is None:
        return
    atomic_write_json(summary_path, summary)


def run_one(
    *,
    run_root: Path,
    seed: int,
    data_dir: Path,
    n_users: int,
    cities: Sequence[str],
    imn_run_dir: Path,
    run_log_dir: Optional[Path],
    dry_run: bool,
    allow_nonzero_generation_exit: bool = False,
    execute: Optional[ExecuteFn] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Preflight one run, then UrbanEPR→Smolak. Returns (exit_code, summary)."""
    execute_fn = execute or default_execute
    started = _utc_now()
    seed_i = int(seed)
    imn_abs = urban_runner.absolutize_without_follow(imn_run_dir, base=_REPO)
    summary: Dict[str, Any] = {
        "started_at_utc": started,
        "dry_run": bool(dry_run),
        "python": sys.executable,
        "repo": str(_REPO),
        "n_users": int(n_users),
        "cities": list(cities),
        "data_dir": str(data_dir),
        "imn_run_dir": str(imn_abs),
        "seed": seed_i,
        "allow_nonzero_generation_exit": bool(allow_nonzero_generation_exit),
        "competitor_order": list(COMPETITOR_ORDER),
        "competitors": {},
        "failures": [],
        "status": "pending",
        "exit_code": None,
        "run_log_dir": None,
        "summary_path": None,
    }
    summary_path: Optional[Path] = None
    allocated_log_dir: Optional[Path] = None

    if not dry_run:
        try:
            allocated_log_dir = allocate_run_log_dir(run_log_dir)
            summary_path = allocated_log_dir / "run_summary.json"
            summary["run_log_dir"] = str(allocated_log_dir)
            summary["summary_path"] = str(summary_path)
            summary["status"] = "allocated"
            _persist_summary(summary, summary_path)
        except RunnerError as exc:
            summary["status"] = "run_log_dir_refused"
            summary["exit_code"] = 2
            summary["error"] = str(exc)
            summary["finished_at_utc"] = _utc_now()
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2, summary

    try:
        report = preflight(
            run_root=run_root,
            seed=seed_i,
            data_dir=data_dir,
            n_users=n_users,
            cities=cities,
            imn_run_dir=imn_abs,
            allow_nonzero_generation_exit=allow_nonzero_generation_exit,
        )
    except (RunnerError, urban_runner.RunnerError, smolak_runner.RunnerError) as exc:
        summary["status"] = "preflight_failed"
        summary["exit_code"] = 2
        summary["error"] = str(exc)
        summary["finished_at_utc"] = _utc_now()
        _persist_summary(summary, summary_path)
        print(f"ERROR: {exc}", file=sys.stderr)
        if summary_path is not None:
            print(f"Wrote preflight-failure summary: {summary_path}", flush=True)
        return 2, summary

    summary["run_root"] = report["run_root"]
    summary["online_summary"] = report["online_summary"]
    summary["smolak_traj_folders"] = report["smolak_traj_folders"]
    summary["seed"] = seed_i  # explicit; never overwritten by online-run metadata

    print(f"run_root={report['run_root']}")
    print(f"seed={seed_i}")
    print(f"imn_run_dir={imn_abs}")
    for city, traj in report["smolak_traj_folders"].items():
        print(f"smolak_traj[{city}]={traj}")
    for name in COMPETITOR_ORDER:
        print(f"command[{name}]= {' '.join(report['commands'][name])}")

    if dry_run:
        summary["status"] = "dry_run_ok"
        summary["exit_code"] = 0
        summary["finished_at_utc"] = _utc_now()
        summary["run_log_dir"] = None
        summary["summary_path"] = None
        print("dry-run: OK (no files or directories created; competitors not executed)")
        return 0, summary

    assert allocated_log_dir is not None and summary_path is not None
    summary["status"] = "running"
    summary["exit_code"] = None
    _persist_summary(summary, summary_path)
    print(f"Wrote initial run summary: {summary_path}", flush=True)

    failures: List[str] = []
    slug = run_root_slug(Path(report["run_root"]))
    for name in COMPETITOR_ORDER:
        cmd = report["commands"][name]
        log_path = allocated_log_dir / f"{slug}__{name}.log"
        if log_path.exists() or log_path.is_symlink():
            step = {
                "competitor": name,
                "command": list(cmd),
                "log_path": str(log_path),
                "status": "failed",
                "error": f"Refusing existing competitor log path: {log_path}",
                "finished_at_utc": _utc_now(),
            }
            summary["competitors"][name] = step
            failures.append(step["error"])
            _persist_summary(summary, summary_path)
            print(f"ERROR: {step['error']}", file=sys.stderr, flush=True)
            continue

        step = {
            "competitor": name,
            "command": list(cmd),
            "log_path": str(log_path),
            "started_at_utc": _utc_now(),
            "status": "running",
        }
        summary["competitors"][name] = step
        _persist_summary(summary, summary_path)
        print(
            f"[{_utc_now()}] RUN {name} run_root={report['run_root']} seed={seed_i}",
            flush=True,
        )
        try:
            proc = execute_fn(cmd, log_path)
            rc = int(proc.returncode)
            step["returncode"] = rc
            step["finished_at_utc"] = _utc_now()
            if rc == 0:
                step["status"] = "ok"
                print(
                    f"[{_utc_now()}] OK {name} run_root={report['run_root']}",
                    flush=True,
                )
            else:
                step["status"] = "failed"
                msg = (
                    f"{report['run_root']} {name}: returncode={rc} "
                    f"(log={log_path})"
                )
                failures.append(msg)
                print(f"ERROR: {msg}", file=sys.stderr, flush=True)
        except Exception as exc:  # noqa: BLE001
            step["returncode"] = None
            step["status"] = "failed"
            step["error"] = f"{type(exc).__name__}: {exc}"
            step["finished_at_utc"] = _utc_now()
            step["traceback"] = traceback.format_exc()
            msg = f"{report['run_root']} {name}: {step['error']} (log={log_path})"
            failures.append(msg)
            print(f"ERROR: {msg}", file=sys.stderr, flush=True)
            try:
                if not log_path.exists():
                    log_path.write_text(
                        step.get("traceback") or step["error"] + "\n",
                        encoding="utf-8",
                    )
            except OSError:
                pass
        _persist_summary(summary, summary_path)

    summary["failures"] = failures
    summary["finished_at_utc"] = _utc_now()
    if failures:
        summary["status"] = "failed"
        summary["exit_code"] = 1
    else:
        summary["status"] = "ok"
        summary["exit_code"] = 0
    _persist_summary(summary, summary_path)
    print(f"Wrote final run summary: {summary_path}", flush=True)
    if failures:
        print(
            f"Runner finished with {len(failures)} failure(s); status=failed",
            file=sys.stderr,
        )
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
    else:
        print("Runner finished OK (UrbanEPR then Smolak).")
    return int(summary["exit_code"]), summary


def _option_occurrences(argv: Sequence[str], option: str) -> int:
    """Count ``--opt`` / ``--opt=value`` appearances in *argv*."""
    prefix = option + "="
    return sum(1 for a in argv if a == option or a.startswith(prefix))


def reject_duplicate_singleton_options(argv: Sequence[str]) -> Optional[str]:
    """Return an error message if a singleton option appears more than once."""
    for option in ("--run-root", "--seed", "--imn-run-dir"):
        n = _option_occurrences(argv, option)
        if n > 1:
            return f"{option} must be supplied exactly once (got {n})"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    dup_err = reject_duplicate_singleton_options(raw_argv)
    if dup_err is not None:
        print(f"ERROR: {dup_err}", file=sys.stderr)
        return 2

    parser = argparse.ArgumentParser(
        description=(
            "Run UrbanEPR then Smolak for one completed online-generation "
            "--run-root with an explicit --seed."
        )
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Completed online-generation run directory (exactly one).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help=(
            "Explicit seed passed to UrbanEPR and Smolak (not inferred from "
            "the online run)."
        ),
    )
    parser.add_argument(
        "--imn-run-dir",
        type=Path,
        required=True,
        help=(
            "IMN-generation run directory whose "
            "<city>/trajectories/ folders supply Smolak inputs."
        ),
    )
    parser.add_argument(
        "--n-users",
        type=int,
        default=urban_runner.adapter.DEFAULT_N_USERS,
        help=(
            "Users per city for both competitors "
            f"(default: {urban_runner.adapter.DEFAULT_N_USERS})."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=urban_runner.DEFAULT_DATA_DIR,
        help=f"GPW / spatial data dir for UrbanEPR (default: {urban_runner.DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--cities",
        type=str,
        default=",".join(urban_runner.PUBLIC_CITIES),
        help="Comma-separated public city labels (default: milan,zurich,shenzhen).",
    )
    parser.add_argument(
        "--run-log-dir",
        type=Path,
        default=None,
        help=(
            "Fresh directory for run_summary.json and per-competitor logs. "
            "Must not already exist. Default: "
            "logs/competitor_runs/<utc_timestamp>/ under the repo. "
            "Not used (and not created) with --dry-run."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preflight and print the exact UrbanEPR then Smolak commands; "
            "do not create files/directories or run competitors."
        ),
    )
    parser.add_argument(
        "--allow-nonzero-generation-exit",
        action="store_true",
        help=(
            "Allow online runs whose run_summary exit_code is nonzero, as long "
            "as every expected Exp1–Exp3 leaf still has usable "
            "synthetic_trajectories CSVs. Needed for the known Exp3 "
            "relcal_zurich_shenzhen_to_milan calendar hard-fail."
        ),
    )
    args = parser.parse_args(raw_argv)

    from src.config.runtime_config import apply_run_runtime_config

    apply_run_runtime_config(Path(args.run_root))
    cities = [c.strip() for c in str(args.cities).split(",") if c.strip()]
    if not cities:
        print("ERROR: --cities resolved to an empty list", file=sys.stderr)
        return 2
    for city in cities:
        if not urban_runner.adapter.is_supported_public_city(city):
            print(
                f"ERROR: unsupported city {city!r}; expected one of "
                f"{list(urban_runner.adapter.supported_public_cities())}",
                file=sys.stderr,
            )
            return 2
    cities = [urban_runner.adapter.public_city_label(c) for c in cities]

    data_dir = args.data_dir.expanduser()
    if not data_dir.is_absolute():
        data_dir = (_REPO / data_dir).resolve()
    else:
        data_dir = data_dir.resolve()

    rc, _summary = run_one(
        run_root=args.run_root,
        seed=int(args.seed),
        data_dir=data_dir,
        n_users=int(args.n_users),
        cities=cities,
        imn_run_dir=args.imn_run_dir,
        run_log_dir=args.run_log_dir,
        dry_run=bool(args.dry_run),
        allow_nonzero_generation_exit=bool(args.allow_nonzero_generation_exit),
    )
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
