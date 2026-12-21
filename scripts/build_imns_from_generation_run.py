#!/usr/bin/env python3
"""
Build IMNs from trajectories under a generation experiment run directory.

Processes in order:
  1. IMN-cloning outputs: exp1_local_mobility/<city>/synthetic_trajectories/
  2. IMN-cloning outputs: exp2_remote_mobility/<source>__<target>/synthetic_trajectories/
  3. IMN-cloning outputs: exp3_multi_source/<mix_id>/generation/synthetic_trajectories/
  4. Competitors: competitors/urban_epr/<city>/*.csv
  5. Competitors: competitors/smolak/<city>/*.csv

Our method CSVs are pre-segmented by trajectory_id (one routed leg per id).
Competitor CSVs use trajectory_id (or synthetic_user_id) as the user key; points
are trip-segmented with the standard trajectory_segmenter before build_imn.

Example:
  python3 scripts/build_imns_from_generation_run.py \\
    --run-root results/online_generation/<run_id> \\
    --generated-cells exp1/milan,exp1/zurich,exp1/shenzhen \\
    --generated-cells exp2/zurich__shenzhen,exp2/shenzhen__zurich

  python3 scripts/build_imns_from_generation_run.py \\
    --run-root results/online_generation/<run_id> --only imn_cloning --max-users 5 \\
    --generated-cells exp1/milan --dry-run
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "libs"))

from imn_generation import (  # noqa: E402
    agenda_converter,
    clear_tuples4json,
    trajectories_from_presegmented_points,
)
from individual_mobility_network import build_imn  # noqa: E402
from trajectory import Trajectory  # noqa: E402
from scripts.exp3_cells import iter_exp3_imn_build_jobs  # noqa: E402
from scripts.generated_imn_cells import (  # noqa: E402
    GeneratedCellSelectionError,
    add_generated_cells_argument,
    generated_cell_paths,
    resolve_generated_imn_jobs,
)
from scripts.generated_imn_time import (  # noqa: E402
    CLOCK_NAIVE_WALL_UTC,
    CLOCK_TARGET_LOCAL,
    city_timezone,
    target_city_for_generated_job,
    unix_seconds_for_clock,
)
from src.metrics.stay_comparison import discover_imn_trajectory_files  # noqa: E402

TRAJ_COLS = ("trajectory_id", "lat", "lon", "time", "day_date")
MIN_TRAJS_DEFAULT = 2


def _log(msg: str) -> None:
    print(msg, flush=True)


def _to_unix_seconds(
    df: pd.DataFrame,
    *,
    clock: str = CLOCK_NAIVE_WALL_UTC,
    city: str | None = None,
) -> pd.Series:
    """Convert trajectory clocks to Unix seconds.

    IMN-Cloning and competitor CSVs store ``day_date`` and ``time`` as the
    city's local civil clock. Those digits are localized with the city
    timezone, then stored as UTC Unix seconds.
    """
    return unix_seconds_for_clock(df, clock=clock, city=city)


def _normalize_traj_df(
    df: pd.DataFrame,
    *,
    clock: str = CLOCK_NAIVE_WALL_UTC,
    city: str | None = None,
) -> pd.DataFrame:
    if set(TRAJ_COLS).issubset(df.columns):
        out = df[list(TRAJ_COLS)].copy()
    elif {"synthetic_user_id", "timestamp", "lat", "lon"}.issubset(df.columns):
        dt = pd.to_datetime(df["timestamp"], errors="coerce")
        out = pd.DataFrame(
            {
                "trajectory_id": df["synthetic_user_id"],
                "lat": df["lat"].astype(float),
                "lon": df["lon"].astype(float),
                "time": (dt.dt.hour * 3600 + dt.dt.minute * 60 + dt.dt.second).astype(float),
                "day_date": dt.dt.date.astype(str),
            }
        )
    else:
        raise ValueError(f"Unrecognized trajectory columns: {list(df.columns)}")
    out["longitude"] = out["lon"].astype(float)
    out["latitude"] = out["lat"].astype(float)
    out["timestamp"] = _to_unix_seconds(out, clock=clock, city=city)
    return out.dropna(subset=["longitude", "latitude", "timestamp"])


def _uid_to_int(uid: Any, mapping: dict[Any, int]) -> int:
    if uid not in mapping:
        mapping[uid] = len(mapping) + 1
    return mapping[uid]


def trajectories_from_cell_jumps(user_df: pd.DataFrame, vehicle_uid: int, *, round_decimals: int = 5) -> dict:
    """
    UrbanEPR/Smolak-style hourly tracks: one trajectory per move between stay cells.
    Each trip is two points (origin cell at departure, destination cell at arrival).
    """
    u = user_df.sort_values(["day_date", "time"]).reset_index(drop=True)
    if len(u) < 2:
        return {}

    lat = np.round(u["latitude"].to_numpy(dtype=float), round_decimals)
    lon = np.round(u["longitude"].to_numpy(dtype=float), round_decimals)
    ts = u["timestamp"].to_numpy(dtype=float)

    seg_starts = [0]
    for i in range(1, len(u)):
        if lat[i] != lat[i - 1] or lon[i] != lon[i - 1]:
            seg_starts.append(i)
    if len(seg_starts) < 2:
        return {}

    trajs: dict = {}
    tid = 0
    for s in range(len(seg_starts) - 1):
        i_from = seg_starts[s + 1] - 1
        i_to = seg_starts[s + 1]
        if i_from < 0 or i_to >= len(u):
            continue
        t0, t1 = float(ts[i_from]), float(ts[i_to])
        if t1 < t0:
            t0, t1 = t1, t0
        if t1 == t0:
            t1 = t0 + 1.0
        obj = [
            [float(lon[i_from]), float(lat[i_from]), t0],
            [float(lon[i_to]), float(lat[i_to]), t1],
        ]
        trajs[tid] = Trajectory(
            id=tid,
            object=obj,
            vehicle=int(vehicle_uid),
            length=None,
            duration=float(t1 - t0),
            start_time=t0,
            end_time=t1,
        )
        tid += 1
    return trajs


def _write_imn_line(imn: dict, out_path: Path) -> None:
    line = json.dumps(clear_tuples4json(imn), default=agenda_converter) + "\n"
    with gzip.open(out_path, "ab") as fout:
        fout.write(line.encode("utf-8"))


def build_imns_from_user_dir(
    traj_dir: Path,
    output_gz: Path,
    *,
    min_trajs: int,
    max_users: int | None,
    skip_existing: bool,
    timezone_city: str,
) -> dict[str, str]:
    """Pre-segmented per-user CSVs (IMN-cloning synthetic_trajectories/)."""
    if skip_existing and output_gz.is_file():
        _log(f"[skip] exists: {output_gz}")
        return {"status": "skipped_exists"}

    files = discover_imn_trajectory_files(traj_dir)
    if not files:
        raise FileNotFoundError(f"No user_*_*_trajectory.csv under {traj_dir}")
    if max_users is not None:
        files = files[:max_users]

    tz = city_timezone(timezone_city)
    _log(f"  target_city={timezone_city} tz={tz} clock=target local civil → UTC")

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    if output_gz.exists():
        output_gz.unlink()

    uid_map: dict[Any, int] = {}
    statuses: dict[str, str] = {}
    ok = 0

    for i, (uid, path) in enumerate(files, start=1):
        df = _normalize_traj_df(
            pd.read_csv(path),
            clock=CLOCK_TARGET_LOCAL,
            city=timezone_city,
        )
        uid_int = _uid_to_int(uid, uid_map)
        trajs = trajectories_from_presegmented_points(df, uid_int, "trajectory_id")
        if len(trajs) <= min_trajs:
            statuses[str(uid)] = f"skipped ({len(trajs)} trajectories)"
            continue
        imn = build_imn({"uid": uid, "trajectories": trajs}, timezone=tz)
        if imn is None:
            statuses[str(uid)] = "failed"
            continue
        imn["uid"] = uid
        imn["uid_internal"] = uid_int
        _write_imn_line(imn, output_gz)
        statuses[str(uid)] = f"ok ({len(trajs)} trajectories)"
        ok += 1
        if i % 50 == 0 or i == len(files):
            _log(f"  … {i}/{len(files)} users, {ok} IMNs written")

    _log(f"  → {output_gz} ({ok} users)")
    return statuses


def competitor_city_from_csv(csv_path: Path) -> str:
    """City folder name for a competitor CSV under ``.../<city>/<file>.csv``."""
    city = csv_path.parent.name
    if not city:
        raise ValueError(f"Cannot infer competitor city from {csv_path}")
    return city


def build_imns_from_competitor_csv(
    csv_path: Path,
    output_gz: Path,
    *,
    user_column: str,
    min_trajs: int,
    max_users: int | None,
    skip_existing: bool,
    city: str | None = None,
) -> dict[str, str]:
    """One CSV per city; user_column groups rows (UrbanEPR/Smolak)."""
    if skip_existing and output_gz.is_file():
        _log(f"[skip] exists: {output_gz}")
        return {"status": "skipped_exists"}

    city = city or competitor_city_from_csv(csv_path)
    tz = city_timezone(city)
    _log(f"  city={city} tz={tz} clock=local civil → UTC")
    df = _normalize_traj_df(
        pd.read_csv(csv_path),
        clock=CLOCK_TARGET_LOCAL,
        city=city,
    )
    if user_column not in df.columns:
        raise ValueError(f"{csv_path}: missing column {user_column!r}")

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    if output_gz.exists():
        output_gz.unlink()

    uid_map: dict[Any, int] = {}
    statuses: dict[str, str] = {}
    ok = 0
    users = sorted(df[user_column].unique().tolist())
    if max_users is not None:
        users = users[:max_users]

    for i, uid in enumerate(users, start=1):
        user_df = df.loc[df[user_column] == uid]
        if len(user_df) < 2:
            statuses[str(uid)] = "skipped (<2 points)"
            continue
        uid_int = _uid_to_int(uid, uid_map)
        trajs = trajectories_from_cell_jumps(user_df, uid_int)
        if len(trajs) <= min_trajs:
            statuses[str(uid)] = f"skipped ({len(trajs)} trajectories)"
            continue
        imn = build_imn({"uid": uid, "trajectories": trajs}, timezone=tz)
        if imn is None:
            statuses[str(uid)] = "failed"
            continue
        imn["uid"] = uid
        imn["uid_internal"] = uid_int
        _write_imn_line(imn, output_gz)
        statuses[str(uid)] = f"ok ({len(trajs)} trajectories)"
        ok += 1
        if i % 50 == 0 or i == len(users):
            _log(f"  … {i}/{len(users)} users, {ok} IMNs written")

    _log(f"  → {output_gz} ({ok} users)")
    return statuses


def _out_root(run_root: Path, out_subdir: str) -> Path:
    return run_root / "imn_from_trajectories" / out_subdir


def _iter_imn_cloning_jobs(run_root: Path) -> Iterator[tuple[str, Path, Path]]:
    exp1 = run_root / "exp1_local_mobility"
    if exp1.is_dir():
        for city_dir in sorted(exp1.iterdir()):
            traj_dir = city_dir / "synthetic_trajectories"
            if traj_dir.is_dir():
                label = f"exp1/{city_dir.name}"
                _, out_dir = generated_cell_paths(
                    run_root, label, "imn_from_trajectories"
                )
                yield label, traj_dir, out_dir

    exp2 = run_root / "exp2_remote_mobility"
    if exp2.is_dir():
        for cell_dir in sorted(exp2.iterdir()):
            traj_dir = cell_dir / "synthetic_trajectories"
            if traj_dir.is_dir():
                label = f"exp2/{cell_dir.name}"
                _, out_dir = generated_cell_paths(
                    run_root, label, "imn_from_trajectories"
                )
                yield label, traj_dir, out_dir

    yield from iter_exp3_imn_build_jobs(run_root, output_root_name="imn_from_trajectories")


def _competitor_csv(city_dir: Path, pattern: str) -> Path | None:
    matches = sorted(city_dir.glob(pattern))
    return matches[0] if matches else None


def _iter_competitor_jobs(run_root: Path) -> Iterator[tuple[str, Path, Path, str]]:
    epr_root = run_root / "competitors" / "urban_epr"
    if epr_root.is_dir():
        for city_dir in sorted(epr_root.iterdir()):
            if not city_dir.is_dir():
                continue
            csv_path = _competitor_csv(city_dir, "urban_epr_*.csv")
            if csv_path is None:
                continue
            rel = Path("competitors") / "urban_epr" / city_dir.name
            yield f"urban_epr/{city_dir.name}", csv_path, _out_root(run_root, str(rel)), "trajectory_id"

    smolak_root = run_root / "competitors" / "smolak"
    if smolak_root.is_dir():
        for city_dir in sorted(smolak_root.iterdir()):
            if not city_dir.is_dir():
                continue
            csv_path = _competitor_csv(city_dir, "synthetic_3w_*.csv")
            if csv_path is None:
                continue
            rel = Path("competitors") / "smolak" / city_dir.name
            yield f"smolak/{city_dir.name}", csv_path, _out_root(run_root, str(rel)), "trajectory_id"


def collect_full_build_failures(summary: dict[str, Any]) -> list[str]:
    """Return human-readable failure strings for selected jobs in ``summary``."""
    failures: list[str] = []
    for label, job in (summary.get("jobs") or {}).items():
        if not isinstance(job, dict):
            failures.append(f"{label}: invalid job summary entry")
            continue
        if "error" in job:
            failures.append(f"{label}: {job['error']}")
            continue
        statuses = job.get("statuses") or {}
        if isinstance(statuses, dict) and statuses.get("status") == "skipped_exists":
            continue
        out_raw = job.get("output")
        out_path = Path(str(out_raw)) if out_raw else None
        if out_path is None or not out_path.is_file() or out_path.stat().st_size <= 0:
            failures.append(
                f"{label}: missing or empty output "
                f"{out_path if out_path is not None else '(none)'}"
            )
            continue
        if isinstance(statuses, dict) and "status" not in statuses:
            n_ok = sum(1 for s in statuses.values() if str(s).startswith("ok"))
            if n_ok == 0:
                failures.append(f"{label}: no IMNs written")
    return failures


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Generation run root (e.g. results/online_generation/<run_id>).",
    )
    p.add_argument(
        "--only",
        choices=("all", "imn_cloning", "competitors"),
        default="all",
        help="Process IMN-cloning jobs first, then competitors (default: all).",
    )
    add_generated_cells_argument(p)
    p.add_argument("--min-trajs", type=int, default=MIN_TRAJS_DEFAULT)
    p.add_argument("--max-users", type=int, default=None, help="Limit users per job (testing).")
    p.add_argument("--skip-existing", action="store_true", help="Skip if output .json.gz exists.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_root = args.run_root.resolve()
    if not run_root.is_dir():
        raise SystemExit(f"Run root not found: {run_root}")
    from src.config.runtime_config import apply_run_runtime_config

    apply_run_runtime_config(run_root)

    building_generated = args.only in ("all", "imn_cloning")
    try:
        requested_cells, generated_jobs = resolve_generated_imn_jobs(
            run_root,
            args.generated_cells,
            output_root_name="imn_from_trajectories",
            building_generated=building_generated,
            discover_jobs=lambda: _iter_imn_cloning_jobs(run_root),
        )
    except GeneratedCellSelectionError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    selected_cells = [label for label, _, _ in generated_jobs]

    summary: dict[str, Any] = {
        "run_root": str(run_root),
        "generated_cells_requested": requested_cells,
        "generated_cells_selected": selected_cells,
        "jobs": {},
    }
    t_all = time.perf_counter()

    if args.dry_run:
        _log("[dry-run] no IMNs will be built; cell output directories are not created")
        _log(f"[dry-run] generated_cells_requested={requested_cells}")
        _log(f"[dry-run] generated_cells_selected={selected_cells}")
        for label, traj_dir, out_dir in generated_jobs:
            _log(f"[dry-run] {label} input={traj_dir} output={out_dir / 'imns.json.gz'}")
        if args.only in ("all", "competitors"):
            for label, csv_path, out_dir, _user_col in _iter_competitor_jobs(run_root):
                _log(
                    f"[dry-run] competitor {label} input={csv_path} "
                    f"output={out_dir / 'imns.json.gz'}"
                )
        return 0

    if args.only in ("all", "imn_cloning"):
        _log("=== IMN-cloning (exp1 + exp2 + exp3) ===")
        for label, traj_dir, out_dir in generated_jobs:
            out_gz = out_dir / "imns.json.gz"
            _log(f"\n[{label}] {traj_dir}")
            t0 = time.perf_counter()
            try:
                statuses = build_imns_from_user_dir(
                    traj_dir,
                    out_gz,
                    min_trajs=args.min_trajs,
                    max_users=args.max_users,
                    skip_existing=args.skip_existing,
                    timezone_city=target_city_for_generated_job(label),
                )
                summary["jobs"][label] = {
                    "input": str(traj_dir),
                    "output": str(out_gz),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "statuses": statuses,
                }
            except Exception as e:
                _log(f"  ERROR: {e}")
                summary["jobs"][label] = {
                    "input": str(traj_dir),
                    "output": str(out_gz),
                    "error": str(e),
                }

    if args.only in ("all", "competitors"):
        _log("\n=== Competitors (urban_epr, smolak) ===")
        for label, csv_path, out_dir, user_col in _iter_competitor_jobs(run_root):
            out_gz = out_dir / "imns.json.gz"
            _log(f"\n[{label}] {csv_path.name}")
            t0 = time.perf_counter()
            try:
                statuses = build_imns_from_competitor_csv(
                    csv_path,
                    out_gz,
                    user_column=user_col,
                    min_trajs=args.min_trajs,
                    max_users=args.max_users,
                    skip_existing=args.skip_existing,
                    city=label.split("/", 1)[-1],
                )
                summary["jobs"][label] = {
                    "input": str(csv_path),
                    "output": str(out_gz),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "statuses": statuses,
                }
            except Exception as e:
                _log(f"  ERROR: {e}")
                summary["jobs"][label] = {
                    "input": str(csv_path),
                    "output": str(out_gz),
                    "error": str(e),
                }

    failures = collect_full_build_failures(summary)
    summary["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    summary["ok"] = len(failures) == 0
    summary["failures"] = failures

    summary_path = run_root / "imn_from_trajectories" / "build_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _log(f"\nDone in {summary['elapsed_s']}s. Summary: {summary_path}")
    if failures:
        _log(f"FAILED: {len(failures)} job(s)")
        for item in failures:
            _log(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
