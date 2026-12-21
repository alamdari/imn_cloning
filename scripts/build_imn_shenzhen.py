#!/usr/bin/env python3
"""Build Shenzhen public both-OD min20 dataset (IMN; POI optional / separate).

Standalone Shenzhen dataset builder: raw validation, both-OD bbox selection,
min-trips eligibility, and IMN orchestration live in this script. Shared IMN
algorithms remain in ``imn_generation.py`` helpers and ``libs/`` (``build_imn``).

Steps:
  1) Filter Attachment1: both OD inside CITY_CONFIGS[\"shenzhen20km\"] study bbox
     (bbox key unchanged); keep users with ≥20 retained trips.
  2) Report actual selection counts (no fixed expected-cohort blockers).
  3) Build IMNs in memory from filtered trip rows (shared trajectories_from_trip_rows
     + build_imn + serialization; no imn_generation.py subprocess).
  4) Optionally POI-label with add_poi_to_imns.py (default: skip; run separately).
  5) Write validation report under reports/shenzhen_imn_build/
     (includes timing_summary.json; imn_build = in-process wall time).

Default final paths (public dataset label: shenzhen):
  data/shenzhen_imn.json.gz
  data/shenzhen_trajectories/
  data/shenzhen_imn_poi.json.gz (only with --run-poi)

Optional filtered trip export (not required for the build):
  --write-filtered-csv → data/shenzhen_filtered_trips.csv

POI labelling timing: prefer separate ``add_poi_to_imns.py --timing-json
reports/shenzhen_imn_build/poi_timing.json`` (still pass ``--city shenzhen20km``
for the study bbox).

Does not run generation or quality measures.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "libs") not in sys.path:
    sys.path.insert(0, str(_REPO / "libs"))

from imn_generation import (  # noqa: E402
    TRIP_TABLE_COLS,
    _validate_coordinate_ranges,
    _validate_datetime_column,
    _validate_finite_numeric_column,
    _validate_integer_user_ids,
    agenda_converter,
    clear_tuples4json,
    trajectories_from_trip_rows,
)
from individual_mobility_network import build_imn  # noqa: E402
from scripts.dataset_prep_timing import write_timing_summary  # noqa: E402
from src.config.cities import CITY_CONFIGS, city_bbox_lonlat, get_city_bbox  # noqa: E402

SHENZHEN_INPUT_TIMEZONE = CITY_CONFIGS["shenzhen"]["timezone"]

DEFAULT_MIN_TRIPS = 20
MIN_TRAJS_FOR_IMN = 2  # same skip threshold as imn_generation.py CLI

PROTECTED = [
    # Legacy full pool (renamed; do not overwrite)
    _REPO / "data" / "shenzhen_imn_legacy_full_pool.json.gz",
    _REPO / "data" / "shenzhen_imn_pois_legacy_full_pool.json.gz",
    # Legacy top-1000 quality extracts (not final paper dataset)
    _REPO / "data" / "shenzhen_imn_top1000_quality_r20km.json.gz",
    _REPO / "data" / "shenzhen_imn_top1000_quality.json.gz",
    _REPO / "data" / "shenzhen_imn_top1000_quality_r20km_pois_v2.json.gz",
    _REPO / "data" / "Attachment1-szdata_202405.csv",
]

REQUIRED_RAW_COLS = ("ObjectID",) + TRIP_TABLE_COLS


def _rel(path: Path) -> str:
    """Repo-relative path when possible; otherwise absolute (supports paths outside repo)."""
    try:
        return str(path.resolve().relative_to(_REPO))
    except ValueError:
        return str(path.resolve())


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def _assert_not_protected(path: Path) -> None:
    rp = path.resolve()
    for p in PROTECTED:
        if p.resolve() == rp:
            raise SystemExit(f"Refusing to write protected paper path: {path}")


def _assert_safe_output_paths(
    raw_csv: Path, outputs: List[Tuple[str, Path]]
) -> None:
    """Refuse outputs that collide with --raw-csv or with each other (even with --overwrite)."""
    raw_res = raw_csv.resolve()
    seen: Dict[Path, str] = {}
    for label, path in outputs:
        res = path.resolve()
        if res == raw_res:
            raise SystemExit(
                f"Refusing to use {label}={path} because it resolves to the same "
                f"path as --raw-csv ({raw_csv}). This is blocked even with --overwrite."
            )
        if res in seen:
            raise SystemExit(
                f"Refusing colliding output paths: {label}={path} and "
                f"{seen[res]} resolve to the same location ({res})."
            )
        seen[res] = label


def _validate_raw_trip_values(df: pd.DataFrame) -> None:
    """Reject missing/invalid ObjectID, coordinates, and timestamps before selection."""
    user_col = "ObjectID"
    _validate_integer_user_ids(df, user_col)
    for field in ("StartLon", "StartLat", "StopLon", "StopLat"):
        _validate_finite_numeric_column(df, field, user_col, label="coordinate")
    _validate_coordinate_ranges(
        df,
        lon_fields=("StartLon", "StopLon"),
        lat_fields=("StartLat", "StopLat"),
        user_col=user_col,
    )
    _validate_datetime_column(df, "StartTime", user_col)
    _validate_datetime_column(df, "StopTime", user_col)


def filter_raw(
    raw_csv: Path,
    bbox_latlon: Tuple[float, float, float, float],
    *,
    min_trips: int = DEFAULT_MIN_TRIPS,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int], float, float]:
    """Validate raw values, filter both-OD bbox trips, apply min-trips eligibility."""
    min_lat, min_lon, max_lat, max_lon = bbox_latlon
    t0 = time.perf_counter()
    raw_full = pd.read_csv(raw_csv)
    load_raw_s = time.perf_counter() - t0

    missing = [c for c in REQUIRED_RAW_COLS if c not in raw_full.columns]
    if missing:
        raise SystemExit(
            f"Malformed raw CSV {raw_csv}: missing columns {missing}; "
            f"required: {REQUIRED_RAW_COLS}"
        )

    # Validate before selection so eligibility counts match rows later built into IMNs
    # (no silent drop in trajectories_from_trip_rows).
    _validate_raw_trip_values(raw_full)

    raw_counts = {
        "raw_users": int(raw_full["ObjectID"].nunique()),
        "raw_records": int(len(raw_full)),
    }
    t0 = time.perf_counter()
    start_in = (
        (raw_full["StartLat"] >= min_lat)
        & (raw_full["StartLat"] <= max_lat)
        & (raw_full["StartLon"] >= min_lon)
        & (raw_full["StartLon"] <= max_lon)
    )
    stop_in = (
        (raw_full["StopLat"] >= min_lat)
        & (raw_full["StopLat"] <= max_lat)
        & (raw_full["StopLon"] >= min_lon)
        & (raw_full["StopLon"] <= max_lon)
    )
    both = start_in & stop_in
    retained_trips = raw_full.loc[both].copy()
    counts = retained_trips.groupby("ObjectID").size()
    keep_users = set(counts[counts >= int(min_trips)].index.tolist())
    filtered = retained_trips[retained_trips["ObjectID"].isin(keep_users)].copy()

    # Times already validated; normalize for active-day stats.
    cal = pd.to_datetime(filtered["StartTime"], format="mixed").dt.normalize()
    filtered["_cal_date"] = cal
    user_stats = (
        filtered.groupby("ObjectID")
        .agg(
            n_trips=("ObjectID", "size"),
            n_days=("_cal_date", "nunique"),
        )
        .reset_index()
    )
    filtered = filtered.drop(columns=["_cal_date"])
    selection_s = time.perf_counter() - t0
    return filtered, user_stats, raw_counts, load_raw_s, selection_s


def report_selection(user_stats: pd.DataFrame, n_trips: int, min_trips: int) -> None:
    n_users = int(len(user_stats))
    trips_med = float(user_stats["n_trips"].median()) if n_users else float("nan")
    days_med = float(user_stats["n_days"].median()) if n_users else float("nan")
    print(
        f"Selection: users={n_users} trips={n_trips} "
        f"trips_med={trips_med} days_med={days_med} "
        f"(both-OD bbox, min_trips={min_trips})"
    )


def build_imns_from_trip_table(
    filtered: pd.DataFrame,
    imn_out: Path,
    traj_dir: Path,
    *,
    user_col: str = "ObjectID",
    min_trajs_no: int = MIN_TRAJS_FOR_IMN,
) -> Dict[str, str]:
    """Build IMNs in memory from Shenzhen trip rows (Zurich-style direct call).

    Preserves ``imn_generation.py --trip_endpoints`` output formats:
      - gzip JSONL IMNs with ``uid``
      - ``user_{uid}_trajectories.json`` with uid / num_trajectories / trajectories
    """
    imn_out.parent.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    statuses: Dict[str, str] = {}
    with gzip.GzipFile(imn_out, "w") as fout:
        for user_count, (uid, user_df) in enumerate(
            filtered.groupby(user_col, sort=True), start=1
        ):
            try:
                uid_int = int(uid)
            except (TypeError, ValueError) as exc:
                raise SystemExit(
                    f"Non-integer ObjectID after filtering: {uid!r}"
                ) from exc

            n_rows = int(len(user_df))
            trajs_dict = trajectories_from_trip_rows(
                user_df, uid_int, input_timezone=SHENZHEN_INPUT_TIMEZONE
            )
            if len(trajs_dict) != n_rows:
                raise SystemExit(
                    f"Internal error: uid={uid!r} had {n_rows} validated trip rows "
                    f"but trajectories_from_trip_rows produced {len(trajs_dict)} "
                    f"trajectories (silent row drop is not allowed after eligibility)."
                )

            if len(trajs_dict) > min_trajs_no:
                traj_record = {
                    "uid": int(uid_int),
                    "num_trajectories": len(trajs_dict),
                    "trajectories": trajs_dict,
                }
                traj_filename = traj_dir / f"user_{uid}_trajectories.json"
                with open(traj_filename, "w", encoding="utf-8") as traj_fout:
                    json.dump(
                        clear_tuples4json(traj_record),
                        traj_fout,
                        default=agenda_converter,
                    )

            if len(trajs_dict) <= min_trajs_no:
                statuses[str(uid)] = f"skipped ({len(trajs_dict)} trajectories)"
                if user_count % 10 == 0:
                    print(
                        f"[{user_count}] User {uid}: {len(trajs_dict)} "
                        f"trajectories (skipped - too few)"
                    )
                continue

            imn = build_imn({"uid": int(uid_int), "trajectories": trajs_dict})
            if imn is not None:
                imn["uid"] = uid
                line = (
                    json.dumps(clear_tuples4json(imn), default=agenda_converter) + "\n"
                )
                fout.write(line.encode("utf-8"))
                statuses[str(uid)] = f"ok ({len(trajs_dict)} trajectories)"
                print(
                    f"[{user_count}] User {uid}: {len(trajs_dict)} trajectories → IMN created"
                )
            else:
                statuses[str(uid)] = f"failed ({len(trajs_dict)} trajectories)"
                print(
                    f"[{user_count}] User {uid}: {len(trajs_dict)} trajectories → IMN failed"
                )
    return statuses


def _iter_imn(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def imn_user_stats(path: Path) -> pd.DataFrame:
    rows = []
    for imn in _iter_imn(path):
        uid = str(imn.get("uid"))
        locs = imn.get("location_prototype") or {}
        edges = ((imn.get("graph") or {}).get("edges")) or []
        tf = imn.get("traj_location_from_to") or {}
        feats = imn.get("location_features") or {}
        lats, lons, ws = [], [], []
        for lid, xy in locs.items():
            lon, lat = float(xy[0]), float(xy[1])
            w = float((feats.get(str(lid), {}) or {}).get("loc_support", 1.0))
            lats.append(lat)
            lons.append(lon)
            ws.append(max(w, 1.0))
        if ws:
            warr = np.asarray(ws, dtype=float)
            com_lat = float(np.average(lats, weights=warr))
            com_lon = float(np.average(lons, weights=warr))
            d2 = [
                w * (_haversine_m(com_lat, com_lon, la, lo) ** 2)
                for la, lo, w in zip(lats, lons, ws)
            ]
            rog = math.sqrt(float(np.sum(d2) / np.sum(warr)))
        else:
            rog = float("nan")
        rows.append(
            {
                "uid": uid,
                "n_nodes": len(locs),
                "n_edges": len(edges),
                "n_trips": len(tf),
                "rog_m": rog,
            }
        )
    return pd.DataFrame(rows)


def run_cmd(cmd: List[str], log_path: Path) -> None:
    import os

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise SystemExit(f"Command failed ({proc.returncode}). Log tail:\n{tail}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-csv", type=Path, default=_REPO / "data" / "Attachment1-szdata_202405.csv")
    p.add_argument(
        "--filtered-csv",
        type=Path,
        default=_REPO / "data" / "shenzhen_filtered_trips.csv",
        help="Destination for optional filtered-trip export (see --write-filtered-csv).",
    )
    p.add_argument(
        "--write-filtered-csv",
        action="store_true",
        help="Write filtered trips to --filtered-csv (not required for IMN build).",
    )
    p.add_argument(
        "--imn-out",
        type=Path,
        default=_REPO / "data" / "shenzhen_imn.json.gz",
    )
    p.add_argument(
        "--poi-out",
        type=Path,
        default=_REPO / "data" / "shenzhen_imn_poi.json.gz",
    )
    p.add_argument(
        "--traj-dir",
        type=Path,
        default=_REPO / "data" / "shenzhen_trajectories",
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=_REPO / "reports" / "shenzhen_imn_build",
    )
    p.add_argument(
        "--min-trips",
        type=int,
        default=DEFAULT_MIN_TRIPS,
        help=(
            "Minimum retained both-OD trips per user after bbox filter "
            f"(default: {DEFAULT_MIN_TRIPS})."
        ),
    )
    p.add_argument(
        "--current-imn",
        type=Path,
        default=_REPO / "data" / "shenzhen_imn_top1000_quality_r20km.json.gz",
        help="Legacy top1000 extract used only for overlap comparison (not final).",
    )
    p.add_argument(
        "--dryrun-user-list",
        type=Path,
        default=_REPO / "reports" / "shenzhen_zurich_style_selection" / "recommended_user_ids.txt",
        help="Optional UID list for overlap reporting (not a hard blocker).",
    )
    p.add_argument(
        "--dryrun-cohort-variants",
        type=Path,
        default=_REPO / "reports" / "shenzhen_zurich_style_selection" / "cohort_variants.csv",
        help="Optional cohort_variants.csv for comparison reporting.",
    )
    p.add_argument("--skip-imn", action="store_true")
    p.add_argument(
        "--run-poi",
        action="store_true",
        help="Also run POI enrichment here (default: skip; run add_poi_to_imns.py separately).",
    )
    p.add_argument(
        "--skip-poi",
        action="store_true",
        help=argparse.SUPPRESS,  # backward-compatible alias; POI is skipped by default
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing filtered CSV / IMN / trajectories / POI outputs.",
    )
    p.add_argument("--python", type=str, default=sys.executable)
    args = p.parse_args()
    args.skip_poi = not args.run_poi

    if args.min_trips < 1:
        raise SystemExit(f"--min-trips must be >= 1; got {args.min_trips}")

    output_specs: List[Tuple[str, Path]] = [
        ("--imn-out", args.imn_out),
        ("--poi-out", args.poi_out),
        ("--traj-dir", args.traj_dir),
        ("--report-dir", args.report_dir),
        ("--filtered-csv", args.filtered_csv),
    ]
    _assert_safe_output_paths(args.raw_csv, output_specs)

    outs_to_guard = [args.imn_out, args.poi_out, args.traj_dir, args.report_dir]
    if args.write_filtered_csv:
        outs_to_guard.append(args.filtered_csv)
    for out in outs_to_guard:
        _assert_not_protected(out)

    bbox = get_city_bbox("shenzhen20km")
    bbox_ll = city_bbox_lonlat("shenzhen20km")
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    t_total0 = time.perf_counter()
    timing_s: Dict[str, Optional[float]] = {
        "load_raw": None,
        "selection_or_filter": None,
        "imn_build": None,
        "post_filter": None,
        "write_outputs": None,
        "total": None,
    }

    print("=== 1) Filter raw trips ===", flush=True)
    if not args.raw_csv.is_file():
        raise SystemExit(f"Missing raw CSV: {args.raw_csv}")
    filtered, user_stats, raw_counts, load_raw_s, selection_s = filter_raw(
        args.raw_csv, bbox, min_trips=args.min_trips
    )
    timing_s["load_raw"] = load_raw_s
    timing_s["selection_or_filter"] = selection_s
    n_trips = int(len(filtered))
    report_selection(user_stats, n_trips, args.min_trips)
    selected_uids = set(user_stats["ObjectID"].astype(str))

    dryrun_compare: Optional[Dict[str, Any]] = None
    if args.dryrun_user_list.is_file():
        dry = {
            ln.strip()
            for ln in args.dryrun_user_list.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        overlap = selected_uids & dry
        dryrun_compare = {
            "path": _rel(args.dryrun_user_list),
            "dryrun_n": len(dry),
            "selected_n": len(selected_uids),
            "overlap_n": len(overlap),
            "only_selected_n": len(selected_uids - dry),
            "only_dryrun_n": len(dry - selected_uids),
            "exact_match": selected_uids == dry,
        }
        print(
            f"Dry-run UID list compare ({_rel(args.dryrun_user_list)}): "
            f"overlap={len(overlap)}/{len(selected_uids)} selected "
            f"(dry={len(dry)}; exact_match={selected_uids == dry})"
        )
    else:
        print(f"No dry-run UID list at {_rel(args.dryrun_user_list)} (skip compare).")

    write_filtered_s = 0.0
    if args.write_filtered_csv:
        if args.filtered_csv.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite existing {args.filtered_csv}\n"
                f"Pass --overwrite or move the file aside."
            )
        t0 = time.perf_counter()
        args.filtered_csv.parent.mkdir(parents=True, exist_ok=True)
        filtered.to_csv(args.filtered_csv, index=False)
        write_filtered_s = time.perf_counter() - t0
        print(f"Wrote {_rel(args.filtered_csv)} ({n_trips} rows)")
    else:
        print("Skipping filtered CSV export (pass --write-filtered-csv to write it).")

    user_stats.to_csv(report_dir / "selected_users_raw_stats.csv", index=False)

    # IMN build
    if not args.skip_imn:
        print("=== 2) Build IMNs in memory from filtered trip rows ===", flush=True)
        if args.imn_out.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite existing {args.imn_out}\n"
                f"Pass --overwrite or move the file aside."
            )
        if args.traj_dir.exists() and any(args.traj_dir.iterdir()) and not args.overwrite:
            raise SystemExit(
                f"Refusing to reuse non-empty traj dir {args.traj_dir}\n"
                f"Pass --overwrite or move/clear the directory."
            )
        if args.overwrite and args.imn_out.exists():
            args.imn_out.unlink()
        if args.overwrite and args.traj_dir.exists():
            for old in args.traj_dir.glob("user_*_trajectories.json"):
                old.unlink()
        t0 = time.perf_counter()
        statuses = build_imns_from_trip_table(
            filtered,
            args.imn_out,
            args.traj_dir,
            user_col="ObjectID",
            min_trajs_no=MIN_TRAJS_FOR_IMN,
        )
        timing_s["imn_build"] = time.perf_counter() - t0
        n_ok = sum(1 for s in statuses.values() if s.startswith("ok"))
        n_fail = sum(1 for s in statuses.values() if s.startswith("failed"))
        n_skip = sum(1 for s in statuses.values() if s.startswith("skipped"))
        print(
            f"IMN build statuses: ok={n_ok} failed={n_fail} skipped={n_skip} "
            f"({timing_s['imn_build']:.1f}s)"
        )
    else:
        print("Skipping IMN build (--skip-imn)")
        timing_s["imn_build"] = 0.0

    if not args.imn_out.is_file():
        raise SystemExit(f"Missing IMN output: {args.imn_out}")

    timing_s["post_filter"] = 0.0
    imn_df = imn_user_stats(args.imn_out)
    imn_uids = set(imn_df["uid"].astype(str)) if len(imn_df) else set()
    failed = sorted(selected_uids - imn_uids)
    imn_df.to_csv(report_dir / "built_imn_per_user.csv", index=False)
    if len(imn_df):
        print(
            f"IMN users built={len(imn_uids)} failed={len(failed)} "
            f"nodes_med={imn_df['n_nodes'].median():.1f} "
            f"edges_med={imn_df['n_edges'].median():.1f} "
            f"trips_med={imn_df['n_trips'].median():.1f} "
            f"rog_med={imn_df['rog_m'].median():.1f}"
        )
    else:
        print(f"IMN users built=0 failed={len(failed)}")

    # POI
    bbox_str = f"{bbox_ll[0]},{bbox_ll[1]},{bbox_ll[2]},{bbox_ll[3]}"
    poi_cmd_meta = {
        "bbox": bbox_str,
        "bbox_source": "CITY_CONFIGS shenzhen20km via city_bbox_lonlat",
        "tile_grid": 2,
        "other_per_key": True,
        "buffer_m": 200,
        "area_name": "shenzhen",
        "city_config_key": "shenzhen20km",
    }
    if not args.skip_poi:
        print("=== 3) POI labeling ===", flush=True)
        if args.poi_out.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite existing {args.poi_out}\n"
                f"Pass --overwrite or move the file aside."
            )
        if args.overwrite and args.poi_out.exists():
            args.poi_out.unlink()
        poi_cmd = [
            args.python,
            str(_REPO / "add_poi_to_imns.py"),
            str(args.imn_out),
            str(args.poi_out),
            "--city",
            "shenzhen20km",
            "--tile-grid",
            "2",
            "--other-per-key",
            "--buffer",
            "200",
            "--area-name",
            "shenzhen",
            "--timing-json",
            str(report_dir / "poi_timing.json"),
        ]
        if args.overwrite:
            poi_cmd.append("--overwrite")
        run_cmd(poi_cmd, report_dir / "poi_build.log")
    else:
        print(
            "Skipping POI (default). Run separately, e.g.:\n"
            f"  python3 add_poi_to_imns.py {args.imn_out} {args.poi_out} "
            f"--city shenzhen20km --tile-grid 2 --other-per-key --buffer 200 "
            f"--area-name shenzhen",
            flush=True,
        )

    # Comparisons
    current_df = imn_user_stats(args.current_imn) if args.current_imn.is_file() else pd.DataFrame()
    current_uids = set(current_df["uid"].astype(str)) if len(current_df) else set()
    overlap = imn_uids & current_uids

    dry_row = None
    if args.dryrun_cohort_variants.is_file():
        dv = pd.read_csv(args.dryrun_cohort_variants)
        hit = dv[
            (dv["rule"] == "strict_both_od") & (dv["min_trips"] == int(args.min_trips))
        ]
        if len(hit):
            dry_row = hit.iloc[0].to_dict()

    def _median(series: pd.Series) -> Optional[float]:
        return float(series.median()) if len(series) else None

    summary = {
        "bbox_latlon_min_lat_min_lon_max_lat_max_lon": list(bbox),
        "bbox_lonlat": list(bbox_ll),
        "selection": {
            "min_trips": int(args.min_trips),
            "n_users": int(len(selected_uids)),
            "n_trips": n_trips,
            "trips_per_user_median": _median(user_stats["n_trips"]),
            "active_days_median": _median(user_stats["n_days"]),
            "filtered_csv": (
                _rel(args.filtered_csv) if args.write_filtered_csv else None
            ),
            "filtered_csv_written": bool(args.write_filtered_csv),
        },
        "dryrun_user_list_compare": dryrun_compare,
        "imn_build": {
            "imn_out": _rel(args.imn_out),
            "traj_dir": _rel(args.traj_dir),
            "mode": "in_memory_trip_rows",
            "n_imn_users": int(len(imn_uids)),
            "n_failed_users": int(len(failed)),
            "failed_users_sample": failed[:20],
            "nodes_median": _median(imn_df["n_nodes"]) if len(imn_df) else None,
            "nodes_mean": float(imn_df["n_nodes"].mean()) if len(imn_df) else None,
            "edges_median": _median(imn_df["n_edges"]) if len(imn_df) else None,
            "edges_mean": float(imn_df["n_edges"].mean()) if len(imn_df) else None,
            "trips_median": _median(imn_df["n_trips"]) if len(imn_df) else None,
            "trips_mean": float(imn_df["n_trips"].mean()) if len(imn_df) else None,
            "rog_m_median": _median(imn_df["rog_m"]) if len(imn_df) else None,
            "rog_m_mean": float(imn_df["rog_m"].mean()) if len(imn_df) else None,
        },
        "poi": {
            "poi_out": _rel(args.poi_out) if args.poi_out.exists() else None,
            **poi_cmd_meta,
        },
        "vs_current_top1000_quality_r20km": {
            "current_imn": _rel(args.current_imn),
            "current_n": len(current_uids),
            "new_n": len(imn_uids),
            "overlap_n": len(overlap),
            "overlap_frac_of_current": (
                len(overlap) / len(current_uids) if current_uids else None
            ),
            "current_nodes_median": (
                float(current_df["n_nodes"].median()) if len(current_df) else None
            ),
            "current_edges_median": (
                float(current_df["n_edges"].median()) if len(current_df) else None
            ),
            "current_trips_median": (
                float(current_df["n_trips"].median()) if len(current_df) else None
            ),
            "current_rog_m_median": (
                float(current_df["rog_m"].median()) if len(current_df) else None
            ),
        },
        "vs_dryrun_estimates": dry_row,
        "dryrun_cohort_variants": _rel(args.dryrun_cohort_variants),
        "protected_untouched": [_rel(p) for p in PROTECTED if p.exists()],
    }
    t0 = time.perf_counter()
    (report_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (report_dir / "failed_imn_users.txt").write_text(
        "\n".join(failed) + ("\n" if failed else ""), encoding="utf-8"
    )

    # REPORT.md
    lines = [
        f"# Shenzhen (public) both-OD min{args.min_trips} dataset build",
        "",
        "## Selection (raw)",
        f"- Study bbox: CITY_CONFIGS[`shenzhen20km`] lon/lat: `{bbox_str}`",
        f"- Rule: both OD inside study bbox; users with ≥{args.min_trips} retained trips",
        f"- Selected users: **{len(selected_uids)}**",
        f"- Retained trips: **{n_trips}**",
        f"- Median trips/user: **{_median(user_stats['n_trips'])}**",
        f"- Median active calendar days: **{_median(user_stats['n_days'])}**",
        (
            f"- Filtered raw CSV: `{_rel(args.filtered_csv)}`"
            if args.write_filtered_csv
            else "- Filtered raw CSV: not written (pass `--write-filtered-csv`)"
        ),
        "",
        "## IMN rebuild (in-memory trip rows)",
        f"- Output: `{_rel(args.imn_out)}`",
        f"- Trajectories: `{_rel(args.traj_dir)}`",
        f"- Built IMN users: **{len(imn_uids)}**; failed: **{len(failed)}**",
    ]
    if len(imn_df):
        lines.append(
            f"- Median nodes / edges / trips / RoG(m): "
            f"**{imn_df['n_nodes'].median():.1f}** / "
            f"**{imn_df['n_edges'].median():.1f}** / "
            f"**{imn_df['n_trips'].median():.1f}** / "
            f"**{imn_df['rog_m'].median():.0f}**"
        )
    lines += [
        "",
        "## POI labeling",
        f"- Output: `{_rel(args.poi_out) if args.poi_out.exists() else 'NOT BUILT'}`",
        f"- Bbox used: `{bbox_str}` (CITY_CONFIGS `shenzhen20km`)",
        f"- Flags: `--city shenzhen20km --tile-grid 2 --other-per-key --buffer 200 "
        f"--area-name shenzhen`",
        "- Prefer separate `add_poi_to_imns.py --timing-json` for IMN labelling / POI stage.",
        "",
        "## vs legacy `top1000_quality_r20km` (not final)",
        (
            f"- Comparison file: `{_rel(args.current_imn)}`"
        ),
        (
            f"- Overlap: **{len(overlap)}** / {len(current_uids)} current "
            f"({100 * len(overlap) / len(current_uids):.1f}% of current)"
            if current_uids
            else "- (current missing)"
        ),
    ]
    if len(imn_df):
        lines.append(
            f"- New medians nodes/edges/trips/RoG: "
            f"{imn_df['n_nodes'].median():.1f} / {imn_df['n_edges'].median():.1f} / "
            f"{imn_df['n_trips'].median():.1f} / {imn_df['rog_m'].median():.0f}"
        )
    if len(current_df):
        lines.append(
            f"- Current medians nodes/edges/trips/RoG: "
            f"{current_df['n_nodes'].median():.1f} / {current_df['n_edges'].median():.1f} / "
            f"{current_df['n_trips'].median():.1f} / {current_df['rog_m'].median():.0f}"
        )
    lines += ["", "## vs dry-run estimates"]
    lines.append(f"- Cohort variants path: `{_rel(args.dryrun_cohort_variants)}`")
    if dryrun_compare is not None:
        lines.append(
            f"- UID list `{dryrun_compare['path']}`: overlap "
            f"{dryrun_compare['overlap_n']} / selected {dryrun_compare['selected_n']} "
            f"(exact_match={dryrun_compare['exact_match']})"
        )
    if dry_row is not None:
        lines += [
            f"- Dry-run users/trips (min_trips={args.min_trips}): "
            f"{int(dry_row['n_users'])} / {int(dry_row['n_trips_retained'])}",
            f"- Dry-run IMN-present users / nodes med / RoG med: "
            f"{int(dry_row['n_users_with_imn'])} / {float(dry_row['imn_nodes_median']):.1f} / "
            f"{float(dry_row['rog_m_median']):.0f}",
            "- Note: dry-run IMN stats may come from filtering an older IMN pool; "
            "this build rebuilds IMNs from filtered raw trips.",
        ]
    else:
        lines.append(
            f"- No matching dry-run row (rule=strict_both_od, min_trips={args.min_trips})."
        )
    lines += [
        "",
        "## Timing",
        f"- Structured stages: `{_rel(report_dir / 'timing_summary.json')}`",
        "",
        "## Protected files (untouched)",
        *[f"- `{_rel(p)}`" for p in PROTECTED if p.exists()],
        "",
        "No generation / quality measures were run.",
    ]
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    timing_s["write_outputs"] = write_filtered_s + (time.perf_counter() - t0)
    timing_s["total"] = time.perf_counter() - t_total0

    timing_path = write_timing_summary(
        report_dir,
        city="shenzhen",
        script="scripts/build_imn_shenzhen.py",
        input_files={"raw_csv": _rel(args.raw_csv)},
        output_files={
            "filtered_csv": (
                _rel(args.filtered_csv) if args.write_filtered_csv else None
            ),
            "imn": _rel(args.imn_out),
            "trajectories_dir": _rel(args.traj_dir),
            "poi": _rel(args.poi_out) if args.poi_out.exists() else None,
            "report_dir": _rel(report_dir),
        },
        counts={
            "raw_users": raw_counts["raw_users"],
            "raw_records": raw_counts["raw_records"],
            "selected_users": int(len(selected_uids)),
            "imn_users_before_filter": int(len(selected_uids)),
            "final_imn_users": int(len(imn_uids)),
            "failed_imn_users": int(len(failed)),
            "min_trips": int(args.min_trips),
        },
        timing_s={k: (None if v is None else round(float(v), 3)) for k, v in timing_s.items()},
        extra={
            "imn_build_note": (
                "in-memory trip-row build via trajectories_from_trip_rows + build_imn"
            ),
            "poi_note": (
                "POI/labelling is separate via add_poi_to_imns.py --timing-json "
                "(or --run-poi which writes poi_timing.json here)"
            ),
        },
    )
    print(f"Wrote {report_dir / 'REPORT.md'}")
    print(f"Wrote {timing_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
