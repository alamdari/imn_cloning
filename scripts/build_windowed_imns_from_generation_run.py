#!/usr/bin/env python3
"""
Build windowed IMNs from trajectories under a generation experiment run directory.

This script is for **equal-duration calendar-window IMN evaluation**: instead of
one IMN per user over the full observation period, each user gets one IMN per
fixed consecutive calendar window (default 7 days, stride 7 calendar days).

Windows for the three study cities come from the *intended evaluation calendar*,
not occupancy min/max: Milan Apr 1–7 (1 window), Zurich Nov 1–28 (4 windows),
Shenzhen May 1–27 (4 windows, last May 22–27 is six days). Exp1 / real /
competitor jobs use that city calendar. Exp2 generated jobs use **source
week-count on the target calendar** (same rule as equal-week scoring), so
e.g. ZH→MI plans four Milan-dated weeks. Legacy Exp3 generated jobs use the
target city after ``_to_``. Relative-calendar ``exp3/relcal_*`` jobs use the
mix output horizon (target evaluation start + policy length), not occupancy
min/max, so planned weeks are kept even when a day has no generated points.

Do **not** pass ``--allow-short-final-window`` globally for these cities: extra
observed dates would also create extra Milan and Zurich windows. That flag is
occupancy-fallback only. Rows are included when ``day_date`` falls in
``[window_start, window_end]``.

Output root: ``<run-root>/imn_from_trajectories_windowed/`` (does not touch
``imn_from_trajectories/``).

Processes the same jobs as ``build_imns_from_generation_run.py``:
  1. IMN-cloning: exp1_local_mobility/<city>/synthetic_trajectories/
  2. IMN-cloning: exp2_remote_mobility/<source>__<target>/synthetic_trajectories/
  3. IMN-cloning: exp3_multi_source/<mix_id>/generation/synthetic_trajectories/
  4. Competitors: competitors/urban_epr/<city>/*.csv
  5. Competitors: competitors/smolak/<city>/*.csv

Plus optional REAL windowed IMNs via explicit ``--real-trajectories city=path``:
  ``imn_from_trajectories_windowed/<city>/imns.json.gz``
  Prefer ``--run-root`` = the imn_generation run (same place as city trajectories),
  not an online_generation seed run.

IMN-cloning CSVs are pre-segmented by trajectory_id; competitors use cell jumps;
real folders use ``user_*_trajectories.json``.

Example:
  python3 scripts/build_windowed_imns_from_generation_run.py \\
    --run-root results/online_generation/<run_id> \\
    --window-days 7 --window-stride-days 7 \\
    --generated-cells exp2/milan__zurich,exp2/milan__shenzhen \\
    --generated-cells exp2/zurich__milan,exp2/shenzhen__milan \\
    --generated-cells exp2/zurich__shenzhen,exp2/shenzhen__zurich \\
    --generated-cells exp3/relcal_milan_shenzhen_to_zurich \\
    --generated-cells exp3/relcal_milan_zurich_to_shenzhen \\
    --generated-cells exp3/relcal_zurich_shenzhen_to_milan

  python3 scripts/build_windowed_imns_from_generation_run.py \\
    --run-root data/imn_generation \\
    --only real --max-users 5 \\
    --real-trajectories milan=data/imn_generation/milan/trajectories \\
    --real-trajectories zurich=data/imn_generation/zurich/trajectories \\
    --real-trajectories shenzhen=data/imn_generation/shenzhen/trajectories
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, List, Sequence, Tuple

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
import individual_mobility_network as _imn_mod  # noqa: E402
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
from src.config.evaluation_calendars import resolve_window_plan  # noqa: E402
from src.metrics.stay_comparison import discover_imn_trajectory_files  # noqa: E402
from src.spatial.resources import resolve_city_timezone  # noqa: E402

TRAJ_COLS = ("trajectory_id", "lat", "lon", "time", "day_date")
MIN_TRAJS_DEFAULT = 2
OUTPUT_ROOT_NAME = "imn_from_trajectories_windowed"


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
    Window membership still uses the local ``day_date`` already on each row.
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


def _to_date(day: str) -> pd.Timestamp:
    return pd.to_datetime(day, errors="coerce").normalize()


def _date_str(dt: pd.Timestamp) -> str:
    return dt.strftime("%Y-%m-%d")


def calendar_span_days(window_start: str, window_end: str) -> int:
    start = _to_date(window_start)
    end = _to_date(window_end)
    return int((end - start).days) + 1


def plan_calendar_windows(
    anchor_start: str,
    anchor_end: str,
    *,
    window_days: int,
    window_stride_days: int,
    allow_short_final_window: bool,
) -> Tuple[List[Tuple[str, str, int, bool]], int]:
    """
    Plan fixed consecutive calendar windows for a job.

    Returns list of (window_start, window_end, calendar_span_days, is_short_final)
    and count of skipped short final windows (0 or 1 per job).
    """
    start_dt = _to_date(anchor_start)
    end_dt = _to_date(anchor_end)
    if pd.isna(start_dt) or pd.isna(end_dt) or start_dt > end_dt:
        return [], 0

    windows: List[Tuple[str, str, int, bool]] = []
    n_skipped_short = 0
    cur = start_dt

    while cur <= end_dt:
        win_end = cur + pd.Timedelta(days=window_days - 1)
        if win_end > end_dt:
            if not allow_short_final_window:
                n_skipped_short = 1
                break
            win_end = end_dt
            span = calendar_span_days(_date_str(cur), _date_str(win_end))
            windows.append((_date_str(cur), _date_str(win_end), span, True))
            break

        ws, we = _date_str(cur), _date_str(win_end)
        windows.append((ws, we, window_days, False))
        cur = cur + pd.Timedelta(days=window_stride_days)

    return windows, n_skipped_short


def filter_df_to_calendar_window(
    df: pd.DataFrame, window_start: str, window_end: str
) -> pd.DataFrame:
    """Keep rows whose day_date falls in [window_start, window_end] inclusive."""
    days = pd.to_datetime(df["day_date"], errors="coerce").dt.normalize()
    start = _to_date(window_start)
    end = _to_date(window_end)
    mask = (days >= start) & (days <= end)
    return df.loc[mask].copy()


def _day_tag(day: str) -> str:
    """Normalize day_date to YYYYMMDD for window uid suffix."""
    dt = pd.to_datetime(day, errors="coerce")
    if pd.isna(dt):
        return str(day).replace("-", "")
    return dt.strftime("%Y%m%d")


def _window_uid(original_uid: Any, window_start: str, window_end: str) -> str:
    return f"{original_uid}__w{_day_tag(window_start)}_{_day_tag(window_end)}"


def trajectories_from_cell_jumps(
    user_df: pd.DataFrame, vehicle_uid: int, *, round_decimals: int = 5
) -> dict:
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
    for j in range(1, len(u)):
        if lat[j] != lat[j - 1] or lon[j] != lon[j - 1]:
            seg_starts.append(j)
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


@dataclass
class WindowBuildStats:
    n_users: int = 0
    n_windows: int = 0
    n_imns_written: int = 0
    n_skipped_too_few_trajs: int = 0
    n_skipped_short_final_window: int = 0
    n_failed: int = 0
    failure_reason_counts: dict[str, int] = field(default_factory=dict)
    calendar_anchor_start: str = ""
    calendar_anchor_end: str = ""
    calendar_plan: str = ""
    calendar_city: str = ""
    n_planned_windows: int = 0
    skipped_existing: bool = False
    inventory: List[dict[str, Any]] = field(default_factory=list)
    sanity_violations: List[str] = field(default_factory=list)


def _record_inventory(
    stats: WindowBuildStats,
    *,
    job: str,
    user_id: Any,
    window_start: str,
    window_end: str,
    calendar_span_days: int,
    n_observed_days: int,
    n_points: int,
    n_trajs: int,
    status: str,
    is_short_final: bool,
) -> None:
    stats.inventory.append(
        {
            "job": job,
            "user_id": user_id,
            "window_start": window_start,
            "window_end": window_end,
            "calendar_span_days": calendar_span_days,
            "n_observed_days": n_observed_days,
            "n_points": n_points,
            "n_trajs": n_trajs,
            "is_short_final": is_short_final,
            "status": status,
        }
    )


def _build_one_window_imn(
    *,
    job: str,
    original_uid: Any,
    window_start: str,
    window_end: str,
    calendar_span: int,
    is_short_final: bool,
    window_df: pd.DataFrame,
    uid_map: dict[Any, int],
    stats: WindowBuildStats,
    min_trajs: int,
    output_gz: Path,
    traj_builder: str,
    window_days: int,
    allow_short_final_window: bool,
    timezone=None,
) -> None:
    """Build and write one windowed IMN if enough trajectories."""
    n_observed_days = int(window_df["day_date"].nunique()) if len(window_df) else 0
    n_points = len(window_df)
    window_uid = _window_uid(original_uid, window_start, window_end)
    stats.n_windows += 1

    # Sanity: emitted full windows must match window_days unless this slot is
    # the planned short leftover (Shenzhen May 22–27).
    if calendar_span != window_days and not is_short_final:
        stats.sanity_violations.append(
            f"{job} user={original_uid} window={window_start}..{window_end} "
            f"calendar_span_days={calendar_span} expected={window_days}"
        )

    if traj_builder == "presegmented":
        uid_int = _uid_to_int(window_uid, uid_map)
        trajs = trajectories_from_presegmented_points(window_df, uid_int, "trajectory_id")
    elif traj_builder == "cell_jumps":
        if len(window_df) < 2:
            stats.n_skipped_too_few_trajs += 1
            _record_inventory(
                stats,
                job=job,
                user_id=original_uid,
                window_start=window_start,
                window_end=window_end,
                calendar_span_days=calendar_span,
                n_observed_days=n_observed_days,
                n_points=n_points,
                n_trajs=0,
                status="skipped (<2 points)",
                is_short_final=is_short_final,
            )
            return
        uid_int = _uid_to_int(window_uid, uid_map)
        trajs = trajectories_from_cell_jumps(window_df, uid_int)
    else:
        raise ValueError(traj_builder)

    n_trajs = len(trajs)
    if n_trajs <= min_trajs:
        stats.n_skipped_too_few_trajs += 1
        _record_inventory(
            stats,
            job=job,
            user_id=original_uid,
            window_start=window_start,
            window_end=window_end,
            calendar_span_days=calendar_span,
            n_observed_days=n_observed_days,
            n_points=n_points,
            n_trajs=n_trajs,
            status=f"skipped ({n_trajs} trajectories <= {min_trajs})",
            is_short_final=is_short_final,
        )
        return

    imn = build_imn({"uid": window_uid, "trajectories": trajs}, timezone=timezone)
    if imn is None:
        # Read live module attr (locations_detection reassigns it on each call).
        reason = _imn_mod.LAST_LOCATIONS_DETECTION_FAILURE or "build_imn_returned_none"
        stats.n_failed += 1
        stats.failure_reason_counts[reason] = stats.failure_reason_counts.get(reason, 0) + 1
        _record_inventory(
            stats,
            job=job,
            user_id=original_uid,
            window_start=window_start,
            window_end=window_end,
            calendar_span_days=calendar_span,
            n_observed_days=n_observed_days,
            n_points=n_points,
            n_trajs=n_trajs,
            status=f"failed ({reason})",
            is_short_final=is_short_final,
        )
        return

    imn["uid"] = window_uid
    imn["uid_internal"] = uid_int
    imn["window_original_uid"] = original_uid
    imn["window_start"] = window_start
    imn["window_end"] = window_end
    imn["calendar_span_days"] = calendar_span
    _write_imn_line(imn, output_gz)
    stats.n_imns_written += 1

    if calendar_span != window_days and not is_short_final:
        stats.sanity_violations.append(
            f"EMITTED {job} user={original_uid} window={window_start}..{window_end} "
            f"calendar_span_days={calendar_span} != window_days={window_days}"
        )

    _record_inventory(
        stats,
        job=job,
        user_id=original_uid,
        window_start=window_start,
        window_end=window_end,
        calendar_span_days=calendar_span,
        n_observed_days=n_observed_days,
        n_points=n_points,
        n_trajs=n_trajs,
        status=f"ok ({n_trajs} trajectories)",
        is_short_final=is_short_final,
    )


def _apply_window_plan(
    *,
    job: str,
    stats: WindowBuildStats,
    occupancy_start: str,
    occupancy_end: str,
    window_days: int,
    window_stride_days: int,
    allow_short_final_window: bool,
    calendar_city: str | None = None,
) -> Tuple[List[Tuple[str, str, int, bool]], bool]:
    """Plan windows from the intended city calendar when one applies."""
    plan = resolve_window_plan(
        job=job,
        calendar_city=calendar_city,
        occupancy_start=occupancy_start,
        occupancy_end=occupancy_end,
        window_days=window_days,
        stride_days=window_stride_days,
        allow_short_final_occupancy=allow_short_final_window,
    )
    stats.calendar_anchor_start = plan.anchor_start
    stats.calendar_anchor_end = plan.anchor_end
    stats.calendar_plan = plan.plan_kind
    stats.calendar_city = plan.city or ""
    stats.n_planned_windows = len(plan.windows)
    stats.n_skipped_short_final_window = plan.n_skipped_short
    extra = ""
    if plan.n_skipped_short:
        extra = " (skipped 1 short final)"
    elif any(w[3] for w in plan.windows):
        extra = " (kept intended short final)"
    _log(
        f"  calendar plan={plan.plan_kind} city={plan.city or '-'} "
        f"{plan.anchor_start} .. {plan.anchor_end} "
        f"(occupancy {occupancy_start} .. {occupancy_end}) "
        f"→ {len(plan.windows)} windows{extra}"
    )
    return list(plan.windows), bool(plan.allow_short_final)


def _job_day_bounds_from_dfs(dfs: Sequence[pd.DataFrame]) -> Tuple[str, str]:
    mins: List[pd.Timestamp] = []
    maxs: List[pd.Timestamp] = []
    for df in dfs:
        if df.empty:
            continue
        days = pd.to_datetime(df["day_date"], errors="coerce").dt.normalize()
        mins.append(days.min())
        maxs.append(days.max())
    if not mins:
        raise ValueError("No day_date values found for job calendar anchor")
    return _date_str(min(mins)), _date_str(max(maxs))


def _process_users_with_calendar_windows(
    *,
    job: str,
    users: Sequence[Tuple[Any, pd.DataFrame]],
    windows: Sequence[Tuple[str, str, int, bool]],
    output_gz: Path,
    uid_map: dict[Any, int],
    stats: WindowBuildStats,
    min_trajs: int,
    traj_builder: str,
    window_days: int,
    allow_short_final_window: bool,
    timezone=None,
) -> None:
    for i, (uid, df) in enumerate(users, start=1):
        for window_start, window_end, calendar_span, is_short_final in windows:
            window_df = filter_df_to_calendar_window(df, window_start, window_end)
            _build_one_window_imn(
                job=job,
                original_uid=uid,
                window_start=window_start,
                window_end=window_end,
                calendar_span=calendar_span,
                is_short_final=is_short_final,
                window_df=window_df,
                uid_map=uid_map,
                stats=stats,
                min_trajs=min_trajs,
                output_gz=output_gz,
                traj_builder=traj_builder,
                window_days=window_days,
                allow_short_final_window=allow_short_final_window,
                timezone=timezone,
            )
        if i % 50 == 0 or i == len(users):
            _log(
                f"  … {i}/{len(users)} users, "
                f"{stats.n_windows} windows, {stats.n_imns_written} IMNs"
            )


def build_windowed_imns_from_user_dir(
    job: str,
    traj_dir: Path,
    output_gz: Path,
    *,
    window_days: int,
    window_stride_days: int,
    allow_short_final_window: bool,
    min_trajs: int,
    max_users: int | None,
    skip_existing: bool,
) -> WindowBuildStats:
    """Pre-segmented per-user CSVs (IMN-cloning synthetic_trajectories/)."""
    stats = WindowBuildStats()
    if skip_existing and output_gz.is_file():
        _log(f"[skip] exists: {output_gz}")
        stats.skipped_existing = True
        return stats

    files = discover_imn_trajectory_files(traj_dir)
    if not files:
        raise FileNotFoundError(f"No user_*_*_trajectory.csv under {traj_dir}")
    if max_users is not None:
        files = files[:max_users]

    timezone_city = target_city_for_generated_job(job)
    tz = city_timezone(timezone_city)
    _log(f"  target_city={timezone_city} tz={tz} clock=target local civil → UTC")

    user_frames: List[Tuple[Any, pd.DataFrame]] = []
    for uid, path in files:
        user_frames.append(
            (
                uid,
                _normalize_traj_df(
                    pd.read_csv(path),
                    clock=CLOCK_TARGET_LOCAL,
                    city=timezone_city,
                ),
            )
        )

    occupancy_start, occupancy_end = _job_day_bounds_from_dfs(
        [df for _, df in user_frames]
    )
    windows, allow_short_used = _apply_window_plan(
        job=job,
        stats=stats,
        occupancy_start=occupancy_start,
        occupancy_end=occupancy_end,
        window_days=window_days,
        window_stride_days=window_stride_days,
        allow_short_final_window=allow_short_final_window,
    )
    stats.n_users = len(user_frames)

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    if output_gz.exists():
        output_gz.unlink()

    uid_map: dict[Any, int] = {}
    _process_users_with_calendar_windows(
        job=job,
        users=user_frames,
        windows=windows,
        output_gz=output_gz,
        uid_map=uid_map,
        stats=stats,
        min_trajs=min_trajs,
        traj_builder="presegmented",
        window_days=window_days,
        allow_short_final_window=allow_short_used,
        timezone=tz,
    )

    _log_window_stats(output_gz, stats)
    return stats


def build_windowed_imns_from_competitor_csv(
    job: str,
    csv_path: Path,
    output_gz: Path,
    *,
    user_column: str,
    window_days: int,
    window_stride_days: int,
    allow_short_final_window: bool,
    min_trajs: int,
    max_users: int | None,
    skip_existing: bool,
    city: str | None = None,
) -> WindowBuildStats:
    """One CSV per city; user_column groups rows (UrbanEPR/Smolak)."""
    stats = WindowBuildStats()
    if skip_existing and output_gz.is_file():
        _log(f"[skip] exists: {output_gz}")
        stats.skipped_existing = True
        return stats

    city = city or job.split("/", 1)[-1] or csv_path.parent.name
    tz = city_timezone(city)
    _log(f"  city={city} tz={tz} clock=local civil → UTC")
    # Window dates remain the competitor local day_date values.
    df = _normalize_traj_df(
        pd.read_csv(csv_path),
        clock=CLOCK_TARGET_LOCAL,
        city=city,
    )
    if user_column not in df.columns:
        raise ValueError(f"{csv_path}: missing column {user_column!r}")

    users_list = sorted(df[user_column].unique().tolist())
    if max_users is not None:
        users_list = users_list[:max_users]

    user_frames: List[Tuple[Any, pd.DataFrame]] = [
        (uid, df.loc[df[user_column] == uid].copy()) for uid in users_list
    ]

    occupancy_start, occupancy_end = _job_day_bounds_from_dfs(
        [udf for _, udf in user_frames]
    )
    windows, allow_short_used = _apply_window_plan(
        job=job,
        stats=stats,
        occupancy_start=occupancy_start,
        occupancy_end=occupancy_end,
        window_days=window_days,
        window_stride_days=window_stride_days,
        allow_short_final_window=allow_short_final_window,
    )
    stats.n_users = len(user_frames)

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    if output_gz.exists():
        output_gz.unlink()

    uid_map: dict[Any, int] = {}
    _process_users_with_calendar_windows(
        job=job,
        users=user_frames,
        windows=windows,
        output_gz=output_gz,
        uid_map=uid_map,
        stats=stats,
        min_trajs=min_trajs,
        traj_builder="cell_jumps",
        window_days=window_days,
        allow_short_final_window=allow_short_used,
        timezone=tz,
    )

    _log_window_stats(output_gz, stats)
    return stats


def discover_real_trajectory_files(traj_dir: Path) -> List[Tuple[Any, Path]]:
    """Parse ``user_{id}_trajectories.json`` → ``(user_id, path)``."""
    out: List[Tuple[Any, Path]] = []
    for p in sorted(traj_dir.glob("user_*_trajectories.json")):
        parts = p.stem.split("_")
        # user_<uid>_trajectories
        if len(parts) < 3 or parts[0] != "user" or parts[-1] != "trajectories":
            continue
        token = "_".join(parts[1:-1]) if len(parts) > 3 else parts[1]
        if not token:
            continue
        try:
            uid: Any = int(token)
        except ValueError:
            uid = token
        out.append((uid, p))
    return out


def load_real_trajectory_json_as_df(path: Path, *, local_tz: Any) -> pd.DataFrame:
    """
    Load ``user_*_trajectories.json`` into the normalized point frame used for windowing.

    Points are ``[lon, lat, unix_ts]``. The stored ``unix_ts`` is kept as the
    original UTC instant. ``day_date`` is the local calendar date in
    ``local_tz`` so windows match the city's observation calendar.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    trajs = data.get("trajectories") or {}
    rows: List[dict[str, Any]] = []
    for tid_str, traj_obj in trajs.items():
        if not isinstance(traj_obj, dict):
            continue
        points = traj_obj.get("object") or []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 3:
                continue
            lon, lat, ts = float(point[0]), float(point[1]), float(point[2])
            if not np.isfinite(lon) or not np.isfinite(lat) or not np.isfinite(ts):
                continue
            dt_local = pd.to_datetime(ts, unit="s", utc=True).tz_convert(local_tz)
            rows.append(
                {
                    "trajectory_id": tid_str,
                    "lat": lat,
                    "lon": lon,
                    "longitude": lon,
                    "latitude": lat,
                    "timestamp": ts,
                    "day_date": dt_local.date().isoformat(),
                    "time": float(dt_local.hour * 3600 + dt_local.minute * 60 + dt_local.second),
                }
            )
    return pd.DataFrame(rows)


def parse_real_trajectories_args(raw: Sequence[str] | None) -> dict[str, Path]:
    """Parse repeated ``city=path`` specs; fail loudly on bad syntax or missing dirs."""
    out: dict[str, Path] = {}
    if not raw:
        return out
    for item in raw:
        if "=" not in item:
            raise SystemExit(
                f"Invalid --real-trajectories {item!r}; expected city=path "
                f"(e.g. milan=data/milan_trajectories)"
            )
        city, path_str = item.split("=", 1)
        city = city.strip()
        path_str = path_str.strip()
        if not city or not path_str:
            raise SystemExit(f"Invalid --real-trajectories {item!r}; empty city or path")
        path = Path(path_str)
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        else:
            path = path.resolve()
        if not path.is_dir():
            raise SystemExit(
                f"--real-trajectories {city}={path_str}: directory not found: {path}"
            )
        files = discover_real_trajectory_files(path)
        if not files:
            raise SystemExit(
                f"--real-trajectories {city}={path}: no user_*_trajectories.json files found"
            )
        out[city] = path
    return out


def build_windowed_imns_from_real_traj_dir(
    job: str,
    city: str,
    traj_dir: Path,
    output_gz: Path,
    *,
    window_days: int,
    window_stride_days: int,
    allow_short_final_window: bool,
    min_trajs: int,
    max_users: int | None,
    skip_existing: bool,
) -> WindowBuildStats:
    """Real ``user_*_trajectories.json`` folders → windowed IMNs (presegmented)."""
    stats = WindowBuildStats()
    if skip_existing and output_gz.is_file():
        _log(f"[skip] exists: {output_gz}")
        stats.skipped_existing = True
        return stats

    files = discover_real_trajectory_files(traj_dir)
    if not files:
        raise FileNotFoundError(f"No user_*_trajectories.json under {traj_dir}")
    if max_users is not None:
        files = files[:max_users]

    local_tz = resolve_city_timezone(city)
    user_frames: List[Tuple[Any, pd.DataFrame]] = []
    for uid, path in files:
        df = load_real_trajectory_json_as_df(path, local_tz=local_tz)
        if df.empty:
            continue
        user_frames.append((uid, df))
    if not user_frames:
        raise FileNotFoundError(f"No usable real trajectories under {traj_dir}")

    occupancy_start, occupancy_end = _job_day_bounds_from_dfs(
        [df for _, df in user_frames]
    )
    windows, allow_short_used = _apply_window_plan(
        job=job,
        stats=stats,
        occupancy_start=occupancy_start,
        occupancy_end=occupancy_end,
        window_days=window_days,
        window_stride_days=window_stride_days,
        allow_short_final_window=allow_short_final_window,
        calendar_city=city,
    )
    stats.n_users = len(user_frames)
    _log(f"  tz={local_tz}")

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    if output_gz.exists():
        output_gz.unlink()

    uid_map: dict[Any, int] = {}
    _process_users_with_calendar_windows(
        job=job,
        users=user_frames,
        windows=windows,
        output_gz=output_gz,
        uid_map=uid_map,
        stats=stats,
        min_trajs=min_trajs,
        traj_builder="presegmented",
        window_days=window_days,
        allow_short_final_window=allow_short_used,
        timezone=local_tz,
    )

    _log_window_stats(output_gz, stats)
    return stats


def _log_window_stats(output_gz: Path, stats: WindowBuildStats) -> None:
    _log(
        f"  → {output_gz}\n"
        f"     users={stats.n_users} windows={stats.n_windows} "
        f"imns_written={stats.n_imns_written} "
        f"skipped_too_few_trajs={stats.n_skipped_too_few_trajs} "
        f"skipped_short_final_windows={stats.n_skipped_short_final_window}"
    )


def _out_root(run_root: Path, out_subdir: str) -> Path:
    return run_root / OUTPUT_ROOT_NAME / out_subdir


def _iter_imn_cloning_jobs(run_root: Path) -> Iterator[tuple[str, Path, Path]]:
    exp1 = run_root / "exp1_local_mobility"
    if exp1.is_dir():
        for city_dir in sorted(exp1.iterdir()):
            traj_dir = city_dir / "synthetic_trajectories"
            if traj_dir.is_dir():
                label = f"exp1/{city_dir.name}"
                _, out_dir = generated_cell_paths(run_root, label, OUTPUT_ROOT_NAME)
                yield label, traj_dir, out_dir

    exp2 = run_root / "exp2_remote_mobility"
    if exp2.is_dir():
        for cell_dir in sorted(exp2.iterdir()):
            traj_dir = cell_dir / "synthetic_trajectories"
            if traj_dir.is_dir():
                label = f"exp2/{cell_dir.name}"
                _, out_dir = generated_cell_paths(run_root, label, OUTPUT_ROOT_NAME)
                yield label, traj_dir, out_dir

    yield from iter_exp3_imn_build_jobs(run_root, output_root_name=OUTPUT_ROOT_NAME)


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


def _stats_to_dict(stats: WindowBuildStats) -> dict[str, Any]:
    return {
        "n_users": stats.n_users,
        "n_windows": stats.n_windows,
        "n_imns_written": stats.n_imns_written,
        "n_skipped_too_few_trajs": stats.n_skipped_too_few_trajs,
        "n_skipped_short_final_window": stats.n_skipped_short_final_window,
        "n_failed": stats.n_failed,
        "failure_reason_counts": dict(stats.failure_reason_counts),
        "calendar_anchor_start": stats.calendar_anchor_start,
        "calendar_anchor_end": stats.calendar_anchor_end,
        "calendar_plan": stats.calendar_plan,
        "calendar_city": stats.calendar_city,
        "n_planned_windows": stats.n_planned_windows,
        "sanity_violations": stats.sanity_violations,
        "skipped_existing": bool(stats.skipped_existing),
    }


def _record_job_result(
    *,
    summary: dict[str, Any],
    all_inventory: List[dict[str, Any]],
    rebuilt_jobs: set[str],
    skipped_existing_jobs: List[str],
    label: str,
    input_path: str,
    output_gz: Path,
    stats: WindowBuildStats,
    elapsed_s: float,
) -> None:
    """Record job outputs unless --skip-existing preserved a prior run."""
    if stats.skipped_existing:
        skipped_existing_jobs.append(label)
        _log(f"[skip-existing] preserving prior summary/inventory for {label}")
        return
    rebuilt_jobs.add(label)
    all_inventory.extend(stats.inventory)
    summary["jobs"][label] = {
        "input": input_path,
        "output": str(output_gz),
        "elapsed_s": elapsed_s,
        **_stats_to_dict(stats),
    }


def run_emitted_window_sanity_check(
    inventory: Sequence[dict[str, Any]],
    *,
    window_days: int,
    allow_short_final_window: bool,
) -> List[str]:
    """Verify emitted IMNs use full calendar spans unless short-final is allowed."""
    violations: List[str] = []
    for row in inventory:
        status = str(row.get("status", ""))
        if not status.startswith("ok"):
            continue
        span = int(row["calendar_span_days"])
        is_short = bool(row.get("is_short_final"))
        if span == window_days:
            continue
        if is_short:
            # Intended leftover (Shenzhen May 22–27) or occupancy fallback with
            # --allow-short-final-window. Planned short windows are valid.
            continue
        violations.append(
            f"{row.get('job')} user={row.get('user_id')} "
            f"window={row.get('window_start')}..{row.get('window_end')} "
            f"calendar_span_days={span} (expected {window_days}"
            f"{', short-final allowed' if allow_short_final_window else ''})"
        )
    return violations


def _localize_windowed_output_path(out_raw: Any, output_root: Path | None) -> Path | None:
    """Map a job output path onto the current host's windowed output root.

    Prior summaries may carry absolute paths from another machine
    (for example ``<imn_run>/imn_from_trajectories_windowed/...``). When
    ``output_root`` is set, remapping keeps validation working after rsync.
    """
    if out_raw is None:
        return None
    path = Path(str(out_raw))
    if output_root is None:
        return path
    marker = OUTPUT_ROOT_NAME
    parts = path.parts
    if marker in parts:
        idx = parts.index(marker)
        return output_root.joinpath(*parts[idx + 1 :])
    return path


def collect_windowed_build_failures(
    summary: dict[str, Any],
    *,
    sanity_violations: Sequence[str],
    output_root: Path | None = None,
    only_labels: Sequence[str] | None = None,
) -> list[str]:
    """Return human-readable failures for job errors, bad outputs, or sanity issues."""
    failures: list[str] = []
    allowed = set(only_labels) if only_labels is not None else None
    for label, job in (summary.get("jobs") or {}).items():
        if allowed is not None and label not in allowed:
            continue
        if not isinstance(job, dict):
            failures.append(f"{label}: invalid job summary entry")
            continue
        if "error" in job:
            failures.append(f"{label}: {job['error']}")
            continue
        if job.get("skipped_existing"):
            continue
        out_path = _localize_windowed_output_path(job.get("output"), output_root)
        if out_path is None or not out_path.is_file() or out_path.stat().st_size <= 0:
            failures.append(
                f"{label}: missing or empty output "
                f"{out_path if out_path is not None else '(none)'}"
            )
            continue
        # Keep summary portable after rsync / cross-host merges.
        if output_root is not None:
            job["output"] = str(out_path)
        job_sanity = list(job.get("sanity_violations") or [])
        if job_sanity:
            failures.append(
                f"{label}: {len(job_sanity)} job-level sanity violation(s); "
                f"first={job_sanity[0]}"
            )
            continue
        if int(job.get("n_imns_written") or 0) <= 0:
            failures.append(f"{label}: no IMNs written")
    if sanity_violations:
        failures.append(
            f"emitted-window sanity: {len(sanity_violations)} violation(s); "
            f"first={sanity_violations[0]}"
        )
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
        "--window-days",
        type=int,
        default=7,
        help="Fixed calendar window length in days (default: 7).",
    )
    p.add_argument(
        "--window-stride-days",
        type=int,
        default=7,
        help="Calendar-day stride between window starts (default: 7).",
    )
    p.add_argument(
        "--allow-short-final-window",
        action="store_true",
        help=(
            "Occupancy-fallback only: include a leftover shorter than --window-days "
            "when the job has no intended city calendar. Do not use globally for "
            "Milan/Zurich/Shenzhen; extra occupancy would add extra Milan/Zurich "
            "windows. Shenzhen's intended May 22–27 window is already retained."
        ),
    )
    p.add_argument(
        "--only",
        choices=("all", "imn_cloning", "competitors", "real"),
        default="all",
        help=(
            "Which job groups to process (default: all = imn_cloning + competitors; "
            "real jobs run when --real-trajectories is provided)."
        ),
    )
    add_generated_cells_argument(p)
    p.add_argument(
        "--real-trajectories",
        action="append",
        default=None,
        metavar="CITY=PATH",
        help=(
            "Build windowed REAL IMNs from a trajectory folder. Repeatable. "
            "Example: --real-trajectories milan=data/milan_trajectories. "
            "Writes to imn_from_trajectories_windowed/<city>/imns.json.gz. "
            "Fails if path is missing or has no user_*_trajectories.json."
        ),
    )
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

    window_days = int(args.window_days)
    window_stride_days = int(args.window_stride_days)
    if window_days <= 0 or window_stride_days <= 0:
        raise SystemExit("--window-days and --window-stride-days must be positive")

    output_root = run_root / OUTPUT_ROOT_NAME

    real_specs = parse_real_trajectories_args(args.real_trajectories)
    if args.only == "real" and not real_specs:
        raise SystemExit("--only real requires one or more --real-trajectories city=path")

    building_generated = args.only in ("all", "imn_cloning")
    try:
        requested_cells, generated_jobs = resolve_generated_imn_jobs(
            run_root,
            args.generated_cells,
            output_root_name=OUTPUT_ROOT_NAME,
            building_generated=building_generated,
            discover_jobs=lambda: _iter_imn_cloning_jobs(run_root),
        )
    except GeneratedCellSelectionError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    selected_cells = [label for label, _, _ in generated_jobs]

    summary: dict[str, Any] = {
        "run_root": str(run_root),
        "output_root": str(output_root),
        "window_days": window_days,
        "window_stride_days": window_stride_days,
        "allow_short_final_window": bool(args.allow_short_final_window),
        "real_trajectories": {k: str(v) for k, v in real_specs.items()},
        "generated_cells_requested": requested_cells,
        "generated_cells_selected": selected_cells,
        "generated_utc": datetime.utcnow().isoformat() + "Z",
        "jobs": {},
    }
    all_inventory: List[dict[str, Any]] = []
    rebuilt_jobs: set[str] = set()
    skipped_existing_jobs: List[str] = []
    t_all = time.perf_counter()

    _log("=== Windowed IMN build ===")
    _log(f"run_root={run_root}")
    _log(f"output_root={output_root}")
    _log(f"window_days={window_days} window_stride_days={window_stride_days}")
    _log(f"allow_short_final_window={bool(args.allow_short_final_window)}")
    if real_specs:
        _log(f"real_trajectories={{{', '.join(f'{k}={v}' for k, v in real_specs.items())}}}")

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
        if real_specs and args.only in ("all", "real"):
            for city, traj_dir in sorted(real_specs.items()):
                out_gz = _out_root(run_root, city) / "imns.json.gz"
                _log(f"[dry-run] {city} input={traj_dir} output={out_gz}")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "imn_cloning"):
        _log("\n=== IMN-cloning (exp1 + exp2 + exp3) ===")
        for label, traj_dir, out_dir in generated_jobs:
            out_gz = out_dir / "imns.json.gz"
            _log(f"\n[{label}] {traj_dir}")
            t0 = time.perf_counter()
            try:
                stats = build_windowed_imns_from_user_dir(
                    label,
                    traj_dir,
                    out_gz,
                    window_days=window_days,
                    window_stride_days=window_stride_days,
                    allow_short_final_window=bool(args.allow_short_final_window),
                    min_trajs=args.min_trajs,
                    max_users=args.max_users,
                    skip_existing=args.skip_existing,
                )
                _record_job_result(
                    summary=summary,
                    all_inventory=all_inventory,
                    rebuilt_jobs=rebuilt_jobs,
                    skipped_existing_jobs=skipped_existing_jobs,
                    label=label,
                    input_path=str(traj_dir),
                    output_gz=out_gz,
                    stats=stats,
                    elapsed_s=round(time.perf_counter() - t0, 1),
                )
            except Exception as e:
                _log(f"  ERROR: {e}")
                summary["jobs"][label] = {
                    "input": str(traj_dir),
                    "output": str(out_gz),
                    "error": str(e),
                }
                rebuilt_jobs.add(label)

    if args.only in ("all", "competitors"):
        _log("\n=== Competitors (urban_epr, smolak) ===")
        for label, csv_path, out_dir, user_col in _iter_competitor_jobs(run_root):
            out_gz = out_dir / "imns.json.gz"
            _log(f"\n[{label}] {csv_path.name}")
            t0 = time.perf_counter()
            try:
                stats = build_windowed_imns_from_competitor_csv(
                    label,
                    csv_path,
                    out_gz,
                    user_column=user_col,
                    window_days=window_days,
                    window_stride_days=window_stride_days,
                    allow_short_final_window=bool(args.allow_short_final_window),
                    min_trajs=args.min_trajs,
                    max_users=args.max_users,
                    skip_existing=args.skip_existing,
                    city=label.split("/", 1)[-1],
                )
                _record_job_result(
                    summary=summary,
                    all_inventory=all_inventory,
                    rebuilt_jobs=rebuilt_jobs,
                    skipped_existing_jobs=skipped_existing_jobs,
                    label=label,
                    input_path=str(csv_path),
                    output_gz=out_gz,
                    stats=stats,
                    elapsed_s=round(time.perf_counter() - t0, 1),
                )
            except Exception as e:
                _log(f"  ERROR: {e}")
                summary["jobs"][label] = {
                    "input": str(csv_path),
                    "output": str(out_gz),
                    "error": str(e),
                }
                rebuilt_jobs.add(label)

    if real_specs and args.only in ("all", "real"):
        _log("\n=== Real trajectories (windowed) ===")
        for city, traj_dir in sorted(real_specs.items()):
            label = f"real/{city}"
            out_dir = _out_root(run_root, city)
            out_gz = out_dir / "imns.json.gz"
            _log(f"\n[{label}] {traj_dir}")
            t0 = time.perf_counter()
            try:
                stats = build_windowed_imns_from_real_traj_dir(
                    label,
                    city,
                    traj_dir,
                    out_gz,
                    window_days=window_days,
                    window_stride_days=window_stride_days,
                    allow_short_final_window=bool(args.allow_short_final_window),
                    min_trajs=args.min_trajs,
                    max_users=args.max_users,
                    skip_existing=args.skip_existing,
                )
                _record_job_result(
                    summary=summary,
                    all_inventory=all_inventory,
                    rebuilt_jobs=rebuilt_jobs,
                    skipped_existing_jobs=skipped_existing_jobs,
                    label=label,
                    input_path=str(traj_dir),
                    output_gz=out_gz,
                    stats=stats,
                    elapsed_s=round(time.perf_counter() - t0, 1),
                )
            except Exception as e:
                _log(f"  ERROR: {e}")
                summary["jobs"][label] = {
                    "input": str(traj_dir),
                    "output": str(out_gz),
                    "error": str(e),
                }
                rebuilt_jobs.add(label)

    inventory_path = output_root / "window_inventory.csv"
    summary_path = output_root / "build_summary.json"

    # Merge with any previous inventory/summary.
    # Only jobs actually rebuilt this invocation replace prior rows/stats.
    prior_inventory: List[dict[str, Any]] = []
    if inventory_path.is_file():
        try:
            prior_df = pd.read_csv(inventory_path)
            if not prior_df.empty and "job" in prior_df.columns:
                keep = prior_df.loc[~prior_df["job"].astype(str).isin(rebuilt_jobs)]
                prior_inventory = keep.to_dict(orient="records")
        except Exception as exc:
            _log(f"[warn] could not merge prior inventory: {exc}")

    merged_inventory = prior_inventory + all_inventory
    pd.DataFrame(
        merged_inventory,
        columns=[
            "job",
            "user_id",
            "window_start",
            "window_end",
            "calendar_span_days",
            "n_observed_days",
            "n_points",
            "n_trajs",
            "is_short_final",
            "status",
        ],
    ).to_csv(inventory_path, index=False)

    sanity_violations = run_emitted_window_sanity_check(
        merged_inventory,
        window_days=window_days,
        allow_short_final_window=bool(args.allow_short_final_window),
    )

    if summary_path.is_file():
        try:
            prior_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            prior_jobs = dict(prior_summary.get("jobs") or {})
            # Only overwrite jobs that were actually rebuilt (or errored) this run.
            prior_jobs.update(summary["jobs"])
            summary["jobs"] = prior_jobs
        except Exception as exc:
            _log(f"[warn] could not merge prior build_summary: {exc}")

    summary["skipped_existing_jobs"] = list(skipped_existing_jobs)
    summary["rebuilt_jobs"] = sorted(rebuilt_jobs)
    summary["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    summary["sanity_check"] = {
        "emitted_window_span_ok": len(sanity_violations) == 0,
        "n_violations": len(sanity_violations),
        "violations": sanity_violations[:20],
    }
    summary["totals"] = {
        "n_users": sum(j.get("n_users", 0) for j in summary["jobs"].values() if "error" not in j),
        "n_windows": sum(j.get("n_windows", 0) for j in summary["jobs"].values() if "error" not in j),
        "n_imns_written": sum(
            j.get("n_imns_written", 0) for j in summary["jobs"].values() if "error" not in j
        ),
        "n_skipped_too_few_trajs": sum(
            j.get("n_skipped_too_few_trajs", 0)
            for j in summary["jobs"].values()
            if "error" not in j
        ),
        "n_skipped_short_final_window": sum(
            j.get("n_skipped_short_final_window", 0)
            for j in summary["jobs"].values()
            if "error" not in j
        ),
        "inventory_rows": len(merged_inventory),
    }
    # Scoped --only runs merge prior jobs into build_summary for inventory
    # continuity, but must not fail the exit code on untouched prior entries
    # (e.g. stale real/* paths under an online_generation run when this
    # invocation was --only imn_cloning). Score only jobs this run touched.
    only_labels = None
    if args.only != "all":
        only_labels = sorted(set(rebuilt_jobs) | set(skipped_existing_jobs))
    failures = collect_windowed_build_failures(
        summary,
        sanity_violations=sanity_violations,
        output_root=output_root,
        only_labels=only_labels,
    )
    summary["ok"] = len(failures) == 0
    summary["failures"] = failures
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _log(f"\n=== Done in {summary['elapsed_s']}s ===")
    _log(f"Summary: {summary_path}")
    _log(f"Inventory: {inventory_path}")
    _log(f"Totals: {summary['totals']}")
    if skipped_existing_jobs:
        _log(f"skipped_existing_jobs={skipped_existing_jobs}")
    if sanity_violations:
        _log(f"SANITY FAIL: {len(sanity_violations)} emitted windows with wrong calendar span")
        for v in sanity_violations[:5]:
            _log(f"  {v}")
    else:
        _log(
            "Sanity OK: all emitted IMNs have calendar_span_days == window_days "
            "(or allowed short-final windows only)"
        )
    if failures:
        _log(f"FAILED: {len(failures)} issue(s)")
        for item in failures:
            _log(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
