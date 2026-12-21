#!/usr/bin/env python3
"""
Build city-scale MOBIS trip IMNs with bbox user/trip filtering.

Standalone Zurich/MOBIS dataset builder: home-city eligibility, personal-car
leg filtering, trip-point construction (LV95→WGS84 + CH filter), strict-OD
bbox retention, and IMN orchestration live in this script. Shared IMN
algorithms remain in ``libs/individual_mobility_network.py`` and
``imn_generation.py``.

Pipeline (default: personal-car trip mode):
  1. Home-city household pool + month + min-legs eligibility.
  2. Optional personal-car leg filter (mode / detected_mode) before trip trajectories.
  3. Trip trajectories via ``legs_to_point_table`` (includes CH filter).
  4. Per user: strict OD-inside trips within the configured bbox.
  5. Keep users with retained strict-OD car trips >= --min-retained-car-trips (default).
     With ``--mode-filter none``, user selection uses ``--inside-fraction-min``
     instead (legacy inside_trip_fraction rule). ``--inside-fraction-min`` is
     ignored under personal-car mode.

Does not modify ``run_mobis_imn.py`` or ``src/`` (legacy callers still use that script).

City and bbox are configurable. Output paths default to the supplied ``--city``
(``data/<city>_…``, ``reports/<city>_imn_build/``).

Example (Zurich paper path; every meaningful setting shown explicitly):

  python3 scripts/build_imn_mobis_city_trips.py \\
      --city zurich \\
      --home-city zurich \\
      --bbox 47.1757,8.3386,47.7467,9.0198 \\
      --legs-path data/data_MOBIS/tracking/legs.csv \\
      --participants-path data/data_MOBIS/tracking/participants.csv \\
      --month 2019-11 \\
      --min-legs 20 \\
      --min-trajs 2 \\
      --max-trip-duration-hours 24 \\
      --mode-filter personal-car \\
      --car-mode-column mode \\
      --car-mode-value 'Mode::Car' \\
      --min-retained-car-trips 20 \\
      --output data/zurich_imn.json.gz \\
      --trajectories-dir data/zurich_trajectories \\
      --participant-map data/zurich_participant_map.json \\
      --report-dir reports/zurich_imn_build \\
      --overwrite

Optional: ``--write-points-csv --points-csv data/<city>_points.csv`` to export points.
Optional: ``--n-users N`` to cap users after the bbox retention filter.
POI enrichment is separate: add_poi_to_imns.py --timing-json → data/<city>_imn_poi.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "libs"))

from individual_mobility_network import build_imn  # noqa: E402
from imn_generation import (  # noqa: E402
    agenda_converter,
    clear_tuples4json,
    trajectories_from_presegmented_points,
)
from scripts.dataset_prep_timing import write_timing_summary  # noqa: E402
from src.config.cities import get_city_bbox, list_city_keys  # noqa: E402

try:
    from pyproj import Transformer
except ImportError as e:
    raise SystemExit(
        "pyproj is required for MOBIS (EPSG:2056 → WGS84). Install with: pip install pyproj"
    ) from e

DEFAULT_CITY = "zurich"
DEFAULT_FRACTION_MIN = 0.80
WARN_USERS_BELOW = 900
DEFAULT_CAR_MODE_VALUE = "Mode::Car"
# Internal CSV scan size for MOBIS legs (not a user-facing knob).
LEGS_CHUNK_SIZE = 1_000_000

# Same as run_mobis_imn.LEG_COLS plus mode columns loaded in this script only.
LEG_COLS_WITH_MODE = [
    "participant_id",
    "leg_id",
    "trip_id",
    "started_at",
    "finished_at",
    "start_x",
    "start_y",
    "mid_x",
    "mid_y",
    "end_x",
    "end_y",
    "implausible",
    "mode",
    "detected_mode",
]


# ---------------------------------------------------------------------------
# MOBIS dataset helpers (formerly used via dynamic import of run_mobis_imn.py).
# Shared IMN core remains in libs/ + imn_generation.py.
# ---------------------------------------------------------------------------
LV95_TO_WGS84 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
# Rough Switzerland bounds after WGS84 reprojection (drops obvious bad rows abroad).
CH_LON_MIN, CH_LON_MAX = 5.5, 11.5
CH_LAT_MIN, CH_LAT_MAX = 45.5, 48.5

# Deterministic MOBIS survey household rules (--home-city).
# A participant matches if hh_kanton (case-insensitive) is listed OR hh_postcode is in range.
# Rules are fixed in code; changing them changes which IMNs are built.
# Pool sizes (2019-11, typical): zurich ≫ bern ≳ geneva for cohort size when --n-users is omitted.
HOME_CITY_RULES: dict[str, tuple[frozenset[str], tuple[int, int] | None]] = {
    "geneva": (frozenset({"genève", "geneve", "geneva", "ge"}), (1200, 1299)),
    "lausanne": (frozenset(), (1000, 1019)),
    "zurich": (frozenset({"zürich", "zurich", "zh"}), (8000, 8099)),
    "bern": (frozenset({"bern", "be"}), (3000, 3099)),
    "basel": (frozenset({"basel-stadt", "basel-landschaft"}), (4000, 4159)),
    "lucerne": (frozenset({"luzern"}), (6000, 6019)),
    "vaud": (frozenset({"vaud"}), None),
    "aargau": (frozenset({"aargau", "ag"}), None),
}


def _to_unix_seconds(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (ts - epoch).dt.total_seconds().astype("float64")


def _reproject(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = LV95_TO_WGS84.transform(xs.astype(float), ys.astype(float))
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


def load_home_city_participants(participants_path: Path, city: str) -> set[str]:
    """Participants whose MOBIS survey household matches a fixed --home-city rule."""
    if city not in HOME_CITY_RULES:
        raise ValueError(
            f"Unknown home city {city!r}; choose from: {', '.join(sorted(HOME_CITY_RULES))}"
        )
    kantons, pc_range = HOME_CITY_RULES[city]
    df = pd.read_csv(
        participants_path,
        usecols=["participant_id", "hh_postcode", "hh_kanton"],
    )
    pid = df["participant_id"].astype(str).str.strip()
    kanton = df["hh_kanton"].astype(str).str.strip().str.lower()
    by_kanton = kanton.isin(kantons) if kantons else pd.Series(False, index=df.index)
    if pc_range is not None:
        lo, hi = pc_range
        postcode = pd.to_numeric(df["hh_postcode"], errors="coerce")
        by_postcode = postcode.between(lo, hi)
    else:
        by_postcode = pd.Series(False, index=df.index)
    mask = (by_kanton | by_postcode) & pid.str.len().gt(0)
    return set(pid.loc[mask])

def _select_top_by_leg_counts(
    counts: dict[str, int],
    n_users: int | None,
    min_legs: int,
    *,
    pool: set[str] | None,
    context: str,
) -> list[str]:
    if pool is not None:
        counts = {pid: c for pid, c in counts.items() if pid in pool}
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    eligible = [pid for pid, c in ranked if c >= min_legs]
    selected = eligible if n_users is None else eligible[:n_users]
    if not selected:
        pool_note = f" (home-city pool: {len(pool):,})" if pool is not None else ""
        raise SystemExit(
            f"No participants have >= {min_legs} legs {context}{pool_note}."
        )
    if n_users is not None and len(selected) < n_users:
        pool_note = f" (home-city pool: {len(pool):,})" if pool is not None else ""
        raise SystemExit(
            f"Only {len(selected)} participants have >= {min_legs} legs {context}"
            f"{pool_note}; requested {n_users}."
        )
    return selected
def parse_month(month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Calendar month YYYY-MM → [start, end) in UTC (filter on leg started_at)."""
    try:
        start = pd.Timestamp(f"{month}-01", tz="UTC")
    except ValueError as e:
        raise SystemExit(f"Invalid --month {month!r}; use YYYY-MM (e.g. 2019-10).") from e
    end = start + pd.offsets.MonthBegin(1)
    return start, end


def resolve_build_period(
    month: str, period_end: str | None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Month window, optionally shortened by an exclusive UTC ``--period-end`` date.

    ``period_end`` is YYYY-MM-DD at 00:00 UTC. Legs with ``started_at`` in
    ``[month start, period_end)`` are kept. Omit it to use the full month.
    """
    start, month_end = parse_month(month)
    if not period_end:
        return start, month_end
    text = str(period_end).strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise SystemExit(
            f"Invalid --period-end {period_end!r}; use YYYY-MM-DD (exclusive, UTC)."
        )
    try:
        end = pd.Timestamp(text, tz="UTC")
    except ValueError as e:
        raise SystemExit(
            f"Invalid --period-end {period_end!r}; use YYYY-MM-DD (exclusive, UTC)."
        ) from e
    if end <= start or end > month_end:
        raise SystemExit(
            f"--period-end {end.date().isoformat()} must be after "
            f"{start.date().isoformat()} and on or before "
            f"{month_end.date().isoformat()} "
            f"(exclusive UTC end inside --month {month})."
        )
    return start, end


def top_participants_in_period(
    legs_path: Path,
    n_users: int | None,
    min_legs: int,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    chunk_size: int,
    *,
    pool: set[str] | None = None,
) -> list[str]:
    """One pass: most legs in [period_start, period_end) by started_at."""
    counts: dict[str, int] = {}
    n_read = 0
    t0 = time.perf_counter()
    for chunk in pd.read_csv(
        legs_path, usecols=["participant_id", "started_at"], chunksize=chunk_size
    ):
        n_read += len(chunk)
        st = pd.to_datetime(chunk["started_at"], utc=True, errors="coerce")
        in_period = (st >= period_start) & (st < period_end)
        sub = chunk.loc[in_period, "participant_id"].astype(str)
        for pid, c in sub.value_counts().items():
            if pool is None or pid in pool:
                counts[pid] = counts.get(pid, 0) + int(c)
    print(f"  scanned {n_read:,} leg rows in {time.perf_counter() - t0:.1f}s")
    return _select_top_by_leg_counts(
        counts,
        n_users,
        min_legs,
        pool=pool,
        context=f"in {period_start:%Y-%m}",
    )
def clean_legs(legs: pd.DataFrame, drop_implausible: bool = True) -> pd.DataFrame:
    """Drop implausible legs and rows with non-finite coordinates."""
    legs = legs.copy()
    if drop_implausible and "implausible" in legs.columns:
        impl = legs["implausible"]
        if impl.dtype == object or str(impl.dtype) == "string":
            bad = impl.astype(str).str.upper().isin({"TRUE", "1", "T", "YES"})
        else:
            bad = impl.astype(bool)
        legs = legs.loc[~bad]

    coord_cols = ["start_x", "start_y", "end_x", "end_y"]
    for c in coord_cols:
        legs = legs.loc[legs[c].notna() & np.isfinite(legs[c].astype(float))]
    return legs.reset_index(drop=True)
def _format_trip_id(value) -> str | None:
    if pd.isna(value):
        return None
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        return str(int(float(s)))
    except (TypeError, ValueError):
        return s


def _trip_key(participant_id: str, trip_id, leg_id: str) -> str:
    """MOBIS trip_id when present; otherwise one synthetic trip per leg."""
    tid = _format_trip_id(trip_id)
    if tid is not None:
        return tid
    return f"leg_{leg_id}"


def _enrich_legs(legs: pd.DataFrame) -> pd.DataFrame:
    """Parse times and WGS84 coordinates per leg row; drop rows with bad times."""
    legs = legs.copy()
    legs["participant_id"] = legs["participant_id"].astype(str)
    legs["leg_id"] = legs["leg_id"].astype(str)

    t0 = _to_unix_seconds(legs["started_at"])
    t1 = _to_unix_seconds(legs["finished_at"])
    ok = t0.notna() & t1.notna()
    legs = legs.loc[ok].reset_index(drop=True)
    t0 = t0.loc[ok].reset_index(drop=True)
    t1 = t1.loc[ok].reset_index(drop=True)
    swap = t1 < t0
    if swap.any():
        t0, t1 = t0.where(~swap, t1), t1.where(~swap, t0)
    same = t1 <= t0
    if same.any():
        t1 = t1 + same.astype("float64")
    tm = (t0 + t1) / 2.0

    mid_x = legs["mid_x"].fillna(legs["start_x"])
    mid_y = legs["mid_y"].fillna(legs["start_y"])

    legs["_t0"] = t0
    legs["_t1"] = t1
    legs["_tm"] = tm
    legs["_lon_s"], legs["_lat_s"] = _reproject(
        legs["start_x"].to_numpy(), legs["start_y"].to_numpy()
    )
    legs["_lon_m"], legs["_lat_m"] = _reproject(mid_x.to_numpy(), mid_y.to_numpy())
    legs["_lon_e"], legs["_lat_e"] = _reproject(
        legs["end_x"].to_numpy(), legs["end_y"].to_numpy()
    )
    return legs


def _filter_bbox(points: pd.DataFrame, legs: pd.DataFrame, id_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    in_ch = (
        points["longitude"].between(CH_LON_MIN, CH_LON_MAX)
        & points["latitude"].between(CH_LAT_MIN, CH_LAT_MAX)
    )
    keep = points.assign(_in_ch=in_ch).groupby(id_col, sort=False)["_in_ch"].all()
    kept_ids = set(keep[keep].index)
    points = points.loc[points[id_col].isin(kept_ids)].reset_index(drop=True)
    if id_col == "leg_id":
        legs = legs.loc[legs["leg_id"].isin(kept_ids)].reset_index(drop=True)
    else:
        legs = legs.loc[legs["trajectory_id"].isin(kept_ids)].reset_index(drop=True)
    return points, legs
def _drop_long_trips(legs: pd.DataFrame, max_trip_duration_hours: float) -> pd.DataFrame:
    if max_trip_duration_hours <= 0:
        return legs
    legs = legs.copy()
    legs["trajectory_id"] = [
        _trip_key(p, t, l)
        for p, t, l in zip(
            legs["participant_id"],
            legs["trip_id"] if "trip_id" in legs.columns else [None] * len(legs),
            legs["leg_id"],
        )
    ]
    span_h = legs.groupby(["participant_id", "trajectory_id"], sort=False)["started_at"].apply(
        lambda s: (
            pd.to_datetime(s, utc=True).max() - pd.to_datetime(s, utc=True).min()
        ).total_seconds()
        / 3600.0
    )
    bad = span_h[span_h > max_trip_duration_hours].index
    if len(bad) == 0:
        return legs.drop(columns=["trajectory_id"], errors="ignore")
    bad_set = set(bad)
    mask = [
        (row.participant_id, row.trajectory_id) not in bad_set
        for row in legs[["participant_id", "trajectory_id"]].itertuples(index=False)
    ]
    return legs.loc[mask].drop(columns=["trajectory_id"], errors="ignore").reset_index(drop=True)


def legs_to_point_table(
    legs: pd.DataFrame,
    *,
    unit: str = "leg",
    max_trip_duration_hours: float = 24.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if unit == "trip":
        return _legs_to_points_per_trip(legs, max_trip_duration_hours=max_trip_duration_hours)
    return _legs_to_points_per_leg(legs)


def _legs_to_points_per_leg(legs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One MOBIS leg → one trajectory (3 points: start, mid, end)."""
    legs = _enrich_legs(legs)
    n = len(legs)
    pid = legs["participant_id"].to_numpy()
    lid = legs["leg_id"].to_numpy()
    longitude = np.column_stack([legs["_lon_s"], legs["_lon_m"], legs["_lon_e"]]).ravel()
    latitude = np.column_stack([legs["_lat_s"], legs["_lat_m"], legs["_lat_e"]]).ravel()
    timestamp = np.column_stack([legs["_t0"], legs["_tm"], legs["_t1"]]).ravel()

    points = pd.DataFrame(
        {
            "participant_id": np.repeat(pid, 3),
            "trajectory_id": np.repeat(lid, 3),
            "leg_id": np.repeat(lid, 3),
            "point_seq": np.tile([0, 1, 2], n),
            "longitude": longitude,
            "latitude": latitude,
            "timestamp": timestamp,
        }
    )
    points, legs = _filter_bbox(points, legs, "leg_id")
    legs = legs.drop(
        columns=[c for c in legs.columns if c.startswith("_")],
        errors="ignore",
    )
    return points, legs


def _legs_to_points_per_trip(
    legs: pd.DataFrame, *, max_trip_duration_hours: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Legs sharing trip_id → one trajectory: concatenate each leg's start/mid/end in time order.
    build_imn uses trajectory start (= first leg start) and end (= last leg end).
    """
    legs = _enrich_legs(legs)
    legs = _drop_long_trips(legs, max_trip_duration_hours)
    if legs.empty:
        return pd.DataFrame(), legs

    trip_ids = [
        _trip_key(p, t, l)
        for p, t, l in zip(
            legs["participant_id"],
            legs["trip_id"] if "trip_id" in legs.columns else [None] * len(legs),
            legs["leg_id"],
        )
    ]
    legs["trajectory_id"] = trip_ids
    legs = legs.sort_values(
        ["participant_id", "trajectory_id", "_t0", "leg_id"]
    ).reset_index(drop=True)

    rows: list[dict] = []
    for (_, traj_id), grp in legs.groupby(["participant_id", "trajectory_id"], sort=False):
        seq = 0
        for _, leg in grp.iterrows():
            for j, (lon, lat, ts) in enumerate(
                [
                    (leg["_lon_s"], leg["_lat_s"], leg["_t0"]),
                    (leg["_lon_m"], leg["_lat_m"], leg["_tm"]),
                    (leg["_lon_e"], leg["_lat_e"], leg["_t1"]),
                ]
            ):
                rows.append(
                    {
                        "participant_id": leg["participant_id"],
                        "trajectory_id": traj_id,
                        "leg_id": leg["leg_id"],
                        "point_seq": seq,
                        "longitude": float(lon),
                        "latitude": float(lat),
                        "timestamp": float(ts),
                    }
                )
                seq += 1

    points = pd.DataFrame(rows)
    points, legs = _filter_bbox(points, legs, "trajectory_id")
    legs = legs.drop(
        columns=[c for c in legs.columns if c.startswith("_")],
        errors="ignore",
    )
    return points, legs
def _first_mismatch_mask(
    got: np.ndarray, expected: np.ndarray, *, rtol: float = 1e-9, atol: float = 1e-9
) -> np.ndarray:
    return ~np.isclose(got, expected, rtol=rtol, atol=atol, equal_nan=False)


def _validate_leg_points_vectorized(points: pd.DataFrame, legs: pd.DataFrame) -> None:
    """O(n) check: each leg_id has start/mid/end rows matching enriched leg coords."""
    legs = legs.set_index("leg_id", drop=False)
    leg_ids = legs.index.astype(str)

    sizes = points.groupby("leg_id", sort=False).size()
    if len(sizes) != len(leg_ids):
        missing = set(leg_ids) - set(sizes.index.astype(str))
        extra = set(sizes.index.astype(str)) - set(leg_ids)
        detail = ""
        if missing:
            detail += f"; missing legs in points e.g. {next(iter(missing))}"
        if extra:
            detail += f"; extra legs in points e.g. {next(iter(extra))}"
        raise AssertionError(
            f"leg_id sets differ: {len(leg_ids)} legs vs {len(sizes)} in points{detail}"
        )

    bad_size = sizes[sizes != 3]
    if len(bad_size):
        lid = str(bad_size.index[0])
        raise AssertionError(f"leg {lid}: expected 3 points, got {int(bad_size.iloc[0])}")

    pts = points.sort_values(["leg_id", "point_seq"]).reset_index(drop=True)
    leg_sub = legs.loc[pts["leg_id"].to_numpy()].reset_index(drop=True)

    if not (pts["participant_id"].to_numpy() == leg_sub["participant_id"].to_numpy()).all():
        bad = np.where(pts["participant_id"].to_numpy() != leg_sub["participant_id"].to_numpy())[0]
        lid = pts.iloc[int(bad[0])]["leg_id"]
        raise AssertionError(f"leg {lid}: participant mismatch")

    for seq, (lon_c, lat_c, t_c) in enumerate(
        [("_lon_s", "_lat_s", "_t0"), ("_lon_m", "_lat_m", "_tm"), ("_lon_e", "_lat_e", "_t1")]
    ):
        mask = pts["point_seq"].to_numpy() == seq
        if not mask.any():
            raise AssertionError(f"no point_seq={seq} rows in points table")
        got_lon = pts.loc[mask, "longitude"].to_numpy(dtype=float)
        got_lat = pts.loc[mask, "latitude"].to_numpy(dtype=float)
        got_ts = pts.loc[mask, "timestamp"].to_numpy(dtype=float)
        exp_lon = leg_sub.loc[mask, lon_c].to_numpy(dtype=float)
        exp_lat = leg_sub.loc[mask, lat_c].to_numpy(dtype=float)
        exp_ts = leg_sub.loc[mask, t_c].to_numpy(dtype=float)
        bad = (
            _first_mismatch_mask(got_lon, exp_lon)
            | _first_mismatch_mask(got_lat, exp_lat)
            | _first_mismatch_mask(got_ts, exp_ts)
        )
        if bad.any():
            lid = pts.loc[mask, "leg_id"].iloc[int(np.where(bad)[0][0])]
            raise AssertionError(f"leg {lid} point {seq}: coord/timestamp mismatch")


def validate_point_table(
    points: pd.DataFrame, legs: pd.DataFrame, *, unit: str = "leg"
) -> None:
    """Verify point rows match source legs (per-leg or concatenated per trip)."""
    legs = _enrich_legs(legs)
    if unit == "trip" and "trajectory_id" not in legs.columns:
        legs["trajectory_id"] = [
            _trip_key(p, t, l)
            for p, t, l in zip(
                legs["participant_id"],
                legs["trip_id"] if "trip_id" in legs.columns else [None] * len(legs),
                legs["leg_id"],
            )
        ]

    _validate_leg_points_vectorized(points, legs)

    if unit == "trip":
        exp = legs.groupby("trajectory_id", sort=False).size() * 3
        got = points.groupby("trajectory_id", sort=False).size()
        if not exp.index.equals(got.index):
            raise AssertionError("trajectory_id sets differ between legs and points")
        mismatch = exp != got.reindex(exp.index)
        if mismatch.any():
            tid = mismatch.index[mismatch.argmax()]
            raise AssertionError(
                f"trip {tid}: expected {int(exp.loc[tid])} points, got {int(got.loc[tid])}"
            )


def build_imns_from_points(
    points: pd.DataFrame,
    participant_map: dict[str, int],
    output_gz: Path,
    trajectories_dir: Path | None,
    min_trajs_no: int,
) -> dict[str, str]:
    output_gz.parent.mkdir(parents=True, exist_ok=True)
    if output_gz.exists():
        output_gz.unlink()
    if trajectories_dir:
        trajectories_dir.mkdir(parents=True, exist_ok=True)

    points = points.copy()
    points["id"] = points["participant_id"].map(participant_map)
    if points["id"].isna().any():
        raise ValueError("participant_map missing entries for some rows")

    statuses: dict[str, str] = {}
    for user_count, (participant_id, user_df) in enumerate(
        points.groupby("participant_id", sort=True), start=1
    ):
        t_user = time.perf_counter()
        uid_int = participant_map[participant_id]
        if "trajectory_id" not in user_df.columns:
            user_df = user_df.rename(columns={"leg_id": "trajectory_id"})
        trajs_dict = trajectories_from_presegmented_points(
            user_df, uid_int, "trajectory_id"
        )

        if trajectories_dir and len(trajs_dict) > min_trajs_no:
            traj_record = {
                "uid": participant_id,
                "uid_internal": uid_int,
                "num_trajectories": len(trajs_dict),
                "trajectories": trajs_dict,
            }
            traj_path = trajectories_dir / f"user_{participant_id}_trajectories.json"
            with open(traj_path, "w", encoding="utf-8") as fout:
                json.dump(
                    clear_tuples4json(traj_record),
                    fout,
                    default=agenda_converter,
                )

        imh = {"uid": participant_id, "trajectories": trajs_dict}

        if len(trajs_dict) <= min_trajs_no:
            statuses[participant_id] = f"skipped ({len(trajs_dict)} trajectories)"
            print(f"[{user_count}] {participant_id}: {statuses[participant_id]}")
            continue

        imn = build_imn(imh)
        elapsed = time.perf_counter() - t_user
        if imn is not None:
            imn["uid"] = participant_id
            imn["uid_internal"] = uid_int
            line = json.dumps(clear_tuples4json(imn), default=agenda_converter) + "\n"
            with gzip.open(output_gz, "ab") as fout:
                fout.write(line.encode("utf-8"))
            statuses[participant_id] = f"ok ({len(trajs_dict)} trajectories)"
            print(
                f"[{user_count}] {participant_id}: IMN created "
                f"({len(trajs_dict)} trajectories, {elapsed:.1f}s)"
            )
        else:
            statuses[participant_id] = f"failed ({len(trajs_dict)} trajectories)"
            print(f"[{user_count}] {participant_id}: IMN failed ({elapsed:.1f}s)")

    return statuses


def load_legs_for_participants_with_mode(
    legs_path: Path,
    participant_ids: list[str],
    chunk_size: int,
    period_start: pd.Timestamp | None = None,
    period_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load MOBIS legs including ``mode`` and ``detected_mode`` (this script only)."""
    want = set(participant_ids)
    parts: list[pd.DataFrame] = []
    n_read = 0
    n_kept = 0
    t0 = time.perf_counter()
    for chunk in pd.read_csv(legs_path, usecols=LEG_COLS_WITH_MODE, chunksize=chunk_size):
        n_read += len(chunk)
        mask = chunk["participant_id"].astype(str).isin(want)
        if period_start is not None and period_end is not None:
            st = pd.to_datetime(chunk["started_at"], utc=True, errors="coerce")
            mask &= (st >= period_start) & (st < period_end)
        sub = chunk.loc[mask]
        if len(sub):
            n_kept += len(sub)
            parts.append(sub)
        if n_read % (chunk_size * 4) == 0:
            print(f"  … scanned {n_read:,} / ~6.3M leg rows (in progress)", flush=True)
    print(
        f"  scanned {n_read:,} leg rows, kept {n_kept:,} "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    if not parts:
        raise SystemExit("No leg rows found for selected participants / period.")
    return pd.concat(parts, ignore_index=True)


def filter_personal_car_legs(
    legs: pd.DataFrame,
    *,
    car_mode_column: str,
    car_mode_value: str,
) -> pd.DataFrame:
    if car_mode_column not in legs.columns:
        raise SystemExit(
            f"Car mode column {car_mode_column!r} missing from legs "
            f"(available: {sorted(legs.columns)})"
        )
    col = legs[car_mode_column].astype(str)
    kept = legs.loc[col == car_mode_value].copy()
    return kept.reset_index(drop=True)


def _retained_trip_stats(series: pd.Series) -> Dict[str, float]:
    if series.empty:
        return {"min": 0, "median": 0.0, "mean": 0.0, "max": 0}
    return {
        "min": int(series.min()),
        "median": float(series.median()),
        "mean": round(float(series.mean()), 2),
        "max": int(series.max()),
    }


def _parse_bbox(spec: str) -> Tuple[float, float, float, float]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 4:
        raise SystemExit(f"--bbox expects min_lat,min_lon,max_lat,max_lon; got {spec!r}")
    min_lat, min_lon, max_lat, max_lon = (float(x) for x in parts)
    if min_lat >= max_lat or min_lon >= max_lon:
        raise SystemExit(f"Invalid bbox: {spec!r}")
    return min_lat, min_lon, max_lat, max_lon


def _bbox_csv_from_city(city: str) -> str:
    min_lat, min_lon, max_lat, max_lon = get_city_bbox(city)
    return f"{min_lat},{min_lon},{max_lat},{max_lon}"


def _in_bbox(lat: float, lon: float, bbox: Tuple[float, float, float, float]) -> bool:
    min_lat, min_lon, max_lat, max_lon = bbox
    return min_lat <= lat <= max_lat and min_lon <= lon <= max_lon


def _strict_od_inside(grp: pd.DataFrame, bbox: Tuple[float, float, float, float]) -> bool:
    g = grp.sort_values(["timestamp", "point_seq"], na_position="last")
    if g.empty:
        return False
    lat0 = float(g.iloc[0]["latitude"])
    lon0 = float(g.iloc[0]["longitude"])
    lat1 = float(g.iloc[-1]["latitude"])
    lon1 = float(g.iloc[-1]["longitude"])
    return _in_bbox(lat0, lon0, bbox) and _in_bbox(lat1, lon1, bbox)


def _trip_retention_table(
    points: pd.DataFrame, bbox: Tuple[float, float, float, float]
) -> pd.DataFrame:
    rows: List[dict] = []
    for (uid, tid), grp in points.groupby(["participant_id", "trajectory_id"], sort=False):
        rows.append(
            {
                "uid": str(uid),
                "trajectory_id": str(tid),
                "n_points": int(len(grp)),
                "strict_od_inside": _strict_od_inside(grp, bbox),
            }
        )
    return pd.DataFrame(rows)


def _user_fraction_stats(trip_df: pd.DataFrame) -> pd.DataFrame:
    orig = trip_df.groupby("uid").size().rename("original_trip_count")
    kept = trip_df[trip_df["strict_od_inside"]].groupby("uid").size().rename("retained_trip_count")
    out = orig.to_frame().join(kept, how="left").fillna(0)
    out["retained_trip_count"] = out["retained_trip_count"].astype(int)
    out["inside_trip_fraction"] = out["retained_trip_count"] / out["original_trip_count"]
    return out.reset_index()


def _filter_points_to_retained(
    points: pd.DataFrame, trip_df: pd.DataFrame, kept_uids: set[str]
) -> pd.DataFrame:
    keys = trip_df[trip_df["strict_od_inside"] & trip_df["uid"].isin(kept_uids)][
        ["uid", "trajectory_id"]
    ]
    return points.merge(
        keys,
        left_on=["participant_id", "trajectory_id"],
        right_on=["uid", "trajectory_id"],
        how="inner",
    ).drop(columns=["uid"])


def _validate_retained_trips(
    points: pd.DataFrame, bbox: Tuple[float, float, float, float]
) -> None:
    for (uid, tid), grp in points.groupby(["participant_id", "trajectory_id"], sort=False):
        if not _strict_od_inside(grp, bbox):
            raise AssertionError(
                f"Retained trip failed strict OD-inside check: uid={uid} trajectory_id={tid}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--city",
        type=str,
        default=DEFAULT_CITY,
        choices=list_city_keys(),
        help=(
            "City key for output naming/organization and default bbox "
            f"(default: {DEFAULT_CITY})."
        ),
    )
    p.add_argument(
        "--legs-path",
        type=Path,
        default=REPO_ROOT / "data/data_MOBIS/tracking/legs.csv",
    )
    p.add_argument(
        "--participants-path",
        type=Path,
        default=REPO_ROOT / "data/data_MOBIS/tracking/participants.csv",
    )
    p.add_argument("--month", type=str, default="2019-11")
    p.add_argument(
        "--period-end",
        type=str,
        default=None,
        help=(
            "Optional exclusive UTC end date YYYY-MM-DD inside --month. "
            "Default: first day of the next month (the full calendar month). "
            "Example: 2019-11-22 keeps legs with started_at in "
            "[2019-11-01, 2019-11-22)."
        ),
    )
    p.add_argument(
        "--home-city",
        type=str,
        default=None,
        help="MOBIS home-city pool key (default: same as --city).",
    )
    p.add_argument("--min-legs", type=int, default=20)
    p.add_argument("--min-trajs", type=int, default=2)
    p.add_argument("--max-trip-duration-hours", type=float, default=24.0)
    p.add_argument(
        "--bbox",
        type=str,
        default=None,
        help=(
            "min_lat,min_lon,max_lat,max_lon. "
            "Default: CITY_CONFIGS[--city] study bbox."
        ),
    )
    p.add_argument(
        "--inside-fraction-min",
        type=float,
        default=DEFAULT_FRACTION_MIN,
        help=(
            "Min inside_trip_fraction for user selection when "
            f"--mode-filter none (default: {DEFAULT_FRACTION_MIN}). "
            "Ignored when --mode-filter personal-car "
            "(selection uses --min-retained-car-trips instead)."
        ),
    )
    p.add_argument(
        "--mode-filter",
        choices=("none", "personal-car"),
        default="personal-car",
        help="Leg filtering before trip trajectories (default: personal-car).",
    )
    p.add_argument(
        "--car-mode-column",
        choices=("mode", "detected_mode"),
        default="mode",
        help="Column used for personal-car filtering (default: mode).",
    )
    p.add_argument(
        "--car-mode-value",
        type=str,
        default=DEFAULT_CAR_MODE_VALUE,
        help=f"Exact mode value to keep (default: {DEFAULT_CAR_MODE_VALUE}).",
    )
    p.add_argument(
        "--min-retained-car-trips",
        type=int,
        default=20,
        help="Personal-car mode: min strict-OD-inside car trips per user (default: 20).",
    )
    p.add_argument(
        "--n-users",
        type=int,
        default=None,
        help="Optional cap after user filter (most retained trips first).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="IMN json.gz path (default: data/<city>_imn.json.gz).",
    )
    p.add_argument(
        "--trajectories-dir",
        type=Path,
        default=None,
        help="Per-user trajectory JSON dir (default: data/<city>_trajectories).",
    )
    p.add_argument(
        "--participant-map",
        type=Path,
        default=None,
        help="Participant map JSON (default: data/<city>_participant_map.json).",
    )
    p.add_argument(
        "--points-csv",
        type=Path,
        default=None,
        help="Optional points CSV path when --write-points-csv is set "
        "(default: data/<city>_points.csv).",
    )
    p.add_argument("--write-points-csv", action="store_true")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing IMN / trajectories / participant-map outputs.",
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Directory for timing_summary.json (default: reports/<city>_imn_build).",
    )
    args = p.parse_args()

    city = str(args.city).strip()
    if args.home_city is None:
        args.home_city = city
    if args.bbox is None:
        args.bbox = _bbox_csv_from_city(city)
    if args.output is None:
        args.output = REPO_ROOT / "data" / f"{city}_imn.json.gz"
    if args.trajectories_dir is None:
        args.trajectories_dir = REPO_ROOT / "data" / f"{city}_trajectories"
    if args.participant_map is None:
        args.participant_map = REPO_ROOT / "data" / f"{city}_participant_map.json"
    if args.points_csv is None:
        args.points_csv = REPO_ROOT / "data" / f"{city}_points.csv"
    if args.report_dir is None:
        args.report_dir = REPO_ROOT / "reports" / f"{city}_imn_build"
    return args


def _refuse_existing(path: Path, overwrite: bool, what: str) -> None:
    if path.exists() and not overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing {what}: {path}\n"
            f"Pass --overwrite or move the path aside."
        )


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def main() -> int:
    args = parse_args()
    bbox = _parse_bbox(args.bbox)
    t_all = time.perf_counter()
    use_car_filter = args.mode_filter == "personal-car"
    report_dir = args.report_dir.resolve()
    timing_s: Dict[str, Optional[float]] = {
        "load_raw": None,
        "selection_or_filter": None,
        "imn_build": None,
        "post_filter": None,
        "write_outputs": None,
        "total": None,
    }

    if not args.legs_path.is_file():
        raise SystemExit(f"Missing legs: {args.legs_path}")
    if not args.participants_path.is_file():
        raise SystemExit(f"Missing participants: {args.participants_path}")

    print(f"=== MOBIS city trip IMN builder ({args.city}) ===")
    print(f"Home-city pool key: {args.home_city}")
    print(f"BBox: {bbox}")
    if use_car_filter:
        print(
            f"Mode filter: personal-car ({args.car_mode_column} == {args.car_mode_value!r})"
        )
        print(f"Min retained strict-OD car trips per user: {args.min_retained_car_trips}")
    else:
        print(f"Inside-trip fraction threshold: {args.inside_fraction_min}")

    t0 = time.perf_counter()
    home_pool = load_home_city_participants(args.participants_path, args.home_city)
    period_start, period_end = resolve_build_period(args.month, args.period_end)
    print(f"Home-city pool ({args.home_city}): {len(home_pool):,}")
    print(
        f"Period [start, end) UTC: {period_start.isoformat()} .. {period_end.isoformat()}"
    )

    selected = top_participants_in_period(
        args.legs_path,
        n_users=None,
        min_legs=args.min_legs,
        period_start=period_start,
        period_end=period_end,
        chunk_size=LEGS_CHUNK_SIZE,
        pool=home_pool,
    )
    print(
        f"Eligible (>={args.min_legs} legs in "
        f"[{period_start:%Y-%m-%d}, {period_end:%Y-%m-%d}) UTC): {len(selected):,}"
    )

    legs = load_legs_for_participants_with_mode(
        args.legs_path,
        selected,
        LEGS_CHUNK_SIZE,
        period_start=period_start,
        period_end=period_end,
    )
    legs = clean_legs(legs, drop_implausible=True)
    clean_legs_before_mode_filter = int(len(legs))
    print(f"Legs after clean: {clean_legs_before_mode_filter:,}")
    timing_s["load_raw"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    car_legs_retained = clean_legs_before_mode_filter
    if use_car_filter:
        legs = filter_personal_car_legs(
            legs,
            car_mode_column=args.car_mode_column,
            car_mode_value=args.car_mode_value,
        )
        car_legs_retained = int(len(legs))
        print(
            f"Personal-car legs retained ({args.car_mode_column} == {args.car_mode_value!r}): "
            f"{car_legs_retained:,} / {clean_legs_before_mode_filter:,}"
        )
        if car_legs_retained == 0:
            raise SystemExit("No personal-car legs remain after mode filter.")

    points, legs = legs_to_point_table(
        legs,
        unit="trip",
        max_trip_duration_hours=args.max_trip_duration_hours,
    )
    n_users_ch = int(points["participant_id"].nunique())
    trip_trajectories_after_ch_filter = int(
        points[["participant_id", "trajectory_id"]].drop_duplicates().shape[0]
    )
    print(
        f"Trip trajectories after trip build + CH filter: "
        f"{n_users_ch} users, {trip_trajectories_after_ch_filter} trips, {len(points)} points"
    )

    if len(legs):
        validate_point_table(points, legs, unit="trip")

    trip_df = _trip_retention_table(points, bbox)
    user_stats = _user_fraction_stats(trip_df)
    strict_od_inside_trajectories_all_users = int(trip_df["strict_od_inside"].sum())
    strict_od_fraction_all_users = (
        strict_od_inside_trajectories_all_users / trip_trajectories_after_ch_filter
        if trip_trajectories_after_ch_filter
        else 0.0
    )

    if use_car_filter:
        passing = user_stats[
            user_stats["retained_trip_count"] >= args.min_retained_car_trips
        ].copy()
        passing = passing.sort_values(
            ["retained_trip_count", "inside_trip_fraction", "uid"],
            ascending=[False, False, True],
        )
    else:
        passing = user_stats[
            user_stats["inside_trip_fraction"] >= args.inside_fraction_min
        ].copy()
        passing = passing.sort_values(
            ["retained_trip_count", "inside_trip_fraction", "uid"],
            ascending=[False, False, True],
        )
    if args.n_users is not None:
        passing = passing.head(args.n_users)
    kept_uids = set(passing["uid"].astype(str))

    if not use_car_filter and len(kept_uids) < WARN_USERS_BELOW:
        print(
            f"WARNING: only {len(kept_uids)} users pass inside_trip_fraction >= "
            f"{args.inside_fraction_min} (expected >= {WARN_USERS_BELOW} for Zurich experiments)"
        )

    filtered_points = _filter_points_to_retained(points, trip_df, kept_uids)
    exported_retained_trajectories = int(
        filtered_points[["participant_id", "trajectory_id"]].drop_duplicates().shape[0]
    )
    exported_fraction_all_users = (
        exported_retained_trajectories / trip_trajectories_after_ch_filter
        if trip_trajectories_after_ch_filter
        else 0.0
    )

    _validate_retained_trips(filtered_points, bbox)
    for _, row in passing.iterrows():
        if use_car_filter:
            if int(row["retained_trip_count"]) < args.min_retained_car_trips:
                raise AssertionError(
                    f"User {row['uid']} below min_retained_car_trips="
                    f"{args.min_retained_car_trips}"
                )
        elif float(row["inside_trip_fraction"]) < args.inside_fraction_min - 1e-12:
            raise AssertionError(f"User {row['uid']} below fraction threshold")

    # Per-user trajectory counts in filtered points must match retained_trip_count
    exported_counts = filtered_points.groupby("participant_id")["trajectory_id"].nunique()
    for _, row in passing.iterrows():
        uid = str(row["uid"])
        exp = int(row["retained_trip_count"])
        got = int(exported_counts.get(uid, 0))
        if got != exp:
            raise AssertionError(f"User {uid}: retained_trip_count={exp} but export has {got}")
    timing_s["selection_or_filter"] = time.perf_counter() - t0

    print(
        f"Users passing selection: {len(kept_uids)}"
        + (
            f" (retained strict-OD car trips >= {args.min_retained_car_trips})"
            if use_car_filter
            else f" (inside_trip_fraction >= {args.inside_fraction_min})"
        )
    )
    print(
        f"Total trajectories after CH filter: {trip_trajectories_after_ch_filter:,}"
    )
    print(
        f"Strict OD-inside trajectories (all users): "
        f"{strict_od_inside_trajectories_all_users:,} "
        f"({100 * strict_od_fraction_all_users:.1f}% of post-CH trips)"
    )
    print(
        f"Exported trajectories for selected users: {exported_retained_trajectories:,} "
        f"({100 * exported_fraction_all_users:.1f}% of post-CH trips)"
    )

    _refuse_existing(args.output, args.overwrite, "IMN")
    traj_nonempty = (
        args.trajectories_dir.is_dir() and any(args.trajectories_dir.iterdir())
    )
    if traj_nonempty and not args.overwrite:
        raise SystemExit(
            f"Refusing to reuse non-empty traj dir: {args.trajectories_dir}\n"
            f"Pass --overwrite or move/clear the directory."
        )
    _refuse_existing(args.participant_map, args.overwrite, "participant map")
    if args.write_points_csv:
        _refuse_existing(args.points_csv, args.overwrite, "points CSV")
    if args.overwrite and args.output.exists():
        args.output.unlink()

    t0 = time.perf_counter()
    kept_sorted = sorted(kept_uids)
    participant_map = {pid: i + 1 for i, pid in enumerate(kept_sorted)}

    args.participant_map.parent.mkdir(parents=True, exist_ok=True)
    with args.participant_map.open("w", encoding="utf-8") as f:
        participant_payload: Dict[str, Any] = {
            "participant_id_to_internal": participant_map,
            "selected_after_bbox_user_filter": kept_sorted,
            "city": args.city,
            "month": args.month,
            "period_start_utc": str(period_start),
            "period_end_utc": str(period_end),
            "trajectory_unit": "trip",
            "home_city": args.home_city,
            "home_city_pool_size": len(home_pool),
            "bbox": list(bbox),
            "mode_filter": args.mode_filter,
            "eligible_before_bbox_user_filter": len(selected),
            "users_passing_selection": len(kept_uids),
        }
        if use_car_filter:
            participant_payload.update(
                {
                    "car_mode_column": args.car_mode_column,
                    "car_mode_value": args.car_mode_value,
                    "min_retained_car_trips": args.min_retained_car_trips,
                }
            )
        else:
            participant_payload["inside_trip_fraction_min"] = args.inside_fraction_min
            participant_payload["users_passing_inside_fraction"] = len(kept_uids)
        json.dump(participant_payload, f, indent=2)
    print(f"Wrote participant map: {args.participant_map}")

    if args.write_points_csv:
        out = filtered_points.copy()
        out["id"] = out["participant_id"].map(participant_map)
        cols = [
            "id",
            "trajectory_id",
            "point_seq",
            "longitude",
            "latitude",
            "timestamp",
            "participant_id",
        ]
        if "leg_id" in out.columns:
            cols.insert(2, "leg_id")
        out[cols].to_csv(args.points_csv, index=False)
        print(f"Wrote points CSV: {args.points_csv}")
    write_pre_imn_s = time.perf_counter() - t0

    print(f"Building IMNs → {args.output}")
    t0 = time.perf_counter()
    statuses = build_imns_from_points(
        filtered_points,
        participant_map,
        args.output,
        args.trajectories_dir,
        args.min_trajs,
    )
    timing_s["imn_build"] = time.perf_counter() - t0
    print(f"IMN build finished in {timing_s['imn_build']:.1f}s")
    timing_s["post_filter"] = 0.0

    t0 = time.perf_counter()
    per_user_records: List[dict] = []
    for _, row in user_stats.iterrows():
        uid = str(row["uid"])
        if uid in kept_uids:
            status = statuses.get(uid, "not_built")
        elif use_car_filter:
            if int(row["retained_trip_count"]) >= args.min_retained_car_trips:
                status = "filtered_by_n_users_cap"
            else:
                status = "below_min_retained_car_trips"
        elif float(row["inside_trip_fraction"]) >= args.inside_fraction_min:
            status = "filtered_by_n_users_cap"
        else:
            status = "below_inside_trip_fraction"
        per_user_records.append(
            {
                "uid": uid,
                "original_trip_count": int(row["original_trip_count"]),
                "retained_trip_count": int(row["retained_trip_count"]),
                "inside_trip_fraction": round(float(row["inside_trip_fraction"]), 6),
                "status": status,
            }
        )

    status_counts = dict(Counter(r["status"] for r in per_user_records))
    ok_users = [u for u, s in statuses.items() if s.startswith("ok")]
    skipped_min = [u for u, s in statuses.items() if s.startswith("skipped")]
    written_ok = len(ok_users)

    ok_retained = passing.set_index("uid").loc[ok_users, "retained_trip_count"]
    passing_retained = passing["retained_trip_count"]
    elapsed_s = round(time.perf_counter() - t_all, 1)
    summary: Dict[str, Any] = {
        "city": args.city,
        "bbox": list(bbox),
        "month": args.month,
        "period_start_utc": str(period_start),
        "period_end_utc": str(period_end),
        "home_city": args.home_city,
        "min_legs": args.min_legs,
        "min_trajs": args.min_trajs,
        "trajectory_unit": "trip",
        "max_trip_duration_hours": args.max_trip_duration_hours,
        "mode_filter": args.mode_filter,
        "trip_trajectories_after_ch_filter": trip_trajectories_after_ch_filter,
        "strict_od_inside_trajectories_all_users": strict_od_inside_trajectories_all_users,
        "strict_od_fraction_all_users": round(strict_od_fraction_all_users, 4),
        "exported_retained_trajectories": exported_retained_trajectories,
        "exported_fraction_all_users": round(exported_fraction_all_users, 4),
        "users_passing_selection": len(kept_uids),
        "retained_trips_per_passing_user": _retained_trip_stats(passing_retained),
        "original_home_city_pool_size": len(home_pool),
        "eligible_users_before_bbox_filter": len(selected),
        "users_after_cleaning_ch_filter": n_users_ch,
        "users_written_ok": written_ok,
        "users_skipped_min_trajs": len(skipped_min),
        "per_user": per_user_records,
        "status_counts": status_counts,
        "output_paths": {
            "imn_gz": str(args.output.resolve()),
            "trajectories_dir": str(args.trajectories_dir.resolve()),
            "participant_map": str(args.participant_map.resolve()),
            "summary": str(args.output.with_suffix(".summary.json").resolve()),
            "timing_summary": str((report_dir / "timing_summary.json").resolve()),
        },
        "mobis_statuses": statuses,
        "retained_trips_per_written_user": {
            "min": int(ok_retained.min()) if len(ok_retained) else 0,
            "median": float(ok_retained.median()) if len(ok_retained) else 0.0,
            "mean": round(float(ok_retained.mean()), 2) if len(ok_retained) else 0.0,
            "max": int(ok_retained.max()) if len(ok_retained) else 0,
        },
        "elapsed_s": elapsed_s,
    }
    if use_car_filter:
        summary.update(
            {
                "car_mode_column": args.car_mode_column,
                "car_mode_value": args.car_mode_value,
                "min_retained_car_trips": args.min_retained_car_trips,
                "clean_legs_before_mode_filter": clean_legs_before_mode_filter,
                "car_legs_retained": car_legs_retained,
                "users_passing_min_retained_car_trips": len(kept_uids),
                "inside_trip_fraction_diagnostic": {
                    "mean": round(float(user_stats["inside_trip_fraction"].mean()), 4),
                    "median": round(float(user_stats["inside_trip_fraction"].median()), 4),
                },
            }
        )
    else:
        summary["inside_trip_fraction_threshold"] = args.inside_fraction_min
        summary["users_passing_inside_fraction"] = len(kept_uids)

    summary_path = args.output.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    timing_s["write_outputs"] = write_pre_imn_s + (time.perf_counter() - t0)
    timing_s["total"] = time.perf_counter() - t_all
    # Keep elapsed_s aligned with total (rounded) for the existing summary field.
    summary["elapsed_s"] = round(float(timing_s["total"]), 1)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    timing_path = write_timing_summary(
        report_dir,
        city=args.city,
        script="scripts/build_imn_mobis_city_trips.py",
        input_files={
            "legs_path": _rel(args.legs_path),
            "participants_path": _rel(args.participants_path),
        },
        output_files={
            "imn": _rel(args.output),
            "trajectories_dir": _rel(args.trajectories_dir),
            "participant_map": _rel(args.participant_map),
            "summary": _rel(summary_path),
            "report_dir": _rel(report_dir),
        },
        counts={
            "raw_users": int(len(home_pool)),
            "raw_records": int(clean_legs_before_mode_filter),
            "selected_users": int(len(kept_uids)),
            "imn_users_before_filter": int(len(kept_uids)),
            "final_imn_users": int(written_ok),
            "failed_imn_users": int(len(skipped_min)),
        },
        timing_s={k: (None if v is None else round(float(v), 3)) for k, v in timing_s.items()},
        extra={
            "elapsed_s": summary["elapsed_s"],
            "eligible_users_before_bbox_filter": int(len(selected)),
            "note": (
                "elapsed_s kept in *.summary.json; timing_summary.json is the "
                "common schema. POI/labelling is separate via "
                "add_poi_to_imns.py --timing-json"
            ),
        },
    )

    imn_lines = 0
    if args.output.is_file():
        with gzip.open(args.output, "rt", encoding="utf-8") as f:
            imn_lines = sum(1 for line in f if line.strip())

    print("\n=== Final report ===")
    print(f"Total trajectories after CH filter: {trip_trajectories_after_ch_filter:,}")
    print(
        f"Strict OD-inside trajectories (all users): "
        f"{strict_od_inside_trajectories_all_users:,} "
        f"({100 * strict_od_fraction_all_users:.1f}% of post-CH trips)"
    )
    print(
        f"Exported trajectories for selected users: {exported_retained_trajectories:,} "
        f"({100 * exported_fraction_all_users:.1f}% of post-CH trips)"
    )
    if use_car_filter:
        print(
            f"Users passing selection (retained strict-OD car trips >= "
            f"{args.min_retained_car_trips}): {len(kept_uids)}"
        )
        rpp = summary["retained_trips_per_passing_user"]
        print(
            f"Retained trips/user (passing): min={rpp['min']}, median={rpp['median']}, "
            f"mean={rpp['mean']}, max={rpp['max']}"
        )
    else:
        print(
            f"Users passing selection (inside_trip_fraction >= "
            f"{args.inside_fraction_min:.0%}): {len(kept_uids)}"
        )
    print(f"IMNs written (ok): {written_ok} (gzip lines: {imn_lines})")
    print(f"Skipped min-trajs: {len(skipped_min)}")
    rps = summary["retained_trips_per_written_user"]
    print(
        f"Retained trips/user (written): min={rps['min']}, median={rps['median']}, "
        f"mean={rps['mean']}, max={rps.get('max', 0)}"
    )
    print(f"IMN: {args.output}")
    print(f"Trajectories: {args.trajectories_dir}")
    print(f"Summary: {summary_path}")
    print(f"Timing summary: {timing_path}")
    print(f"Elapsed: {summary['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
