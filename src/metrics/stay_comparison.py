"""
Stay-level descriptors for synthetic mobility (fair across generators).

Avoids trip-level GPS geometry: works from stay locations and dwell-style weights only.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.metrics.trajectory_stats import haversine_distance


def _local_xy_m(
    lats: np.ndarray,
    lons: np.ndarray,
    lat0: float,
    lon0: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tangent-plane meters east/north from (lat0, lon0)."""
    R = 6371000.0
    phi0 = np.radians(lat0)
    x = R * np.radians(lons - lon0) * np.cos(phi0)
    y = R * np.radians(lats - lat0)
    return x, y


def radius_of_gyration_m(
    lats: np.ndarray,
    lons: np.ndarray,
    weights: np.ndarray,
) -> float:
    """
    Mass-weighted radius of gyration (meters) in a local tangent plane.

    R_g^2 = sum_i w_i ||r_i - r_cm||^2 / sum_i w_i
    """
    w = np.asarray(weights, dtype=float)
    if w.size == 0 or np.sum(w) <= 0:
        return float("nan")
    lat0 = float(np.average(np.asarray(lats, dtype=float), weights=w))
    lon0 = float(np.average(np.asarray(lons, dtype=float), weights=w))
    x, y = _local_xy_m(
        np.asarray(lats, dtype=float),
        np.asarray(lons, dtype=float),
        lat0,
        lon0,
    )
    x_cm = float(np.average(x, weights=w))
    y_cm = float(np.average(y, weights=w))
    dx = x - x_cm
    dy = y - y_cm
    return float(np.sqrt(np.average(dx * dx + dy * dy, weights=w)))


def radius_of_gyration_topk_m(
    lats: np.ndarray,
    lons: np.ndarray,
    weights: np.ndarray,
    k: int,
) -> float:
    """R_g using only the k largest-weight locations (ties broken arbitrarily)."""
    w = np.asarray(weights, dtype=float)
    if k <= 0 or w.size == 0:
        return float("nan")
    order = np.argsort(-w)
    kk = min(k, len(order))
    idx = order[:kk]
    return radius_of_gyration_m(lats[idx], lons[idx], w[idx])


def _round_loc(lat: float, lon: float, nd: int) -> Tuple[float, float]:
    return (round(lat, nd), round(lon, nd))


def stays_from_urban_epr_hourly(
    df: pd.DataFrame,
    round_decimals: int = 5,
    step_minutes: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Hourly UrbanEPR points → stay segments (merged consecutive identical cells).

    Weight = dwell duration in hours (each row = step_minutes/60 at that location).
    """
    d = df.sort_values(["day_date", "time"]).copy()
    d["_day"] = pd.to_datetime(d["day_date"].astype(str))
    d["_dt"] = d["_day"] + pd.to_timedelta(d["time"], unit="s")

    lats = d["lat"].to_numpy(float)
    lons = d["lon"].to_numpy(float)
    if len(d) == 0:
        return (
            np.array([]),
            np.array([]),
            np.array([]),
            {"n_rows": 0, "n_stay_segments": 0},
        )

    rlats = np.round(lats, round_decimals)
    rlons = np.round(lons, round_decimals)

    loc_lats: List[float] = []
    loc_lons: List[float] = []
    weights: List[float] = []
    step_h = float(step_minutes) / 60.0

    run_lat = float(rlats[0])
    run_lon = float(rlons[0])
    run_h = step_h

    for i in range(1, len(rlats)):
        if rlats[i] == run_lat and rlons[i] == run_lon:
            run_h += step_h
        else:
            loc_lats.append(run_lat)
            loc_lons.append(run_lon)
            weights.append(run_h)
            run_lat = float(rlats[i])
            run_lon = float(rlons[i])
            run_h = step_h
    loc_lats.append(run_lat)
    loc_lons.append(run_lon)
    weights.append(run_h)

    seg_counts: Dict[Tuple[float, float], int] = defaultdict(int)
    for la, lo in zip(loc_lats, loc_lons):
        seg_counts[_round_loc(float(la), float(lo), round_decimals)] += 1
    meta = {
        "n_rows": len(d),
        "n_stay_segments": len(weights),
        "hours_total": float(sum(weights)),
        "per_loc_visit_counts": list(seg_counts.values()),
    }
    return (
        np.asarray(loc_lats, dtype=float),
        np.asarray(loc_lons, dtype=float),
        np.asarray(weights, dtype=float),
        meta,
    )


def imn_sorted_legs_from_df(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    One record per trip leg: O/D coords and local timestamps (first/last row per trajectory_id).
    """
    if df is None or len(df) == 0:
        return []
    d = df.copy()
    d["_day"] = pd.to_datetime(d["day_date"].astype(str))
    d["_dt"] = d["_day"] + pd.to_timedelta(d["time"], unit="s")
    legs: List[Dict[str, Any]] = []
    for _, g in d.groupby("trajectory_id", sort=False):
        g = g.sort_values("_dt")
        legs.append(
            {
                "o_lat": float(g["lat"].iloc[0]),
                "o_lon": float(g["lon"].iloc[0]),
                "d_lat": float(g["lat"].iloc[-1]),
                "d_lon": float(g["lon"].iloc[-1]),
                "t_start": g["_dt"].iloc[0],
                "t_end": g["_dt"].iloc[-1],
                "day_date": str(g["day_date"].iloc[0]),
                "n_points": int(len(g)),
            }
        )
    legs.sort(key=lambda x: x["t_start"])
    return legs


def stays_from_imn_sorted_legs(
    legs: List[Dict[str, Any]],
    round_decimals: int = 5,
    visit_seconds: float = 3600.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Stay masses from pre-built sorted legs (same rules as ``stays_from_imn_leg_csv``).
    """
    if not legs:
        return (
            np.array([]),
            np.array([]),
            np.array([]),
            {"n_legs": 0, "n_unique_stay_locs": 0},
        )

    gap_dwell: Dict[Tuple[float, float], float] = {}
    visits: Dict[Tuple[float, float], int] = {}

    for leg in legs:
        o = _round_loc(leg["o_lat"], leg["o_lon"], round_decimals)
        dd = _round_loc(leg["d_lat"], leg["d_lon"], round_decimals)
        visits[o] = visits.get(o, 0) + 1
        visits[dd] = visits.get(dd, 0) + 1

    for i in range(len(legs) - 1):
        a, b = legs[i], legs[i + 1]
        d_i = _round_loc(a["d_lat"], a["d_lon"], round_decimals)
        o_j = _round_loc(b["o_lat"], b["o_lon"], round_decimals)
        if d_i == o_j:
            gap = float((b["t_start"] - a["t_end"]).total_seconds())
            if gap > 0:
                gap_dwell[d_i] = gap_dwell.get(d_i, 0.0) + gap

    all_keys = set(visits.keys())
    loc_lats: List[float] = []
    loc_lons: List[float] = []
    weights: List[float] = []
    for key in all_keys:
        lat, lon = key
        w = float(visits[key]) * visit_seconds + gap_dwell.get(key, 0.0)
        loc_lats.append(lat)
        loc_lons.append(lon)
        weights.append(w)

    meta = {
        "n_legs": len(legs),
        "n_unique_stay_locs": len(all_keys),
        "gap_dwell_seconds_total": float(sum(gap_dwell.values())),
        "per_loc_visit_counts": [int(visits[k]) for k in all_keys],
    }
    return (
        np.asarray(loc_lats, dtype=float),
        np.asarray(loc_lons, dtype=float),
        np.asarray(weights, dtype=float),
        meta,
    )


def stays_from_imn_leg_csv(
    df: pd.DataFrame,
    round_decimals: int = 5,
    visit_seconds: float = 3600.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    IMN-style synthetic CSV: each trajectory_id = one routed trip between stays.

    Trip polyline geometry is not used—only first/last point per trajectory_id.
    """
    return stays_from_imn_sorted_legs(
        imn_sorted_legs_from_df(df),
        round_decimals=round_decimals,
        visit_seconds=visit_seconds,
    )


def user_daily_stats_imn_from_sorted_legs(
    legs: List[Dict[str, Any]],
    round_decimals: int = 5,
) -> Dict[str, float]:
    """Per calendar day stats from sorted IMN legs (matches ``user_daily_stats_imn``)."""
    if not legs:
        return {
            "mean_distinct_locs_per_day": float("nan"),
            "std_distinct_locs_per_day": float("nan"),
            "mean_legs_per_day": float("nan"),
            "n_calendar_days": 0.0,
        }
    by_day_locs: Dict[str, set] = defaultdict(set)
    by_day_legs: Dict[str, int] = defaultdict(int)
    for leg in legs:
        day = str(leg.get("day_date", leg["t_start"].date().isoformat()))
        o = _round_loc(leg["o_lat"], leg["o_lon"], round_decimals)
        dd = _round_loc(leg["d_lat"], leg["d_lon"], round_decimals)
        by_day_locs[day].add(o)
        by_day_locs[day].add(dd)
        by_day_legs[day] += 1
    days = sorted(by_day_locs.keys())
    distinct_counts = [len(by_day_locs[day]) for day in days]
    leg_counts = [by_day_legs[day] for day in days]
    return {
        "mean_distinct_locs_per_day": float(np.mean(distinct_counts)),
        "std_distinct_locs_per_day": float(np.std(distinct_counts))
        if len(distinct_counts) > 1
        else 0.0,
        "mean_legs_per_day": float(np.mean(leg_counts)),
        "n_calendar_days": float(len(days)),
    }


def location_entropy(weights: np.ndarray) -> float:
    """Shannon entropy (nats) of normalized location dwell/visit-mass weights."""
    w = np.asarray(weights, dtype=float)
    s = w.sum()
    if s <= 0:
        return float("nan")
    p = w[w > 0] / s
    return float(-np.sum(p * np.log(p)))


def visit_count_entropy(counts: np.ndarray) -> float:
    """Shannon entropy (nats) of normalized per-location visit counts (paper FL)."""
    c = np.asarray(counts, dtype=float)
    c = c[c > 0]
    s = c.sum()
    if s <= 0:
        return float("nan")
    p = c / s
    return float(-np.sum(p * np.log(p)))


def visit_count_entropy_from_segments(
    lats: np.ndarray,
    lons: np.ndarray,
    round_decimals: int,
) -> float:
    """Entropy over how often each rounded location appears as a stay segment."""
    if len(lats) == 0:
        return float("nan")
    cnt: Dict[Tuple[float, float], int] = defaultdict(int)
    for la, lo in zip(lats, lons):
        cnt[_round_loc(float(la), float(lo), round_decimals)] += 1
    return visit_count_entropy(np.asarray(list(cnt.values()), dtype=float))


def fl_visit_entropy_from_meta(
    meta: Dict[str, Any],
    lats: np.ndarray,
    lons: np.ndarray,
    round_decimals: int,
) -> float:
    """Paper FL: Shannon entropy (nats) over per-location visit counts."""
    counts = meta.get("per_loc_visit_counts")
    if isinstance(counts, list) and counts:
        return visit_count_entropy(np.asarray(counts, dtype=float))
    return visit_count_entropy_from_segments(lats, lons, round_decimals)


def jl_distances_m_from_legs(legs: List[Dict[str, Any]]) -> List[float]:
    """Straight-line O→D distance (m) per trip leg."""
    dists: List[float] = []
    for leg in legs:
        if int(leg.get("n_points", 2)) < 2:
            continue
        dists.append(
            haversine_distance(
                leg["o_lat"],
                leg["o_lon"],
                leg["d_lat"],
                leg["d_lon"],
            )
        )
    return dists


def inter_trip_stay_durations_hours_from_legs(
    legs: List[Dict[str, Any]],
    round_decimals: int,
) -> List[float]:
    """
    Reconstructed inter-trip stay duration (hours): positive gap between consecutive legs
    when leg *i* destination equals leg *i+1* origin (same rounded stay).
    """
    dwells: List[float] = []
    for i in range(len(legs) - 1):
        a, b = legs[i], legs[i + 1]
        if _round_loc(a["d_lat"], a["d_lon"], round_decimals) != _round_loc(
            b["o_lat"], b["o_lon"], round_decimals
        ):
            continue
        gap_s = float((b["t_start"] - a["t_end"]).total_seconds())
        if gap_s > 0:
            dwells.append(gap_s / 3600.0)
    return dwells


def legs_from_imn_trips(
    imn: Dict[str, Any],
    *,
    local_tz: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Sorted trip legs from a ``read_imn()`` user record.

    ``tid_se_times`` are Unix epoch seconds; when *local_tz* is set, leg timestamps are
    converted to that timezone (required for correct inter-trip gaps on real data).
    """
    locs = imn.get("locations", {}) or {}
    legs: List[Dict[str, Any]] = []
    for origin, dest, t_start_raw, t_end_raw in imn.get("trips", []):
        if origin not in locs or dest not in locs:
            continue
        o_lon, o_lat = locs[origin]["coordinates"]
        d_lon, d_lat = locs[dest]["coordinates"]
        t_start_s = float(t_start_raw)
        t_end_s = float(t_end_raw)
        if not np.isfinite(t_start_s) or not np.isfinite(t_end_s) or t_end_s < t_start_s:
            continue
        if local_tz is not None:
            t_start = pd.to_datetime(t_start_s, unit="s", utc=True).tz_convert(local_tz)
            t_end = pd.to_datetime(t_end_s, unit="s", utc=True).tz_convert(local_tz)
        else:
            t_start = pd.to_datetime(t_start_s, unit="s", utc=True)
            t_end = pd.to_datetime(t_end_s, unit="s", utc=True)
        legs.append(
            {
                "o_lat": float(o_lat),
                "o_lon": float(o_lon),
                "d_lat": float(d_lat),
                "d_lon": float(d_lon),
                "t_start": t_start,
                "t_end": t_end,
                "day_date": t_start.date().isoformat(),
                "n_points": 2,
            }
        )
    legs.sort(key=lambda x: x["t_start"])
    return legs


def stays_from_time_series_with_keys(
    df: pd.DataFrame,
    location_keys: Sequence[Any],
    *,
    step_minutes: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Hourly (or fixed-step) time series → merged stay segments.

    Consecutive rows sharing the same *location_key* are merged; weight = dwell in hours
    (``step_minutes / 60`` per row). Lat/lon at each stay come from the first row of the run.
    """
    d = df.sort_values(["day_date", "time"]).copy()
    lats = d["lat"].to_numpy(float)
    lons = d["lon"].to_numpy(float)
    keys = list(location_keys)
    if len(d) == 0 or len(keys) != len(d):
        return (
            np.array([]),
            np.array([]),
            np.array([]),
            {"n_rows": len(d), "n_stay_segments": 0},
        )

    loc_lats: List[float] = []
    loc_lons: List[float] = []
    weights: List[float] = []
    merged_keys: List[Any] = []
    step_h = float(step_minutes) / 60.0

    run_key = keys[0]
    run_lat = float(lats[0])
    run_lon = float(lons[0])
    run_h = step_h

    for i in range(1, len(keys)):
        if keys[i] == run_key:
            run_h += step_h
        else:
            loc_lats.append(run_lat)
            loc_lons.append(run_lon)
            weights.append(run_h)
            merged_keys.append(run_key)
            run_key = keys[i]
            run_lat = float(lats[i])
            run_lon = float(lons[i])
            run_h = step_h
    loc_lats.append(run_lat)
    loc_lons.append(run_lon)
    weights.append(run_h)
    merged_keys.append(run_key)

    seg_counts: Dict[Any, int] = defaultdict(int)
    for key in merged_keys:
        seg_counts[key] += 1

    meta = {
        "n_rows": len(d),
        "n_stay_segments": len(weights),
        "hours_total": float(sum(weights)),
        "per_loc_visit_counts": list(seg_counts.values()),
    }
    return (
        np.asarray(loc_lats, dtype=float),
        np.asarray(loc_lons, dtype=float),
        np.asarray(weights, dtype=float),
        meta,
    )


def gini_coefficient(weights: np.ndarray) -> float:
    """Gini of nonnegative weights (0 = equal, 1 = concentrated)."""
    w = np.sort(np.asarray(weights, dtype=float))
    if w.size == 0 or w.sum() <= 0:
        return float("nan")
    n = len(w)
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * w) / (n * np.sum(w))) - (n + 1) / n)


def chronological_jump_mean_m_urban_epr(df: pd.DataFrame, round_decimals: int = 5) -> float:
    """Mean haversine jump between consecutive hourly cells (time order), skipping zero moves."""
    d = df.sort_values(["day_date", "time"])
    if len(d) < 2:
        return float("nan")
    lat = d["lat"].to_numpy(float)
    lon = d["lon"].to_numpy(float)
    rl = np.round(lat, round_decimals)
    ro = np.round(lon, round_decimals)
    dists: List[float] = []
    for i in range(len(d) - 1):
        if rl[i] == rl[i + 1] and ro[i] == ro[i + 1]:
            continue
        dists.append(
            haversine_distance(float(lat[i]), float(lon[i]), float(lat[i + 1]), float(lon[i + 1]))
        )
    return float(np.mean(dists)) if dists else float("nan")


def _imn_sorted_legs(df: pd.DataFrame) -> List[Tuple[float, float, float, float, Any]]:
    d = df.copy()
    d["_day"] = pd.to_datetime(d["day_date"].astype(str))
    d["_dt"] = d["_day"] + pd.to_timedelta(d["time"], unit="s")
    legs: List[Tuple[float, float, float, float, Any]] = []
    for _, g in d.groupby("trajectory_id", sort=False):
        g = g.sort_values("_dt")
        legs.append(
            (
                float(g["lat"].iloc[0]),
                float(g["lon"].iloc[0]),
                float(g["lat"].iloc[-1]),
                float(g["lon"].iloc[-1]),
                g["_dt"].iloc[0],
            )
        )
    legs.sort(key=lambda x: x[4])
    return legs


def stay_sequence_jump_mean_m_imn(df: pd.DataFrame, round_decimals: int = 5) -> float:
    """
    Mean haversine distance along the **stay visitation path** in time order.

    Builds [O1, D1, O2, D2, ...] from trip legs (first/last point per trajectory_id only),
    merges consecutive points that coincide after rounding (same stay), then averages
    segment lengths between consecutive merged points. Includes within-trip O→D displacement
    and any inter-trip move when the next origin differs from the previous destination.
    """
    legs = _imn_sorted_legs(df)
    if not legs:
        return float("nan")
    pts: List[Tuple[float, float]] = []
    for ola, olo, dla, dlo, _ in legs:
        pts.append((ola, olo))
        pts.append((dla, dlo))

    merged: List[Tuple[float, float]] = []
    for p in pts:
        r = _round_loc(p[0], p[1], round_decimals)
        if not merged or _round_loc(merged[-1][0], merged[-1][1], round_decimals) != r:
            merged.append(p)

    if len(merged) < 2:
        return float("nan")
    dists: List[float] = []
    for i in range(len(merged) - 1):
        a, b = merged[i], merged[i + 1]
        dists.append(haversine_distance(a[0], a[1], b[0], b[1]))
    return float(np.mean(dists))


def mean_leg_od_distance_m_imn(df: pd.DataFrame) -> float:
    """Mean straight-line O→D distance per trip leg (stay-to-stay for each trip)."""
    legs = _imn_sorted_legs(df)
    if not legs:
        return float("nan")
    dists = [
        haversine_distance(ola, olo, dla, dlo)
        for ola, olo, dla, dlo, _ in legs
    ]
    return float(np.mean(dists)) if dists else float("nan")


# Backwards-compatible name
def chronological_jump_mean_m_imn(df: pd.DataFrame, round_decimals: int = 5) -> float:
    return stay_sequence_jump_mean_m_imn(df, round_decimals=round_decimals)


@dataclass
class StayMetrics:
    user_id: Any  # int for numeric datasets (Milan/Shenzhen), str for MOBIS (e.g. ERLCK)
    method: str
    n_locations: int
    rg_full_m: float
    rg_k2_m: float
    rg_k5_m: float
    entropy_loc: float
    gini_w: float
    weight_sum: float
    meta: Dict[str, Any]


def compute_user_stay_metrics(
    lats: np.ndarray,
    lons: np.ndarray,
    weights: np.ndarray,
    user_id: Any,
    method: str,
    meta: Dict[str, Any],
    k_list: Sequence[int] = (2, 5),
) -> StayMetrics:
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return StayMetrics(
            user_id,
            method,
            0,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            0.0,
            meta,
        )

    rg_full = radius_of_gyration_m(lats, lons, w)
    rg_k2 = radius_of_gyration_topk_m(lats, lons, w, k_list[0]) if len(k_list) > 0 else float("nan")
    rg_k5 = radius_of_gyration_topk_m(lats, lons, w, k_list[1]) if len(k_list) > 1 else float("nan")

    return StayMetrics(
        user_id=user_id,
        method=method,
        n_locations=int(len(w)),
        rg_full_m=rg_full,
        rg_k2_m=rg_k2,
        rg_k5_m=rg_k5,
        entropy_loc=location_entropy(w),
        gini_w=gini_coefficient(w),
        weight_sum=float(np.sum(w)),
        meta=meta,
    )


def user_daily_stats_imn(df: pd.DataFrame, round_decimals: int = 5) -> Dict[str, float]:
    """
    Per calendar day (from leg start date): distinct rounded leg endpoints, trip counts.

    Uses only first/last point per trajectory_id; assigns each leg to the day_date of its
    first row (typical single-day leg).
    """
    return user_daily_stats_imn_from_sorted_legs(
        imn_sorted_legs_from_df(df), round_decimals=round_decimals
    )


def user_daily_stats_epr(
    df: pd.DataFrame,
    round_decimals: int = 5,
    step_minutes: int = 60,
) -> Dict[str, float]:
    """Per day: distinct rounded cells; mean grid moves (cell changes) per day."""
    d = df.sort_values(["day_date", "time"]).copy()
    d["_day"] = d["day_date"].astype(str)

    distinct_counts: List[int] = []
    move_counts: List[int] = []

    for _, g in d.groupby("_day", sort=True):
        rl = np.round(g["lat"].to_numpy(float), round_decimals)
        ro = np.round(g["lon"].to_numpy(float), round_decimals)
        distinct_counts.append(len(set(zip(rl, ro))))
        moves = 0
        for i in range(len(rl) - 1):
            if rl[i] != rl[i + 1] or ro[i] != ro[i + 1]:
                moves += 1
        move_counts.append(moves)

    if not distinct_counts:
        return {
            "mean_distinct_locs_per_day": float("nan"),
            "std_distinct_locs_per_day": float("nan"),
            "mean_hourly_moves_per_day": float("nan"),
            "n_calendar_days": 0.0,
        }

    return {
        "mean_distinct_locs_per_day": float(np.mean(distinct_counts)),
        "std_distinct_locs_per_day": float(np.std(distinct_counts))
        if len(distinct_counts) > 1
        else 0.0,
        "mean_hourly_moves_per_day": float(np.mean(move_counts)),
        "mean_moves_per_day": float(np.mean(move_counts)),
        "step_minutes": float(step_minutes),
        "n_calendar_days": float(len(distinct_counts)),
    }


def discover_imn_trajectory_files(synthetic_dir: Path) -> List[Tuple[Any, Path]]:
    """
    Parse ``user_{id}_{city}_trajectory.csv`` → ``(user_id, path)``.

    ``city`` is the last ``_``-separated token before the ``_trajectory`` suffix
    (e.g. ``milan``, ``zurich``, ``shenzhen20km``). ``user_id`` is everything
    between ``user_`` and ``_{city}`` and may itself contain underscores / ``__``
    (Exp3 multi-source ids like ``mix__source__original``).

    ``user_id`` is parsed as ``int`` when the full id token is purely numeric
    (Milan/Shenzhen); otherwise it is kept as ``str`` (MOBIS ids like ``ERLCK``,
    and Exp3 compound ids). Files whose name does not match the expected pattern
    are skipped.
    """
    out: List[Tuple[Any, Path]] = []
    for p in sorted(synthetic_dir.glob("user_*_*_trajectory.csv")):
        stem = p.stem
        if not stem.startswith("user_") or not stem.endswith("_trajectory"):
            continue
        # user_{uid}_{city}_trajectory
        body = stem[len("user_") : -len("_trajectory")]
        split_at = body.rfind("_")
        if split_at <= 0:
            continue
        token = body[:split_at]
        city = body[split_at + 1 :]
        if not token or not city:
            continue
        uid: Any
        try:
            uid = int(token)
        except ValueError:
            uid = token
        out.append((uid, p))
    return out
