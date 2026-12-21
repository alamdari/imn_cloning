"""Grid-based HP / OD / PE helpers for mobility quality measures."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pyproj import Transformer

from src.config.cities import city_bbox_lonlat, city_metric_grid_epsg

GridCell = str  # "ix:iy"
HourlyHp = Dict[int, Counter]
OdFlows = Counter


class CityMetricGrid:
    """Stable target-city metric grid in UTM (cell size in km)."""

    def __init__(self, city_key: str, *, cell_km: float = 1.0) -> None:
        if float(cell_km) <= 0:
            raise ValueError(f"cell_km must be positive, got {cell_km}")
        self.city_key = str(city_key)
        self.cell_km = float(cell_km)
        self.step_m = self.cell_km * 1000.0
        self.epsg = int(city_metric_grid_epsg(city_key))
        min_lon, min_lat, max_lon, max_lat = city_bbox_lonlat(city_key)
        self.bbox_lonlat = (min_lon, min_lat, max_lon, max_lat)
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{self.epsg}", always_xy=True)
        x0, y0 = to_utm.transform(min_lon, min_lat)
        x1, y1 = to_utm.transform(max_lon, max_lat)
        self.xmin = float(min(x0, x1))
        self.ymin = float(min(y0, y1))
        self._to_utm = to_utm

    def cell(self, lat: float, lon: float) -> GridCell:
        easting, northing = self._to_utm.transform(float(lon), float(lat))
        ix = int(np.floor((float(easting) - self.xmin) / self.step_m))
        iy = int(np.floor((float(northing) - self.ymin) / self.step_m))
        return f"{ix}:{iy}"

    def meta(self) -> Dict[str, Any]:
        return {
            "city_key": self.city_key,
            "cell_km": self.cell_km,
            "step_m": self.step_m,
            "epsg": self.epsg,
            "bbox_lonlat": list(self.bbox_lonlat),
            "origin_easting_m": self.xmin,
            "origin_northing_m": self.ymin,
        }


def _round_loc(lat: float, lon: float, nd: int) -> Tuple[float, float]:
    return (round(float(lat), nd), round(float(lon), nd))


def add_dwell_interval_to_hourly_hp(
    out: HourlyHp,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    cell: GridCell,
) -> None:
    """Increment hour-of-day cell counts once per clock hour overlapped by [t0, t1)."""
    if t1 <= t0:
        return
    cur = t0.replace(minute=0, second=0, microsecond=0)
    if cur > t0:
        cur -= timedelta(hours=1)
    while cur < t1:
        hour_end = cur + timedelta(hours=1)
        if hour_end > t0 and cur < t1:
            out[int(cur.hour)][cell] += 1
        cur += timedelta(hours=1)


def hourly_hp_from_imn_legs(
    legs: Sequence[Mapping[str, Any]],
    grid: CityMetricGrid,
    *,
    match_decimals: int,
) -> HourlyHp:
    """
    Legacy HP for IMN / Real / generated trip legs.

    Occupancy uses reconstructed inter-trip dwell: when leg i destination equals
    leg i+1 origin (same rounded stay), count each local clock hour overlapped by
    [t_end_i, t_start_{i+1}) at the destination grid cell.
    """
    out: HourlyHp = defaultdict(Counter)
    for i in range(len(legs) - 1):
        a, b = legs[i], legs[i + 1]
        if _round_loc(a["d_lat"], a["d_lon"], match_decimals) != _round_loc(
            b["o_lat"], b["o_lon"], match_decimals
        ):
            continue
        cell = grid.cell(float(a["d_lat"]), float(a["d_lon"]))
        add_dwell_interval_to_hourly_hp(out, a["t_end"], b["t_start"], cell)
    return out


def hourly_hp_from_timeseries(
    frame: pd.DataFrame,
    grid: CityMetricGrid,
) -> HourlyHp:
    """Legacy HP for UrbanEPR/Smolak: each row is one occupancy event at its local hour."""
    out: HourlyHp = defaultdict(Counter)
    if frame is None or len(frame) == 0:
        return out
    d = frame.sort_values(["day_date", "time"])
    for lat, lon, t in zip(
        d["lat"].to_numpy(dtype=float),
        d["lon"].to_numpy(dtype=float),
        d["time"].to_numpy(dtype=float),
    ):
        h = int(t // 3600) % 24
        out[h][grid.cell(float(lat), float(lon))] += 1
    return out


def _hour_marks_in_interval(t0: pd.Timestamp, t1: pd.Timestamp) -> List[pd.Timestamp]:
    """Local-hour timestamps H with t0 <= H < t1."""
    if t1 <= t0:
        return []
    t0 = pd.Timestamp(t0)
    t1 = pd.Timestamp(t1)
    cur = t0.replace(minute=0, second=0, microsecond=0)
    if cur < t0:
        cur = cur + timedelta(hours=1)
    marks: List[pd.Timestamp] = []
    while cur < t1:
        marks.append(cur)
        cur = cur + timedelta(hours=1)
    return marks


def hourly_hp_stationary_from_imn_legs(
    legs: Sequence[Mapping[str, Any]],
    grid: CityMetricGrid,
    *,
    match_decimals: int,
) -> Tuple[HourlyHp, int]:
    """
    Stationary occupancy at fixed local-hour snapshots (IMN / Real / generated).

    Count a user at hour mark H only when H falls inside a connected inter-trip stay
    [t_end_i, t_start_{i+1}) with matching destination≈next origin. Excludes travel,
    disconnected gaps, and pre-first / post-last stays.
    Returns (hourly cell counts, n_user_hour observations).
    """
    out: HourlyHp = defaultdict(Counter)
    n_obs = 0
    for i in range(len(legs) - 1):
        a, b = legs[i], legs[i + 1]
        if _round_loc(a["d_lat"], a["d_lon"], match_decimals) != _round_loc(
            b["o_lat"], b["o_lon"], match_decimals
        ):
            continue
        cell = grid.cell(float(a["d_lat"]), float(a["d_lon"]))
        for mark in _hour_marks_in_interval(a["t_end"], b["t_start"]):
            out[int(mark.hour)][cell] += 1
            n_obs += 1
    return out, n_obs


def _timeseries_neighbors_adjacent(
    day_prev: Any, t_prev: float, day_curr: Any, t_curr: float
) -> bool:
    """True if curr is the next hourly sample after prev in a 60m series."""
    if day_prev == day_curr:
        return abs(float(t_curr) - float(t_prev) - 3600.0) < 1.0
    # Midnight wrap: 23:00 → 00:00 next calendar day.
    return float(t_prev) >= 82800.0 - 1.0 and float(t_curr) < 1.0


def hourly_hp_stationary_from_timeseries_interior3(
    frame: pd.DataFrame,
    grid: CityMetricGrid,
) -> Tuple[HourlyHp, int]:
    """
    Legacy (biased) timeseries HP: count only interior samples of 3-in-a-row same cell.

    Kept for A/B comparison. Excludes run endpoints and all stays shorter than 3 hours.
    """
    out: HourlyHp = defaultdict(Counter)
    n_obs = 0
    if frame is None or len(frame) == 0:
        return out, 0
    d = frame.sort_values(["day_date", "time"]).reset_index(drop=True)
    if len(d) < 3:
        return out, 0
    lats = d["lat"].to_numpy(dtype=float)
    lons = d["lon"].to_numpy(dtype=float)
    times = d["time"].to_numpy(dtype=float)
    days = d["day_date"].to_numpy()
    cells = [grid.cell(float(lats[i]), float(lons[i])) for i in range(len(d))]
    for i in range(1, len(d) - 1):
        if cells[i - 1] != cells[i] or cells[i] != cells[i + 1]:
            continue
        if not _timeseries_neighbors_adjacent(days[i - 1], times[i - 1], days[i], times[i]):
            continue
        if not _timeseries_neighbors_adjacent(days[i], times[i], days[i + 1], times[i + 1]):
            continue
        h = int(float(times[i]) // 3600) % 24
        out[h][cells[i]] += 1
        n_obs += 1
    return out, n_obs


def hourly_hp_stationary_from_timeseries(
    frame: pd.DataFrame,
    grid: CityMetricGrid,
) -> Tuple[HourlyHp, int]:
    """
    Stationary occupancy at fixed local-hour snapshots (UrbanEPR / Smolak).

    Segment the 60-minute series into maximal runs of temporally adjacent samples
    that share the same metric-grid cell. Count **every** sample in each run
    (including run endpoints and length-1 / length-2 stays).

    This matches the IMN/Real semantics of counting every hour mark inside a stay,
    rather than requiring three consecutive same-cell samples and dropping the
    first/last hour of longer stays.
    Returns (hourly cell counts, n_user_hour observations).
    """
    out: HourlyHp = defaultdict(Counter)
    n_obs = 0
    if frame is None or len(frame) == 0:
        return out, 0
    d = frame.sort_values(["day_date", "time"]).reset_index(drop=True)
    lats = d["lat"].to_numpy(dtype=float)
    lons = d["lon"].to_numpy(dtype=float)
    times = d["time"].to_numpy(dtype=float)
    days = d["day_date"].to_numpy()
    n = len(d)
    cells = [grid.cell(float(lats[i]), float(lons[i])) for i in range(n)]
    i = 0
    while i < n:
        j = i + 1
        while j < n and cells[j] == cells[i] and _timeseries_neighbors_adjacent(
            days[j - 1], times[j - 1], days[j], times[j]
        ):
            j += 1
        # Count all samples in [i, j) — full stay occupancy at native hourly resolution.
        for k in range(i, j):
            h = int(float(times[k]) // 3600) % 24
            out[h][cells[k]] += 1
            n_obs += 1
        i = j
    return out, n_obs


def merge_hourly_hp(parts: Iterable[HourlyHp]) -> HourlyHp:
    out: HourlyHp = defaultdict(Counter)
    for part in parts:
        for hour, counter in part.items():
            out[int(hour)].update(counter)
    return out


def merge_hourly_hp_with_obs(
    parts: Iterable[Tuple[HourlyHp, int]],
) -> Tuple[HourlyHp, int]:
    out: HourlyHp = defaultdict(Counter)
    n_obs = 0
    for part, n in parts:
        for hour, counter in part.items():
            out[int(hour)].update(counter)
        n_obs += int(n)
    return out, n_obs


def od_flows_from_legs(legs: Sequence[Mapping[str, Any]], grid: CityMetricGrid) -> OdFlows:
    """Count directed inter-cell flows; same-cell O→D legs are excluded."""
    c: OdFlows = Counter()
    for leg in legs:
        if int(leg.get("n_points", 2)) < 2:
            continue
        oz = grid.cell(float(leg["o_lat"]), float(leg["o_lon"]))
        dz = grid.cell(float(leg["d_lat"]), float(leg["d_lon"]))
        if oz == dz:
            continue
        c[(oz, dz)] += 1
    return c


def od_flows_from_timeseries(frame: pd.DataFrame, grid: CityMetricGrid) -> OdFlows:
    """Count consecutive location changes only (ignore same-cell consecutive rows)."""
    c: OdFlows = Counter()
    if frame is None or len(frame) < 2:
        return c
    d = frame.sort_values(["day_date", "time"])
    lat = d["lat"].to_numpy(dtype=float)
    lon = d["lon"].to_numpy(dtype=float)
    prev: Optional[GridCell] = None
    for i in range(len(d)):
        cell = grid.cell(float(lat[i]), float(lon[i]))
        if prev is not None and cell != prev:
            c[(prev, cell)] += 1
        prev = cell
    return c


def merge_od_flows(parts: Iterable[OdFlows]) -> OdFlows:
    out: OdFlows = Counter()
    for part in parts:
        out.update(part)
    return out


def jsd_counters(a: Counter, b: Counter) -> float:
    keys = list(set(a.keys()) | set(b.keys()))
    if not keys:
        return float("nan")
    p = np.asarray([float(a.get(k, 0)) for k in keys], dtype=float)
    q = np.asarray([float(b.get(k, 0)) for k in keys], dtype=float)
    if p.sum() <= 0 or q.sum() <= 0:
        return float("nan")
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(
        0.5
        * (
            np.sum(p * np.log((p + eps) / (m + eps)))
            + np.sum(q * np.log((q + eps) / (m + eps)))
        )
    )


def mean_hourly_jsd(method_hp: HourlyHp, real_hp: HourlyHp) -> Tuple[float, Dict[str, float]]:
    hourly: Dict[str, float] = {}
    vals: List[float] = []
    for h in range(24):
        v = jsd_counters(method_hp.get(h, Counter()), real_hp.get(h, Counter()))
        hourly[str(h)] = v
        if np.isfinite(v):
            vals.append(float(v))
    mean = float(np.mean(vals)) if vals else float("nan")
    return mean, hourly


def hourly_entropy_profile(hp: HourlyHp) -> List[float]:
    out: List[float] = []
    for h in range(24):
        counts = np.asarray(list(hp.get(h, Counter()).values()), dtype=float)
        if counts.size == 0 or counts.sum() <= 0:
            out.append(float("nan"))
            continue
        p = counts / counts.sum()
        out.append(float(-np.sum(p * np.log(p + 1e-12))))
    return out


def rmse_mae(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    mask = np.isfinite(aa) & np.isfinite(bb)
    if not np.any(mask):
        return float("nan"), float("nan")
    diff = aa[mask] - bb[mask]
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    return rmse, mae


def hp_to_frame(hp: HourlyHp) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for h in range(24):
        for cell, count in sorted(hp.get(h, Counter()).items(), key=lambda kv: kv[0]):
            rows.append({"hour": h, "grid_cell": cell, "count": int(count)})
    return pd.DataFrame(rows, columns=["hour", "grid_cell", "count"])


def od_to_frame(flows: OdFlows) -> pd.DataFrame:
    rows = [
        {"origin_cell": o, "dest_cell": d, "count": int(n)}
        for (o, d), n in flows.most_common()
    ]
    return pd.DataFrame(rows, columns=["origin_cell", "dest_cell", "count"])


def pe_to_frame(entropy: Sequence[float]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"hour": h, "entropy": float(entropy[h])} for h in range(24)],
        columns=["hour", "entropy"],
    )


def hp_hourly_entropy_frame(entropy: Sequence[float]) -> pd.DataFrame:
    return pe_to_frame(entropy)
