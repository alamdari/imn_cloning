import argparse
import bisect
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from src.config.cities import CITY_CONFIGS, get_city_bbox
from smolak_imn_adapter import (
    DEFAULT_CELL_SIZE_KM,
    DEFAULT_N_SYN_USERS,
    SUPPORTED_TIME_RES_MIN,
    build_intended_calendar_ticks,
    city_evaluation_spec,
    decode_trajectory_epoch,
    load_and_validate_temporal_reference_csv,
    output_stem,
    public_city_label,
    validate_intended_calendar_ticks,
)


TIME_RES_MIN = SUPPORTED_TIME_RES_MIN  # hourly experiment format (no 30→60 duplication)
# ASSUMPTION: regular 1 km x 1 km aggregation grid.
# The paper allows any aggregation layer; 1 km grid follows the real-data experiment setup.
CELL_SIZE_KM = DEFAULT_CELL_SIZE_KM
N_SYN_USERS = DEFAULT_N_SYN_USERS
SEED = 42
R_EARTH_M = 6378137.0

rng = np.random.RandomState(SEED)

Cell = Tuple[int, int]
Point = Tuple[datetime, float, float]


@dataclass
class SyntheticUser:
    synthetic_user_id: int
    cluster_id: int
    home_cell: Cell
    work_cell: Cell


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * 6371.0 * math.asin(math.sqrt(a))


def to_web_mercator_m(lat: float, lon: float) -> Tuple[float, float]:
    x = R_EARTH_M * math.radians(lon)
    lat_clamped = min(max(lat, -85.05112878), 85.05112878)
    y = R_EARTH_M * math.log(math.tan(math.pi / 4.0 + math.radians(lat_clamped) / 2.0))
    return x, y


def from_web_mercator_m(x: float, y: float) -> Tuple[float, float]:
    lon = math.degrees(x / R_EARTH_M)
    lat = math.degrees(2.0 * math.atan(math.exp(y / R_EARTH_M)) - math.pi / 2.0)
    return lat, lon


def point_to_cell(lat: float, lon: float, cell_size_km: float) -> Cell:
    # Aggregation layer mapping: all coordinates are converted to grid cells before modeling.
    x_m, y_m = to_web_mercator_m(lat, lon)
    cell_size_m = cell_size_km * 1000.0
    return int(math.floor(x_m / cell_size_m)), int(math.floor(y_m / cell_size_m))


def cell_center_lat_lon(cell: Cell, cell_size_km: float) -> Tuple[float, float]:
    # ASSUMPTION / NOT specified in paper: cell centers represent cell locations.
    # This is consistent with aggregation-layer modeling in the paper.
    cell_size_m = cell_size_km * 1000.0
    x_m = (cell[0] + 0.5) * cell_size_m
    y_m = (cell[1] + 0.5) * cell_size_m
    return from_web_mercator_m(x_m, y_m)


def _city_bbox(target_city: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not target_city:
        return None
    # Public Shenzhen / legacy aliases resolve to the active study bbox key.
    key = public_city_label(target_city)
    if key not in CITY_CONFIGS and target_city in CITY_CONFIGS:
        key = target_city
    return get_city_bbox(key)


def _in_bbox(lat: float, lon: float, bbox: Optional[Tuple[float, float, float, float]]) -> bool:
    if bbox is None:
        return True
    min_lat, min_lon, max_lat, max_lon = bbox
    return (min_lat <= lat <= max_lat) and (min_lon <= lon <= max_lon)


def _clip_to_bbox(lat: float, lon: float, bbox: Optional[Tuple[float, float, float, float]]) -> Tuple[float, float]:
    if bbox is None:
        return lat, lon
    min_lat, min_lon, max_lat, max_lon = bbox
    return (
        min(max(lat, min_lat), max_lat),
        min(max(lon, min_lon), max_lon),
    )


def load_trajectories(
    traj_folder: str,
    target_city: Optional[str] = None,
) -> Dict[str, List[Point]]:
    """Load trajectory JSONs.

    When ``target_city`` is set, epoch numbers are decoded as UTC instants and
    converted to that city's local timezone. Without ``target_city``, epochs
    are digit-preserved (UTC-component naive).
    """
    bbox = _city_bbox(target_city)
    public = public_city_label(target_city) if target_city else None
    user_points: Dict[str, List[Point]] = {}
    # Deterministic input order: sorted filenames (not os.listdir order).
    for fname in sorted(os.listdir(traj_folder)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(traj_folder, fname), "r", encoding="utf-8") as f:
            d = json.load(f)
        uid = str(d["uid"])
        points: List[Point] = []
        # Sort trajectory keys so multi-trip users are order-stable.
        for _tr_key in sorted(d["trajectories"].keys(), key=lambda k: str(k)):
            tr = d["trajectories"][_tr_key]
            for lon, lat, ts in tr["object"]:
                lat = float(lat)
                lon = float(lon)
                if not _in_bbox(lat, lon, bbox):
                    continue
                if public:
                    tick = decode_trajectory_epoch(float(ts), public)
                else:
                    tick = datetime.fromtimestamp(
                        float(ts), tz=timezone.utc
                    ).replace(tzinfo=None)
                points.append((tick, lat, lon))
        if points:
            user_points[uid] = sorted(points)
    return user_points


def load_home_work_csv(path: str) -> Dict[str, Tuple[float, float, float, float]]:
    home_work: Dict[str, Tuple[float, float, float, float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"uid", "home_lat", "home_lon", "work_lat", "work_lon"}
        missing = required.difference(set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Missing required columns in home/work CSV: {sorted(missing)}")
        for row in reader:
            uid = str(row["uid"])
            home_work[uid] = (
                float(row["home_lat"]),
                float(row["home_lon"]),
                float(row["work_lat"]),
                float(row["work_lon"]),
            )
    return home_work


def load_temporal_reference_csv(path: str) -> List[datetime]:
    """
    Paper §3.1: temporal reference is an external file of timestamps for WHEN simulation.
    """
    ticks: List[datetime] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        col = "timestamp" if "timestamp" in fieldnames else (fieldnames[0] if fieldnames else None)
        if col is None:
            raise ValueError(f"Temporal reference CSV is empty: {path}")
        for row in reader:
            raw = (row.get(col) or "").strip()
            if not raw:
                continue
            try:
                ticks.append(datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None))
            except ValueError:
                ticks.append(datetime.utcfromtimestamp(float(raw)))
    if not ticks:
        raise ValueError(f"No timestamps parsed from temporal reference CSV: {path}")
    return sorted(ticks)


def build_generated_temporal_reference(
    points: Dict[str, List[Point]], time_res_min: int
) -> List[datetime]:
    """
    FALLBACK when no external temporal reference is supplied (paper expects external input).

    Clock-aligned regular ticks from UTC midnight of the first observation day through the
    last observation (e.g. 00:00, 00:30, …), not offset by the raw first fix time.
    """
    times = [p[0] for user_points in points.values() for p in user_points]
    if not times:
        raise ValueError("No trajectory timestamps available to build temporal reference.")
    end = max(times)
    step = timedelta(minutes=time_res_min)
    start_min = min(times)
    t = start_min.replace(hour=0, minute=0, second=0, microsecond=0)
    ticks: List[datetime] = []
    while t <= end:
        ticks.append(t)
        t += step
    return ticks


def resolve_temporal_reference(
    points: Dict[str, List[Point]],
    time_res_min: int,
    temporal_reference_csv: Optional[str],
    *,
    target_city: Optional[str] = None,
    require_evaluation_calendar: bool = False,
) -> Tuple[List[datetime], str, Dict[str, Any]]:
    """Returns (ticks, source, meta).

    Experiment cities must use an explicit evaluation-calendar reference (CSV or
    built in-process). Min/max trajectory span is only a legacy fallback for
    non-evaluation cities when ``require_evaluation_calendar`` is false.
    """
    public = public_city_label(target_city) if target_city else None
    has_calendar = False
    if public:
        try:
            city_evaluation_spec(public)
            has_calendar = True
        except KeyError:
            has_calendar = False

    if temporal_reference_csv:
        if has_calendar:
            ticks, meta = load_and_validate_temporal_reference_csv(
                temporal_reference_csv, public, time_res_min=time_res_min
            )
            return ticks, "evaluation_calendar_csv", meta
        ticks = load_temporal_reference_csv(temporal_reference_csv)
        meta = {
            "source": "external",
            "csv_path": temporal_reference_csv,
            "n_ticks": len(ticks),
            "start": ticks[0].isoformat(),
            "end": ticks[-1].isoformat(),
            "time_res_min": int(time_res_min),
        }
        return ticks, "external", meta

    if has_calendar:
        ticks = build_intended_calendar_ticks(public, time_res_min=time_res_min)
        meta = validate_intended_calendar_ticks(ticks, public, time_res_min=time_res_min)
        meta["csv_path"] = None
        return ticks, "evaluation_calendar", meta

    if require_evaluation_calendar:
        raise ValueError(
            "Evaluation-calendar temporal reference required, but target_city "
            f"{target_city!r} has no intended evaluation period."
        )
    ticks = build_generated_temporal_reference(points, time_res_min)
    meta = {
        "source": "generated_from_trajectory_span",
        "csv_path": None,
        "n_ticks": len(ticks),
        "start": ticks[0].isoformat() if ticks else None,
        "end": ticks[-1].isoformat() if ticks else None,
        "time_res_min": int(time_res_min),
        "note": "Legacy fallback; experiment runs must use evaluation calendars.",
    }
    return ticks, "generated", meta


def _iter_locf_bin_events(
    sorted_pts: List[Point],
    cell_size_km: float,
    time_res_min: int,
    *,
    hwo_max_gap_minutes: Optional[float] = None,
):
    """
    Walk aligned LOCF bins. Yields:
      ("used", tick_datetime, occupied_cell)
      ("no_obs", tick_epoch)
      ("gap", tick_epoch)
    Shared by HWO estimation and non-paper home/work inference fallback.
    """
    if not sorted_pts:
        return
    # Align LOCF bins on the same naive wall-clock timeline as the points
    # (city-local when --target-city is set; legacy UTC-naive otherwise).
    times_epoch = [_naive_timeline_seconds(p[0]) for p in sorted_pts]
    step_s = int(time_res_min) * 60
    if step_s <= 0:
        raise ValueError("time_res_min must be positive for LOCF resampling.")
    max_gap_s: Optional[int] = None
    if hwo_max_gap_minutes is not None:
        if hwo_max_gap_minutes < 0:
            raise ValueError("--hwo-max-gap-minutes must be nonnegative.")
        max_gap_s = int(round(float(hwo_max_gap_minutes) * 60.0))

    first_e = times_epoch[0]
    last_e = times_epoch[-1]
    start_tick_e = first_e - (first_e % step_s)
    end_tick_e = last_e - (last_e % step_s)
    if last_e % step_s != 0:
        end_tick_e += step_s

    tick_e = start_tick_e
    while tick_e <= end_tick_e:
        idx = bisect.bisect_right(times_epoch, tick_e) - 1
        if idx < 0:
            yield "no_obs", tick_e, None
            tick_e += step_s
            continue
        obs_e = times_epoch[idx]
        if max_gap_s is not None and (tick_e - obs_e) > max_gap_s:
            yield "gap", tick_e, None
            tick_e += step_s
            continue
        _ts, lat, lon = sorted_pts[idx]
        cell = point_to_cell(lat, lon, cell_size_km)
        yield "used", _naive_from_timeline_seconds(tick_e), cell
        tick_e += step_s


def infer_home_work_from_locf_bins(
    trajectories: Dict[str, List[Point]],
    cell_size_km: float,
    time_res_min: int,
    *,
    hwo_max_gap_minutes: Optional[float] = None,
) -> Tuple[Dict[str, Tuple[float, float, float, float]], Dict[str, int]]:
    """
    FALLBACK only — paper §3.1 supplies home/work explicitly; detection is not part of 3W.

    Home: most frequent LOCF-occupied cell in 19:00–07:00.
    Work: most frequent LOCF-occupied cell in 09:00–17:00 excluding home.
    Uses the same LOCF/binning as HWO (not raw GPS fixes).
    """
    home_work: Dict[str, Tuple[float, float, float, float]] = {}
    n_skipped_no_night = 0
    n_skipped_no_work = 0

    for uid in sorted(trajectories.keys(), key=lambda x: str(x)):
        points = trajectories[uid]
        if not points:
            continue
        night_cells: List[Cell] = []
        day_cells: List[Cell] = []
        for kind, tick_dt, cell in _iter_locf_bin_events(
            sorted(points, key=lambda p: p[0]),
            cell_size_km,
            time_res_min,
            hwo_max_gap_minutes=hwo_max_gap_minutes,
        ):
            if kind != "used":
                continue
            assert cell is not None and tick_dt is not None
            hour = tick_dt.hour
            if hour >= 19 or hour < 7:
                night_cells.append(cell)
            if 9 <= hour < 17:
                day_cells.append(cell)
        if not night_cells:
            n_skipped_no_night += 1
            continue
        home_cell = Counter(night_cells).most_common(1)[0][0]
        day_without_home = [c for c in day_cells if c != home_cell]
        if not day_without_home:
            n_skipped_no_work += 1
            continue
        work_cell = Counter(day_without_home).most_common(1)[0][0]
        home_lat, home_lon = cell_center_lat_lon(home_cell, cell_size_km)
        work_lat, work_lon = cell_center_lat_lon(work_cell, cell_size_km)
        home_work[uid] = (home_lat, home_lon, work_lat, work_lon)

    stats = {
        "n_users_with_trajectory": len(trajectories),
        "n_inferred": len(home_work),
        "n_skipped_no_night_bins": n_skipped_no_night,
        "n_skipped_no_work_bins": n_skipped_no_work,
    }
    return home_work, stats


def print_home_work_inference_diagnostics(stats: Dict[str, int]) -> None:
    print("Home/work inference (NON-PAPER fallback; use --home-work-csv for paper-faithful input)")
    print(
        f"  users_with_trajectory={stats['n_users_with_trajectory']}, "
        f"inferred={stats['n_inferred']}, "
        f"skipped_no_night_bins={stats['n_skipped_no_night_bins']}, "
        f"skipped_no_work_bins={stats['n_skipped_no_work_bins']}"
    )


def _naive_timeline_seconds(dt: datetime) -> int:
    """Seconds on an abstract timeline for naive wall-clock datetimes.

    Used for LOCF bin alignment when points are city-local naive (not UTC).
    Do not use ``datetime.timestamp()`` here — that would apply the host TZ.
    """
    return int((dt.replace(tzinfo=None) - datetime(1970, 1, 1)).total_seconds())


def _naive_from_timeline_seconds(sec: int) -> datetime:
    return datetime(1970, 1, 1) + timedelta(seconds=int(sec))


def _chebyshev_cell_distance(a: Cell, b: Cell) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _hwo_label_from_cell(
    cell: Cell, home_cell: Cell, work_cell: Cell, neighbor_cells: int
) -> str:
    """
    Home vs work vs other on the aggregation grid.
    neighbor_cells=0: exact cell match (paper). neighbor_cells>=1: Chebyshev distance
    on cell indices (e.g. 1 = same or any of 8 neighbors), home wins if both match.
    """
    nc = max(0, int(neighbor_cells))
    if _chebyshev_cell_distance(cell, home_cell) <= nc:
        return "H"
    if _chebyshev_cell_distance(cell, work_cell) <= nc:
        return "W"
    return "O"


def _accumulate_hwo_from_locf_bins(
    sorted_pts: List[Point],
    home_cell: Cell,
    work_cell: Cell,
    cell_size_km: float,
    time_res_min: int,
    hwo_neighbor_cells: int,
    home_counts: np.ndarray,
    work_counts: np.ndarray,
    other_counts: np.ndarray,
    *,
    hwo_max_gap_minutes: Optional[float] = None,
) -> Tuple[int, int, int]:
    """
    Paper §5.2 (real GPS case): regular time bins + last observation carried forward before
    building occupancy; each bin contributes one H/W/O count (not one per raw GPS fix).

    Returns ``(n_gap_skips, n_no_obs_ticks, n_ticks_used)`` (gap/no-obs from LOCF loop).
    """
    if not sorted_pts:
        return 0, 0, 0

    n_gap_skips = 0
    n_no_obs_ticks = 0
    n_ticks_used = 0
    nbin = home_counts.shape[0]
    for kind, tick_dt, cell in _iter_locf_bin_events(
        sorted_pts, cell_size_km, time_res_min, hwo_max_gap_minutes=hwo_max_gap_minutes
    ):
        if kind == "no_obs":
            n_no_obs_ticks += 1
            continue
        if kind == "gap":
            n_gap_skips += 1
            continue
        assert tick_dt is not None and cell is not None
        minute = tick_dt.hour * 60 + tick_dt.minute
        slot = min(int((minute / 1440.0) * nbin), nbin - 1)
        lab = _hwo_label_from_cell(cell, home_cell, work_cell, hwo_neighbor_cells)
        if lab == "H":
            home_counts[slot] += 1.0
        elif lab == "W":
            work_counts[slot] += 1.0
        else:
            other_counts[slot] += 1.0
        n_ticks_used += 1

    return n_gap_skips, n_no_obs_ticks, n_ticks_used


def compute_hwo_profiles(
    trajectories: Dict[str, List[Point]],
    home_work: Dict[str, Tuple[float, float, float, float]],
    cell_size_km: float,
    time_res_min: int,
    *,
    hwo_neighbor_cells: int = 0,
    hwo_max_gap_minutes: Optional[float] = None,
) -> Tuple[np.ndarray, List[str], int, Dict[str, float]]:
    # WHO phase (paper, Algorithm 1): per-user H/W/O probabilities per time slot.
    # No transition model is used here; slots are independent frequency estimates.
    bins = int(24 * 60 / time_res_min)
    profiles = []
    users = []

    sum_gap_skips = 0
    sum_no_obs = 0
    sum_ticks_used = 0
    sum_loop_ticks = 0

    for uid in sorted(trajectories.keys(), key=lambda x: str(x)):
        points = trajectories[uid]
        if uid not in home_work or not points:
            continue
        h_lat, h_lon, w_lat, w_lon = home_work[uid]
        home_cell = point_to_cell(h_lat, h_lon, cell_size_km)
        work_cell = point_to_cell(w_lat, w_lon, cell_size_km)

        home_counts = np.zeros(bins, dtype=float)
        work_counts = np.zeros(bins, dtype=float)
        other_counts = np.zeros(bins, dtype=float)

        sorted_pts = sorted(points, key=lambda p: p[0])
        g, n, u = _accumulate_hwo_from_locf_bins(
            sorted_pts,
            home_cell,
            work_cell,
            cell_size_km,
            time_res_min,
            hwo_neighbor_cells,
            home_counts,
            work_counts,
            other_counts,
            hwo_max_gap_minutes=hwo_max_gap_minutes,
        )
        sum_gap_skips += g
        sum_no_obs += n
        sum_ticks_used += u
        sum_loop_ticks += g + n + u

        total = home_counts + work_counts + other_counts
        home_prob = np.divide(home_counts, total, out=np.zeros_like(home_counts), where=total > 0)
        work_prob = np.divide(work_counts, total, out=np.zeros_like(work_counts), where=total > 0)
        other_prob = np.divide(other_counts, total, out=np.zeros_like(other_counts), where=total > 0)
        profiles.append(np.concatenate([home_prob, work_prob, other_prob]))
        users.append(uid)

    if not profiles:
        raise ValueError("No HWO profiles computed. Check trajectory/home-work overlap.")
    hwo_locf_metrics: Dict[str, float] = {
        "hwo_locf_gap_skips_total": float(sum_gap_skips),
        "hwo_locf_no_obs_ticks_total": float(sum_no_obs),
        "hwo_locf_ticks_used_total": float(sum_ticks_used),
        "hwo_locf_loop_ticks_total": float(sum_loop_ticks),
        "hwo_locf_gap_skip_share_of_loop": float(sum_gap_skips / max(1, sum_loop_ticks)),
    }
    return np.array(profiles), users, bins, hwo_locf_metrics


def cluster_profiles(X: np.ndarray, random_seed: int) -> Tuple[np.ndarray, int]:
    # WHO clustering (paper): KMeans with silhouette-based k selection.
    if len(X) < 2:
        return np.zeros(len(X), dtype=int), 1

    best_score = -1.0
    best_labels = None
    best_k = 1

    for k in range(2, 6):
        if k >= len(X):
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=random_seed)
        labels = km.fit_predict(X)
        # Duplicate / near-duplicate HWO profiles can collapse KMeans to <k labels.
        if len(set(int(x) for x in labels)) < 2:
            continue
        try:
            score = silhouette_score(X, labels)
        except ValueError:
            continue
        if score > best_score:
            best_score = score
            best_labels = labels
            best_k = k

    if best_labels is None:
        best_labels = np.zeros(len(X), dtype=int)
        best_k = 1
    return best_labels, best_k


def compute_user_spread_pca(points: List[Point]) -> Optional[float]:
    # Spread estimation for WHERE: ratio minor/major from ellipse fitted to user activities.
    # ASSUMPTION / NOT specified in paper: PCA-based ellipse fitting is used.
    # All trajectory points are used, consistent with "all recorded activities" in the paper.
    if len(points) < 2:
        return None
    xy = np.array([to_web_mercator_m(lat, lon) for _, lat, lon in points], dtype=float) / 1000.0
    centered = xy - xy.mean(axis=0)
    cov = np.cov(centered.T)
    evals = np.linalg.eigvalsh(cov)
    evals = np.clip(np.sort(evals), 0.0, None)
    major = math.sqrt(evals[-1]) if evals[-1] > 0 else 0.0
    minor = math.sqrt(evals[0]) if evals[0] > 0 else 0.0
    if major == 0.0:
        return None
    return float(minor / major)


def normalize_counter(counter: Counter) -> Dict[Cell, float]:
    total = float(sum(counter.values()))
    if total <= 0:
        return {}
    # Sorted keys keep sampling order stable under the seeded RNG.
    return {
        cell: count / total
        for cell, count in sorted(counter.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    }


def build_cluster_distributions(
    users: List[str],
    labels: np.ndarray,
    home_work: Dict[str, Tuple[float, float, float, float]],
    X: np.ndarray,
    bins: int,
    trajectories: Dict[str, List[Point]],
    cell_size_km: float,
) -> Dict[int, dict]:
    # WHO + WHERE parameter estimation over aggregation cells.
    user_index = {uid: idx for idx, uid in enumerate(users)}
    cluster_to_users: Dict[int, List[str]] = defaultdict(list)
    for uid, label in zip(users, labels):
        cluster_to_users[int(label)].append(uid)

    result: Dict[int, dict] = {}
    for cluster_id in sorted(cluster_to_users.keys()):
        uids = sorted(cluster_to_users[cluster_id], key=lambda x: str(x))
        home_prob = []
        work_prob = []
        other_prob = []
        home_counter: Counter = Counter()
        work_counter: Counter = Counter()
        commute_by_home_cell: Dict[Cell, List[float]] = defaultdict(list)
        spreads = []

        for uid in uids:
            idx = user_index[uid]
            v = X[idx]
            home_prob.append(v[:bins])
            work_prob.append(v[bins : 2 * bins])
            other_prob.append(v[2 * bins :])

            h_lat, h_lon, w_lat, w_lon = home_work[uid]
            home_cell = point_to_cell(h_lat, h_lon, cell_size_km)
            work_cell = point_to_cell(w_lat, w_lon, cell_size_km)
            # Home/Work distributions over cells (paper, Algorithm 2): normalized frequencies.
            home_counter[home_cell] += 1
            work_counter[work_cell] += 1

            commute_km = haversine_km(h_lat, h_lon, w_lat, w_lon)
            # CommutingDistance (paper): commuting distances are aggregated per home cell.
            commute_by_home_cell[home_cell].append(commute_km)

            spread = compute_user_spread_pca(trajectories[uid])
            if spread is not None:
                spreads.append(spread)

        if not spreads:
            raise ValueError(f"Cluster {cluster_id} has no valid user spread values.")

        # Median commuting distance per home cell, as described in the paper.
        commute_median = {
            cell: float(np.median(distances)) for cell, distances in commute_by_home_cell.items()
        }
        home_distribution = normalize_counter(home_counter)
        work_distribution = normalize_counter(work_counter)
        if not home_distribution or not work_distribution:
            raise ValueError(f"Cluster {cluster_id} has empty home or work distribution.")

        result[cluster_id] = {
            "home_prob": np.mean(home_prob, axis=0),
            "work_prob": np.mean(work_prob, axis=0),
            "other_prob": np.mean(other_prob, axis=0),
            "home_distribution": home_distribution,
            "work_distribution": work_distribution,
            "commuting_distance_by_home_cell": commute_median,
            "spread": float(np.mean(spreads)),
            "n_users": len(uids),
        }
    return result


def _slot_normalized_hwo_probs(h: np.ndarray, w: np.ndarray, o: np.ndarray) -> np.ndarray:
    """
    Per circadian slot, normalize (H, W, O) like ``simulate()``:
    divide by H+W+O when positive; if sum <= 0, use home-only (1, 0, 0).
    Returns shape (3, n_slots).
    """
    p = np.vstack([np.asarray(h, dtype=float), np.asarray(w, dtype=float), np.asarray(o, dtype=float)])
    totals = p.sum(axis=0)
    out = np.zeros_like(p)
    pos = totals > 0
    out[:, pos] = p[:, pos] / totals[pos]
    out[0, ~pos] = 1.0
    return out


def print_hwo_cluster_and_locf_diagnostics(
    clusters: Dict[int, dict],
    time_res_min: int,
    hwo_locf_metrics: Dict[str, float],
    *,
    hwo_max_gap_minutes: Optional[float],
) -> None:
    """
    Console diagnostics: cluster marginal HWO peakedness, expected i.i.d. state flips per day,
    and LOCF binning gap/no-obs tallies from ``compute_hwo_profiles``.
    """
    bins = int(24 * 60 / time_res_min)
    max_slot_maxes: List[float] = []
    expected_hwo_changes_per_day: List[float] = []

    for cid in sorted(clusters.keys()):
        cl = clusters[cid]
        p = _slot_normalized_hwo_probs(cl["home_prob"], cl["work_prob"], cl["other_prob"])
        max_slot_maxes.append(float(np.max(np.max(p, axis=0))))

        if bins >= 2:
            prob_same = np.sum(p[:, :-1] * p[:, 1:], axis=0)
            wrap_same = float(np.sum(p[:, -1] * p[:, 0]))
            expected_hwo_changes_per_day.append(float(np.sum(1.0 - prob_same) + (1.0 - wrap_same)))
        else:
            expected_hwo_changes_per_day.append(0.0)

    msm = np.asarray(max_slot_maxes, dtype=float)
    ech = np.asarray(expected_hwo_changes_per_day, dtype=float)

    print("HWO / LOCF diagnostics")
    print(
        "  Per-cluster max circadian-slot probability "
        "(max over slots of max(H,W,O) after per-slot normalization, as in simulate()) — "
        "min / mean / max: "
        f"{float(np.min(msm)):.4f} / {float(np.mean(msm)):.4f} / {float(np.max(msm)):.4f}"
    )
    print(
        "  Expected H/W/O state changes per synthetic day "
        "(i.i.d. draws on normalized slot probs; consecutive slots incl. wrap last→first) — "
        "min / mean / max: "
        f"{float(np.min(ech)):.4f} / {float(np.mean(ech)):.4f} / {float(np.max(ech)):.4f}"
    )

    lt = int(hwo_locf_metrics.get("hwo_locf_loop_ticks_total", 0.0))
    gs = int(hwo_locf_metrics.get("hwo_locf_gap_skips_total", 0.0))
    noo = int(hwo_locf_metrics.get("hwo_locf_no_obs_ticks_total", 0.0))
    used = int(hwo_locf_metrics.get("hwo_locf_ticks_used_total", 0.0))
    share_gap = float(hwo_locf_metrics.get("hwo_locf_gap_skip_share_of_loop", 0.0))
    print("  LOCF HWO binning (all users, summed ticks):")
    print(f"    loop_ticks_total={lt}, ticks_used={used}, no_obs_ticks={noo}, gap_skips={gs}")
    print(f"    gap_skip_share_of_loop_ticks={share_gap:.6f}")
    if hwo_max_gap_minutes is None:
        print("    (--hwo-max-gap-minutes unset → no gap-based skips)")
    else:
        print(f"    (--hwo-max-gap-minutes={hwo_max_gap_minutes})")


def allocate_users_per_cluster(clusters: Dict[int, dict], n_syn_users: int) -> Dict[int, int]:
    # Synthetic users are allocated proportionally to observed cluster sizes, following the paper.
    total = sum(cl["n_users"] for cl in clusters.values())
    if total <= 0:
        raise ValueError("Cannot allocate synthetic users: no observed users in clusters.")
    raw = {cid: (clusters[cid]["n_users"] / total) * n_syn_users for cid in clusters}
    base = {cid: int(math.floor(v)) for cid, v in raw.items()}
    remainder = n_syn_users - sum(base.values())
    ranked = sorted(clusters.keys(), key=lambda cid: (raw[cid] - base[cid]), reverse=True)
    for cid in ranked[:remainder]:
        base[cid] += 1
    return base


def sample_cell_from_distribution(distribution: Dict[Cell, float]) -> Cell:
    cells = sorted(distribution.keys(), key=lambda c: (c[0], c[1]))
    probs = np.array([distribution[c] for c in cells], dtype=float)
    probs = probs / probs.sum()
    idx = rng.choice(len(cells), p=probs)
    return cells[int(idx)]


def cell_center_xy_km(cell: Cell, cell_size_km: float) -> np.ndarray:
    lat, lon = cell_center_lat_lon(cell, cell_size_km)
    x_m, y_m = to_web_mercator_m(lat, lon)
    return np.array([x_m / 1000.0, y_m / 1000.0], dtype=float)


def sample_work_cell_with_annulus(
    home_cell: Cell,
    work_distribution: Dict[Cell, float],
    target_commute_km: float,
    cell_size_km: float,
) -> Cell:
    home_xy = cell_center_xy_km(home_cell, cell_size_km)
    # Paper defines annulus around commuting distance with width ~ aggregation cell size.
    # ASSUMPTION: inner/outer radii are d +/- cell_size/2 (faithful formula-level interpretation).
    inner = max(0.0, target_commute_km - cell_size_km / 2.0)
    outer = target_commute_km + cell_size_km / 2.0

    candidates = []
    candidate_probs = []
    for cell in sorted(work_distribution.keys(), key=lambda c: (c[0], c[1])):
        prob = work_distribution[cell]
        cell_xy = cell_center_xy_km(cell, cell_size_km)
        dist = float(np.linalg.norm(cell_xy - home_xy))
        if inner <= dist <= outer:
            candidates.append(cell)
            candidate_probs.append(prob)

    if not candidates:
        # NOTE: fallback to closest-radius cell is NOT defined in paper; added for robustness.
        best_cell = None
        best_gap = float("inf")
        for cell in sorted(work_distribution.keys(), key=lambda c: (c[0], c[1])):
            cell_xy = cell_center_xy_km(cell, cell_size_km)
            dist = float(np.linalg.norm(cell_xy - home_xy))
            gap = abs(dist - target_commute_km)
            if gap < best_gap:
                best_gap = gap
                best_cell = cell
        if best_cell is None:
            raise ValueError("No work cell available for annulus sampling.")
        return best_cell

    probs = np.array(candidate_probs, dtype=float)
    probs = probs / probs.sum()
    return candidates[int(rng.choice(len(candidates), p=probs))]


def generate_synthetic_users(
    clusters: Dict[int, dict],
    n_syn_users: int,
    cell_size_km: float,
) -> List[SyntheticUser]:
    # WHERE (part 1): cluster shares + home/work cell sampling with annulus constraint.
    allocation = allocate_users_per_cluster(clusters, n_syn_users)
    synthetic_users: List[SyntheticUser] = []
    sid = 0

    for cluster_id in sorted(allocation.keys()):
        n_cluster_users = allocation[cluster_id]
        cluster = clusters[cluster_id]
        for _ in range(n_cluster_users):
            home_cell = sample_cell_from_distribution(cluster["home_distribution"])
            commute_map = cluster["commuting_distance_by_home_cell"]
            if home_cell not in commute_map:
                raise ValueError(
                    f"Missing commuting distance for sampled home cell {home_cell} in cluster {cluster_id}."
                )
            commute_km = commute_map[home_cell]
            work_cell = sample_work_cell_with_annulus(
                home_cell=home_cell,
                work_distribution=cluster["work_distribution"],
                target_commute_km=commute_km,
                cell_size_km=cell_size_km,
            )
            synthetic_users.append(
                SyntheticUser(
                    synthetic_user_id=sid,
                    cluster_id=cluster_id,
                    home_cell=home_cell,
                    work_cell=work_cell,
                )
            )
            sid += 1
    return synthetic_users


def build_activity_space_params(
    home_cell: Cell, work_cell: Cell, spread: float, cell_size_km: float
) -> Tuple[np.ndarray, float, float, float]:
    # WHERE (paper): ellipse centered at home and oriented toward work.
    home_xy = cell_center_xy_km(home_cell, cell_size_km)
    work_xy = cell_center_xy_km(work_cell, cell_size_km)
    vec = work_xy - home_xy
    # ASSUMPTION: commuting distance is interpreted as semi-major axis
    # (home at ellipse center, work on major-axis boundary).
    major = float(np.linalg.norm(vec))
    if major == 0.0:
        major = cell_size_km / 2.0
    minor = major * spread
    angle = math.atan2(vec[1], vec[0]) if np.linalg.norm(vec) > 0 else 0.0
    return home_xy, major, minor, angle


def _sample_point_in_ellipse_xy(
    center_xy_km: np.ndarray, major: float, minor: float, angle: float
) -> Tuple[float, float]:
    r = math.sqrt(rng.rand())
    theta = 2.0 * math.pi * rng.rand()
    x_local = r * major * math.cos(theta)
    y_local = r * minor * math.sin(theta)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    x_rot = x_local * cos_a - y_local * sin_a
    y_rot = x_local * sin_a + y_local * cos_a
    return center_xy_km[0] + x_rot, center_xy_km[1] + y_rot


def sample_other_from_ellipse_with_cell(
    center_xy_km: np.ndarray,
    major: float,
    minor: float,
    angle: float,
    cell_size_km: float,
    *,
    continuous: bool = False,
) -> Tuple[float, float, Cell]:
    """
    Paper §3.4: random location inside the activity-space ellipse.

    Default (aggregation layer): uniform draw in ellipse → map to grid cell → cell centroid.
    ``continuous=True``: return the raw draw (sub-cell coordinates; ablation / debug only).
    """
    x_km, y_km = _sample_point_in_ellipse_xy(center_xy_km, major, minor, angle)
    lat_raw, lon_raw = from_web_mercator_m(x_km * 1000.0, y_km * 1000.0)
    cell = point_to_cell(lat_raw, lon_raw, cell_size_km)
    if continuous:
        return lat_raw, lon_raw, cell
    lat, lon = cell_center_lat_lon(cell, cell_size_km)
    return lat, lon, cell


def sample_other_from_ellipse(
    center_xy_km: np.ndarray,
    major: float,
    minor: float,
    angle: float,
    cell_size_km: float,
    *,
    continuous: bool = False,
) -> Tuple[float, float]:
    lat, lon, _cell = sample_other_from_ellipse_with_cell(
        center_xy_km, major, minor, angle, cell_size_km, continuous=continuous
    )
    return lat, lon


def simulate(
    synthetic_users: List[SyntheticUser],
    clusters: Dict[int, dict],
    ticks: List[datetime],
    bins: int,
    cell_size_km: float,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    *,
    persist_other_coordinates: bool = False,
    continuous_other_sampling: bool = False,
    output_csv: Optional[str] = None,
    progress_every: int = 50,
) -> Tuple[List[Tuple[int, datetime, float, float, int, int]], set[Cell]]:
    # WHEN phase (paper, Algorithm 4): state sampled independently at each time step (no memory).
    # Other: random draw in activity space; default snaps to aggregation-cell centroid.
    # persist_other_coordinates: debug/ablation only (not paper-default).
    #
    # If output_csv is set, stream rows to disk per user (avoids holding ~1.3M tuples in RAM
    # on memory-tight machines). Returned rows list is then empty.
    stream = output_csv is not None
    rows: List[Tuple[int, datetime, float, float, int, int]] = []
    used_cells: set[Cell] = set()
    out_f = None
    writer = None
    if stream:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_f = out_path.open("w", encoding="utf-8", newline="")
        writer = csv.writer(out_f)
        writer.writerow(["synthetic_user_id", "timestamp", "lat", "lon", "cell_x", "cell_y"])
        print(f"  streaming output to {out_path} ({len(synthetic_users)} users × {len(ticks)} ticks)", flush=True)

    n_users = len(synthetic_users)
    try:
        for ui, su in enumerate(synthetic_users, start=1):
            cluster = clusters[su.cluster_id]
            home_lat, home_lon = cell_center_lat_lon(su.home_cell, cell_size_km)
            work_lat, work_lon = cell_center_lat_lon(su.work_cell, cell_size_km)
            used_cells.add(su.home_cell)
            used_cells.add(su.work_cell)
            center_xy, major, minor, angle = build_activity_space_params(
                su.home_cell, su.work_cell, cluster["spread"], cell_size_km
            )

            prev_state = -1
            last_other_lat: Optional[float] = None
            last_other_lon: Optional[float] = None
            last_other_cell: Optional[Cell] = None

            for ts in ticks:
                minute = ts.hour * 60 + ts.minute
                slot = min(int((minute / 1440.0) * bins), bins - 1)
                probs = np.array(
                    [
                        cluster["home_prob"][slot],
                        cluster["work_prob"][slot],
                        cluster["other_prob"][slot],
                    ],
                    dtype=float,
                )
                if probs.sum() <= 0:
                    state = 0
                else:
                    probs = probs / probs.sum()
                    state = int(rng.choice(3, p=probs))

                if state == 0:
                    lat, lon = home_lat, home_lon
                    cell = su.home_cell
                elif state == 1:
                    lat, lon = work_lat, work_lon
                    cell = su.work_cell
                else:
                    if (
                        persist_other_coordinates
                        and prev_state == 2
                        and last_other_lat is not None
                        and last_other_lon is not None
                        and last_other_cell is not None
                    ):
                        lat, lon = last_other_lat, last_other_lon
                        cell = last_other_cell
                    else:
                        lat, lon, cell = sample_other_from_ellipse_with_cell(
                            center_xy,
                            major,
                            minor,
                            angle,
                            cell_size_km,
                            continuous=continuous_other_sampling,
                        )
                        if not _in_bbox(lat, lon, bbox):
                            lat, lon = _clip_to_bbox(lat, lon, bbox)
                        last_other_lat, last_other_lon = lat, lon
                        last_other_cell = cell
                lat, lon = _clip_to_bbox(lat, lon, bbox)
                used_cells.add(cell)
                if stream:
                    writer.writerow(
                        [su.synthetic_user_id, ts.isoformat(), lat, lon, int(cell[0]), int(cell[1])]
                    )
                else:
                    rows.append(
                        (su.synthetic_user_id, ts, lat, lon, int(cell[0]), int(cell[1]))
                    )
                prev_state = state

            if progress_every and (ui % progress_every == 0 or ui == n_users):
                print(f"  WHEN progress {ui}/{n_users} users", flush=True)
                if stream:
                    out_f.flush()
    finally:
        if out_f is not None:
            out_f.close()
    return rows, used_cells


def write_output(rows: List[Tuple[int, datetime, float, float, int, int]], output_csv: str) -> None:
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["synthetic_user_id", "timestamp", "lat", "lon", "cell_x", "cell_y"])
        for sid, ts, lat, lon, cell_x, cell_y in rows:
            writer.writerow([sid, ts.isoformat(), lat, lon, cell_x, cell_y])


def write_grid_sidecar(
    cells: set[Cell],
    output_csv: str,
    *,
    cell_size_km: float,
    target_city: Optional[str],
) -> Path:
    """Write Web-Mercator aggregation cell indices and centroids used during generation."""
    out_path = Path(output_csv)
    sidecar_csv = out_path.with_name(f"{out_path.stem}_grid.csv")
    sidecar_meta = out_path.with_name(f"{out_path.stem}_grid_meta.json")

    rows = []
    for cell_x, cell_y in sorted(cells):
        lat, lon = cell_center_lat_lon((cell_x, cell_y), cell_size_km)
        rows.append(
            {
                "cell_x": int(cell_x),
                "cell_y": int(cell_y),
                "centroid_lat": float(lat),
                "centroid_lon": float(lon),
                "cell_size_km": float(cell_size_km),
            }
        )
    with sidecar_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["cell_x", "cell_y", "centroid_lat", "centroid_lon", "cell_size_km"],
        )
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "target_city": target_city,
        "cell_size_km": float(cell_size_km),
        "grid_projection": "EPSG:3857 Web Mercator meters (see point_to_cell / cell_center_lat_lon)",
        "n_cells": len(rows),
        "sidecar_csv": sidecar_csv.name,
    }
    with sidecar_meta.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return sidecar_csv


def save_intermediate_outputs(
    output_dir: str,
    home_work: Dict[str, Tuple[float, float, float, float]],
    ticks: List[datetime],
    X: np.ndarray,
    users: List[str],
    labels: np.ndarray,
    clusters: Dict[int, dict],
    synthetic_users: List[SyntheticUser],
    *,
    temporal_reference_source: str,
    temporal_reference_csv: Optional[str] = None,
    temporal_reference_meta: Optional[Dict[str, Any]] = None,
    home_work_source: str = "external",
    home_work_inference_stats: Optional[Dict[str, int]] = None,
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Home/work pairs used by the run (loaded or inferred)
    with (out_dir / "home_work_pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "home_lat", "home_lon", "work_lat", "work_lon"])
        for uid in sorted(home_work.keys(), key=lambda x: str(x)):
            h_lat, h_lon, w_lat, w_lon = home_work[uid]
            w.writerow([uid, h_lat, h_lon, w_lat, w_lon])

    # 2) Temporal reference (evaluation calendar for experiment cities)
    with (out_dir / "temporal_reference.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp"])
        for ts in ticks:
            w.writerow([ts.isoformat()])
    temporal_meta = {
        "source": temporal_reference_source,
        "n_ticks": len(ticks),
        "csv_path": temporal_reference_csv,
        "first_tick": ticks[0].isoformat() if ticks else None,
        "last_tick": ticks[-1].isoformat() if ticks else None,
    }
    if temporal_reference_meta:
        temporal_meta.update(temporal_reference_meta)
    with (out_dir / "temporal_reference_meta.json").open("w", encoding="utf-8") as f:
        json.dump(temporal_meta, f, indent=2)

    if home_work_inference_stats is not None:
        hw_meta = {
            "source": home_work_source,
            "note": "NON-PAPER fallback; paper requires explicit home/work pairs (--home-work-csv).",
            **home_work_inference_stats,
        }
        with (out_dir / "home_work_inference_meta.json").open("w", encoding="utf-8") as f:
            json.dump(hw_meta, f, indent=2)

    # 3) WHO matrix and mapping
    np.savez_compressed(out_dir / "who_hwo_profiles.npz", X=X)
    with (out_dir / "who_users.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "cluster_label"])
        for uid, label in zip(users, labels):
            w.writerow([uid, int(label)])

    # 4) Cluster distributions (JSON-serializable form)
    clusters_json = {}
    for cid, cl in clusters.items():
        clusters_json[str(cid)] = {
            "home_prob": [float(v) for v in cl["home_prob"]],
            "work_prob": [float(v) for v in cl["work_prob"]],
            "other_prob": [float(v) for v in cl["other_prob"]],
            "home_distribution": {f"{c[0]},{c[1]}": float(p) for c, p in cl["home_distribution"].items()},
            "work_distribution": {f"{c[0]},{c[1]}": float(p) for c, p in cl["work_distribution"].items()},
            "commuting_distance_by_home_cell": {
                f"{c[0]},{c[1]}": float(d) for c, d in cl["commuting_distance_by_home_cell"].items()
            },
            "spread": float(cl["spread"]),
            "n_users": int(cl["n_users"]),
        }
    with (out_dir / "cluster_distributions.json").open("w", encoding="utf-8") as f:
        json.dump(clusters_json, f)

    # 5) Synthetic users before WHEN simulation
    with (out_dir / "synthetic_users.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["synthetic_user_id", "cluster_id", "home_cell_x", "home_cell_y", "work_cell_x", "work_cell_y"])
        for su in synthetic_users:
            w.writerow(
                [
                    su.synthetic_user_id,
                    su.cluster_id,
                    su.home_cell[0],
                    su.home_cell[1],
                    su.work_cell[0],
                    su.work_cell[1],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smolak et al. 3W-Full implementation (WHO + WHERE + WHEN) with 1km grid."
    )
    parser.add_argument("--traj-folder", default="data/milan_trajectories")
    parser.add_argument(
        "--target-city",
        default=None,
        choices=sorted(CITY_CONFIGS.keys()),
        help="Optional city key for spatial filtering of input trajectories via CITY_CONFIGS bbox.",
    )
    parser.add_argument(
        "--home-work-csv",
        default=None,
        help=(
            "Paper-faithful input: CSV with uid,home_lat,home_lon,work_lat,work_lon. "
            "If omitted, home/work are inferred via LOCF bins (non-paper fallback)."
        ),
    )
    parser.add_argument(
        "--temporal-reference-csv",
        default=None,
        help=(
            "CSV of WHEN timestamps. For milan/zurich/shenzhen this must match the "
            "intended evaluation calendar (hourly). If omitted for those cities, "
            "ticks are built from the shared evaluation calendar (not traj min/max)."
        ),
    )
    parser.add_argument("--time-res-min", type=int, default=TIME_RES_MIN)
    parser.add_argument("--cell-size-km", type=float, default=CELL_SIZE_KM)
    parser.add_argument("--n-syn-users", type=int, default=N_SYN_USERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output CSV path (default: results/smolak_original/"
            "<synthetic_3w_{city}_{n}_{time}m>.csv)."
        ),
    )
    parser.add_argument(
        "--save-intermediate-dir",
        default=None,
        help="Optional directory to save intermediate artifacts from WHO/WHERE/WHEN setup.",
    )
    parser.add_argument(
        "--hwo-neighbor-cells",
        type=int,
        default=0,
        help=(
            "Chebyshev radius on the aggregation grid for classifying a bin as home/work "
            "(0 = exact cell only, paper-style; 1 = include 8 neighboring cells). "
            "Helps GPS noise when home/work anchors are cell centers."
        ),
    )
    parser.add_argument(
        "--continuous-other-sampling",
        action="store_true",
        help=(
            "Other locations use continuous ellipse draws instead of aggregation-cell centroids. "
            "Default matches the paper's grid/aggregation layer."
        ),
    )
    parser.add_argument(
        "--persist-other-synthetic-coordinates",
        action="store_true",
        help=(
            "Debug/ablation: consecutive synthetic Other ticks reuse the same coordinates. "
            "Not paper-default."
        ),
    )
    parser.add_argument(
        "--hwo-max-gap-minutes",
        type=float,
        default=None,
        help=(
            "If set, skip an LOCF HWO tick when the last observation is older than this many minutes. "
            "Unset = carry forward across arbitrary gaps (previous behavior)."
        ),
    )
    args = parser.parse_args()
    if int(args.time_res_min) != TIME_RES_MIN:
        raise SystemExit(
            f"--time-res-min must be {TIME_RES_MIN} (hourly experiment format); "
            f"got {args.time_res_min}."
        )

    target_city = args.target_city
    public = public_city_label(target_city) if target_city else None
    output_path = args.output
    if not output_path:
        city_tag = public or "unknown"
        stem = output_stem(city_tag, args.n_syn_users, args.time_res_min)
        output_path = str(Path("results") / "smolak_original" / f"{stem}.csv")

    meta = run_smolak_pipeline(
        traj_folder=args.traj_folder,
        target_city=target_city,
        home_work_csv=args.home_work_csv,
        temporal_reference_csv=args.temporal_reference_csv,
        time_res_min=args.time_res_min,
        cell_size_km=args.cell_size_km,
        n_syn_users=args.n_syn_users,
        seed=args.seed,
        output_csv=output_path,
        save_intermediate_dir=args.save_intermediate_dir,
        hwo_neighbor_cells=args.hwo_neighbor_cells,
        continuous_other_sampling=args.continuous_other_sampling,
        persist_other_synthetic_coordinates=args.persist_other_synthetic_coordinates,
        hwo_max_gap_minutes=args.hwo_max_gap_minutes,
        require_evaluation_calendar=bool(public in ("milan", "zurich", "shenzhen")),
        progress_every=50,
    )
    print(f"Done. Output written to {meta['output_csv']}")
    print(f"Grid sidecar written to {meta['grid_sidecar']}")


def run_smolak_pipeline(
    *,
    traj_folder: str,
    target_city: Optional[str],
    home_work_csv: Optional[str],
    temporal_reference_csv: Optional[str],
    time_res_min: int,
    cell_size_km: float,
    n_syn_users: int,
    seed: int,
    output_csv: str,
    save_intermediate_dir: Optional[str] = None,
    hwo_neighbor_cells: int = 0,
    continuous_other_sampling: bool = False,
    persist_other_synthetic_coordinates: bool = False,
    hwo_max_gap_minutes: Optional[float] = None,
    require_evaluation_calendar: bool = True,
    progress_every: int = 50,
    stream_output: bool = True,
) -> Dict[str, Any]:
    """Programmatic 3W-Full run used by CLI and the standalone competitor runner."""
    if int(time_res_min) != TIME_RES_MIN:
        raise ValueError(
            f"Only hourly output is supported (time_res_min={TIME_RES_MIN}); got {time_res_min}."
        )

    global rng
    rng = np.random.RandomState(int(seed))

    public = public_city_label(target_city) if target_city else None
    print("Loading trajectories...")
    trajectories = load_trajectories(traj_folder, target_city=target_city)
    if not trajectories:
        raise RuntimeError(
            "No trajectories remained after loading/filtering. Check traj-folder/target-city."
        )

    home_work_source = "external"
    home_work_inference_stats: Optional[Dict[str, int]] = None
    if home_work_csv:
        print("Loading external home/work pairs (paper §3.1 input)...")
        home_work = load_home_work_csv(home_work_csv)
    else:
        print("Inferring home/work from LOCF occupancy bins (NON-PAPER fallback)...")
        home_work, home_work_inference_stats = infer_home_work_from_locf_bins(
            trajectories,
            cell_size_km,
            time_res_min,
            hwo_max_gap_minutes=hwo_max_gap_minutes,
        )
        home_work_source = "inferred_locf"
        print_home_work_inference_diagnostics(home_work_inference_stats)

    ticks, temporal_reference_source, temporal_meta = resolve_temporal_reference(
        trajectories,
        time_res_min,
        temporal_reference_csv,
        target_city=target_city,
        require_evaluation_calendar=require_evaluation_calendar,
    )
    print(
        f"Temporal reference: source={temporal_reference_source}, n_ticks={len(ticks)}, "
        f"first={ticks[0].isoformat()}, last={ticks[-1].isoformat()}"
    )
    if temporal_reference_source == "generated":
        print("  WARNING: trajectory-span ticks (not evaluation calendar)")

    print("WHO: computing H/W/O profiles...")
    X, users, bins, hwo_locf_metrics = compute_hwo_profiles(
        trajectories=trajectories,
        home_work=home_work,
        cell_size_km=cell_size_km,
        time_res_min=time_res_min,
        hwo_neighbor_cells=hwo_neighbor_cells,
        hwo_max_gap_minutes=hwo_max_gap_minutes,
    )

    print("WHO: clustering profiles...")
    labels, k = cluster_profiles(X, random_seed=int(seed))
    print(f"Selected k={k}")

    print("WHERE: building clustered spatial distributions...")
    clusters = build_cluster_distributions(
        users=users,
        labels=labels,
        home_work=home_work,
        X=X,
        bins=bins,
        trajectories=trajectories,
        cell_size_km=cell_size_km,
    )

    print_hwo_cluster_and_locf_diagnostics(
        clusters,
        time_res_min,
        hwo_locf_metrics,
        hwo_max_gap_minutes=hwo_max_gap_minutes,
    )

    print("WHERE: generating synthetic users...")
    synthetic_users = generate_synthetic_users(
        clusters=clusters,
        n_syn_users=n_syn_users,
        cell_size_km=cell_size_km,
    )

    if save_intermediate_dir:
        print("Saving intermediate artifacts...")
        save_intermediate_outputs(
            output_dir=save_intermediate_dir,
            home_work=home_work,
            ticks=ticks,
            X=X,
            users=users,
            labels=labels,
            clusters=clusters,
            synthetic_users=synthetic_users,
            temporal_reference_source=temporal_reference_source,
            temporal_reference_csv=temporal_reference_csv,
            temporal_reference_meta=temporal_meta,
            home_work_source=home_work_source,
            home_work_inference_stats=home_work_inference_stats,
        )

    n_input_users = len(trajectories)
    del trajectories
    del home_work
    del X
    del users
    del labels

    print("WHEN: simulating trajectories...")
    bbox = _city_bbox(target_city)
    rows, used_cells = simulate(
        synthetic_users=synthetic_users,
        clusters=clusters,
        ticks=ticks,
        bins=bins,
        cell_size_km=cell_size_km,
        bbox=bbox,
        persist_other_coordinates=persist_other_synthetic_coordinates,
        continuous_other_sampling=continuous_other_sampling,
        output_csv=output_csv if stream_output else None,
        progress_every=progress_every,
    )
    if rows:
        write_output(rows, output_csv)
        n_rows = len(rows)
    else:
        # Streamed path: count from tick × user product.
        n_rows = int(n_syn_users) * len(ticks)
    sidecar = write_grid_sidecar(
        used_cells,
        output_csv,
        cell_size_km=cell_size_km,
        target_city=public or target_city,
    )
    return {
        "output_csv": str(output_csv),
        "grid_sidecar": str(sidecar),
        "seed": int(seed),
        "n_syn_users": int(n_syn_users),
        "n_input_users": int(n_input_users),
        "n_rows": int(n_rows),
        "n_ticks": len(ticks),
        "time_res_min": int(time_res_min),
        "cell_size_km": float(cell_size_km),
        "target_city": public or target_city,
        "k_clusters": int(k),
        "temporal_reference_source": temporal_reference_source,
        "temporal_reference": temporal_meta,
        "home_work_source": home_work_source,
        "home_work_inference_stats": home_work_inference_stats,
        "hwo_neighbor_cells": int(hwo_neighbor_cells),
        "hwo_locf_metrics": hwo_locf_metrics,
        "parameters": {
            "s_note": "Smolak 3W-Full WHO/WHERE/WHEN",
            "time_res_min": int(time_res_min),
            "cell_size_km": float(cell_size_km),
            "n_syn_users": int(n_syn_users),
            "seed": int(seed),
            "hwo_neighbor_cells": int(hwo_neighbor_cells),
            "continuous_other_sampling": bool(continuous_other_sampling),
            "persist_other_synthetic_coordinates": bool(
                persist_other_synthetic_coordinates
            ),
            "hwo_max_gap_minutes": hwo_max_gap_minutes,
        },
    }


if __name__ == "__main__":
    main()