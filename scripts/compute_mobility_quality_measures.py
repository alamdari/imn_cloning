#!/usr/bin/env python3
"""Compute mobility quality measures for one generated case (no user pairing).

Each user is loaded once into ``UserProfile`` with two explicit parts:

- ``movement_segments_m`` — distances between location changes (JL / TL only)
- ``stay_events`` — chronological stays, each with ``location_key``, coordinates,
  and optional ``duration_h``

Stay-based measures (SD, VL, FL, RG) are derived only from ``stay_events``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.metrics.imn_cloning_cohort import (
    CohortResolution,
    CohortResolutionError,
    base_uid_from_value,
    build_cohort_audit,
    clear_filtered_imn_object_cache,
    filter_imn_dict_to_cohort,
    normalize_uid,
    resolve_imn_cloning_cohort,
    resolve_graph_imn_real_reference,
    verify_cohort_coverage,
    write_cohort_audit,
)
from src.io.imn_loading import read_imn
from src.metrics.imn_graph import (
    NI_METRIC_FIELDS,
    ImnMethodData,
    PrototypeFits,
    assign_prototypes,
    fit_prototypes,
    load_imn_method,
    prototype_histogram,
    state_labels,
)
from src.metrics.pattern_measures import (
    SA_HWO_ACTIVITY_LABELS,
    SA_HWO_ACTIVITY_MAPPING,
    ST_LOCATION_LABELS,
    ST_TIME_BIN_RANGES,
    ST_TIME_BINS,
    build_etr_detail_tables,
    build_fa_detail_tables,
    build_sa_hwo_detail_tables,
    build_st_detail_tables,
    counter_to_serializable,
    empty_pattern_fraction,
    etr_users_frame,
    fa_counter_to_serializable,
    fa_pattern_counter,
    fa_users_frame,
    jsd_fa_counters,
    jsd_pattern_counters,
    jsd_sequence_counters,
    load_etr,
    load_fa,
    load_sa_hwo,
    load_st_pair_counts,
    load_st_patterns,
    load_trip_pattern_bundle,
    pattern_counter,
    pattern_to_string,
    sa_hwo_counter_to_serializable,
    sa_hwo_sequence_counter,
    sa_hwo_users_frame,
    skip_reason_counts,
    user_st_pattern_from_pair_counts,
)
from src.metrics.spatial_flow_measures import (
    CityMetricGrid,
    hp_hourly_entropy_frame,
    hp_to_frame,
    hourly_entropy_profile,
    hourly_hp_from_imn_legs,
    hourly_hp_from_timeseries,
    hourly_hp_stationary_from_imn_legs,
    hourly_hp_stationary_from_timeseries,
    jsd_counters,
    mean_hourly_jsd,
    merge_hourly_hp,
    merge_hourly_hp_with_obs,
    merge_od_flows,
    od_flows_from_legs,
    od_flows_from_timeseries,
    od_to_frame,
    pe_to_frame,
    rmse_mae,
)
from src.metrics.stay_comparison import (
    discover_imn_trajectory_files,
    imn_sorted_legs_from_df,
    jl_distances_m_from_legs,
    legs_from_imn_trips,
    radius_of_gyration_m,
    visit_count_entropy,
)
from src.metrics.trajectory_stats import haversine_distance
from src.spatial.resources import resolve_city_timezone
from src.config.evaluation_calendars import (
    diff_observed_window_bounds,
    is_relcal_mix_id,
    planned_equal_week_window_bounds,
    planned_relcal_graph_window_bounds,
    uses_intended_graph_calendars,
)

TRAJ_COLS = ("trajectory_id", "lat", "lon", "time", "day_date")
LocationKey = Any
TRAJECTORY_MEASURES = ("JL", "TL", "SD", "RG", "VL", "FL", "HP", "OD", "PE", "RE")
GRAPH_NI_MEASURES = (
    "NI_n_nodes",
    "NI_n_edges",
    "NI_total_transitions",
    "NI_density",
    "NI_reciprocity",
    "NI_avg_degree",
    "NI_diameter",
)
ST_MEASURES = ("ST", "ST2", "ST5", "ST10", "ST15")
SA_HWO_MEASURES = ("SA_HWO",)
ETR_MEASURES = ("ETR",)
FA_MEASURES = ("FA",)
# These reopen cohort IMN files and ignore window slices — safe to compute once
# per equal-week cell and reuse across Cartesian pairs.
FULL_FILE_PATTERN_MEASURES = frozenset(
    ST_MEASURES + SA_HWO_MEASURES + ETR_MEASURES + FA_MEASURES
)
GRAPH_MEASURES = (
    GRAPH_NI_MEASURES
    + ("TM", "DM")
    + ST_MEASURES
    + SA_HWO_MEASURES
    + ETR_MEASURES
    + FA_MEASURES
)
ALL_MEASURES = TRAJECTORY_MEASURES + GRAPH_MEASURES
PROTOTYPE_MEASURES = ("TM", "DM")
SPATIAL_FLOW_MEASURES = ("HP", "OD", "PE")

TrajectoryMeasureFn = Callable[[Dict[str, "MethodData"], "RunConfig"], "MeasureResult"]
GraphMeasureFn = Callable[
    [Dict[str, ImnMethodData], "RunConfig", Optional[PrototypeFits]], "MeasureResult"
]


# --------------------------------------------------------------------------- #
# Stay representation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StayEvent:
    """One chronological stay visit (not a movement segment)."""

    location_key: LocationKey
    lat: float
    lon: float
    duration_h: Optional[float]  # None = unknown (e.g. timeline boundary)


@dataclass(frozen=True)
class TrackObservation:
    lat: float
    lon: float
    location_key: LocationKey


@dataclass
class UserProfile:
    user_id: Any
    movement_segments_m: List[float]
    stay_events: List[StayEvent]
    # Per-user caches shared across VL/FL/RG/RE (and TL/SD) within a cell run.
    _loc_visit_cache: Dict[int, Counter] = field(default_factory=dict, repr=False, compare=False)
    _loc_keys_cache: Dict[int, List[Tuple[float, float]]] = field(
        default_factory=dict, repr=False, compare=False
    )
    _rg_cache: Dict[int, float] = field(default_factory=dict, repr=False, compare=False)
    _total_distance_cache: Optional[float] = field(default=None, repr=False, compare=False)
    _known_stay_durations_cache: Optional[List[float]] = field(
        default=None, repr=False, compare=False
    )

    @property
    def n_segments(self) -> int:
        return len(self.movement_segments_m)

    @property
    def total_distance_m(self) -> float:
        if self._total_distance_cache is None:
            self._total_distance_cache = (
                float(sum(self.movement_segments_m)) if self.movement_segments_m else 0.0
            )
        return self._total_distance_cache

    @property
    def mean_segment_m(self) -> float:
        if not self.movement_segments_m:
            return float("nan")
        return float(np.mean(self.movement_segments_m))

    @property
    def known_stay_durations_h(self) -> List[float]:
        if self._known_stay_durations_cache is None:
            self._known_stay_durations_cache = [
                float(e.duration_h)
                for e in self.stay_events
                if e.duration_h is not None and float(e.duration_h) > 0
            ]
        return self._known_stay_durations_cache

    @property
    def n_stay_events(self) -> int:
        return len(self.stay_events)

    @property
    def mean_known_stay_duration_h(self) -> float:
        durs = self.known_stay_durations_h
        if not durs:
            return float("nan")
        return float(np.mean(durs))

    @property
    def vl(self) -> int:
        """Distinct locations using the stay-construction ``location_key``."""
        return len({e.location_key for e in self.stay_events})

    @property
    def fl_entropy(self) -> float:
        """Visit entropy using the stay-construction ``location_key``."""
        if not self.stay_events:
            return float("nan")
        counts = Counter(e.location_key for e in self.stay_events)
        return visit_count_entropy(np.asarray(list(counts.values()), dtype=float))

    def loc_round_keys(self, round_decimals: int) -> List[Tuple[float, float]]:
        """Chronological rounded (lat, lon) keys for stay events."""
        nd = int(round_decimals)
        cached = self._loc_keys_cache.get(nd)
        if cached is None:
            cached = [_loc_round_key(e.lat, e.lon, nd) for e in self.stay_events]
            self._loc_keys_cache[nd] = cached
        return cached

    def loc_visit_counter(self, round_decimals: int) -> Counter:
        """Insertion-ordered visit counts at rounded stay locations."""
        nd = int(round_decimals)
        cached = self._loc_visit_cache.get(nd)
        if cached is None:
            cached = Counter(self.loc_round_keys(nd))
            self._loc_visit_cache[nd] = cached
        return cached

    def vl_at(self, round_decimals: int) -> int:
        """Distinct locations from stay lat/lon rounded to ``round_decimals``."""
        return len(self.loc_visit_counter(round_decimals))

    def fl_entropy_at(self, round_decimals: int) -> float:
        """Visit entropy from stay lat/lon rounded to ``round_decimals``."""
        counts = self.loc_visit_counter(round_decimals)
        if not counts:
            return float("nan")
        return visit_count_entropy(np.asarray(list(counts.values()), dtype=float))

    def rg_m(self, round_decimals: int = 2) -> float:
        """RG from original stay coordinates (``round_decimals`` ignored for geometry)."""
        # Fixed cache key: RG no longer depends on loc_round_decimals.
        del round_decimals
        cache_key = -1
        cached = self._rg_cache.get(cache_key)
        if cached is None:
            cached = rg_from_stay_events(self.stay_events)
            self._rg_cache[cache_key] = cached
        return cached


@dataclass
class MethodData:
    key: str
    users: Dict[Any, UserProfile]
    notes: Dict[str, str] = field(default_factory=dict)
    # Richer inputs for HP/OD (same user keys / windows as ``users``).
    legs_by_user: Dict[Any, List[Dict[str, Any]]] = field(default_factory=dict)
    timeseries_by_user: Dict[Any, pd.DataFrame] = field(default_factory=dict)

    def all_movement_segments(self) -> List[float]:
        out: List[float] = []
        for user in self.users.values():
            out.extend(user.movement_segments_m)
        return out

    def pooled_known_stay_durations_h(self) -> List[float]:
        out: List[float] = []
        for user in self.users.values():
            out.extend(user.known_stay_durations_h)
        return out


@dataclass
class MeasureResult:
    code: str
    distributions_by_method: Dict[str, List[float]]
    per_user_by_method: Dict[str, pd.DataFrame]
    summary_section: Dict[str, Any]
    # Optional relative-path -> DataFrame exports (e.g. ST pattern_details/).
    detail_tables: Dict[str, pd.DataFrame] = field(default_factory=dict)


@dataclass
class RunConfig:
    generated_trajectories_dir: Optional[Path]
    urban_epr_csv: Optional[Path]
    smolak_csv: Optional[Path]
    real_imn_file: Optional[Path]
    real_graph_imn_file: Optional[Path]
    output_dir: Path
    target_city: str
    source_city: str
    round_decimals: int
    epr_step_minutes: int
    jsd_bins: int
    max_users: Optional[int]
    measures: Tuple[str, ...]
    generated_imn_file: Optional[Path]
    urban_epr_imn_file: Optional[Path]
    smolak_imn_file: Optional[Path]
    graph_top_m: int
    k_tm: int
    k_dm: int
    kmeans_seed: int
    window_mode: str
    st_delta: int
    st_include_empty: bool
    etr_delta_edge: int
    grid_cell_km: float
    cohort_user_ids_file: Optional[Path] = None
    cohort: Optional[CohortResolution] = None
    run_seed: Optional[int] = None
    # Used only when window_mode == "equal-week-fixed" (intended equal-week traj eval).
    equal_window_days: int = 7
    equal_window_stride_days: int = 7
    # Explicit graph equal-week pairing (not inferred from UID suffixes).
    graph_imn_mode: str = "raw"
    # VL/FL and RE top-k ranking for real/IMN: stay lat/lon rounding.
    # UrbanEPR/Smolak VL/FL/RE use native cell ids. RG / RG_k geometry is unrounded.
    loc_round_decimals: int = 2
    # Runtime knobs for traj scoring (not CLI). Paired equal-week sets these.
    traj_lightweight_outputs: bool = False
    traj_include_hp_legacy: bool = True


def _real_timezone_city(config: RunConfig) -> str:
    """Real trajectory reference always uses the target city's IMN timezone."""
    return config.target_city.strip()


def _graph_real_imn_file(config: RunConfig) -> Optional[Path]:
    """Real IMN used for graph/pattern measures (optional override)."""
    return config.real_graph_imn_file or config.real_imn_file


def _pattern_cohort_user_ids(
    config: RunConfig,
    role: str,
) -> Optional[FrozenSet[str]]:
    """Role-specific cohort IDs for direct pattern IMN loaders."""
    if config.cohort is None:
        return None
    if role == "imn":
        return frozenset(config.cohort.generated_user_ids)
    if role == "real":
        return frozenset(config.cohort.real_cohort_user_ids)
    return None


# --------------------------------------------------------------------------- #
# Stay event builders
# --------------------------------------------------------------------------- #


def _loc_key_imn(lat: float, lon: float, round_decimals: int) -> Tuple[float, float]:
    return (round(float(lat), round_decimals), round(float(lon), round_decimals))


def stay_events_from_imn_legs(
    legs: List[Dict[str, Any]],
    round_decimals: int,
) -> List[StayEvent]:
    """
    Chronological stay sequence from sorted trip legs.

    For each leg: append origin when it differs from the last stay, then append destination.
    Consecutive identical ``location_key`` values are merged (A→B, B→C → [A, B, C] not [A, B, B, C]).

    ``duration_h`` is assigned to a leg's destination stay only when that destination equals the
    next leg's origin and the inter-trip gap is positive. Disconnected legs (e.g. A→B then C→D)
    still record every visit: [A, B, C, D].
    """
    if not legs:
        return []

    events: List[StayEvent] = []

    def _append(lat: float, lon: float, duration_h: Optional[float]) -> None:
        key = _loc_key_imn(lat, lon, round_decimals)
        if events and events[-1].location_key == key:
            if duration_h is not None and duration_h > 0:
                prev = events[-1]
                events[-1] = StayEvent(key, prev.lat, prev.lon, duration_h)
            return
        events.append(StayEvent(key, float(lat), float(lon), duration_h))

    for i, leg in enumerate(legs):
        _append(leg["o_lat"], leg["o_lon"], None)

        duration_h: Optional[float] = None
        if i + 1 < len(legs):
            nxt = legs[i + 1]
            if _loc_key_imn(leg["d_lat"], leg["d_lon"], round_decimals) == _loc_key_imn(
                nxt["o_lat"], nxt["o_lon"], round_decimals
            ):
                gap_s = float((nxt["t_start"] - leg["t_end"]).total_seconds())
                if gap_s > 0:
                    duration_h = gap_s / 3600.0
        _append(leg["d_lat"], leg["d_lon"], duration_h)

    return events


def stay_events_from_time_series(
    frame: pd.DataFrame,
    location_keys: List[LocationKey],
    step_minutes: int,
) -> List[StayEvent]:
    """
    Merge consecutive rows with the same ``location_key`` into one stay event.

    ``duration_h = n_rows_in_run * step_minutes / 60``.
    Coordinates are taken from the **first row** of each merged run (exported lat/lon).
    """
    d = frame.sort_values(["day_date", "time"])
    lats = d["lat"].to_numpy(dtype=float)
    lons = d["lon"].to_numpy(dtype=float)
    if len(d) == 0 or len(location_keys) != len(d):
        return []

    step_h = float(step_minutes) / 60.0
    events: List[StayEvent] = []

    run_key = location_keys[0]
    run_lat = float(lats[0])
    run_lon = float(lons[0])
    run_rows = 1

    for i in range(1, len(d)):
        if location_keys[i] == run_key:
            run_rows += 1
        else:
            events.append(StayEvent(run_key, run_lat, run_lon, run_rows * step_h))
            run_key = location_keys[i]
            run_lat = float(lats[i])
            run_lon = float(lons[i])
            run_rows = 1
    events.append(StayEvent(run_key, run_lat, run_lon, run_rows * step_h))
    return events


def _loc_round_key(lat: float, lon: float, round_decimals: int) -> Tuple[float, float]:
    return (round(float(lat), round_decimals), round(float(lon), round_decimals))


def _stay_event_point_arrays(
    stay_events: List[StayEvent],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One equally weighted point per stay/stop event at original stay coordinates."""
    if not stay_events:
        return (
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
        )
    lats = np.asarray([float(e.lat) for e in stay_events], dtype=float)
    lons = np.asarray([float(e.lon) for e in stay_events], dtype=float)
    weights = np.ones(len(stay_events), dtype=float)
    return lats, lons, weights


def rg_from_stay_events(stay_events: List[StayEvent]) -> float:
    """
    Radius of gyration over stay/stop events with equal weights.

    One point per stay event (repeated visits counted separately) at the original
    stay coordinates (real/IMN: stay lat/lon; UrbanEPR/Smolak: exported cell-center
    lat/lon): mean location μ from those points, then
    RG = sqrt(sum_i d(l_i, μ)^2 / n). No dwell-time weights or fallback masses.
    Coordinates are not rounded before the distance computation.
    """
    if not stay_events:
        return float("nan")
    lats, lons, weights = _stay_event_point_arrays(stay_events)
    return radius_of_gyration_m(lats, lons, weights)


def rg_topk_from_stay_events(
    stay_events: List[StayEvent],
    k: int,
    *,
    round_decimals: int = 2,
    keys: Optional[Sequence[Any]] = None,
    counts: Optional[Counter] = None,
) -> float:
    """
    Partial RG on stay events at the ``k`` most visited locations.

    Ranking uses the supplied ``keys`` (Real/IMN: round(lat/lon); competitors: native
    cell ids). If ``keys`` is omitted, Real/IMN-style rounded lat/lon keys are built.
    Within the selected locations, each stay event still contributes one equal-weight
    point at its original (unrounded) coordinates.
    """
    if not stay_events or k <= 0:
        return float("nan")
    if keys is None:
        keys = [_loc_round_key(e.lat, e.lon, round_decimals) for e in stay_events]
    if counts is None:
        counts = Counter(keys)
    top_keys = {loc for loc, _ in counts.most_common(int(k))}
    subset = [e for e, key in zip(stay_events, keys) if key in top_keys]
    return rg_from_stay_events(subset)


# --------------------------------------------------------------------------- #
# Movement segments (JL / TL only)
# --------------------------------------------------------------------------- #


def movement_segments_from_tracks(observations: List[TrackObservation]) -> List[float]:
    if len(observations) < 2:
        return []
    segments: List[float] = []
    for i in range(len(observations) - 1):
        a, b = observations[i], observations[i + 1]
        if a.location_key != b.location_key:
            segments.append(haversine_distance(a.lat, a.lon, b.lat, b.lon))
    return segments


def _observations_from_frame(d: pd.DataFrame, location_keys: List[LocationKey]) -> List[TrackObservation]:
    lat = d["lat"].to_numpy(dtype=float)
    lon = d["lon"].to_numpy(dtype=float)
    return [
        TrackObservation(lat=float(lat[i]), lon=float(lon[i]), location_key=location_keys[i])
        for i in range(len(d))
    ]


def _profile_from_legs(
    user_id: Any,
    legs: List[Dict[str, Any]],
    *,
    round_decimals: int,
) -> UserProfile:
    return UserProfile(
        user_id=user_id,
        movement_segments_m=jl_distances_m_from_legs(legs),
        stay_events=stay_events_from_imn_legs(legs, round_decimals),
    )


def _profile_from_time_frame(
    user_id: Any,
    frame: pd.DataFrame,
    location_keys: List[LocationKey],
    *,
    step_minutes: int,
) -> UserProfile:
    obs = _observations_from_frame(frame, location_keys)
    return UserProfile(
        user_id=user_id,
        movement_segments_m=movement_segments_from_tracks(obs),
        stay_events=stay_events_from_time_series(frame, location_keys, step_minutes),
    )


def _location_keys_urban_epr(d: pd.DataFrame, round_decimals: int) -> List[LocationKey]:
    if "cell_id" in d.columns:
        return [int(v) if pd.notna(v) else -1 for v in d["cell_id"]]
    warnings.warn(
        "UrbanEPR CSV has no cell_id column; falling back to rounded lat/lon for location keys. "
        "Regenerate with an updated UrbanEPR exporter.",
        stacklevel=4,
    )
    lat = d["lat"].to_numpy(dtype=float)
    lon = d["lon"].to_numpy(dtype=float)
    return list(zip(np.round(lat, round_decimals), np.round(lon, round_decimals)))


def _location_keys_smolak(d: pd.DataFrame, round_decimals: int) -> List[LocationKey]:
    if {"cell_x", "cell_y"}.issubset(d.columns):
        return list(zip(d["cell_x"].astype(int), d["cell_y"].astype(int)))
    warnings.warn(
        "Smolak CSV has no cell_x/cell_y columns; falling back to rounded lat/lon for location keys. "
        "Regenerate with an updated Smolak exporter.",
        stacklevel=4,
    )
    lat = d["lat"].to_numpy(dtype=float)
    lon = d["lon"].to_numpy(dtype=float)
    return list(zip(np.round(lat, round_decimals), np.round(lon, round_decimals)))


def _read_urban_epr_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, engine="c")
    missing = set(TRAJ_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"UrbanEPR CSV missing columns: {sorted(missing)}")
    cols = list(TRAJ_COLS)
    if "cell_id" in df.columns:
        cols.append("cell_id")
    return df[cols].copy()


def _read_smolak_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, engine="c")
    if set(TRAJ_COLS).issubset(df.columns):
        out = df[list(TRAJ_COLS)].copy()
        if {"cell_x", "cell_y"}.issubset(df.columns):
            out["cell_x"] = df["cell_x"]
            out["cell_y"] = df["cell_y"]
        return out
    req = {"synthetic_user_id", "timestamp", "lat", "lon"}
    if not req.issubset(df.columns):
        raise ValueError(f"Smolak CSV must contain {TRAJ_COLS} or {sorted(req)} columns.")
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
    if {"cell_x", "cell_y"}.issubset(df.columns):
        out["cell_x"] = df["cell_x"]
        out["cell_y"] = df["cell_y"]
    return out.dropna(subset=["trajectory_id", "lat", "lon", "time", "day_date"])


def _cached_competitor_frame(path: Path, method: str) -> pd.DataFrame:
    """Return a parsed competitor CSV, reusing equal_window._CSV_FRAME_CACHE when primed."""
    from src.metrics.equal_window import _CSV_FRAME_CACHE

    cache_key = (method, str(path.resolve()))
    cached = _CSV_FRAME_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if method == "urban_epr":
        df = _read_urban_epr_frame(path)
    elif method == "smolak":
        df = _read_smolak_frame(path)
    else:
        raise ValueError(f"Unknown competitor method: {method!r}")
    _CSV_FRAME_CACHE[cache_key] = df
    return df


def _stay_notes_imn(round_decimals: int) -> Dict[str, str]:
    return {
        "stay_events": (
            "Chronological stay sequence from sorted trip legs: per leg, append origin if new, "
            "then destination; consecutive identical rounded locations are merged (no double-count)."
        ),
        "location_key": f"rounded (lat, lon) with {round_decimals} decimals",
        "duration_h": (
            "Known only for intermediate stays: positive gap (hours) when leg i destination "
            "equals leg i+1 origin. First/last stays have duration_h=None (timeline boundaries)."
        ),
        "coordinates": "lat/lon from trip leg endpoints (first/last trajectory row per leg).",
        "sd": "Pooled known positive duration_h across stay events.",
        "vl": (
            "Count of distinct stay lat/lon rounded with --loc-round-decimals "
            "(default 2; independent of stay-construction --round-decimals)."
        ),
        "fl": (
            "Shannon entropy (nats) over visit counts to lat/lon rounded with "
            "--loc-round-decimals (default 2); each stay event counts as one visit."
        ),
        "rg": (
            "Equal-weight RG over stay/stop events: one point per stay event at original "
            "stay lat/lon (no pre-rounding); RG = sqrt(sum_i d(l_i, μ)^2 / n)."
        ),
    }


def _stay_notes_time_sampled(method: str, step_minutes: int, location_key_desc: str) -> Dict[str, str]:
    return {
        "stay_events": (
            f"Merge consecutive {step_minutes}-minute rows with the same location_key into one stay."
        ),
        "location_key": location_key_desc,
        "duration_h": f"n_rows_in_merged_run * {step_minutes} / 60 (always known for time-sampled stays).",
        "coordinates": "lat/lon from the first row of each merged run (exported coordinates).",
        "sd": "Pooled known positive duration_h across stay events (all time-sampled stays).",
        "vl": (
            f"Count of distinct stay location_key values ({location_key_desc}); "
            "does not re-round lat/lon for VL."
        ),
        "fl": (
            f"Shannon entropy (nats) over visit counts to location_key ({location_key_desc}); "
            "each stay event counts as one visit; does not re-round lat/lon for FL."
        ),
        "rg": (
            "Equal-weight RG over stay/stop events: one point per merged stay run at original "
            "exported cell-center lat/lon (no pre-rounding); RG = sqrt(sum_i d(l_i, μ)^2 / n)."
        ),
        "movement": f"{method}: JL segments on location_key changes; distances from exported lat/lon.",
    }


def _users_from_generated_dir(
    generated_dir: Path,
    *,
    round_decimals: int,
    cohort_user_ids: Optional[Sequence[str]] = None,
) -> Tuple[Dict[Any, UserProfile], Dict[Any, List[Dict[str, Any]]]]:
    files = sorted(discover_imn_trajectory_files(generated_dir), key=lambda x: str(x[0]))
    if not files:
        raise FileNotFoundError(f"No user_*_*_trajectory.csv under {generated_dir}")
    if cohort_user_ids is not None:
        cohort_set = {normalize_uid(x) for x in cohort_user_ids}
        files = [(uid, path) for uid, path in files if normalize_uid(uid) in cohort_set]
    users: Dict[Any, UserProfile] = {}
    legs_by_user: Dict[Any, List[Dict[str, Any]]] = {}
    for uid, path in files:
        df = pd.read_csv(path, usecols=list(TRAJ_COLS), engine="c")
        legs = imn_sorted_legs_from_df(df)
        users[uid] = _profile_from_legs(uid, legs, round_decimals=round_decimals)
        legs_by_user[uid] = legs
    if cohort_user_ids is not None:
        verify_cohort_coverage(
            users,
            cohort_user_ids,
            real_imn_file=generated_dir,
            label="generated",
        )
    return users, legs_by_user


def _users_from_real_imn(
    real_imn_file: Path,
    *,
    local_tz: Any,
    round_decimals: int,
    cohort_user_ids: Sequence[str],
    imns_cache: Optional[Mapping[Any, Any]] = None,
) -> Tuple[Dict[Any, UserProfile], Dict[Any, List[Dict[str, Any]]]]:
    imns = dict(imns_cache) if imns_cache is not None else read_imn(real_imn_file)
    filtered, _ = filter_imn_dict_to_cohort(
        imns,
        cohort_user_ids,
        real_imn_file=real_imn_file,
        label="real",
    )
    users: Dict[Any, UserProfile] = {}
    legs_by_user: Dict[Any, List[Dict[str, Any]]] = {}
    for uid, imn in filtered.items():
        legs = legs_from_imn_trips(imn, local_tz=local_tz)
        users[uid] = _profile_from_legs(uid, legs, round_decimals=round_decimals)
        legs_by_user[uid] = legs
    return users, legs_by_user


def _users_from_time_sampled_csv(
    df: pd.DataFrame,
    *,
    location_key_fn: Callable[[pd.DataFrame, int], List[LocationKey]],
    round_decimals: int,
    step_minutes: int,
    max_users: Optional[int],
) -> Tuple[Dict[Any, UserProfile], Dict[Any, pd.DataFrame]]:
    user_ids = sorted(df["trajectory_id"].dropna().unique().tolist(), key=str)
    if max_users is not None:
        user_ids = user_ids[:max_users]
    users: Dict[Any, UserProfile] = {}
    frames: Dict[Any, pd.DataFrame] = {}
    for uid in user_ids:
        frame = df[df["trajectory_id"] == uid].sort_values(["day_date", "time"])
        keys = location_key_fn(frame, round_decimals)
        users[uid] = _profile_from_time_frame(uid, frame, keys, step_minutes=step_minutes)
        frames[uid] = frame
    return users, frames


def load_all_methods(
    config: RunConfig,
    *,
    phase_times: Optional[Dict[str, float]] = None,
) -> Dict[str, MethodData]:
    if config.cohort is None:
        raise ValueError("load_all_methods requires resolved IMN-cloning cohort on config")
    local_tz = resolve_city_timezone(_real_timezone_city(config))
    smolak_round = 2

    imn_stay = _stay_notes_imn(config.round_decimals)

    t0 = time.perf_counter()
    imn_users, imn_legs = _users_from_generated_dir(
        config.generated_trajectories_dir,
        round_decimals=config.round_decimals,
        cohort_user_ids=config.cohort.generated_user_ids,
    )
    if phase_times is not None:
        phase_times["loading_generated_trajectories"] = phase_times.get(
            "loading_generated_trajectories", 0.0
        ) + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    epr_users, epr_frames = _users_from_time_sampled_csv(
        _cached_competitor_frame(config.urban_epr_csv, "urban_epr"),
        location_key_fn=_location_keys_urban_epr,
        round_decimals=config.round_decimals,
        step_minutes=config.epr_step_minutes,
        max_users=config.max_users,
    )
    if phase_times is not None:
        phase_times["loading_competitor_cohort"] = phase_times.get(
            "loading_competitor_cohort", 0.0
        ) + (time.perf_counter() - t0)

    real_key = str(config.real_imn_file.resolve())
    from src.metrics.equal_window import _READ_IMN_CACHE

    t0 = time.perf_counter()
    real_users, real_legs = _users_from_real_imn(
        config.real_imn_file,
        local_tz=local_tz,
        round_decimals=config.round_decimals,
        cohort_user_ids=config.cohort.real_cohort_user_ids,
        imns_cache=_READ_IMN_CACHE.get(real_key),
    )
    if phase_times is not None:
        phase_times["loading_real_imn_cohort"] = phase_times.get(
            "loading_real_imn_cohort", 0.0
        ) + (time.perf_counter() - t0)
    methods: Dict[str, MethodData] = {
        "imn": MethodData(
            "imn",
            imn_users,
            notes={
                "movement": "One JL segment per routed trip leg (O→D).",
                **imn_stay,
            },
            legs_by_user=imn_legs,
        ),
        "urban_epr": MethodData(
            "urban_epr",
            epr_users,
            notes=_stay_notes_time_sampled(
                "UrbanEPR",
                config.epr_step_minutes,
                "cell_id from CSV (fallback: rounded lat/lon if column missing)",
            ),
            timeseries_by_user=epr_frames,
        ),
        "real": MethodData(
            "real",
            real_users,
            notes={
                "movement": "One JL segment per IMN trip leg (O→D).",
                "timezone": str(local_tz),
                **imn_stay,
            },
            legs_by_user=real_legs,
        ),
    }

    if config.smolak_csv is not None:
        smolak_df = _cached_competitor_frame(config.smolak_csv, "smolak")
        has_cells = {"cell_x", "cell_y"}.issubset(smolak_df.columns)
        key_desc = "(cell_x, cell_y) from CSV" if has_cells else f"rounded lat/lon ({smolak_round} decimals)"
        t0 = time.perf_counter()
        smolak_users, smolak_frames = _users_from_time_sampled_csv(
            smolak_df,
            location_key_fn=_location_keys_smolak,
            round_decimals=smolak_round if not has_cells else config.round_decimals,
            step_minutes=config.epr_step_minutes,
            max_users=config.max_users,
        )
        if phase_times is not None:
            phase_times["loading_competitor_cohort"] = phase_times.get(
                "loading_competitor_cohort", 0.0
            ) + (time.perf_counter() - t0)
        methods["smolak"] = MethodData(
            "smolak",
            smolak_users,
            notes=_stay_notes_time_sampled("Smolak", config.epr_step_minutes, key_desc),
            timeseries_by_user=smolak_frames,
        )
    return methods


def _require_trajectory_paths(config: RunConfig, traj_codes: Tuple[str, ...]) -> None:
    if not traj_codes:
        return
    missing: List[str] = []
    if config.generated_trajectories_dir is None:
        missing.append("--generated-trajectories-dir")
    if config.urban_epr_csv is None:
        missing.append("--urban-epr-csv")
    if config.real_imn_file is None:
        missing.append("--real-imn-file")
    if not config.target_city.strip():
        missing.append("--target-city")
    if missing:
        raise ValueError(
            f"Trajectory measure(s) {list(traj_codes)} require: {', '.join(missing)}"
        )


def _require_imn_paths(config: RunConfig, graph_codes: Tuple[str, ...]) -> None:
    if not graph_codes:
        return
    missing: List[str] = []
    if config.generated_imn_file is None:
        missing.append("--generated-imn-file")
    if config.urban_epr_imn_file is None:
        missing.append("--urban-epr-imn-file")
    if _graph_real_imn_file(config) is None:
        missing.append("--real-imn-file (or --real-graph-imn-file)")
    if (
        any(
            code in ST_MEASURES
            or code in SA_HWO_MEASURES
            or code in ETR_MEASURES
            or code in FA_MEASURES
            for code in graph_codes
        )
        and not config.target_city.strip()
    ):
        missing.append("--target-city (required for ST/SA_HWO/ETR/FA local-time handling)")
    if missing:
        raise ValueError(
            f"Graph measure(s) {list(graph_codes)} require IMN inputs: {', '.join(missing)}"
        )


def load_all_imn_methods(config: RunConfig) -> Dict[str, ImnMethodData]:
    if config.cohort is None:
        raise ValueError("load_all_imn_methods requires resolved IMN-cloning cohort on config")
    if config.generated_imn_file is None or config.urban_epr_imn_file is None:
        raise ValueError("generated_imn_file and urban_epr_imn_file are required for graph measures.")
    graph_real = _graph_real_imn_file(config)
    if graph_real is None:
        raise ValueError("real_imn_file or real_graph_imn_file is required for graph measures.")
    generated_cohort = frozenset(config.cohort.generated_user_ids)
    real_cohort = frozenset(config.cohort.real_cohort_user_ids)
    competitor_common = dict(m_top=config.graph_top_m, max_users=config.max_users, cohort_user_ids=None)
    methods: Dict[str, ImnMethodData] = {
        "imn": load_imn_method(
            config.generated_imn_file,
            "imn",
            m_top=config.graph_top_m,
            max_users=config.max_users,
            cohort_user_ids=generated_cohort,
        ),
        "urban_epr": load_imn_method(config.urban_epr_imn_file, "urban_epr", **competitor_common),
        "real": load_imn_method(
            graph_real,
            "real",
            m_top=config.graph_top_m,
            max_users=config.max_users,
            cohort_user_ids=real_cohort,
        ),
    }
    if config.smolak_imn_file is not None:
        methods["smolak"] = load_imn_method(config.smolak_imn_file, "smolak", **competitor_common)
    return methods


# --------------------------------------------------------------------------- #
# Self-checks (manual validation examples from spec)
# --------------------------------------------------------------------------- #


def _self_check_stay_representation() -> None:
    # 1) Time-sampled: A A B B A A  → 3 stay events, VL=2, FL counts A:2 B:1, SD has 3 values
    keys = ["A", "A", "B", "B", "A", "A"]
    frame = pd.DataFrame(
        {
            "trajectory_id": [0] * 6,
            "lat": [1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
            "lon": [1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
            "time": [0, 1800, 3600, 5400, 7200, 9000],
            "day_date": ["2020-01-01"] * 6,
        }
    )
    events = stay_events_from_time_series(frame, keys, step_minutes=30)
    assert len(events) == 3, events
    profile = UserProfile(0, [], events)
    assert profile.vl == 2, profile.vl
    assert Counter(e.location_key for e in events) == Counter({"A": 2, "B": 1})
    assert profile.fl_entropy == visit_count_entropy(np.asarray([2.0, 1.0]))
    assert len(profile.known_stay_durations_h) == 3

    # 2) IMN legs A→B, B→C  →  stays A, B, C without double-counting B
    t0 = pd.Timestamp("2020-01-01 08:00:00")
    legs = [
        {
            "o_lat": 45.0,
            "o_lon": 9.0,
            "d_lat": 45.1,
            "d_lon": 9.1,
            "t_start": t0,
            "t_end": t0 + pd.Timedelta(hours=1),
            "n_points": 2,
        },
        {
            "o_lat": 45.1,
            "o_lon": 9.1,
            "d_lat": 45.2,
            "d_lon": 9.2,
            "t_start": t0 + pd.Timedelta(hours=3),
            "t_end": t0 + pd.Timedelta(hours=4),
            "n_points": 2,
        },
    ]
    imn_events = stay_events_from_imn_legs(legs, round_decimals=5)
    assert len(imn_events) == 3
    keys_imn = [e.location_key for e in imn_events]
    assert len(keys_imn) == len(set(keys_imn))
    b_event = imn_events[1]
    assert b_event.duration_h == 2.0

    # 2b) Disconnected legs A→B, C→D  →  A, B, C, D (origin C must not be dropped)
    legs_disc = [
        {
            "o_lat": 45.0,
            "o_lon": 9.0,
            "d_lat": 45.1,
            "d_lon": 9.1,
            "t_start": t0,
            "t_end": t0 + pd.Timedelta(hours=1),
            "n_points": 2,
        },
        {
            "o_lat": 45.2,
            "o_lon": 9.2,
            "d_lat": 45.3,
            "d_lon": 9.3,
            "t_start": t0 + pd.Timedelta(hours=5),
            "t_end": t0 + pd.Timedelta(hours=6),
            "n_points": 2,
        },
    ]
    disc_events = stay_events_from_imn_legs(legs_disc, round_decimals=5)
    assert len(disc_events) == 4
    assert all(e.duration_h is None for e in disc_events)

    # 3) No known durations  →  SD empty, VL/FL still defined
    legs_single = [
        {
            "o_lat": 1.0,
            "o_lon": 1.0,
            "d_lat": 2.0,
            "d_lon": 2.0,
            "t_start": t0,
            "t_end": t0 + pd.Timedelta(hours=1),
            "n_points": 2,
        }
    ]
    p = UserProfile(
        1,
        jl_distances_m_from_legs(legs_single),
        stay_events_from_imn_legs(legs_single, round_decimals=5),
    )
    assert p.known_stay_durations_h == []
    assert p.vl == 2
    assert np.isfinite(p.fl_entropy)


# --------------------------------------------------------------------------- #
# JSD + I/O
# --------------------------------------------------------------------------- #


def jsd_from_histograms(a: np.ndarray, b: np.ndarray) -> float:
    if a.sum() <= 0 or b.sum() <= 0:
        return float("nan")
    p = a.astype(float) / float(a.sum())
    q = b.astype(float) / float(b.sum())
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(0.5 * (np.sum(p * np.log((p + eps) / (m + eps))) + np.sum(q * np.log((q + eps) / (m + eps)))))


def jsd_continuous(method_values: List[float], real_values: List[float], bins: int) -> float:
    a = np.asarray(method_values, dtype=float)
    b = np.asarray(real_values, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    lo = float(np.min(np.concatenate([a, b])))
    hi = float(np.max(np.concatenate([a, b])))
    if hi == lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges)
    hb, _ = np.histogram(b, bins=edges)
    return jsd_from_histograms(ha, hb)


def jsd_unit_interval(method_values: List[float], real_values: List[float], bins: int) -> float:
    """JSD on fixed [0, 1] histogram bins (for bounded scores like ETR)."""
    a = np.asarray(method_values, dtype=float)
    b = np.asarray(real_values, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    ha, _ = np.histogram(np.clip(a, 0.0, 1.0), bins=edges)
    hb, _ = np.histogram(np.clip(b, 0.0, 1.0), bins=edges)
    return jsd_from_histograms(ha, hb)


def _jsd_unit_interval_vs_real(
    distributions: Dict[str, List[float]], real_key: str, bins: int
) -> Dict[str, float]:
    real_values = distributions[real_key]
    return {
        key: jsd_unit_interval(values, real_values, bins)
        for key, values in distributions.items()
        if key != real_key
    }


def _jsd_vs_real(
    distributions: Dict[str, List[float]], real_key: str, bins: int
) -> Dict[str, float]:
    real_values = distributions[real_key]
    return {
        key: jsd_continuous(values, real_values, bins)
        for key, values in distributions.items()
        if key != real_key
    }


def write_measure_result(result: MeasureResult, output_dir: Path) -> None:
    code_lower = result.code.lower()
    dist_dir = output_dir / "distributions"
    dist_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if result.code in ST_MEASURES:
        pattern_rows = result.summary_section.get("pattern_counts_by_method") or {}
        for method, rows in pattern_rows.items():
            pd.DataFrame(rows).to_csv(dist_dir / f"{result.code}_{method}.csv", index=False)
    elif result.code in SA_HWO_MEASURES:
        sequence_rows = result.summary_section.get("sequence_counts_by_method") or {}
        for method, rows in sequence_rows.items():
            pd.DataFrame(rows).to_csv(dist_dir / f"{result.code}_{method}.csv", index=False)
    elif result.code in FA_MEASURES or result.code in SPATIAL_FLOW_MEASURES or result.code == "RE":
        # Multi-column distribution CSVs are written via detail_tables.
        pass
    else:
        for method, values in result.distributions_by_method.items():
            pd.DataFrame({"value": values}).to_csv(
                dist_dir / f"{result.code}_{method}.csv", index=False
            )
    for method, frame in result.per_user_by_method.items():
        frame.to_csv(output_dir / f"per_user_{code_lower}_{method}.csv", index=False)
    for rel_path, frame in result.detail_tables.items():
        out_path = output_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path, index=False)


def _method_notes_block(methods: Dict[str, MethodData]) -> Dict[str, Any]:
    return {key: data.notes for key, data in methods.items()}


def _imn_method_notes_block(methods: Dict[str, ImnMethodData]) -> Dict[str, Any]:
    return {key: data.notes for key, data in methods.items()}


def _jsd_prototype_hist_vs_real(
    method_labels: List[int],
    real_labels: List[int],
    k: int,
) -> float:
    real_hist = prototype_histogram(np.asarray(real_labels, dtype=int), k)
    method_hist = prototype_histogram(np.asarray(method_labels, dtype=int), k)
    return jsd_from_histograms(method_hist, real_hist)


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #


def measure_jl(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    distributions = {key: data.all_movement_segments() for key, data in methods.items()}
    if config.traj_lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {
                        "user_id": user.user_id,
                        "n_jumps": user.n_segments,
                        "JL_mean_m": user.mean_segment_m,
                    }
                    for user in data.users.values()
                ]
            )
            for key, data in methods.items()
        }
    return MeasureResult(
        "JL",
        distributions,
        per_user,
        {
            "definition": "Movement segment distance (meters), event-level distribution.",
            "source": "UserProfile.movement_segments_m",
            "pairing": "none",
            "aggregation": f"JSD vs Real on pooled segment lengths ({jsd_bins} shared histogram bins).",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "n_events": {key: len(distributions[key]) for key in methods},
            "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
            "method_notes": _method_notes_block(methods),
        },
    )


def measure_tl(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    distributions = {
        key: [user.total_distance_m for user in data.users.values()] for key, data in methods.items()
    }
    if config.traj_lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {"user_id": user.user_id, "TL_m": user.total_distance_m}
                    for user in data.users.values()
                ]
            )
            for key, data in methods.items()
        }
    return MeasureResult(
        "TL",
        distributions,
        per_user,
        {
            "definition": "Total traveled distance per user (meters), sum of movement segments.",
            "source": "sum(UserProfile.movement_segments_m)",
            "pairing": "none",
            "aggregation": f"JSD vs Real on per-user totals ({jsd_bins} shared histogram bins).",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
            "method_notes": _method_notes_block(methods),
        },
    )


def measure_sd(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    distributions = {key: data.pooled_known_stay_durations_h() for key, data in methods.items()}
    if config.traj_lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {
                        "user_id": user.user_id,
                        "n_sd_events": len(user.known_stay_durations_h),
                        "SD_mean_h": user.mean_known_stay_duration_h,
                    }
                    for user in data.users.values()
                ]
            )
            for key, data in methods.items()
        }
    return MeasureResult(
        "SD",
        distributions,
        per_user,
        {
            "definition": "Stay duration (hours) for stay events with known positive duration_h only.",
            "source": "UserProfile.stay_events where duration_h is not None and > 0",
            "pairing": "none",
            "aggregation": f"JSD vs Real on pooled stay durations ({jsd_bins} shared histogram bins).",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "n_events": {key: len(distributions[key]) for key in methods},
            "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
            "method_notes": _method_notes_block(methods),
        },
    )


def measure_rg(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    distributions = {
        key: [user.rg_m() for user in data.users.values()]
        for key, data in methods.items()
    }
    if config.traj_lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {"user_id": user.user_id, "RG_m": user.rg_m()}
                    for user in data.users.values()
                ]
            )
            for key, data in methods.items()
        }
    return MeasureResult(
        "RG",
        distributions,
        per_user,
        {
            "definition": (
                "Radius of gyration (meters) per user from stay/stop events with equal weights: "
                "one point per stay event at original stay coordinates (real/IMN: stay lat/lon; "
                "UrbanEPR/Smolak: exported grid-cell center lat/lon), "
                "μ = mean of those points, RG = sqrt(sum_i d(l_i, μ)^2 / n). "
                "Coordinates are not rounded before the distance computation."
            ),
            "source": (
                "one equal-weight point per stay_events entry at original lat/lon "
                "(no loc_round_decimals pre-rounding)"
            ),
            "pairing": "none",
            "aggregation": f"JSD vs Real on per-user RG ({jsd_bins} shared histogram bins).",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
            "method_notes": _method_notes_block(methods),
        },
    )


# Methods whose VL/FL/RE location identity is the stay-construction ``location_key``
# (native grid cells), not lat/lon re-rounding. Real and IMN keep loc_round_decimals.
_VL_FL_NATIVE_LOCATION_METHODS = frozenset({"urban_epr", "smolak"})
_RE_NATIVE_LOCATION_METHODS = _VL_FL_NATIVE_LOCATION_METHODS


def _user_vl_value(user: UserProfile, method_key: str, loc_round_decimals: int) -> float:
    """Per-user VL: native location_key for competitors; rounded lat/lon for real/IMN."""
    if method_key in _VL_FL_NATIVE_LOCATION_METHODS:
        return float(user.vl)
    return float(user.vl_at(loc_round_decimals))


def _user_fl_value(user: UserProfile, method_key: str, loc_round_decimals: int) -> float:
    """Per-user FL: native location_key for competitors; rounded lat/lon for real/IMN."""
    if method_key in _VL_FL_NATIVE_LOCATION_METHODS:
        return float(user.fl_entropy)
    return float(user.fl_entropy_at(loc_round_decimals))


def _user_re_location_keys(
    user: UserProfile, method_key: str, loc_round_decimals: int
) -> List[Any]:
    """RE visit-ranking keys: native cells for competitors; round(lat/lon) for real/IMN."""
    if method_key in _RE_NATIVE_LOCATION_METHODS:
        return [e.location_key for e in user.stay_events]
    return list(user.loc_round_keys(loc_round_decimals))


def _user_re_visit_counter(
    user: UserProfile,
    method_key: str,
    loc_round_decimals: int,
    keys: Sequence[Any],
) -> Counter:
    """Visit counts for RE top-k ranking, matching ``_user_re_location_keys``."""
    if method_key in _RE_NATIVE_LOCATION_METHODS:
        return Counter(keys)
    return user.loc_visit_counter(loc_round_decimals)


def measure_vl(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    nd = int(config.loc_round_decimals)
    distributions = {
        key: [_user_vl_value(user, key, nd) for user in data.users.values()]
        for key, data in methods.items()
    }
    if config.traj_lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {"user_id": user.user_id, "VL": _user_vl_value(user, key, nd)}
                    for user in data.users.values()
                ]
            )
            for key, data in methods.items()
        }
    return MeasureResult(
        "VL",
        distributions,
        per_user,
        {
            "definition": (
                "Number of distinct stay locations per user. Real and IMN-cloning identify "
                f"locations by (round(lat, {nd}), round(lon, {nd})) via --loc-round-decimals "
                "(default 2). UrbanEPR uses native cell_id; Smolak uses native (cell_x, cell_y) "
                "(stay-construction location_key / user.vl)."
            ),
            "source": (
                f"real/imn: unique round(lat/lon, {nd}) over stay_events; "
                "urban_epr/smolak: unique stay location_key (native cells)"
            ),
            "loc_round_decimals": nd,
            "location_identity": {
                "real": f"round(lat/lon, {nd})",
                "imn": f"round(lat/lon, {nd})",
                "urban_epr": "native cell_id (location_key)",
                "smolak": "native (cell_x, cell_y) (location_key)",
            },
            "pairing": "none",
            "aggregation": f"JSD vs Real on per-user VL ({jsd_bins} shared histogram bins).",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
            "method_notes": _method_notes_block(methods),
        },
    )


def measure_fl(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    nd = int(config.loc_round_decimals)
    distributions = {
        key: [_user_fl_value(user, key, nd) for user in data.users.values()]
        for key, data in methods.items()
    }
    if config.traj_lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {"user_id": user.user_id, "FL": _user_fl_value(user, key, nd)}
                    for user in data.users.values()
                ]
            )
            for key, data in methods.items()
        }
    return MeasureResult(
        "FL",
        distributions,
        per_user,
        {
            "definition": (
                "Shannon entropy (nats) per user over visit counts to stay locations "
                "(each stay event is one visit). Real and IMN-cloning identify locations by "
                f"(round(lat, {nd}), round(lon, {nd})) via --loc-round-decimals (default 2). "
                "UrbanEPR uses native cell_id; Smolak uses native (cell_x, cell_y) "
                "(stay-construction location_key / user.fl_entropy)."
            ),
            "source": (
                f"real/imn: Counter(round(lat/lon, {nd})) over stay_events; "
                "urban_epr/smolak: Counter(location_key) over stay_events"
            ),
            "loc_round_decimals": nd,
            "location_identity": {
                "real": f"round(lat/lon, {nd})",
                "imn": f"round(lat/lon, {nd})",
                "urban_epr": "native cell_id (location_key)",
                "smolak": "native (cell_x, cell_y) (location_key)",
            },
            "pairing": "none",
            "aggregation": f"JSD vs Real on per-user FL ({jsd_bins} shared histogram bins).",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
            "method_notes": _method_notes_block(methods),
        },
    )


NI_MEASURE_DEFINITIONS: Dict[str, str] = {
    "NI_n_nodes": (
        "Number of distinct locations in the NI topology graph "
        "(all locations appearing in traj_location_from_to, including self-loop-only nodes)."
    ),
    "NI_n_edges": (
        "Number of unique directed edges between distinct locations (o != d); "
        "self-loops excluded from topology."
    ),
    "NI_total_transitions": (
        "Total trip count from traj_location_from_to, including self-transitions."
    ),
    "NI_density": (
        "Graph density (NetworkX) of the NI topology graph (self-loops excluded)."
    ),
    "NI_reciprocity": (
        "Edge reciprocity of the NI topology graph (self-loops excluded)."
    ),
    "NI_avg_degree": (
        "Mean total degree (in + out) over nodes in the NI topology graph "
        "(self-loops excluded)."
    ),
    "NI_diameter": (
        "Diameter of the undirected largest connected component of the NI topology graph "
        "(self-loops excluded)."
    ),
}


def _make_ni_measure(code: str, ni_field: str) -> GraphMeasureFn:
    def _measure(
        methods: Dict[str, ImnMethodData], config: RunConfig, _fits: Optional[PrototypeFits]
    ) -> MeasureResult:
        jsd_bins = config.jsd_bins
        distributions = {
            key: [float(user.ni[ni_field]) for user in data.users.values()]
            for key, data in methods.items()
        }
        col = code  # e.g. NI_n_nodes
        per_user = {
            key: pd.DataFrame(
                [{"user_id": user.user_id, col: float(user.ni[ni_field])} for user in data.users.values()]
            )
            for key, data in methods.items()
        }
        return MeasureResult(
            code,
            distributions,
            per_user,
            {
                "definition": NI_MEASURE_DEFINITIONS[code],
                "source": (
                    f"ImnUserGraph.ni['{ni_field}'] from NI topology graph "
                    f"(self-loops excluded except NI_total_transitions)"
                    if ni_field != "total_transitions"
                    else "len(traj_location_from_to trips), includes self-transitions"
                ),
                "pairing": "none; each method vs target-city real IMNs",
                "aggregation": f"JSD vs Real on per-user values ({jsd_bins} shared histogram bins).",
                "n_users": {key: len(data.users) for key, data in methods.items()},
                "jsd_vs_real": _jsd_vs_real(distributions, "real", jsd_bins),
                "method_notes": _imn_method_notes_block(methods),
            },
        )

    return _measure


def measure_tm(
    methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
) -> MeasureResult:
    if fits is None:
        raise ValueError("TM requires prototype fits.")
    m = config.graph_top_m
    states = state_labels(m)
    real_labels = [int(u.tm_prototype) for u in methods["real"].users.values() if u.tm_prototype is not None]
    distributions = {
        key: [float(u.tm_prototype) for u in data.users.values() if u.tm_prototype is not None]
        for key, data in methods.items()
    }
    per_user = {
        key: pd.DataFrame(
            [{"user_id": u.user_id, "TM_prototype": int(u.tm_prototype)} for u in data.users.values()]
        )
        for key, data in methods.items()
    }
    jsd_vs_real = {
        key: _jsd_prototype_hist_vs_real(
            [int(u.tm_prototype) for u in data.users.values()],
            real_labels,
            fits.tm_k_effective,
        )
        for key, data in methods.items()
        if key != "real"
    }
    real_hist = prototype_histogram(np.asarray(real_labels, dtype=int), fits.tm_k_effective)
    return MeasureResult(
        "TM",
        distributions,
        per_user,
        {
            "definition": (
                f"Top-{m} state transition prototype (KMeans on flattened "
                f"{m + 1}x{m + 1} matrix). Transition shares = counts / total trips; "
                "includes self-transitions on the diagonal."
            ),
            "states": states,
            "normalization": "global (cell count / sum of all cells)",
            "k_requested": fits.tm_k_requested,
            "k_effective": fits.tm_k_effective,
            "kmeans_seed": fits.seed,
            "prototype_hist_real": real_hist.tolist(),
            "prototype_hist_by_method": {
                key: prototype_histogram(
                    np.asarray([int(u.tm_prototype) for u in data.users.values()], dtype=int),
                    fits.tm_k_effective,
                ).tolist()
                for key, data in methods.items()
            },
            "pairing": "none; prototypes fit on real target-city IMNs only",
            "aggregation": "JSD vs Real on prototype-label histograms",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "jsd_vs_real": jsd_vs_real,
            "method_notes": _imn_method_notes_block(methods),
        },
    )


def measure_dm(
    methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
) -> MeasureResult:
    if fits is None:
        raise ValueError("DM requires prototype fits.")
    m = config.graph_top_m
    states = state_labels(m)
    real_labels = [int(u.dm_prototype) for u in methods["real"].users.values() if u.dm_prototype is not None]
    distributions = {
        key: [float(u.dm_prototype) for u in data.users.values() if u.dm_prototype is not None]
        for key, data in methods.items()
    }
    per_user = {
        key: pd.DataFrame(
            [{"user_id": u.user_id, "DM_prototype": int(u.dm_prototype)} for u in data.users.values()]
        )
        for key, data in methods.items()
    }
    jsd_vs_real = {
        key: _jsd_prototype_hist_vs_real(
            [int(u.dm_prototype) for u in data.users.values()],
            real_labels,
            fits.dm_k_effective,
        )
        for key, data in methods.items()
        if key != "real"
    }
    real_hist = prototype_histogram(np.asarray(real_labels, dtype=int), fits.dm_k_effective)
    return MeasureResult(
        "DM",
        distributions,
        per_user,
        {
            "definition": (
                f"Top-{m} state distance prototype (separate KMeans on flattened "
                f"{m + 1}x{m + 1} DM). Each state is a set of locations: L0..L{m - 1} "
                "are singletons; others aggregates ids >= m. Cell (A,B) is the "
                "loc_support-weighted mean haversine over all location pairs in A x B; "
                "empty state -> NaN."
            ),
            "states": states,
            "k_requested": fits.dm_k_requested,
            "k_effective": fits.dm_k_effective,
            "kmeans_seed": fits.seed,
            "prototype_hist_real": real_hist.tolist(),
            "prototype_hist_by_method": {
                key: prototype_histogram(
                    np.asarray([int(u.dm_prototype) for u in data.users.values()], dtype=int),
                    fits.dm_k_effective,
                ).tolist()
                for key, data in methods.items()
            },
            "pairing": "none; prototypes fit on real target-city IMNs only (independent from TM)",
            "aggregation": "JSD vs Real on prototype-label histograms",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "jsd_vs_real": jsd_vs_real,
            "method_notes": _imn_method_notes_block(methods),
        },
    )


def _st_delta_for_code(code: str, config: RunConfig) -> int:
    if code == "ST":
        return int(config.st_delta)
    return int(code.replace("ST", ""))


def _st_pattern_detail_file_list(code: str, method_keys: Sequence[str]) -> List[str]:
    keys: List[str] = []
    for method in method_keys:
        keys.extend(
            [
                f"pattern_details/{code}_users_{method}.csv",
                f"pattern_details/{code}_pair_counts_{method}.csv",
                f"pattern_details/{code}_pattern_distribution_{method}.csv",
                f"pattern_details/{code}_pair_totals_{method}.csv",
            ]
        )
    return sorted(keys)


def _measure_st_from_users(
    *,
    code: str,
    delta: int,
    config: RunConfig,
    local_tz: Any,
    imn_paths: Dict[str, Path],
    users_by_method: Dict[str, Dict[Any, Any]],
    lightweight_outputs: bool = False,
) -> MeasureResult:
    counters = {
        key: pattern_counter(users.values(), include_empty=config.st_include_empty)
        for key, users in users_by_method.items()
    }
    real_counter = counters["real"]
    jsd_vs_real = {
        key: jsd_pattern_counters(counter, real_counter)
        for key, counter in counters.items()
        if key != "real"
    }
    empty_frac = {
        key: empty_pattern_fraction(list(users.values()))
        for key, users in users_by_method.items()
    }
    if lightweight_outputs:
        per_user: Dict[str, pd.DataFrame] = {}
        detail_tables: Dict[str, pd.DataFrame] = {}
        pattern_details_files = _st_pattern_detail_file_list(code, list(users_by_method))
    else:
        per_user = {
            key: pd.DataFrame(
                [
                    {
                        "user_id": u.user_id,
                        "ST_pattern": pattern_to_string(u.pattern),
                        "n_stop_events": u.n_stop_events,
                        "n_kept_pairs": u.n_kept_pairs,
                        "is_empty": bool(u.is_empty),
                    }
                    for u in users.values()
                ]
            )
            for key, users in users_by_method.items()
        }
        detail_tables = build_st_detail_tables(
            users_by_method, counters, delta=delta, measure_code=code
        )
        pattern_details_files = sorted(detail_tables.keys())
    # Placeholder numeric series (pattern JSD uses counters, not these values).
    distributions = {key: [] for key in users_by_method}
    pattern_counts_by_method = {
        key: counter_to_serializable(counter) for key, counter in counters.items()
    }
    return MeasureResult(
        code,
        distributions,
        per_user,
        {
            "definition": (
                "4-bin ST: spatio-temporal stop patterns M_delta(u) from IMN trips "
                "(not 24-hourly ST). "
                "Stops are explicit trip endpoints with consecutive identical locations "
                "merged (A→B, B→C → A,B,C; A→B, C→D → A,B,C,D). "
                "Each stop maps to location state L1/L2/L3/others by frequency-rank loc id "
                "(0→L1, 1→L2, 2→L3, else others) and to one of 4 local-time bins "
                "(T0 00:00–05:59, T1 06:00–11:59, T2 12:00–17:59, T3 18:00–23:59). "
                f"Pairs with absolute count >= delta={delta} form M_delta(u). "
                "JSD vs Real is over the distribution of identical non-empty M_delta(u) "
                "patterns across users"
                + (
                    " (empty patterns included)."
                    if config.st_include_empty
                    else " (empty patterns excluded from JSD by default)."
                )
            ),
            "location_states": list(ST_LOCATION_LABELS),
            "time_bins": list(ST_TIME_BINS),
            "time_bin_ranges": dict(ST_TIME_BIN_RANGES),
            "st_time_resolution": "4_bins",
            "st_not_24_hourly": True,
            "delta": delta,
            "delta_type": "absolute_count",
            "include_empty_in_jsd": config.st_include_empty,
            "empty_pattern_fraction": empty_frac,
            "n_patterns_in_jsd": {key: len(counter) for key, counter in counters.items()},
            "n_users": {key: len(users) for key, users in users_by_method.items()},
            "pattern_counts_by_method": pattern_counts_by_method,
            "pattern_details_dir": "pattern_details",
            "pattern_details_files": pattern_details_files,
            "pairing": "none; each method vs target-city real IMNs",
            "aggregation": (
                "JSD vs Real on user-level M_delta(u) pattern histograms"
                + (
                    "; empty patterns included"
                    if config.st_include_empty
                    else "; empty patterns excluded from JSD (fraction reported separately)"
                )
            ),
            "timezone": str(local_tz),
            "jsd_vs_real": jsd_vs_real,
            "method_notes": {
                key: {
                    "imn_file": str(path),
                    "n_users_loaded": str(len(users_by_method[key])),
                }
                for key, path in imn_paths.items()
            },
        },
        detail_tables=detail_tables,
    )


def _measure_st_impl(
    methods: Dict[str, ImnMethodData],
    config: RunConfig,
    fits: Optional[PrototypeFits],
    *,
    code: str,
    delta: int,
) -> MeasureResult:
    del fits  # ST does not use TM/DM prototypes.
    del methods  # Patterns are loaded from IMN files (need tid_se_times).
    local_tz = resolve_city_timezone(config.target_city.strip())
    imn_paths: Dict[str, Path] = {
        "imn": config.generated_imn_file,  # type: ignore[dict-item]
        "urban_epr": config.urban_epr_imn_file,  # type: ignore[dict-item]
        "real": _graph_real_imn_file(config),  # type: ignore[dict-item]
    }
    if config.smolak_imn_file is not None:
        imn_paths["smolak"] = config.smolak_imn_file

    users_by_method = {
        key: load_st_patterns(
            path,
            local_tz=local_tz,
            delta=delta,
            max_users=config.max_users,
            cohort_user_ids=_pattern_cohort_user_ids(config, key),
            role=key,
        )
        for key, path in imn_paths.items()
    }
    return _measure_st_from_users(
        code=code,
        delta=delta,
        config=config,
        local_tz=local_tz,
        imn_paths=imn_paths,
        users_by_method=users_by_method,
        lightweight_outputs=False,
    )


def _measure_st_codes_shared(
    config: RunConfig,
    st_codes: Sequence[str],
    *,
    lightweight_outputs: bool = False,
) -> Dict[str, MeasureResult]:
    """Compute multiple ST deltas from one stop/pair-count pass per IMN file."""
    local_tz = resolve_city_timezone(config.target_city.strip())
    imn_paths: Dict[str, Path] = {
        "imn": config.generated_imn_file,  # type: ignore[dict-item]
        "urban_epr": config.urban_epr_imn_file,  # type: ignore[dict-item]
        "real": _graph_real_imn_file(config),  # type: ignore[dict-item]
    }
    if config.smolak_imn_file is not None:
        imn_paths["smolak"] = config.smolak_imn_file

    pair_counts_by_method = {
        key: load_st_pair_counts(
            path,
            local_tz=local_tz,
            max_users=config.max_users,
            cohort_user_ids=_pattern_cohort_user_ids(config, key),
            role=key,
        )
        for key, path in imn_paths.items()
    }
    out: Dict[str, MeasureResult] = {}
    for code in st_codes:
        delta = _st_delta_for_code(code, config)
        users_by_method = {
            key: {
                uid: user_st_pattern_from_pair_counts(rec, delta=delta)
                for uid, rec in recs.items()
            }
            for key, recs in pair_counts_by_method.items()
        }
        out[code] = _measure_st_from_users(
            code=code,
            delta=delta,
            config=config,
            local_tz=local_tz,
            imn_paths=imn_paths,
            users_by_method=users_by_method,
            lightweight_outputs=lightweight_outputs,
        )
    return out


def _graph_imn_paths(config: RunConfig) -> Dict[str, Path]:
    imn_paths: Dict[str, Path] = {
        "imn": config.generated_imn_file,  # type: ignore[dict-item]
        "urban_epr": config.urban_epr_imn_file,  # type: ignore[dict-item]
        "real": _graph_real_imn_file(config),  # type: ignore[dict-item]
    }
    if config.smolak_imn_file is not None:
        imn_paths["smolak"] = config.smolak_imn_file
    return imn_paths


def _measure_trip_pattern_codes_shared(
    config: RunConfig,
    trip_codes: Sequence[str],
    *,
    lightweight_outputs: bool = False,
) -> Dict[str, MeasureResult]:
    """One trip pass per IMN file for ETR / FA / SA_HWO."""
    need_etr = "ETR" in trip_codes
    need_fa = "FA" in trip_codes
    need_sa = "SA_HWO" in trip_codes
    local_tz = resolve_city_timezone(config.target_city.strip())
    delta_edge = int(config.etr_delta_edge)
    jsd_bins = int(config.jsd_bins)
    imn_paths = _graph_imn_paths(config)

    bundles = {
        key: load_trip_pattern_bundle(
            path,
            local_tz=local_tz,
            delta_edge=delta_edge,
            max_users=config.max_users,
            cohort_user_ids=_pattern_cohort_user_ids(config, key),
            role=key,
            need_etr=need_etr,
            need_fa=need_fa,
            need_sa=need_sa,
            collect_etr_details=need_etr and not lightweight_outputs,
        )
        for key, path in imn_paths.items()
    }
    out: Dict[str, MeasureResult] = {}

    if need_sa:
        users_by_method = {key: b.sa_users for key, b in bundles.items()}
        counters = {
            key: sa_hwo_sequence_counter(users.values())
            for key, users in users_by_method.items()
        }
        real_counter = counters["real"]
        jsd_vs_real = {
            key: jsd_sequence_counters(counter, real_counter)
            for key, counter in counters.items()
            if key != "real"
        }
        if lightweight_outputs:
            per_user: Dict[str, pd.DataFrame] = {}
            detail_tables: Dict[str, pd.DataFrame] = {}
            pattern_details_files = sorted(
                [
                    f"pattern_details/SA_HWO_days_{m}.csv"
                    for m in users_by_method
                ]
                + [
                    f"pattern_details/SA_HWO_sequence_distribution_{m}.csv"
                    for m in users_by_method
                ]
            )
        else:
            per_user = {
                key: sa_hwo_users_frame(users) for key, users in users_by_method.items()
            }
            detail_tables = build_sa_hwo_detail_tables(users_by_method, counters)
            pattern_details_files = sorted(detail_tables.keys())
        out["SA_HWO"] = MeasureResult(
            "SA_HWO",
            {key: [] for key in users_by_method},
            per_user,
            {
                "definition": (
                    "SA_HWO (not full POI-activity SA): daily home/work/other activity sequences "
                    "from IMN trips only, using frequency-rank location ids. Transport is not "
                    "included. loc id 0→home, 1→work, all other ids→other; for each trip, append "
                    "the origin location id and destination location id; compress consecutive "
                    "identical location IDs within each local day, then map remaining ids to "
                    "home/work/other. Across user-days, count identical sequences f(s) "
                    "and compare synthetic vs real sequence distributions by JSD."
                ),
                "activity_mapping": {
                    "0": "home",
                    "1": "work",
                    "other_loc_ids": "other",
                },
                "activity_labels": list(SA_HWO_ACTIVITY_LABELS),
                "include_transport": False,
                "compression_rule": (
                    "collapse consecutive identical location IDs within each day, then map to H/W/O"
                ),
                "poi_required": False,
                "variant": "SA_HWO",
                "not_full_poi_activity_sa": True,
                "n_user_days": {
                    key: int(sum(u.n_days for u in users.values()))
                    for key, users in users_by_method.items()
                },
                "n_unique_sequences": {
                    key: len(counter) for key, counter in counters.items()
                },
                "n_users": {key: len(users) for key, users in users_by_method.items()},
                "sequence_counts_by_method": {
                    key: sa_hwo_counter_to_serializable(counter)
                    for key, counter in counters.items()
                },
                "pattern_details_dir": "pattern_details",
                "pattern_details_files": pattern_details_files,
                "pairing": "none; each method vs target-city real IMNs",
                "aggregation": "JSD vs Real on user-day sequence histograms f(s)",
                "timezone": str(local_tz),
                "jsd_vs_real": jsd_vs_real,
                "method_notes": {
                    key: {
                        "imn_file": str(path),
                        "n_users_loaded": str(len(users_by_method[key])),
                    }
                    for key, path in imn_paths.items()
                },
            },
            detail_tables=detail_tables,
        )

    if need_etr:
        users_by_method_e = {key: b.etr_users for key, b in bundles.items()}
        skips_by_method = {key: b.etr_skips for key, b in bundles.items()}
        edge_details_by_method = {key: b.etr_details for key, b in bundles.items()}
        distributions = {
            key: [float(u.value) for u in users.values()]
            for key, users in users_by_method_e.items()
        }
        skipped_user_counts = {
            key: skip_reason_counts(skips) for key, skips in skips_by_method.items()
        }
        if lightweight_outputs:
            per_user_e: Dict[str, pd.DataFrame] = {}
            detail_tables_e: Dict[str, pd.DataFrame] = {}
            pattern_details_files_e = sorted(
                f"pattern_details/ETR_edges_{m}.csv" for m in users_by_method_e
            )
        else:
            per_user_e = {
                key: etr_users_frame(users) for key, users in users_by_method_e.items()
            }
            detail_tables_e = build_etr_detail_tables(edge_details_by_method)
            pattern_details_files_e = sorted(detail_tables_e.keys())
        out["ETR"] = MeasureResult(
            "ETR",
            distributions,
            per_user_e,
            {
                "definition": (
                    "ETR (Edge-Time Regularity): for each user, extract directed IMN trips "
                    "(traj_location_from_to + tid_se_times), bin each trip's local start hour into "
                    "T0–T3, and for each directed edge count occurrences per time bin. "
                    f"Edges with edge_count >= delta_edge={delta_edge} are frequent; "
                    "dominant_bin_share = max(T0..T3) / edge_count. "
                    "User ETR is the transition-count-weighted average of dominant_bin_share "
                    "over frequent edges (values in [0,1]). "
                    "Users with fewer than 2 trips or no frequent edges are skipped."
                ),
                "delta_edge": delta_edge,
                "time_bins": list(ST_TIME_BINS),
                "time_bin_ranges": dict(ST_TIME_BIN_RANGES),
                "jsd_bins": jsd_bins,
                "jsd_bin_range": [0.0, 1.0],
                "n_users": {
                    key: len(users) for key, users in users_by_method_e.items()
                },
                "n_users_skipped": {
                    key: int(sum(counts.values()))
                    for key, counts in skipped_user_counts.items()
                },
                "skipped_user_counts": skipped_user_counts,
                "pattern_details_dir": "pattern_details",
                "pattern_details_files": pattern_details_files_e,
                "pairing": "none; each method vs target-city real IMNs",
                "aggregation": (
                    f"JSD vs Real on per-user ETR scores using {jsd_bins} fixed bins on [0,1]"
                ),
                "timezone": str(local_tz),
                "jsd_vs_real": _jsd_unit_interval_vs_real(
                    distributions, "real", jsd_bins
                ),
                "method_notes": {
                    key: {
                        "imn_file": str(path),
                        "n_users_scored": str(len(users_by_method_e[key])),
                        "n_users_skipped": str(
                            sum(skipped_user_counts[key].values())
                        ),
                    }
                    for key, path in imn_paths.items()
                },
            },
            detail_tables=detail_tables_e,
        )

    if need_fa:
        users_by_method_f = {key: b.fa_users for key, b in bundles.items()}
        counters_f = {
            key: fa_pattern_counter(users.values())
            for key, users in users_by_method_f.items()
        }
        real_counter_f = counters_f["real"]
        jsd_vs_real_f = {
            key: jsd_fa_counters(counter, real_counter_f)
            for key, counter in counters_f.items()
            if key != "real"
        }
        if lightweight_outputs:
            per_user_f: Dict[str, pd.DataFrame] = {}
            detail_tables_f: Dict[str, pd.DataFrame] = {}
            pattern_details_files_f = sorted(
                f"pattern_details/FA_days_{m}.csv" for m in users_by_method_f
            )
        else:
            per_user_f = {
                key: fa_users_frame(users) for key, users in users_by_method_f.items()
            }
            detail_tables_f = build_fa_detail_tables(users_by_method_f, counters_f)
            pattern_details_files_f = sorted(
                k for k in detail_tables_f if k.startswith("pattern_details/")
            )
        out["FA"] = MeasureResult(
            "FA",
            {key: [] for key in users_by_method_f},
            per_user_f,
            {
                "definition": (
                    "FA_HWO daily home/work/other activity-frequency pattern "
                    "(measure code FA; not full POI-activity FA). "
                    "From IMN trips (traj_location_from_to + tid_se_times), map loc id 0→home, "
                    "1→work, all other ids→other. For each trip append origin then destination "
                    "location IDs; compress consecutive identical location IDs within each local "
                    "day, then map remaining ids to H/W/O (same convention as SA_HWO). "
                    "The daily FA_HWO pattern is the visit-count triple "
                    "(home_count, work_count, other_count) over the compressed sequence. "
                    "Compare the categorical distribution of daily patterns vs Real by JSD."
                ),
                "variant": "FA_HWO",
                "display_name": "FA_HWO daily home/work/other activity-frequency pattern",
                "poi_required": False,
                "not_full_poi_activity_fa": True,
                "activity_mapping": {
                    "0": "home",
                    "1": "work",
                    "other_loc_ids": "other",
                },
                "compression_rule": (
                    "collapse consecutive identical location IDs within each day, then map to "
                    "H/W/O before counting"
                ),
                "n_user_days": {
                    key: int(sum(u.n_days for u in users.values()))
                    for key, users in users_by_method_f.items()
                },
                "n_users": {
                    key: len(users) for key, users in users_by_method_f.items()
                },
                "n_unique_patterns": {
                    key: len(counter) for key, counter in counters_f.items()
                },
                "pattern_counts_by_method": {
                    key: fa_counter_to_serializable(counter)
                    for key, counter in counters_f.items()
                },
                "pattern_details_dir": "pattern_details",
                "pattern_details_files": pattern_details_files_f,
                "pairing": "none; each method vs target-city real IMNs",
                "aggregation": "JSD vs Real on daily FA_HWO pattern histograms",
                "timezone": str(local_tz),
                "jsd_vs_real": jsd_vs_real_f,
                "method_notes": {
                    key: {
                        "imn_file": str(path),
                        "n_users_loaded": str(len(users_by_method_f[key])),
                    }
                    for key, path in imn_paths.items()
                },
            },
            detail_tables=detail_tables_f,
        )

    return out


def measure_st(
    methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
) -> MeasureResult:
    return _measure_st_impl(methods, config, fits, code="ST", delta=config.st_delta)


def _make_st_fixed_measure(code: str, delta: int) -> GraphMeasureFn:
    def _measure(
        methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
    ) -> MeasureResult:
        return _measure_st_impl(methods, config, fits, code=code, delta=delta)

    return _measure


def measure_sa_hwo(
    methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
) -> MeasureResult:
    del fits  # SA-HWO does not use TM/DM prototypes.
    del methods  # Sequences are loaded from IMN files (need tid_se_times).
    local_tz = resolve_city_timezone(config.target_city.strip())
    imn_paths: Dict[str, Path] = {
        "imn": config.generated_imn_file,  # type: ignore[dict-item]
        "urban_epr": config.urban_epr_imn_file,  # type: ignore[dict-item]
        "real": _graph_real_imn_file(config),  # type: ignore[dict-item]
    }
    if config.smolak_imn_file is not None:
        imn_paths["smolak"] = config.smolak_imn_file

    users_by_method = {
        key: load_sa_hwo(
            path,
            local_tz=local_tz,
            max_users=config.max_users,
            cohort_user_ids=_pattern_cohort_user_ids(config, key),
            role=key,
        )
        for key, path in imn_paths.items()
    }
    counters = {
        key: sa_hwo_sequence_counter(users.values())
        for key, users in users_by_method.items()
    }
    real_counter = counters["real"]
    jsd_vs_real = {
        key: jsd_sequence_counters(counter, real_counter)
        for key, counter in counters.items()
        if key != "real"
    }
    n_user_days = {
        key: int(sum(u.n_days for u in users.values()))
        for key, users in users_by_method.items()
    }
    n_unique_sequences = {key: len(counter) for key, counter in counters.items()}
    per_user = {key: sa_hwo_users_frame(users) for key, users in users_by_method.items()}
    distributions = {key: [] for key in users_by_method}
    sequence_counts_by_method = {
        key: sa_hwo_counter_to_serializable(counter) for key, counter in counters.items()
    }
    detail_tables = build_sa_hwo_detail_tables(users_by_method, counters)
    return MeasureResult(
        "SA_HWO",
        distributions,
        per_user,
        {
            "definition": (
                "SA_HWO (not full POI-activity SA): daily home/work/other activity sequences "
                "from IMN trips only, using frequency-rank location ids. Transport is not "
                "included. loc id 0→home, 1→work, all other ids→other; for each trip, append "
                "the origin location id and destination location id; compress consecutive "
                "identical location IDs within each local day, then map remaining ids to "
                "home/work/other. Across user-days, count identical sequences f(s) "
                "and compare synthetic vs real sequence distributions by JSD."
            ),
            "activity_mapping": {
                "0": "home",
                "1": "work",
                "other_loc_ids": "other",
            },
            "activity_labels": list(SA_HWO_ACTIVITY_LABELS),
            "include_transport": False,
            "compression_rule": (
                "collapse consecutive identical location IDs within each day, then map to H/W/O"
            ),
            "poi_required": False,
            "variant": "SA_HWO",
            "not_full_poi_activity_sa": True,
            "n_user_days": n_user_days,
            "n_unique_sequences": n_unique_sequences,
            "n_users": {key: len(users) for key, users in users_by_method.items()},
            "sequence_counts_by_method": sequence_counts_by_method,
            "pattern_details_dir": "pattern_details",
            "pattern_details_files": sorted(detail_tables.keys()),
            "pairing": "none; each method vs target-city real IMNs",
            "aggregation": "JSD vs Real on user-day sequence histograms f(s)",
            "timezone": str(local_tz),
            "jsd_vs_real": jsd_vs_real,
            "method_notes": {
                key: {
                    "imn_file": str(path),
                    "n_users_loaded": str(len(users_by_method[key])),
                }
                for key, path in imn_paths.items()
            },
        },
        detail_tables=detail_tables,
    )


def measure_etr(
    methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
) -> MeasureResult:
    del fits  # ETR does not use TM/DM prototypes.
    del methods  # Scores are loaded from IMN files (need tid_se_times).
    local_tz = resolve_city_timezone(config.target_city.strip())
    delta_edge = int(config.etr_delta_edge)
    jsd_bins = int(config.jsd_bins)
    imn_paths: Dict[str, Path] = {
        "imn": config.generated_imn_file,  # type: ignore[dict-item]
        "urban_epr": config.urban_epr_imn_file,  # type: ignore[dict-item]
        "real": _graph_real_imn_file(config),  # type: ignore[dict-item]
    }
    if config.smolak_imn_file is not None:
        imn_paths["smolak"] = config.smolak_imn_file

    users_by_method: Dict[str, Dict[Any, Any]] = {}
    skips_by_method: Dict[str, List[Any]] = {}
    edge_details_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for key, path in imn_paths.items():
        users, skips, details = load_etr(
            path,
            local_tz=local_tz,
            delta_edge=delta_edge,
            max_users=config.max_users,
            cohort_user_ids=_pattern_cohort_user_ids(config, key),
            role=key,
        )
        users_by_method[key] = users
        skips_by_method[key] = skips
        edge_details_by_method[key] = details

    distributions = {
        key: [float(u.value) for u in users.values()]
        for key, users in users_by_method.items()
    }
    per_user = {key: etr_users_frame(users) for key, users in users_by_method.items()}
    detail_tables = build_etr_detail_tables(edge_details_by_method)
    skipped_user_counts = {
        key: skip_reason_counts(skips) for key, skips in skips_by_method.items()
    }
    return MeasureResult(
        "ETR",
        distributions,
        per_user,
        {
            "definition": (
                "ETR (Edge-Time Regularity): for each user, extract directed IMN trips "
                "(traj_location_from_to + tid_se_times), bin each trip's local start hour into "
                "T0–T3, and for each directed edge count occurrences per time bin. "
                f"Edges with edge_count >= delta_edge={delta_edge} are frequent; "
                "dominant_bin_share = max(T0..T3) / edge_count. "
                "User ETR is the transition-count-weighted average of dominant_bin_share "
                "over frequent edges (values in [0,1]). "
                "Users with fewer than 2 trips or no frequent edges are skipped."
            ),
            "delta_edge": delta_edge,
            "time_bins": list(ST_TIME_BINS),
            "time_bin_ranges": dict(ST_TIME_BIN_RANGES),
            "jsd_bins": jsd_bins,
            "jsd_bin_range": [0.0, 1.0],
            "n_users": {key: len(users) for key, users in users_by_method.items()},
            "n_users_skipped": {
                key: int(sum(counts.values())) for key, counts in skipped_user_counts.items()
            },
            "skipped_user_counts": skipped_user_counts,
            "pattern_details_dir": "pattern_details",
            "pattern_details_files": sorted(detail_tables.keys()),
            "pairing": "none; each method vs target-city real IMNs",
            "aggregation": (
                f"JSD vs Real on per-user ETR scores using {jsd_bins} fixed bins on [0,1]"
            ),
            "timezone": str(local_tz),
            "jsd_vs_real": _jsd_unit_interval_vs_real(distributions, "real", jsd_bins),
            "method_notes": {
                key: {
                    "imn_file": str(path),
                    "n_users_scored": str(len(users_by_method[key])),
                    "n_users_skipped": str(sum(skipped_user_counts[key].values())),
                }
                for key, path in imn_paths.items()
            },
        },
        detail_tables=detail_tables,
    )


def measure_fa(
    methods: Dict[str, ImnMethodData], config: RunConfig, fits: Optional[PrototypeFits]
) -> MeasureResult:
    del fits
    del methods
    local_tz = resolve_city_timezone(config.target_city.strip())
    imn_paths: Dict[str, Path] = {
        "imn": config.generated_imn_file,  # type: ignore[dict-item]
        "urban_epr": config.urban_epr_imn_file,  # type: ignore[dict-item]
        "real": _graph_real_imn_file(config),  # type: ignore[dict-item]
    }
    if config.smolak_imn_file is not None:
        imn_paths["smolak"] = config.smolak_imn_file

    users_by_method = {
        key: load_fa(
            path,
            local_tz=local_tz,
            max_users=config.max_users,
            cohort_user_ids=_pattern_cohort_user_ids(config, key),
            role=key,
        )
        for key, path in imn_paths.items()
    }
    counters = {
        key: fa_pattern_counter(users.values()) for key, users in users_by_method.items()
    }
    real_counter = counters["real"]
    jsd_vs_real = {
        key: jsd_fa_counters(counter, real_counter)
        for key, counter in counters.items()
        if key != "real"
    }
    per_user = {key: fa_users_frame(users) for key, users in users_by_method.items()}
    detail_tables = build_fa_detail_tables(users_by_method, counters)
    n_user_days = {
        key: int(sum(u.n_days for u in users.values()))
        for key, users in users_by_method.items()
    }
    return MeasureResult(
        "FA",
        {key: [] for key in users_by_method},
        per_user,
        {
            "definition": (
                "FA_HWO daily home/work/other activity-frequency pattern "
                "(measure code FA; not full POI-activity FA). "
                "From IMN trips (traj_location_from_to + tid_se_times), map loc id 0→home, "
                "1→work, all other ids→other. For each trip append origin then destination "
                "location IDs; compress consecutive identical location IDs within each local "
                "day, then map remaining ids to H/W/O (same convention as SA_HWO). "
                "The daily FA_HWO pattern is the visit-count triple "
                "(home_count, work_count, other_count) over the compressed sequence. "
                "Compare the categorical distribution of daily patterns vs Real by JSD."
            ),
            "variant": "FA_HWO",
            "display_name": "FA_HWO daily home/work/other activity-frequency pattern",
            "poi_required": False,
            "not_full_poi_activity_fa": True,
            "activity_mapping": {"0": "home", "1": "work", "other_loc_ids": "other"},
            "compression_rule": (
                "collapse consecutive identical location IDs within each day, then map to "
                "H/W/O before counting"
            ),
            "n_user_days": n_user_days,
            "n_users": {key: len(users) for key, users in users_by_method.items()},
            "n_unique_patterns": {key: len(counter) for key, counter in counters.items()},
            "pattern_counts_by_method": {
                key: fa_counter_to_serializable(counter) for key, counter in counters.items()
            },
            "pattern_details_dir": "pattern_details",
            "pattern_details_files": sorted(
                k for k in detail_tables if k.startswith("pattern_details/")
            ),
            "pairing": "none; each method vs target-city real IMNs",
            "aggregation": "JSD vs Real on daily FA_HWO pattern histograms",
            "timezone": str(local_tz),
            "jsd_vs_real": jsd_vs_real,
            "method_notes": {
                key: {"imn_file": str(path), "n_users_loaded": str(len(users_by_method[key]))}
                for key, path in imn_paths.items()
            },
        },
        detail_tables=detail_tables,
    )


def _method_hourly_hp_legacy(data: MethodData, grid: CityMetricGrid, *, match_decimals: int):
    """Legacy HP: dwell-hour overlap (IMN/Real) vs every timeseries row (EPR/Smolak)."""
    if data.legs_by_user:
        return merge_hourly_hp(
            hourly_hp_from_imn_legs(legs, grid, match_decimals=match_decimals)
            for legs in data.legs_by_user.values()
        )
    if data.timeseries_by_user:
        return merge_hourly_hp(
            hourly_hp_from_timeseries(frame, grid)
            for frame in data.timeseries_by_user.values()
        )
    raise ValueError(
        f"Method {data.key!r} lacks legs_by_user and timeseries_by_user required for HP/OD/PE"
    )


def _method_hourly_hp(
    data: MethodData, grid: CityMetricGrid, *, match_decimals: int
) -> Tuple[Any, int]:
    """
    Stationary occupancy at fixed local-hour snapshots.

    Returns (HourlyHp, n_user_hour_observations).
    """
    if data.legs_by_user:
        return merge_hourly_hp_with_obs(
            hourly_hp_stationary_from_imn_legs(
                legs, grid, match_decimals=match_decimals
            )
            for legs in data.legs_by_user.values()
        )
    if data.timeseries_by_user:
        return merge_hourly_hp_with_obs(
            hourly_hp_stationary_from_timeseries(frame, grid)
            for frame in data.timeseries_by_user.values()
        )
    raise ValueError(
        f"Method {data.key!r} lacks legs_by_user and timeseries_by_user required for HP/OD/PE"
    )


def _method_od_flows(data: MethodData, grid: CityMetricGrid):
    if data.legs_by_user:
        return merge_od_flows(od_flows_from_legs(legs, grid) for legs in data.legs_by_user.values())
    if data.timeseries_by_user:
        return merge_od_flows(
            od_flows_from_timeseries(frame, grid) for frame in data.timeseries_by_user.values()
        )
    raise ValueError(
        f"Method {data.key!r} lacks legs_by_user and timeseries_by_user required for HP/OD/PE"
    )


def _traj_feature_cache(config: RunConfig) -> Optional[Dict[str, Any]]:
    return getattr(config, "_traj_feature_cache", None)


def _city_metric_grid_for_config(config: RunConfig) -> CityMetricGrid:
    cache = _traj_feature_cache(config)
    if cache is not None:
        grid = cache.get("grid")
        if grid is None:
            grid = CityMetricGrid(config.target_city.strip(), cell_km=config.grid_cell_km)
            cache["grid"] = grid
        return grid
    return CityMetricGrid(config.target_city.strip(), cell_km=config.grid_cell_km)


def _method_hourly_hp_cached(
    data: MethodData, grid: CityMetricGrid, config: RunConfig
) -> Tuple[Any, int]:
    cache = _traj_feature_cache(config)
    if cache is None:
        return _method_hourly_hp(data, grid, match_decimals=config.round_decimals)
    bucket: Dict[int, Tuple[Any, int]] = cache.setdefault("hp", {})
    key = id(data)
    hit = bucket.get(key)
    if hit is None:
        hit = _method_hourly_hp(data, grid, match_decimals=config.round_decimals)
        bucket[key] = hit
    return hit


def _method_hourly_hp_legacy_cached(
    data: MethodData, grid: CityMetricGrid, config: RunConfig
):
    cache = _traj_feature_cache(config)
    if cache is None:
        return _method_hourly_hp_legacy(
            data, grid, match_decimals=config.round_decimals
        )
    bucket = cache.setdefault("hp_legacy", {})
    key = id(data)
    hit = bucket.get(key)
    if hit is None:
        hit = _method_hourly_hp_legacy(
            data, grid, match_decimals=config.round_decimals
        )
        bucket[key] = hit
    return hit


def _method_od_flows_cached(data: MethodData, grid: CityMetricGrid, config: RunConfig):
    cache = _traj_feature_cache(config)
    if cache is None:
        return _method_od_flows(data, grid)
    bucket = cache.setdefault("od", {})
    key = id(data)
    hit = bucket.get(key)
    if hit is None:
        hit = _method_od_flows(data, grid)
        bucket[key] = hit
    return hit


def _hourly_entropy_cached(hp: Any, data: MethodData, config: RunConfig):
    cache = _traj_feature_cache(config)
    if cache is None:
        return hourly_entropy_profile(hp)
    bucket = cache.setdefault("hp_entropy", {})
    key = id(data)
    hit = bucket.get(key)
    if hit is None:
        hit = hourly_entropy_profile(hp)
        bucket[key] = hit
    return hit


def measure_hp(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    grid = _city_metric_grid_for_config(config)
    shared = getattr(config, "_shared_hp_pe", None)
    hp_by_method: Dict[str, Any] = {}
    n_user_hours: Dict[str, int] = {}
    entropy_by_method: Dict[str, Any] = {}
    if shared is not None:
        for key in methods:
            hp, n_obs, ent = shared[key]
            hp_by_method[key] = hp
            n_user_hours[key] = int(n_obs)
            entropy_by_method[key] = ent
    else:
        for key, data in methods.items():
            hp, n_obs = _method_hourly_hp_cached(data, grid, config)
            hp_by_method[key] = hp
            n_user_hours[key] = int(n_obs)
            entropy_by_method[key] = _hourly_entropy_cached(hp, data, config)

    # Legacy (pre-stationary) scores for comparison in summary.
    # Paired aggregation keeps pair-0 diagnostics only; later pairs can skip.
    if config.traj_include_hp_legacy:
        legacy_hp = {
            key: _method_hourly_hp_legacy_cached(data, grid, config)
            for key, data in methods.items()
        }
        legacy_jsd = {
            key: mean_hourly_jsd(legacy_hp[key], legacy_hp["real"])[0]
            for key in methods
            if key != "real"
        }
    else:
        legacy_jsd = {}

    real_hp = hp_by_method["real"]
    jsd_mean: Dict[str, float] = {}
    jsd_hourly: Dict[str, Dict[str, float]] = {}
    for key, hp in hp_by_method.items():
        if key == "real":
            continue
        mean_v, hourly = mean_hourly_jsd(hp, real_hp)
        jsd_mean[key] = mean_v
        jsd_hourly[key] = hourly

    detail_tables: Dict[str, pd.DataFrame] = {}
    if not config.traj_lightweight_outputs:
        for key, hp in hp_by_method.items():
            detail_tables[f"distributions/HP_{key}.csv"] = hp_to_frame(hp)
            detail_tables[f"pattern_details/HP_hourly_entropy_{key}.csv"] = (
                hp_hourly_entropy_frame(entropy_by_method[key])
            )
    return MeasureResult(
        "HP",
        {key: [] for key in methods},
        {},
        {
            "definition": (
                "HP as stationary occupancy at fixed local-hour snapshots (not full population "
                "presence). Grid: target-city UTM cells "
                f"(EPSG={grid.epsg}, cell_km={grid.cell_km}). "
                "Real/IMN-Cloning: count only when the hour mark falls inside a connected "
                "inter-trip stay [t_end, next_t_start) with matching dest≈next origin. "
                "UrbanEPR/Smolak: segment the 60m series into maximal temporally adjacent "
                "same-cell runs and count every sample in each run (including run endpoints "
                "and short stays); gaps break runs. "
                "Excludes travel intervals without hourly presence. Compare as mean JSD over "
                "24 hourly grid-cell distributions vs Real."
            ),
            "grid": grid.meta(),
            "metric_type": "mean_jsd_over_hours",
            "occupancy_semantics": "stationary_hour_snapshots",
            "jsd_vs_real_mean": jsd_mean,
            "jsd_vs_real_by_hour": jsd_hourly,
            "jsd_vs_real": jsd_mean,
            "jsd_vs_real_legacy_overlap_or_all_rows": legacy_jsd,
            "n_user_hour_observations": n_user_hours,
            "pairing": "none; pooled stationary occupancy vs target-city real",
            "aggregation": "mean JSD vs Real over hours 0..23 (hours with both empty → NaN skipped)",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "method_notes": _method_notes_block(methods),
        },
        detail_tables=detail_tables,
    )


def measure_od(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    grid = _city_metric_grid_for_config(config)
    flows_by_method = {
        key: _method_od_flows_cached(data, grid, config) for key, data in methods.items()
    }
    real_flows = flows_by_method["real"]
    jsd_vs_real = {
        key: jsd_counters(flows, real_flows)
        for key, flows in flows_by_method.items()
        if key != "real"
    }
    if config.traj_lightweight_outputs:
        detail_tables: Dict[str, pd.DataFrame] = {}
    else:
        detail_tables = {
            f"distributions/OD_{key}.csv": od_to_frame(flows)
            for key, flows in flows_by_method.items()
        }
    return MeasureResult(
        "OD",
        {key: [] for key in methods},
        {},
        {
            "definition": (
                "OD: directed origin→destination movements between distinct target-city metric "
                f"grid cells (EPSG={grid.epsg}, cell_km={grid.cell_km}). "
                "Same-cell flows are excluded for all methods. "
                "IMN/Real/generated: one count per trip leg whose origin_cell != dest_cell. "
                "UrbanEPR/Smolak: consecutive time-sampled rows contribute a flow only when the "
                "grid cell changes. Compare categorical OD-flow distributions vs Real by JSD."
            ),
            "grid": grid.meta(),
            "include_same_cell_flows": False,
            "metric_type": "jsd",
            "n_od_pairs": {key: len(flows) for key, flows in flows_by_method.items()},
            "n_flows": {
                key: int(sum(flows.values())) for key, flows in flows_by_method.items()
            },
            "jsd_vs_real": jsd_vs_real,
            "pairing": "none; pooled OD flows vs target-city real",
            "aggregation": "JSD vs Real on OD-pair count histograms (same-cell excluded)",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "method_notes": _method_notes_block(methods),
        },
        detail_tables=detail_tables,
    )


def measure_pe(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    grid = _city_metric_grid_for_config(config)
    shared = getattr(config, "_shared_hp_pe", None)
    if shared is not None:
        entropy_by_method = {key: shared[key][2] for key in methods}
    else:
        entropy_by_method = {}
        for key, data in methods.items():
            hp, _n_obs = _method_hourly_hp_cached(data, grid, config)
            entropy_by_method[key] = _hourly_entropy_cached(hp, data, config)
    real_entropy = entropy_by_method["real"]
    rmse_vs_real: Dict[str, float] = {}
    mae_vs_real: Dict[str, float] = {}
    for key, ent in entropy_by_method.items():
        if key == "real":
            continue
        rmse, mae = rmse_mae(ent, real_entropy)
        rmse_vs_real[key] = rmse
        mae_vs_real[key] = mae
    if config.traj_lightweight_outputs:
        detail_tables: Dict[str, pd.DataFrame] = {}
    else:
        detail_tables = {
            f"distributions/PE_{key}.csv": pe_to_frame(ent)
            for key, ent in entropy_by_method.items()
        }
    return MeasureResult(
        "PE",
        {key: [] for key in methods},
        {},
        {
            "definition": (
                "PE (population entropy): for each hour h, Shannon entropy of HP's grid-cell "
                "occupancy distribution, PE_h = -sum_j p_hj log(p_hj). "
                "HP here is stationary hour-snapshot occupancy (same as measure HP), including "
                "UrbanEPR/Smolak full same-cell adjacent-run counting. "
                "Compare method vs Real as RMSE (primary) and MAE over the 24-hour entropy vector."
            ),
            "grid": grid.meta(),
            "metric_type": "rmse",
            "derived_from": "HP",
            "occupancy_semantics": "stationary_hour_snapshots",
            "entropy_by_hour": {
                key: [float(v) for v in ent] for key, ent in entropy_by_method.items()
            },
            "rmse_vs_real": rmse_vs_real,
            "mae_vs_real": mae_vs_real,
            "pairing": "none; 24-hour entropy curve vs target-city real",
            "aggregation": "RMSE (and MAE) vs Real over hours 0..23",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "method_notes": _method_notes_block(methods),
        },
        detail_tables=detail_tables,
    )


def _corr_safe(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    mask = np.isfinite(aa) & np.isfinite(bb)
    if int(mask.sum()) < 2:
        return float("nan")
    if float(np.std(aa[mask])) == 0.0 or float(np.std(bb[mask])) == 0.0:
        return float("nan")
    return float(np.corrcoef(aa[mask], bb[mask])[0, 1])


def jsd_2d_log_rg_rg_k2(
    method_rg: Sequence[float],
    method_rg_k2: Sequence[float],
    real_rg: Sequence[float],
    real_rg_k2: Sequence[float],
    bins: int,
) -> float:
    """
    JSD between method and Real over a shared 2D histogram of
    (log1p(RG_m), log1p(RG_k2_m)), using ``bins`` bins per axis.
    """
    def _finite_pairs(rg: Sequence[float], rg_k2: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        a = np.asarray(rg, dtype=float)
        b = np.asarray(rg_k2, dtype=float)
        mask = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0)
        return a[mask], b[mask]

    mx, my = _finite_pairs(method_rg, method_rg_k2)
    rx, ry = _finite_pairs(real_rg, real_rg_k2)
    if mx.size == 0 or rx.size == 0:
        return float("nan")

    x_all = np.concatenate([np.log1p(mx), np.log1p(rx)])
    y_all = np.concatenate([np.log1p(my), np.log1p(ry)])
    n_bins = max(int(bins), 1)

    def _edges(vals: np.ndarray) -> np.ndarray:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
        if hi == lo:
            hi = lo + 1e-9
        return np.linspace(lo, hi, n_bins + 1)

    x_edges = _edges(x_all)
    y_edges = _edges(y_all)
    ha, _, _ = np.histogram2d(np.log1p(mx), np.log1p(my), bins=[x_edges, y_edges])
    hb, _, _ = np.histogram2d(np.log1p(rx), np.log1p(ry), bins=[x_edges, y_edges])
    return jsd_from_histograms(ha.ravel(), hb.ravel())


def measure_re(methods: Dict[str, MethodData], config: RunConfig) -> MeasureResult:
    jsd_bins = config.jsd_bins
    distributions: Dict[str, List[float]] = {}
    per_user: Dict[str, pd.DataFrame] = {}
    detail_tables: Dict[str, pd.DataFrame] = {}
    corr_rg_k2: Dict[str, float] = {}
    rg_by_method: Dict[str, List[float]] = {}
    rg_k2_by_method: Dict[str, List[float]] = {}
    lightweight = bool(config.traj_lightweight_outputs)
    # Table-only k values (1,3,4,5) and ratio_k5 are skipped in lightweight mode;
    # scoring still needs RG, RG_k2, ratio_k2, and the 2D JSD inputs.
    k_values = (2,) if lightweight else tuple(range(1, 6))

    for key, data in methods.items():
        rows: List[Dict[str, Any]] = []
        ratios: List[float] = []
        rg_vals: List[float] = []
        rg_k2_vals: List[float] = []
        nd = int(config.loc_round_decimals)
        for user in data.users.values():
            keys = _user_re_location_keys(user, key, nd)
            counts = _user_re_visit_counter(user, key, nd, keys)
            rg = user.rg_m()
            krog = {
                f"RG_k{k}_m": rg_topk_from_stay_events(
                    user.stay_events,
                    k,
                    round_decimals=nd,
                    keys=keys,
                    counts=counts,
                )
                for k in k_values
            }
            rg_k2 = float(krog["RG_k2_m"])
            ratio_k2 = (
                float(rg_k2) / float(rg)
                if np.isfinite(rg) and np.isfinite(rg_k2) and float(rg) > 0
                else float("nan")
            )
            if not lightweight:
                ratio_k5 = (
                    float(krog["RG_k5_m"]) / float(rg)
                    if np.isfinite(rg) and np.isfinite(krog["RG_k5_m"]) and float(rg) > 0
                    else float("nan")
                )
                rows.append(
                    {
                        "user_id": user.user_id,
                        "RG_m": float(rg),
                        **{k: float(v) for k, v in krog.items()},
                        "ratio_k2": ratio_k2,
                        "ratio_k5": ratio_k5,
                    }
                )
            if np.isfinite(rg) and np.isfinite(rg_k2) and float(rg) >= 0 and float(rg_k2) >= 0:
                rg_vals.append(float(rg))
                rg_k2_vals.append(rg_k2)
            if np.isfinite(ratio_k2):
                ratios.append(ratio_k2)
        distributions[key] = ratios
        rg_by_method[key] = rg_vals
        rg_k2_by_method[key] = rg_k2_vals
        corr_rg_k2[key] = _corr_safe(rg_vals, rg_k2_vals)
        if not lightweight:
            frame = pd.DataFrame(
                rows,
                columns=[
                    "user_id",
                    "RG_m",
                    "RG_k1_m",
                    "RG_k2_m",
                    "RG_k3_m",
                    "RG_k4_m",
                    "RG_k5_m",
                    "ratio_k2",
                    "ratio_k5",
                ],
            )
            per_user[key] = frame
            detail_tables[f"distributions/RE_{key}.csv"] = frame.copy()
            detail_tables[f"pattern_details/RE_krog_{key}.csv"] = frame.copy()

    real_corr = corr_rg_k2.get("real", float("nan"))
    abs_corr_diff = {
        key: float(abs(corr - real_corr))
        if np.isfinite(corr) and np.isfinite(real_corr)
        else float("nan")
        for key, corr in corr_rg_k2.items()
        if key != "real"
    }
    jsd_2d = {
        key: jsd_2d_log_rg_rg_k2(
            rg_by_method[key],
            rg_k2_by_method[key],
            rg_by_method["real"],
            rg_k2_by_method["real"],
            jsd_bins,
        )
        for key in methods
        if key != "real"
    }
    ratio_distributions = {key: list(vals) for key, vals in distributions.items()}
    jsd_ratio = _jsd_vs_real(ratio_distributions, "real", jsd_bins)
    return MeasureResult(
        "RE",
        {key: [] for key in methods},
        per_user,
        {
            "definition": (
                "RE (Returner–Explorer): one point per user (RG_m, RG_k2_m). RG_m uses the same "
                "equal-weight original stay coordinates as measure RG (no pre-rounding). RG_k2_m "
                "is that RG restricted to stay events at the two most visited locations; distances "
                "still use original coordinates. Real and IMN-cloning rank locations by "
                f"round(lat/lon, {int(config.loc_round_decimals)}) visit counts. UrbanEPR and "
                "Smolak rank native grid-cell identifiers (cell_id / (cell_x, cell_y)). "
                "Primary comparison vs Real is JSD over a shared 2D histogram of "
                "(log1p(RG_m), log1p(RG_k2_m)), with "
                f"{jsd_bins} bins per axis (--jsd-bins). Diagnostics: ratio_k2 = RG_k2_m / RG_m "
                "(1D JSD) and |corr(RG, RG_k2)_method − corr_real|. "
                "distributions/RE_<method>.csv stores the per-user RE table "
                "(RG_m, RG_k1..k5, ratio_k2, ratio_k5), not a primary ratio-only distribution."
            ),
            "source": (
                "UserProfile.stay_events: equal-weight points at original lat/lon; "
                "RG_k ranking: real/imn top-k round(lat/lon, loc_round_decimals); "
                "urban_epr/smolak top-k native location_key"
            ),
            "loc_round_decimals": int(config.loc_round_decimals),
            "location_identity": {
                "real": f"round(lat/lon, {int(config.loc_round_decimals)})",
                "imn": f"round(lat/lon, {int(config.loc_round_decimals)})",
                "urban_epr": "native cell_id (location_key)",
                "smolak": "native (cell_x, cell_y) (location_key)",
            },
            "primary_metric": "2d_jsd_log_RG_RG_k2_vs_real",
            "metric_type": "2d_jsd",
            "jsd_bins_per_axis": jsd_bins,
            "jsd_transform": "log1p(RG_m), log1p(RG_k2_m)",
            "n_users": {key: len(data.users) for key, data in methods.items()},
            "n_users_in_2d_jsd": {key: len(vals) for key, vals in rg_by_method.items()},
            "n_users_in_ratio": {key: len(vals) for key, vals in ratio_distributions.items()},
            "corr_RG_vs_RG_k2": corr_rg_k2,
            "abs_corr_diff_RG_vs_RG_k2": abs_corr_diff,
            "jsd_vs_real": jsd_2d,
            "jsd_vs_real_ratio_k2": jsd_ratio,
            "pairing": "none",
            "aggregation": (
                f"Primary: 2D JSD vs Real on log1p(RG), log1p(RG_k2) with {jsd_bins} bins/axis; "
                f"diagnostic: 1D JSD on ratio_k2"
            ),
            "method_notes": _method_notes_block(methods),
        },
        detail_tables=detail_tables,
    )


TRAJECTORY_REGISTERED: Dict[str, TrajectoryMeasureFn] = {
    "JL": measure_jl,
    "TL": measure_tl,
    "SD": measure_sd,
    "RG": measure_rg,
    "VL": measure_vl,
    "FL": measure_fl,
    "HP": measure_hp,
    "OD": measure_od,
    "PE": measure_pe,
    "RE": measure_re,
}

GRAPH_REGISTERED: Dict[str, GraphMeasureFn] = {
    **{code: _make_ni_measure(code, NI_METRIC_FIELDS[code.split("_", 1)[1]]) for code in GRAPH_NI_MEASURES},
    "TM": measure_tm,
    "DM": measure_dm,
    "ST": measure_st,
    "ST2": _make_st_fixed_measure("ST2", 2),
    "ST5": _make_st_fixed_measure("ST5", 5),
    "ST10": _make_st_fixed_measure("ST10", 10),
    "ST15": _make_st_fixed_measure("ST15", 15),
    "SA_HWO": measure_sa_hwo,
    "ETR": measure_etr,
    "FA": measure_fa,
}

REGISTERED_MEASURES: Dict[str, Any] = {**TRAJECTORY_REGISTERED, **GRAPH_REGISTERED}


def run_trajectory_measures(
    methods: Dict[str, MethodData],
    measure_codes: Tuple[str, ...],
    config: RunConfig,
) -> Dict[str, MeasureResult]:
    unknown = [c for c in measure_codes if c not in TRAJECTORY_REGISTERED]
    if unknown:
        raise ValueError(f"Unknown trajectory measure(s): {unknown}")
    # Share one stationary HP pass between HP and PE when both are requested.
    shared_prev = getattr(config, "_shared_hp_pe", None)
    if "HP" in measure_codes and "PE" in measure_codes:
        grid = _city_metric_grid_for_config(config)
        shared: Dict[str, Tuple[Any, int, Any]] = {}
        for key, data in methods.items():
            hp, n_obs = _method_hourly_hp_cached(data, grid, config)
            ent = _hourly_entropy_cached(hp, data, config)
            shared[key] = (hp, int(n_obs), ent)
        config._shared_hp_pe = shared  # type: ignore[attr-defined]
    try:
        return {code: TRAJECTORY_REGISTERED[code](methods, config) for code in measure_codes}
    finally:
        config._shared_hp_pe = shared_prev  # type: ignore[attr-defined]


_WINDOW_SCORE_FIELDS = (
    "jsd_vs_real",
    "jsd_vs_real_mean",
    "rmse_vs_real",
    "mae_vs_real",
    "jsd_vs_real_ratio_k2",
)


def _window_id_suffix(start: str, end: str) -> str:
    return f"__{start}__{end}"


def filter_method_data_to_window(data: MethodData, start: str, end: str) -> MethodData:
    """Keep only user-window profiles whose id ends with ``__start__end``."""
    suffix = _window_id_suffix(str(start), str(end))
    users = {uid: profile for uid, profile in data.users.items() if str(uid).endswith(suffix)}
    legs = {
        uid: legs for uid, legs in data.legs_by_user.items() if str(uid).endswith(suffix)
    }
    frames = {
        uid: frame
        for uid, frame in data.timeseries_by_user.items()
        if str(uid).endswith(suffix)
    }
    return MethodData(
        data.key,
        users,
        notes=dict(data.notes),
        legs_by_user=legs,
        timeseries_by_user=frames,
    )


def slice_methods_for_window_pair(
    methods: Dict[str, MethodData],
    *,
    generated_start: str,
    generated_end: str,
    real_start: str,
    real_end: str,
) -> Dict[str, MethodData]:
    """Slice IMN to generated window i; real/competitors to real window i."""
    out: Dict[str, MethodData] = {}
    for key, data in methods.items():
        if key == "imn":
            out[key] = filter_method_data_to_window(data, generated_start, generated_end)
        else:
            # real, urban_epr, smolak share real-window date bounds
            out[key] = filter_method_data_to_window(data, real_start, real_end)
    return out


def _finite_float(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _mean_std_valid(values: Sequence[float]) -> Tuple[float, float, int]:
    finite = [float(v) for v in values if _finite_float(v)]
    n = len(finite)
    if n == 0:
        return float("nan"), float("nan"), 0
    arr = np.asarray(finite, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0)) if n > 1 else 0.0
    return mean, std, n


def aggregate_paired_window_measure_results(
    per_window_results: Sequence[MeasureResult],
    *,
    n_window_pairs: int,
    generated_n_windows: int,
    real_n_windows: int,
    competitor_n_windows: int,
    window_days_requested: Optional[int],
    window_stride_days: Optional[int],
    pair_records: Optional[Sequence[Dict[str, Any]]] = None,
    window_pairing: str = "cartesian_product",
    allow_all_failed_pairs: bool = False,
) -> MeasureResult:
    """Mean method-vs-real scores across window pairs; preserve MeasureResult shape.

    ``pair_records`` (optional) supplies generated/real indices and bounds for each
    pair so per-pair rows retain provenance. Invalid (NaN) pair scores are kept in
    detail tables with ``status=failed``; the reported mean/std use finite scores
    only, with explicit ``n_valid`` / ``n_failed`` counts (pairs are never dropped
    from the pair inventory).
    """
    if not per_window_results:
        raise RuntimeError("No per-window measure results to aggregate")
    code = per_window_results[0].code
    if any(r.code != code for r in per_window_results):
        raise RuntimeError("Mismatched measure codes in paired-window aggregation")
    if len(per_window_results) != int(n_window_pairs):
        raise RuntimeError(
            f"Expected {n_window_pairs} per-pair results, got {len(per_window_results)}"
        )
    if pair_records is not None and len(pair_records) != len(per_window_results):
        raise RuntimeError("pair_records length must match per_window_results")

    base_section = dict(per_window_results[0].summary_section)
    method_keys: List[str] = []
    for field in _WINDOW_SCORE_FIELDS:
        block = base_section.get(field)
        if isinstance(block, dict):
            method_keys = sorted(set(method_keys) | set(str(k) for k in block.keys()))

    window_level_rows: List[Dict[str, Any]] = []

    for field in _WINDOW_SCORE_FIELDS:
        if not any(isinstance(r.summary_section.get(field), dict) for r in per_window_results):
            continue
        mean_block: Dict[str, float] = {}
        std_block: Dict[str, float] = {}
        n_valid_block: Dict[str, int] = {}
        n_failed_block: Dict[str, int] = {}
        methods_present: set[str] = set()
        for r in per_window_results:
            block = r.summary_section.get(field)
            if isinstance(block, dict):
                methods_present.update(str(k) for k in block.keys())
        for method in sorted(methods_present):
            vals: List[float] = []
            for wi, r in enumerate(per_window_results):
                block = r.summary_section.get(field)
                if not isinstance(block, dict) or method not in block:
                    vals.append(float("nan"))
                else:
                    try:
                        vals.append(float(block[method]))
                    except (TypeError, ValueError):
                        vals.append(float("nan"))
                status = "valid" if _finite_float(vals[-1]) else "failed"
                row: Dict[str, Any] = {
                    "measure": code,
                    "score_field": field,
                    "pair_index": wi,
                    "window_index": wi,  # backward-compatible alias of pair_index
                    "method": method,
                    "value": vals[-1],
                    "status": status,
                }
                if pair_records is not None:
                    rec = pair_records[wi]
                    row.update(
                        {
                            "generated_window_index": rec.get("generated_window_index"),
                            "real_window_index": rec.get("real_window_index"),
                            "generated_start": rec.get("generated_start"),
                            "generated_end": rec.get("generated_end"),
                            "real_start": rec.get("real_start"),
                            "real_end": rec.get("real_end"),
                            "pair_status": rec.get("status", status),
                        }
                    )
                window_level_rows.append(row)
            mean, std, n_valid = _mean_std_valid(vals)
            n_failed = int(len(vals) - n_valid)
            mean_block[method] = mean
            std_block[method] = std
            n_valid_block[method] = n_valid
            n_failed_block[method] = n_failed
            if n_valid == 0 and not allow_all_failed_pairs:
                raise RuntimeError(
                    f"Paired-window scoring for {code}/{field}/{method}: "
                    f"all {len(vals)} window-pair scores are NaN/invalid "
                    f"(n_pairs={len(vals)}, n_failed={n_failed})"
                )
        base_section[field] = mean_block
        base_section[f"{field}_std"] = std_block
        base_section[f"{field}_n_valid_windows"] = n_valid_block
        base_section[f"{field}_n_failed_windows"] = n_failed_block

    base_section["window_score_policy"] = "paired_window_mean"
    base_section["window_pairing"] = str(window_pairing)
    base_section["n_window_pairs"] = int(n_window_pairs)
    base_section["generated_n_windows"] = int(generated_n_windows)
    base_section["real_n_windows"] = int(real_n_windows)
    base_section["competitor_n_windows"] = int(competitor_n_windows)
    if window_days_requested is not None:
        base_section["window_days_requested"] = int(window_days_requested)
    if window_stride_days is not None:
        base_section["window_stride_days"] = int(window_stride_days)
    base_section["pairing"] = (
        "Cartesian equal-week pairs (every generated window × every real window); "
        "UrbanEPR/Smolak use the real window of each pair"
    )
    base_section["aggregation"] = (
        "arithmetic mean of per-pair method-vs-real scalar scores across "
        "n_window_pairs = n_generated × n_real "
        "(failed/NaN pair scores retained in pair tables with status=failed; "
        "mean/std use finite scores only, with n_valid/n_failed reported)"
    )
    n_users_per_window = [r.summary_section.get("n_users") for r in per_window_results]
    if all(isinstance(x, dict) for x in n_users_per_window):
        keys: set[str] = set()
        for d in n_users_per_window:
            assert isinstance(d, dict)
            keys.update(str(k) for k in d.keys())
        base_section["n_users_mean_across_windows"] = {
            k: float(
                np.mean(
                    [
                        float(d.get(k, 0))
                        for d in n_users_per_window
                        if isinstance(d, dict)
                    ]
                )
            )
            for k in sorted(keys)
        }

    detail_tables: Dict[str, pd.DataFrame] = {
        f"distributions/per_window_scores_{code}.csv": pd.DataFrame(window_level_rows)
    }
    return MeasureResult(
        code,
        {key: [] for key in method_keys} if method_keys else {},
        {},
        base_section,
        detail_tables=detail_tables,
    )


def _extract_competitor_traj_cache(
    results: Dict[str, MeasureResult],
) -> Dict[str, Dict[str, Any]]:
    """Capture non-IMN scores/n_users that depend only on the real window."""
    out: Dict[str, Dict[str, Any]] = {}
    for code, result in results.items():
        scores: Dict[str, Dict[str, float]] = {}
        for field in _WINDOW_SCORE_FIELDS:
            block = result.summary_section.get(field)
            if not isinstance(block, dict):
                continue
            kept = {str(k): v for k, v in block.items() if str(k) != "imn"}
            if kept:
                scores[field] = kept
        n_users = {
            str(k): int(v)
            for k, v in dict(result.summary_section.get("n_users") or {}).items()
            if str(k) != "imn"
        }
        method_notes = {
            str(k): v
            for k, v in dict(result.summary_section.get("method_notes") or {}).items()
            if str(k) != "imn"
        }
        out[code] = {
            "scores": scores,
            "n_users": n_users,
            "method_notes": method_notes,
        }
    return out


def _merge_competitor_traj_cache(
    partial: Dict[str, MeasureResult],
    cached_by_code: Dict[str, Dict[str, Any]],
) -> Dict[str, MeasureResult]:
    """Merge real-window competitor scores into imn-vs-real partial results."""
    merged: Dict[str, MeasureResult] = {}
    for code, result in partial.items():
        cached = cached_by_code.get(code) or {}
        summary = dict(result.summary_section)
        for field, block in dict(cached.get("scores") or {}).items():
            cur = dict(summary.get(field) or {})
            cur.update(block)
            summary[field] = cur
        n_users = dict(summary.get("n_users") or {})
        n_users.update(dict(cached.get("n_users") or {}))
        summary["n_users"] = n_users
        notes = dict(summary.get("method_notes") or {})
        notes.update(dict(cached.get("method_notes") or {}))
        if notes:
            summary["method_notes"] = notes
        merged[code] = MeasureResult(
            result.code,
            result.distributions_by_method,
            result.per_user_by_method,
            summary,
            result.detail_tables,
        )
    return merged


def run_trajectory_measures_paired_windows(
    methods: Dict[str, MethodData],
    measure_codes: Tuple[str, ...],
    config: RunConfig,
    window_metadata: Dict[str, Any],
) -> Tuple[Dict[str, MeasureResult], Dict[str, Any]]:
    """Score every generated×real window pair, then mean-aggregate (equal-week-fixed)."""
    gen_bounds = window_metadata.get("generated_window_bounds") or []
    real_bounds = window_metadata.get("real_window_bounds") or []
    if not gen_bounds or not real_bounds:
        raise RuntimeError(
            "paired-window scoring requires generated_window_bounds and real_window_bounds "
            "in window_metadata (equal-week-fixed load path)"
        )
    n_pairs = int(len(gen_bounds) * len(real_bounds))
    if n_pairs <= 0:
        raise RuntimeError("n_window_pairs must be positive for paired-window scoring")

    # Prepare each unique method/window slice once; reuse MethodData objects so
    # HP/OD feature caches keyed by id(data) hit across Cartesian pairs.
    gen_slices: Dict[int, MethodData] = {}
    if "imn" in methods:
        for gi, g in enumerate(gen_bounds):
            gen_slices[gi] = filter_method_data_to_window(
                methods["imn"], str(g["start"]), str(g["end"])
            )
    real_slices: Dict[int, Dict[str, MethodData]] = {}
    real_side_keys = [k for k in methods if k != "imn"]
    for rj, r in enumerate(real_bounds):
        real_slices[rj] = {
            key: filter_method_data_to_window(
                methods[key], str(r["start"]), str(r["end"])
            )
            for key in real_side_keys
        }

    prev_lightweight = config.traj_lightweight_outputs
    prev_legacy = config.traj_include_hp_legacy
    prev_cache = getattr(config, "_traj_feature_cache", None)
    config.traj_lightweight_outputs = True
    config._traj_feature_cache = {}  # type: ignore[attr-defined]

    competitor_cache: Dict[int, Dict[str, Dict[str, Any]]] = {}
    per_window: List[Dict[str, MeasureResult]] = []
    pair_records: List[Dict[str, Any]] = []
    try:
        for gi, g in enumerate(gen_bounds):
            for rj, r in enumerate(real_bounds):
                pair_index = len(pair_records)
                g_start, g_end = str(g["start"]), str(g["end"])
                r_start, r_end = str(r["start"]), str(r["end"])
                rec: Dict[str, Any] = {
                    "pair_index": pair_index,
                    "generated_window_index": gi,
                    "real_window_index": rj,
                    "generated_start": g_start,
                    "generated_end": g_end,
                    "real_start": r_start,
                    "real_end": r_end,
                    "status": "valid",
                    "error": None,
                }
                # Pair 0 supplies non-averaged diagnostics (e.g. legacy HP) to aggregation.
                config.traj_include_hp_legacy = pair_index == 0
                try:
                    sliced: Dict[str, MethodData] = {
                        "imn": gen_slices[gi],
                        **real_slices[rj],
                    }
                    if "real" not in sliced or not sliced["real"].users:
                        raise RuntimeError(
                            f"real side has no user-window profiles ({r_start}..{r_end})"
                        )
                    if "imn" not in sliced or not sliced["imn"].users:
                        raise RuntimeError(
                            f"generated side has no user-window profiles ({g_start}..{g_end})"
                        )
                    if rj in competitor_cache:
                        # Competitor-vs-real scores are invariant to the generated window.
                        slim = {"imn": sliced["imn"], "real": sliced["real"]}
                        partial = run_trajectory_measures(slim, measure_codes, config)
                        per_window.append(
                            _merge_competitor_traj_cache(partial, competitor_cache[rj])
                        )
                    else:
                        full = run_trajectory_measures(sliced, measure_codes, config)
                        competitor_cache[rj] = _extract_competitor_traj_cache(full)
                        per_window.append(full)
                except Exception as exc:  # noqa: BLE001 — pair failure must be recorded
                    rec["status"] = "failed"
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                    method_keys = [k for k in methods if k != "real"]
                    nan_block = {k: float("nan") for k in method_keys}
                    # Placeholder NaN results so aggregation keeps the pair in inventory.
                    per_window.append(
                        {
                            code: MeasureResult(
                                code,
                                {},
                                {},
                                {
                                    "jsd_vs_real": dict(nan_block),
                                    "jsd_vs_real_mean": dict(nan_block),
                                    "rmse_vs_real": dict(nan_block),
                                    "n_users": {k: 0 for k in method_keys},
                                    "pair_error": rec["error"],
                                },
                            )
                            for code in measure_codes
                        }
                    )
                pair_records.append(rec)
    finally:
        config.traj_lightweight_outputs = prev_lightweight
        config.traj_include_hp_legacy = prev_legacy
        config._traj_feature_cache = prev_cache  # type: ignore[attr-defined]

    results: Dict[str, MeasureResult] = {}
    window_level_scores: Dict[str, Any] = {}
    for code in measure_codes:
        code_results = [w[code] for w in per_window]
        results[code] = aggregate_paired_window_measure_results(
            code_results,
            n_window_pairs=n_pairs,
            generated_n_windows=len(gen_bounds),
            real_n_windows=len(real_bounds),
            competitor_n_windows=int(
                window_metadata.get("competitor_n_windows", len(real_bounds))
            ),
            window_days_requested=window_metadata.get("window_days_requested"),
            window_stride_days=window_metadata.get("window_stride_days"),
            pair_records=pair_records,
            window_pairing="cartesian_product",
        )
        primary_field = (
            "rmse_vs_real"
            if code == "PE"
            else "jsd_vs_real_mean"
            if code == "HP"
            else "jsd_vs_real"
        )
        rows = []
        for wi, (r, rec) in enumerate(zip(code_results, pair_records)):
            block = r.summary_section.get(primary_field) or r.summary_section.get("jsd_vs_real")
            methods_to_emit: Dict[str, Any]
            if isinstance(block, dict) and block:
                methods_to_emit = block
            else:
                methods_to_emit = {"imn": float("nan")}
            for method, val in methods_to_emit.items():
                finite = _finite_float(val)
                rows.append(
                    {
                        "pair_index": wi,
                        "window_index": wi,
                        "generated_window_index": rec["generated_window_index"],
                        "real_window_index": rec["real_window_index"],
                        "generated_start": rec["generated_start"],
                        "generated_end": rec["generated_end"],
                        "real_start": rec["real_start"],
                        "real_end": rec["real_end"],
                        "method": method,
                        "score_field": primary_field,
                        "value": float(val) if finite else float("nan"),
                        "status": "valid" if finite and rec["status"] == "valid" else "failed",
                        "pair_status": rec["status"],
                        "error": rec.get("error"),
                    }
                )
        window_level_scores[code] = rows

    n_failed_pairs = sum(1 for rec in pair_records if rec["status"] != "valid")
    meta_update = {
        "window_score_policy": "paired_window_mean",
        "window_pairing": "cartesian_product",
        "n_window_pairs": n_pairs,
        "n_failed_pairs": n_failed_pairs,
        "generated_n_windows": len(gen_bounds),
        "real_n_windows": len(real_bounds),
        "competitor_n_windows": int(
            window_metadata.get("competitor_n_windows", len(real_bounds))
        ),
        "window_pair_records": pair_records,
        "window_level_scores": window_level_scores,
    }
    return results, meta_update


def run_trajectory_quality_cell(
    config: RunConfig,
    *,
    traj_codes: Optional[Tuple[str, ...]] = None,
    phase_times: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, MeasureResult], Dict[str, Any], Dict[str, Any]]:
    """Run trajectory measures for one cell; write outputs and cohort audit."""
    from src.metrics.equal_window import load_trajectory_method_data

    if config.cohort is None:
        raise ValueError("run_trajectory_quality_cell requires resolved cohort on config")
    if config.real_imn_file is None:
        raise ValueError("run_trajectory_quality_cell requires real_imn_file on config")

    codes = tuple(traj_codes or tuple(c for c in config.measures if c in TRAJECTORY_MEASURES))
    if not codes:
        raise ValueError("No trajectory measures requested")

    load_phase_times = phase_times if phase_times is not None else {}
    methods, window_metadata = load_trajectory_method_data(
        config,
        phase_times=load_phase_times if phase_times is not None else None,
    )

    t0 = time.perf_counter()
    use_paired = (
        window_metadata.get("window_strategy_used") == "fixed_equal_week"
        or config.window_mode == "equal-week-fixed"
    )
    if use_paired:
        results, meta_update = run_trajectory_measures_paired_windows(
            methods, codes, config, window_metadata
        )
        window_metadata = {**window_metadata, **meta_update}
    else:
        results = run_trajectory_measures(methods, codes, config)
    if phase_times is not None:
        phase_times["computing_measures"] = phase_times.get("computing_measures", 0.0) + (
            time.perf_counter() - t0
        )

    matched_real_user_count = len(
        {base_uid_from_value(uid) for uid in methods["real"].users}
    )
    competitor_counts = {
        name: len(methods[name].users)
        for name in ("urban_epr", "smolak")
        if name in methods
    }
    cohort_audit = build_cohort_audit(
        resolution=config.cohort,
        real_imn_file=config.real_imn_file,
        matched_real_user_count=matched_real_user_count,
        matched_competitor_user_count=competitor_counts.get("urban_epr"),
    )
    if competitor_counts:
        cohort_audit["competitor_user_counts"] = competitor_counts

    t0 = time.perf_counter()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_cohort_audit(config.output_dir / "cohort_audit.json", cohort_audit)
    for result in results.values():
        write_measure_result(result, config.output_dir)

    summary = build_summary(
        results,
        config,
        window_metadata=window_metadata,
        cohort_audit=cohort_audit,
    )
    with (config.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if phase_times is not None:
        phase_times["writing_outputs"] = phase_times.get("writing_outputs", 0.0) + (
            time.perf_counter() - t0
        )

    return results, cohort_audit, window_metadata


_WINDOWED_IMN_UID_RE = re.compile(r"__w(\d{8})_(\d{8})$")


def _ymd_to_iso(yyyymmdd: str) -> str:
    s = str(yyyymmdd)
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"


def _iso_to_ymd(iso_date: str) -> str:
    return str(iso_date).replace("-", "")


def _windowed_imn_suffix(start: str, end: str) -> str:
    """Build ``__wYYYYMMDD_YYYYMMDD`` from ISO or compact dates."""
    return f"__w{_iso_to_ymd(start)}_{_iso_to_ymd(end)}"


def discover_windowed_imn_bounds(users: Mapping[Any, Any]) -> List[Dict[str, Any]]:
    """Return sorted unique window bounds from ``uid__wYYYYMMDD_YYYYMMDD`` keys.

    Span is not required to equal 7 days: Shenzhen's fourth window
    ``__w20240522_20240527`` (May 22–27) is discovered and scored.
    """
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for uid in users:
        m = _WINDOWED_IMN_UID_RE.search(str(uid))
        if not m:
            continue
        start_iso, end_iso = _ymd_to_iso(m.group(1)), _ymd_to_iso(m.group(2))
        found[(start_iso, end_iso)] = {
            "start": start_iso,
            "end": end_iso,
            "n_dates": None,
        }
    return [found[k] for k in sorted(found)]


def methods_look_windowed(methods: Mapping[str, ImnMethodData]) -> bool:
    """True when imn and real both expose windowed IMN UID suffixes.

    Diagnostic only. Graph equal-week paired scoring is selected by
    ``should_run_graph_paired_windows``, not by this heuristic.
    """
    if "imn" not in methods or "real" not in methods:
        return False
    return bool(discover_windowed_imn_bounds(methods["imn"].users)) and bool(
        discover_windowed_imn_bounds(methods["real"].users)
    )


def should_run_graph_paired_windows(config: RunConfig) -> bool:
    """Equal-week graph pairing is an explicit config mode.

    ``graph_imn_mode=equal-week`` or ``window_mode=equal-week-fixed`` selects
    Cartesian planned-calendar scoring. Missing window suffixes on one side
    must not fall back to pooled scoring.
    """
    graph_mode = str(getattr(config, "graph_imn_mode", "") or "").strip()
    if graph_mode == "equal-week":
        return True
    window_mode = str(getattr(config, "window_mode", "") or "").strip()
    return window_mode == "equal-week-fixed"


def filter_imn_method_data_to_window(
    data: ImnMethodData, start: str, end: str
) -> ImnMethodData:
    suffix = _windowed_imn_suffix(start, end)
    users = {
        uid: user for uid, user in data.users.items() if str(uid).endswith(suffix)
    }
    return ImnMethodData(key=data.key, users=users, notes=dict(data.notes))


def slice_imn_methods_for_window_pair(
    methods: Dict[str, ImnMethodData],
    *,
    generated_start: str,
    generated_end: str,
    real_start: str,
    real_end: str,
) -> Dict[str, ImnMethodData]:
    """Slice generated IMNs to G window; real/competitors to R window."""
    out: Dict[str, ImnMethodData] = {}
    for key, data in methods.items():
        if key == "imn":
            out[key] = filter_imn_method_data_to_window(
                data, generated_start, generated_end
            )
        else:
            out[key] = filter_imn_method_data_to_window(data, real_start, real_end)
    return out


def _observed_method_window_bounds(
    methods: Mapping[str, ImnMethodData], key: str
) -> List[Dict[str, Any]]:
    data = methods.get(key)
    if data is None:
        return []
    return discover_windowed_imn_bounds(data.users)


def _empty_diff() -> Dict[str, List[Dict[str, Any]]]:
    return {"unexpected": [], "missing": []}


def _resolve_graph_pair_windows(
    methods: Mapping[str, ImnMethodData],
    config: RunConfig,
) -> Dict[str, Any]:
    """Planned calendars define pairs; UID suffixes are validation only.

    Exp1/Exp2 (and official Exp3 mix ids) use each city's intended evaluation
    period. Relative-calendar Exp3 uses the mix target output horizon for
    generated IMNs and the *target* city's intended calendar for real/competitors.
    Relcal must not fall back to observed UID suffixes: a missing intended
    window stays in the Cartesian inventory and is marked failed.
    """
    observed_gen = _observed_method_window_bounds(methods, "imn")
    observed_real = _observed_method_window_bounds(methods, "real")
    observed_epr = _observed_method_window_bounds(methods, "urban_epr")
    observed_smolak = _observed_method_window_bounds(methods, "smolak")
    days = int(getattr(config, "equal_window_days", 7) or 7)
    stride = int(getattr(config, "equal_window_stride_days", 7) or 7)
    source_city = str(getattr(config, "source_city", "") or "").strip()
    target_city = str(getattr(config, "target_city", "") or "").strip()

    if is_relcal_mix_id(source_city):
        gen_bounds, real_bounds, gen_city, real_city = planned_relcal_graph_window_bounds(
            source_city,
            target_city,
            window_days=days,
            stride_days=stride,
        )
        calendar_plan = "relcal_target_output_horizon"
        gen_diff = diff_observed_window_bounds(observed_gen, gen_bounds)
        real_diff = diff_observed_window_bounds(observed_real, real_bounds)
    elif uses_intended_graph_calendars(source_city, target_city):
        gen_bounds, real_bounds, gen_city, real_city = planned_equal_week_window_bounds(
            source_city,
            target_city,
            window_days=days,
            stride_days=stride,
        )
        calendar_plan = "intended_evaluation_period"
        gen_diff = diff_observed_window_bounds(observed_gen, gen_bounds)
        real_diff = diff_observed_window_bounds(observed_real, real_bounds)
    else:
        gen_bounds, real_bounds = observed_gen, observed_real
        gen_city = source_city or None
        real_city = target_city or None
        calendar_plan = "observed_uid_suffixes"
        gen_diff = _empty_diff()
        real_diff = _empty_diff()

    competitor_plan = real_bounds
    epr_diff = (
        diff_observed_window_bounds(observed_epr, competitor_plan)
        if "urban_epr" in methods
        else _empty_diff()
    )
    smolak_diff = (
        diff_observed_window_bounds(observed_smolak, competitor_plan)
        if "smolak" in methods
        else _empty_diff()
    )

    if not gen_bounds or not real_bounds:
        raise RuntimeError(
            "graph paired-window scoring requires planned or observed windowed "
            "IMN bounds on both generated and real methods"
        )
    return {
        "generated_window_bounds": gen_bounds,
        "real_window_bounds": real_bounds,
        "observed_generated_window_bounds": observed_gen,
        "observed_real_window_bounds": observed_real,
        "observed_urban_epr_window_bounds": observed_epr,
        "observed_smolak_window_bounds": observed_smolak,
        "calendar_plan": calendar_plan,
        "generated_calendar_city": gen_city,
        "real_calendar_city": real_city,
        "unexpected_generated_window_bounds": gen_diff["unexpected"],
        "unexpected_real_window_bounds": real_diff["unexpected"],
        "unexpected_urban_epr_window_bounds": epr_diff["unexpected"],
        "unexpected_smolak_window_bounds": smolak_diff["unexpected"],
        "missing_generated_window_bounds": gen_diff["missing"],
        "missing_real_window_bounds": real_diff["missing"],
        "missing_urban_epr_window_bounds": epr_diff["missing"],
        "missing_smolak_window_bounds": smolak_diff["missing"],
        "window_days_requested": days,
        "window_stride_days": stride,
    }


def _method_keys_for_scores(methods: Mapping[str, ImnMethodData]) -> List[str]:
    return [k for k in methods if k != "real"]


def _empty_pair_results(
    measure_codes: Tuple[str, ...],
    method_keys: Sequence[str],
    error: Optional[str],
) -> Dict[str, MeasureResult]:
    nan_block = {k: float("nan") for k in method_keys}
    return {
        code: MeasureResult(
            code,
            {},
            {},
            {
                "jsd_vs_real": dict(nan_block),
                "n_users": {k: 0 for k in method_keys},
                "pair_error": error,
            },
        )
        for code in measure_codes
    }


def _force_method_pair_failure(
    results: Dict[str, MeasureResult],
    method: str,
    error: str,
) -> Dict[str, MeasureResult]:
    out: Dict[str, MeasureResult] = {}
    for code, result in results.items():
        summary = dict(result.summary_section)
        for field in _WINDOW_SCORE_FIELDS:
            block = summary.get(field)
            if isinstance(block, dict):
                block = dict(block)
                block[method] = float("nan")
                summary[field] = block
        n_users = dict(summary.get("n_users") or {})
        n_users[method] = 0
        summary["n_users"] = n_users
        method_errors = dict(summary.get("method_errors") or {})
        method_errors[method] = error
        summary["method_errors"] = method_errors
        out[code] = MeasureResult(
            result.code,
            result.distributions_by_method,
            result.per_user_by_method,
            summary,
            result.detail_tables,
        )
    return out


def _missing_slice_methods(
    sliced: Mapping[str, ImnMethodData],
    methods: Mapping[str, ImnMethodData],
) -> List[str]:
    missing: List[str] = []
    if not sliced.get("imn") or not sliced["imn"].users:
        missing.append("imn")
    if not sliced.get("real") or not sliced["real"].users:
        missing.append("real")
    for key in ("urban_epr", "smolak"):
        if key in methods and (key not in sliced or not sliced[key].users):
            missing.append(key)
    return missing


def run_graph_measures_paired_windows(
    methods: Dict[str, ImnMethodData],
    measure_codes: Tuple[str, ...],
    config: RunConfig,
) -> Tuple[Dict[str, MeasureResult], Dict[str, Any]]:
    """Cartesian generated×real window scoring for windowed graph/IMN measures.

    Intended evaluation calendars define the pair inventory (including Shenzhen
    May 22–27). Every method slice is validated: generated, real, UrbanEPR, and
    Smolak. A missing competitor window fails that method's score only; the pair
    stays in the inventory and other methods keep valid scores when possible.
    """
    plan = _resolve_graph_pair_windows(methods, config)
    gen_bounds = plan["generated_window_bounds"]
    real_bounds = plan["real_window_bounds"]
    n_pairs = int(len(gen_bounds) * len(real_bounds))
    pattern_codes = tuple(c for c in measure_codes if c in FULL_FILE_PATTERN_MEASURES)
    slice_codes = tuple(c for c in measure_codes if c not in FULL_FILE_PATTERN_MEASURES)
    needs_prototypes = any(c in PROTOTYPE_MEASURES for c in slice_codes)
    method_keys = _method_keys_for_scores(methods)

    # ST/ETR/FA/SA_HWO ignore window slices and reopen the same cohort files.
    # Score them once per cell; reuse across Cartesian pairs (bit-identical).
    # Equal-week aggregation discards detail/per-user frames — skip building them.
    pattern_results: Dict[str, MeasureResult] = {}
    if pattern_codes:
        pattern_results = run_graph_measures(
            {}, pattern_codes, config, None, lightweight_outputs=True
        )

    per_window: List[Dict[str, MeasureResult]] = []
    pair_records: List[Dict[str, Any]] = []
    last_fits: Optional[PrototypeFits] = None
    fits_by_real_window: Dict[Tuple[str, str], PrototypeFits] = {}
    for gi, g in enumerate(gen_bounds):
        for rj, r in enumerate(real_bounds):
            pair_index = len(pair_records)
            g_start, g_end = str(g["start"]), str(g["end"])
            r_start, r_end = str(r["start"]), str(r["end"])
            rec: Dict[str, Any] = {
                "pair_index": pair_index,
                "generated_window_index": gi,
                "real_window_index": rj,
                "generated_start": g_start,
                "generated_end": g_end,
                "real_start": r_start,
                "real_end": r_end,
                "status": "valid",
                "error": None,
                "missing_methods": [],
                "method_errors": {},
            }
            sliced = slice_imn_methods_for_window_pair(
                methods,
                generated_start=g_start,
                generated_end=g_end,
                real_start=r_start,
                real_end=r_end,
            )
            missing = _missing_slice_methods(sliced, methods)
            rec["missing_methods"] = list(missing)
            method_errors = {
                key: (
                    f"{key} has no windowed IMNs "
                    f"({g_start}..{g_end})"
                    if key == "imn"
                    else f"{key} has no windowed IMNs ({r_start}..{r_end})"
                )
                for key in missing
            }
            rec["method_errors"] = method_errors
            try:
                if "real" in missing:
                    rec["status"] = "failed"
                    rec["error"] = method_errors["real"]
                    per_window.append(
                        _empty_pair_results(measure_codes, method_keys, rec["error"])
                    )
                else:
                    present = {
                        key: data for key, data in sliced.items() if data.users
                    }
                    fits: Optional[PrototypeFits] = None
                    if needs_prototypes:
                        real_key = (r_start, r_end)
                        fits = fits_by_real_window.get(real_key)
                        if fits is None:
                            fits = fit_prototypes(
                                present["real"].users,
                                k_tm=config.k_tm,
                                k_dm=config.k_dm,
                                seed=config.kmeans_seed,
                            )
                            fits_by_real_window[real_key] = fits
                        assign_prototypes(present, fits)
                        last_fits = fits
                    if slice_codes:
                        pair_results = run_graph_measures(
                            present, slice_codes, config, fits
                        )
                    else:
                        pair_results = {}
                    # Reuse full-file pattern scores; force-failure still applies.
                    for code, result in pattern_results.items():
                        pair_results[code] = result
                    for key in missing:
                        if key == "real":
                            continue
                        pair_results = _force_method_pair_failure(
                            pair_results, key, method_errors[key]
                        )
                    if "imn" in missing:
                        rec["status"] = "failed"
                        rec["error"] = method_errors["imn"]
                    elif any(k in missing for k in ("urban_epr", "smolak")):
                        rec["status"] = "partial"
                        rec["error"] = "; ".join(
                            method_errors[k]
                            for k in ("urban_epr", "smolak")
                            if k in method_errors
                        )
                    per_window.append(pair_results)
            except Exception as exc:  # noqa: BLE001
                rec["status"] = "failed"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                per_window.append(
                    _empty_pair_results(measure_codes, method_keys, rec["error"])
                )
            pair_records.append(rec)

    clear_filtered_imn_object_cache()

    results: Dict[str, MeasureResult] = {}
    window_level_scores: Dict[str, Any] = {}
    for code in measure_codes:
        code_results = [w[code] for w in per_window]
        results[code] = aggregate_paired_window_measure_results(
            code_results,
            n_window_pairs=n_pairs,
            generated_n_windows=len(gen_bounds),
            real_n_windows=len(real_bounds),
            competitor_n_windows=len(real_bounds),
            window_days_requested=int(plan["window_days_requested"]),
            window_stride_days=int(plan["window_stride_days"]),
            pair_records=pair_records,
            window_pairing="cartesian_product",
            allow_all_failed_pairs=True,
        )
        rows = []
        for wi, (r, rec) in enumerate(zip(code_results, pair_records)):
            block = r.summary_section.get("jsd_vs_real")
            if not isinstance(block, dict):
                block = {"imn": float("nan")}
            missing_methods = set(rec.get("missing_methods") or [])
            method_errors = rec.get("method_errors") or {}
            for method, val in block.items():
                finite = _finite_float(val)
                method_missing = method in missing_methods
                rows.append(
                    {
                        "pair_index": wi,
                        "generated_window_index": rec["generated_window_index"],
                        "real_window_index": rec["real_window_index"],
                        "generated_start": rec["generated_start"],
                        "generated_end": rec["generated_end"],
                        "real_start": rec["real_start"],
                        "real_end": rec["real_end"],
                        "method": method,
                        "score_field": "jsd_vs_real",
                        "value": float(val) if finite else float("nan"),
                        "status": "failed" if method_missing or not finite else "valid",
                        "pair_status": rec["status"],
                        "error": method_errors.get(method) or rec.get("error"),
                    }
                )
        window_level_scores[code] = rows

    meta = {
        "window_mode": "equal-week-fixed",
        "window_score_policy": "paired_window_mean",
        "window_pairing": "cartesian_product",
        "n_window_pairs": n_pairs,
        "n_failed_pairs": sum(1 for rec in pair_records if rec["status"] == "failed"),
        "n_partial_pairs": sum(1 for rec in pair_records if rec["status"] == "partial"),
        "generated_n_windows": len(gen_bounds),
        "real_n_windows": len(real_bounds),
        "competitor_n_windows": len(real_bounds),
        "generated_window_bounds": gen_bounds,
        "real_window_bounds": real_bounds,
        "observed_generated_window_bounds": plan["observed_generated_window_bounds"],
        "observed_real_window_bounds": plan["observed_real_window_bounds"],
        "observed_urban_epr_window_bounds": plan["observed_urban_epr_window_bounds"],
        "observed_smolak_window_bounds": plan["observed_smolak_window_bounds"],
        "calendar_plan": plan["calendar_plan"],
        "generated_calendar_city": plan["generated_calendar_city"],
        "real_calendar_city": plan["real_calendar_city"],
        "unexpected_generated_window_bounds": plan["unexpected_generated_window_bounds"],
        "unexpected_real_window_bounds": plan["unexpected_real_window_bounds"],
        "unexpected_urban_epr_window_bounds": plan["unexpected_urban_epr_window_bounds"],
        "unexpected_smolak_window_bounds": plan["unexpected_smolak_window_bounds"],
        "missing_generated_window_bounds": plan["missing_generated_window_bounds"],
        "missing_real_window_bounds": plan["missing_real_window_bounds"],
        "missing_urban_epr_window_bounds": plan["missing_urban_epr_window_bounds"],
        "missing_smolak_window_bounds": plan["missing_smolak_window_bounds"],
        "window_pair_records": pair_records,
        "window_level_scores": window_level_scores,
        "equal_window_applied": True,
        "window_strategy_used": "fixed_equal_week",
        "window_days_k": int(plan["window_days_requested"]),
        "window_days_requested": int(plan["window_days_requested"]),
        "window_stride_days": int(plan["window_stride_days"]),
        "prototype_fits_last_pair": (
            {
                "tm_k_effective": last_fits.tm_k_effective,
                "dm_k_effective": last_fits.dm_k_effective,
            }
            if last_fits is not None
            else None
        ),
    }
    return results, meta


def run_graph_quality_cell(
    config: RunConfig,
    *,
    graph_codes: Optional[Tuple[str, ...]] = None,
) -> Tuple[Dict[str, MeasureResult], Dict[str, Any]]:
    """Run graph/IMN measures for one cell; write outputs and cohort audit."""
    if config.cohort is None:
        raise ValueError("run_graph_quality_cell requires resolved cohort on config")
    if config.real_imn_file is None:
        raise ValueError("run_graph_quality_cell requires real_imn_file on config")

    codes = tuple(graph_codes or tuple(c for c in config.measures if c in GRAPH_MEASURES))
    if not codes:
        raise ValueError("No graph measures requested")

    clear_filtered_imn_object_cache()
    imn_methods = load_all_imn_methods(config)

    def _count_matched_base_users(users: Mapping[Any, Any]) -> int:
        return len({base_uid_from_value(uid) for uid in users})

    cohort_audit = build_cohort_audit(
        resolution=config.cohort,
        real_imn_file=config.real_imn_file,
        matched_real_user_count=_count_matched_base_users(imn_methods["real"].users),
        real_graph_imn_file=config.real_graph_imn_file,
        matched_real_graph_user_count=len(imn_methods["real"].users),
        matched_competitor_user_count=len(imn_methods["urban_epr"].users),
    )
    cohort_audit["matched_imn_user_count"] = len(imn_methods["imn"].users)
    cohort_audit["matched_imn_base_user_count"] = _count_matched_base_users(imn_methods["imn"].users)
    cohort_audit["generated_imn_file"] = str(config.generated_imn_file.resolve())
    cohort_audit["urban_epr_imn_file"] = str(config.urban_epr_imn_file.resolve())
    cohort_audit["matched_urban_epr_user_count"] = len(imn_methods["urban_epr"].users)
    if config.smolak_imn_file is not None:
        cohort_audit["smolak_imn_file"] = str(config.smolak_imn_file.resolve())
        cohort_audit["matched_smolak_user_count"] = len(imn_methods["smolak"].users)

    window_metadata: Optional[Dict[str, Any]] = None
    prototype_fits: Optional[PrototypeFits] = None
    cohort_audit["observed_windowed_imn_and_real"] = methods_look_windowed(imn_methods)
    if should_run_graph_paired_windows(config):
        results, window_metadata = run_graph_measures_paired_windows(
            imn_methods, codes, config
        )
        cohort_audit["graph_window_pairing"] = "cartesian_product"
        cohort_audit["graph_window_selection"] = "explicit_equal_week"
    else:
        needs_prototypes = any(c in PROTOTYPE_MEASURES for c in codes)
        if needs_prototypes:
            prototype_fits = fit_prototypes(
                imn_methods["real"].users,
                k_tm=config.k_tm,
                k_dm=config.k_dm,
                seed=config.kmeans_seed,
            )
            assign_prototypes(imn_methods, prototype_fits)
        results = run_graph_measures(imn_methods, codes, config, prototype_fits)
        cohort_audit["graph_window_pairing"] = "pooled"
        cohort_audit["graph_window_selection"] = "raw_pooled"

    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_cohort_audit(config.output_dir / "cohort_audit.json", cohort_audit)
    for result in results.values():
        write_measure_result(result, config.output_dir)

    summary = build_summary(
        results,
        config,
        prototype_fits=prototype_fits,
        window_metadata=window_metadata,
        cohort_audit=cohort_audit,
    )
    with (config.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    clear_filtered_imn_object_cache()
    return results, cohort_audit


def run_graph_measures(
    methods: Dict[str, ImnMethodData],
    measure_codes: Tuple[str, ...],
    config: RunConfig,
    fits: Optional[PrototypeFits],
    *,
    lightweight_outputs: bool = False,
) -> Dict[str, MeasureResult]:
    unknown = [c for c in measure_codes if c not in GRAPH_REGISTERED]
    if unknown:
        raise ValueError(f"Unknown graph measure(s): {unknown}")
    trip_pattern_codes = ("ETR", "FA", "SA_HWO")
    st_codes = [c for c in measure_codes if c in ST_MEASURES]
    trip_codes = [c for c in measure_codes if c in trip_pattern_codes]
    other_codes = [
        c
        for c in measure_codes
        if c not in ST_MEASURES and c not in trip_pattern_codes
    ]
    computed: Dict[str, MeasureResult] = {}
    if len(st_codes) >= 2 or (lightweight_outputs and st_codes):
        # One stop/pair-count pass per file, then apply each delta.
        computed.update(
            _measure_st_codes_shared(
                config, st_codes, lightweight_outputs=lightweight_outputs
            )
        )
    elif len(st_codes) == 1:
        code = st_codes[0]
        computed[code] = GRAPH_REGISTERED[code](methods, config, fits)
    if trip_codes:
        computed.update(
            _measure_trip_pattern_codes_shared(
                config, trip_codes, lightweight_outputs=lightweight_outputs
            )
        )
    for code in other_codes:
        computed[code] = GRAPH_REGISTERED[code](methods, config, fits)
    return {code: computed[code] for code in measure_codes}


def build_summary(
    results: Dict[str, MeasureResult],
    config: RunConfig,
    *,
    prototype_fits: Optional[PrototypeFits] = None,
    window_metadata: Optional[Dict[str, Any]] = None,
    cohort_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "target_city": config.target_city,
        "source_city": config.source_city or None,
        "jsd_bins": config.jsd_bins,
        "implemented_measures": list(results.keys()),
        **{code: result.summary_section for code, result in results.items()},
    }
    if cohort_audit is not None:
        summary["cohort_audit"] = cohort_audit
    # Attach for both trajectory and graph equal-week Cartesian runs.
    if window_metadata is not None:
        summary["window_metadata"] = window_metadata
    traj_codes = [c for c in config.measures if c in TRAJECTORY_MEASURES]
    if traj_codes:
        summary["stay_representation"] = {
            "movement_segments_m": "JL/TL only; location-change segments, separate from stays.",
            "stay_events": "List[StayEvent(location_key, lat, lon, duration_h)]; basis for SD/VL/FL/RG/RE.",
            "rg_vl_fl_re": (
                "RG uses original stay coordinates for all methods (real/IMN stay lat/lon; "
                "UrbanEPR/Smolak exported cell-center lat/lon); no loc_round pre-rounding. "
                "RE shares that RG geometry; RE top-k ranking still uses loc_round_decimals "
                "visit counts. VL/FL: real and IMN use lat/lon rounding; UrbanEPR and Smolak "
                "use stay-construction location_key (native cell_id / (cell_x, cell_y)). "
                "Independent of stay-construction round_decimals. RG is equal-weight per stay event."
            ),
        }
        summary["trajectory_settings"] = {
            "round_decimals": config.round_decimals,
            "loc_round_decimals": config.loc_round_decimals,
            "epr_step_minutes": config.epr_step_minutes,
            "grid_cell_km": config.grid_cell_km,
        }
    graph_codes = [c for c in config.measures if c in GRAPH_MEASURES]
    if graph_codes:
        graph_settings: Dict[str, Any] = {
            "graph_top_m": config.graph_top_m,
            "states": state_labels(config.graph_top_m),
            "k_tm_requested": config.k_tm,
            "k_dm_requested": config.k_dm,
            "kmeans_seed": config.kmeans_seed,
            "generated_imn_file": str(config.generated_imn_file) if config.generated_imn_file else None,
            "urban_epr_imn_file": str(config.urban_epr_imn_file) if config.urban_epr_imn_file else None,
            "smolak_imn_file": str(config.smolak_imn_file) if config.smolak_imn_file else None,
            "real_imn_file": str(config.real_imn_file) if config.real_imn_file else None,
            "real_graph_imn_file": str(_graph_real_imn_file(config))
            if _graph_real_imn_file(config) is not None
            else None,
            "dm_cell_definition": (
                f"loc_support-weighted mean haversine over all location pairs in state A x state B; "
                f"L0..L{config.graph_top_m - 1} singletons, others = ids >= {config.graph_top_m}; "
                "empty state -> NaN (NaN -> 0 for DM KMeans only)"
            ),
            "ni_topology_excludes_self_loops": True,
            "ni_n_edges_definition": "unique directed edges between distinct locations (o != d)",
            "ni_total_transitions_definition": (
                "total trip count from traj_location_from_to, including self-transitions"
            ),
            "tm_includes_self_transitions": True,
        }
        st_codes = [code for code in graph_codes if code in ST_MEASURES]
        if st_codes:
            graph_settings["st_delta"] = config.st_delta
            graph_settings["st_delta_type"] = "absolute_count"
            graph_settings["st_include_empty"] = config.st_include_empty
            graph_settings["st_time_bins"] = list(ST_TIME_BINS)
            graph_settings["st_time_bin_ranges"] = dict(ST_TIME_BIN_RANGES)
            graph_settings["st_time_resolution"] = "4_bins"
            graph_settings["st_not_24_hourly"] = True
            graph_settings["st_location_states"] = list(ST_LOCATION_LABELS)
            graph_settings["st_measures"] = {
                code: (config.st_delta if code == "ST" else int(code.replace("ST", "")))
                for code in st_codes
            }
        if any(code in SA_HWO_MEASURES for code in graph_codes):
            graph_settings["sa_hwo_variant"] = "SA_HWO"
            graph_settings["sa_hwo_activity_mapping"] = dict(SA_HWO_ACTIVITY_MAPPING)
            graph_settings["sa_hwo_include_transport"] = False
            graph_settings["sa_hwo_activity_labels"] = list(SA_HWO_ACTIVITY_LABELS)
            graph_settings["sa_hwo_poi_required"] = False
            graph_settings["sa_hwo_not_full_poi_activity_sa"] = True
        if any(code in ETR_MEASURES for code in graph_codes):
            graph_settings["etr_delta_edge"] = config.etr_delta_edge
            graph_settings["etr_time_bins"] = list(ST_TIME_BINS)
            graph_settings["etr_time_bin_ranges"] = dict(ST_TIME_BIN_RANGES)
            graph_settings["etr_jsd_bin_range"] = [0.0, 1.0]
        if any(code in FA_MEASURES for code in graph_codes):
            graph_settings["fa_variant"] = "FA_HWO"
            graph_settings["fa_display_name"] = (
                "FA_HWO daily home/work/other activity-frequency pattern"
            )
            graph_settings["fa_poi_required"] = False
            graph_settings["fa_not_full_poi_activity_fa"] = True
            graph_settings["fa_activity_mapping"] = {
                "0": "home",
                "1": "work",
                "other_loc_ids": "other",
            }
        if prototype_fits is not None:
            graph_settings["k_tm_effective"] = prototype_fits.tm_k_effective
            graph_settings["k_dm_effective"] = prototype_fits.dm_k_effective
        summary["graph_imn_settings"] = graph_settings
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(
        description="Compute mobility quality measures (no user pairing). Default: all measures."
    )
    p.add_argument(
        "--generated-trajectories-dir",
        type=Path,
        default=None,
        help="Generated IMN trajectory CSVs (required for JL/TL/SD/RG/VL/FL).",
    )
    p.add_argument(
        "--urban-epr-csv",
        type=Path,
        default=None,
        help="UrbanEPR trajectory CSV (required for trajectory measures).",
    )
    p.add_argument("--smolak-csv", type=Path, default=None)
    p.add_argument(
        "--real-imn-file",
        type=Path,
        default=None,
        help=(
            "Target-city real IMN JSONL.gz used for trajectory measures "
            "(and for graph measures unless --real-graph-imn-file is set)."
        ),
    )
    p.add_argument(
        "--real-graph-imn-file",
        type=Path,
        default=None,
        help=(
            "Optional real IMN JSONL.gz for graph/pattern measures only "
            "(e.g. windowed real IMNs). Falls back to --real-imn-file when omitted."
        ),
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--target-city",
        type=str,
        default="",
        help=(
            "City key for local timezone (required for trajectory measures, "
            "4-bin ST, SA_HWO, FA_HWO/FA, and ETR)."
        ),
    )
    p.add_argument(
        "--source-city",
        type=str,
        default="",
        help=(
            "Source dataset city key for IMN-cloning real-reference timezone and "
            "cohort IMN resolution (defaults to --target-city when omitted)."
        ),
    )
    p.add_argument(
        "--cohort-user-ids-file",
        type=Path,
        default=None,
        help=(
            "Optional JSON list (or metadata with selected_user_ids) overriding "
            "cohort discovery from generated outputs."
        ),
    )
    p.add_argument(
        "--run-seed",
        type=int,
        default=None,
        help="Run seed for cross-city target-real cohort sampling (required for exp2 cells).",
    )
    p.add_argument(
        "--measures",
        nargs="+",
        default=list(TRAJECTORY_MEASURES),
        choices=sorted(REGISTERED_MEASURES),
        help=(
            f"Measures to compute (default: {' '.join(TRAJECTORY_MEASURES)}). "
            f"Graph IMN measures: {' '.join(GRAPH_MEASURES)} (require --*-imn-file paths). "
            "Note: ST*/ST2..ST15 are 4-bin ST (T0–T3), not 24-hourly; "
            "SA_HWO is home/work/other sequences without transport (not full POI SA); "
            "FA is FA_HWO daily home/work/other activity-frequency pattern (not full POI FA)."
        ),
    )
    p.add_argument(
        "--round-decimals",
        type=int,
        default=5,
        help=(
            "Decimals for stay-construction location_key rounding when building stay_events "
            "(e.g. consecutive-stay merging / dwell linking for SD). "
            "Does not control JL/TL distances (those use trip endpoints directly)."
        ),
    )
    p.add_argument(
        "--loc-round-decimals",
        type=int,
        default=2,
        help=(
            "Decimals for VL/FL on real/IMN stay lat/lon and for RE top-k visit ranking "
            "(default: 2). RG uses original stay coordinates (no pre-rounding). "
            "UrbanEPR/Smolak VL/FL use native cell keys, not this rounding. "
            "Independent of --round-decimals; does not affect JL/TL."
        ),
    )
    p.add_argument(
        "--epr-step-minutes",
        type=int,
        default=60,
        choices=(30, 60),
        help="UrbanEPR/Smolak row timestep in minutes (must match exported trajectories).",
    )
    p.add_argument("--jsd-bins", type=int, default=50)
    p.add_argument("--max-users", type=int)
    p.add_argument(
        "--generated-imn-file",
        type=Path,
        help="Reconstructed IMN JSONL.gz for generated method (required for graph measures).",
    )
    p.add_argument(
        "--urban-epr-imn-file",
        type=Path,
        help="Reconstructed IMN JSONL.gz for UrbanEPR (required for graph measures).",
    )
    p.add_argument(
        "--smolak-imn-file",
        type=Path,
        help="Reconstructed IMN JSONL.gz for Smolak (optional).",
    )
    p.add_argument(
        "--graph-top-m",
        type=int,
        default=3,
        help="Top frequent locations kept as L0..L{m-1}; others aggregated (default: 3).",
    )
    p.add_argument(
        "--k-tm",
        type=int,
        default=10,
        help="KMeans prototypes for TM (fit on real only; default: 10).",
    )
    p.add_argument(
        "--k-dm",
        type=int,
        default=10,
        help="KMeans prototypes for DM (fit on real only; default: 10).",
    )
    p.add_argument("--kmeans-seed", type=int, default=42)
    p.add_argument(
        "--st-delta",
        type=int,
        default=15,
        help=(
            "Absolute count threshold for (location_state, 4-bin local-time) pairs kept in "
            "M_delta(u) for 4-bin ST (default: 15). Time bins are T0–T3, not 24 hourly bins."
        ),
    )
    p.add_argument(
        "--st-include-empty",
        action="store_true",
        default=False,
        help=(
            "Include empty M_delta(u) patterns in the 4-bin ST JSD distribution "
            "(default: exclude empties; empty fraction is still reported)."
        ),
    )
    p.add_argument(
        "--etr-delta-edge",
        type=int,
        default=2,
        help=(
            "Minimum directed-edge occurrence count for an edge to be frequent in ETR "
            "(default: 2)."
        ),
    )
    p.add_argument(
        "--grid-cell-km",
        type=float,
        default=1.0,
        help="Metric grid cell size in km for HP/OD/PE (default: 1.0).",
    )
    p.add_argument(
        "--window-mode",
        type=str,
        default="auto-equal",
        choices=("raw", "auto-equal", "equal", "equal-week-fixed"),
        help=(
            "Trajectory observation windowing: raw (full spans), auto-equal (legacy equal "
            "windows when date counts differ), equal (legacy k=min(gen,real) sliding), "
            "equal-week-fixed (intended equal-week: fixed window days/stride, default 7/7)."
        ),
    )
    p.add_argument(
        "--equal-window-days",
        type=int,
        default=7,
        help="Fixed window length for --window-mode equal-week-fixed (default: 7).",
    )
    p.add_argument(
        "--equal-window-stride-days",
        type=int,
        default=7,
        help="Window stride for --window-mode equal-week-fixed (default: 7).",
    )
    p.add_argument(
        "--graph-imn-mode",
        type=str,
        default="raw",
        choices=("raw", "equal-week"),
        help=(
            "Graph/IMN scoring: raw = pooled full-period IMNs; equal-week = Cartesian "
            "planned-calendar pairs. Equal-week does not fall back to pooled scoring "
            "when a side lacks window-suffixed UIDs."
        ),
    )
    args = p.parse_args()
    if int(args.equal_window_days) <= 0 or int(args.equal_window_stride_days) <= 0:
        raise SystemExit("--equal-window-days and --equal-window-stride-days must be positive")
    return RunConfig(
        generated_trajectories_dir=args.generated_trajectories_dir,
        urban_epr_csv=args.urban_epr_csv,
        smolak_csv=args.smolak_csv,
        real_imn_file=args.real_imn_file,
        real_graph_imn_file=args.real_graph_imn_file,
        output_dir=args.output_dir,
        target_city=args.target_city,
        source_city=args.source_city,
        round_decimals=args.round_decimals,
        epr_step_minutes=args.epr_step_minutes,
        loc_round_decimals=int(args.loc_round_decimals),
        jsd_bins=args.jsd_bins,
        max_users=args.max_users,
        measures=tuple(args.measures),
        generated_imn_file=args.generated_imn_file,
        urban_epr_imn_file=args.urban_epr_imn_file,
        smolak_imn_file=args.smolak_imn_file,
        graph_top_m=args.graph_top_m,
        k_tm=args.k_tm,
        k_dm=args.k_dm,
        kmeans_seed=args.kmeans_seed,
        window_mode=args.window_mode,
        st_delta=args.st_delta,
        st_include_empty=bool(args.st_include_empty),
        etr_delta_edge=int(args.etr_delta_edge),
        grid_cell_km=float(args.grid_cell_km),
        cohort_user_ids_file=args.cohort_user_ids_file,
        run_seed=args.run_seed,
        equal_window_days=int(args.equal_window_days),
        equal_window_stride_days=int(args.equal_window_stride_days),
        graph_imn_mode=str(args.graph_imn_mode),
    )


def main() -> None:
    _self_check_stay_representation()

    config = parse_args()
    traj_codes = tuple(c for c in config.measures if c in TRAJECTORY_MEASURES)
    graph_codes = tuple(c for c in config.measures if c in GRAPH_MEASURES)
    unknown = [c for c in config.measures if c not in REGISTERED_MEASURES]
    if unknown:
        raise ValueError(f"Unknown measure(s): {unknown}. Available: {sorted(REGISTERED_MEASURES)}")

    _require_trajectory_paths(config, traj_codes)
    _require_imn_paths(config, graph_codes)

    if graph_codes and traj_codes:
        raise SystemExit(
            "Mixed trajectory + graph/IMN measures are not supported in one invocation "
            "under the trajectory real-reference policy. Run graph measures separately."
        )

    try:
        if traj_codes:
            if config.run_seed is None:
                raise CohortResolutionError(
                    "--run-seed is required for trajectory measures (cross-city sampling)."
                )
            if not config.source_city.strip():
                config.source_city = config.target_city.strip()
            config.cohort = resolve_imn_cloning_cohort(
                generated_trajectories_dir=config.generated_trajectories_dir,
                generated_imn_file=config.generated_imn_file,
                cohort_user_ids_file=config.cohort_user_ids_file,
                source_city=config.source_city.strip(),
                target_city=config.target_city.strip(),
                real_imn_file=config.real_imn_file,
                run_seed=int(config.run_seed),
                max_users=config.max_users,
            )
        elif graph_codes:
            if config.run_seed is None:
                raise CohortResolutionError(
                    "--run-seed is required for graph measures (cross-city cohort sampling)."
                )
            if not config.source_city.strip():
                config.source_city = config.target_city.strip()
            if config.generated_imn_file is None:
                raise CohortResolutionError(
                    "Graph measures require --generated-imn-file for cohort discovery."
                )
            if config.real_imn_file is None:
                raise CohortResolutionError(
                    "Graph measures require --real-imn-file for real-reference cohort."
                )
            real_for_graph_cohort = config.real_graph_imn_file or config.real_imn_file
            traj_dir = config.generated_trajectories_dir
            config.cohort = resolve_graph_imn_real_reference(
                source_city=config.source_city.strip(),
                target_city=config.target_city.strip(),
                generated_imn_file=config.generated_imn_file,
                real_imn_file=real_for_graph_cohort,
                run_seed=int(config.run_seed),
                generated_trajectories_dir=traj_dir if traj_dir is not None and traj_dir.is_dir() else None,
                cohort_user_ids_file=config.cohort_user_ids_file,
                max_users=config.max_users,
            )
    except CohortResolutionError as exc:
        raise SystemExit(f"IMN-cloning cohort resolution failed: {exc}") from exc

    if traj_codes:
        if config.real_imn_file is None:
            raise SystemExit("Trajectory measures require --real-imn-file")
        results, cohort_audit, window_metadata = run_trajectory_quality_cell(config, traj_codes=traj_codes)
        print(f"Wrote measures {list(results.keys())} to {config.output_dir}")
        print(
            "Cohort audit: "
            f"mode={cohort_audit['evaluation_mode']}, "
            f"generated_user_count={cohort_audit['generated_user_count']}, "
            f"selected_real_user_count={cohort_audit['selected_real_user_count']}, "
            f"real_imn_file={cohort_audit['real_imn_file']}"
        )
        for code in config.measures:
            section = results[code].summary_section
            if "jsd_vs_real" in section:
                print(f"  {code} JSD vs Real: {section['jsd_vs_real']}")
            elif "rmse_vs_real" in section:
                print(f"  {code} RMSE vs Real: {section['rmse_vs_real']}")
            elif "jsd_vs_real_mean" in section:
                print(f"  {code} mean JSD vs Real: {section['jsd_vs_real_mean']}")
        return

    if graph_codes:
        if config.real_imn_file is None:
            raise SystemExit("Graph measures require --real-imn-file")
        results, cohort_audit = run_graph_quality_cell(config, graph_codes=graph_codes)
        print(f"Wrote measures {list(results.keys())} to {config.output_dir}")
        print(
            "Cohort audit: "
            f"mode={cohort_audit.get('evaluation_mode', 'n/a')}, "
            f"generated_user_count={cohort_audit['generated_user_count']}, "
            f"matched_imn_user_count={cohort_audit.get('matched_imn_user_count')}, "
            f"matched_real_user_count={cohort_audit['matched_real_user_count']}, "
            f"real_imn_file={cohort_audit['real_imn_file']}"
        )
        for code in config.measures:
            section = results[code].summary_section
            if "jsd_vs_real" in section:
                print(f"  {code} JSD vs Real: {section['jsd_vs_real']}")
            elif "rmse_vs_real" in section:
                print(f"  {code} RMSE vs Real: {section['rmse_vs_real']}")
            elif "jsd_vs_real_mean" in section:
                print(f"  {code} mean JSD vs Real: {section['jsd_vs_real_mean']}")
        return

    if config.real_imn_file is None:
        raise SystemExit("IMN-cloning real reference requires --real-imn-file")

    raise SystemExit("No measures requested.")


if __name__ == "__main__":
    main()
