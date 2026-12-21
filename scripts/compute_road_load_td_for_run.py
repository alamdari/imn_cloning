#!/usr/bin/env python3
"""OD-assigned road-load (TD) for one generation run.

Policy (explicit):
- Competitors (UrbanEPR / Smolak): infer OD movements only from consecutive
  time-ordered stays where location changes; repeated same-location samples
  are merged into one stay and do not create trips.
- IMN generated trajectories: each trajectory_id start/end is one OD trip
  (same loader as mobility-quality JL segments).
- Real data: reuse mobility-quality real trip loaders (legs_from_imn_trips /
  cohort resolution).
- Routing: scipy travel-time shortest paths on the shared cached city drive
  graph (SPEED_CORRECTION applied in-memory). Edge id = (u, v, key).
- Label: OD-assigned road-load, not observed traffic / not native IMN routes.

Dry-run reports trip counts, routed/failed counts, graph path, and
city/method coverage before writing full edge-count outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.compute_mobility_quality_measures import (  # noqa: E402
    _location_keys_smolak,
    _location_keys_urban_epr,
    _read_smolak_frame,
    _read_urban_epr_frame,
    jsd_from_histograms,
)
from scripts.run_mobility_quality_batch import (  # noqa: E402
    DEFAULT_REAL_IMN,
    FINAL_THREE,
    _competitor_csvs,
    _resolve_real_imn,
    _trajectories_dir,
)
from src.config.cities import CITY_CONFIGS  # noqa: E402
from src.metrics.imn_cloning_cohort import (  # noqa: E402
    CohortResolutionError,
    filter_imn_dict_to_cohort,
    load_run_config,
    resolve_trajectory_real_reference,
    run_seed_from_config,
)
from src.metrics.stay_comparison import (  # noqa: E402
    discover_imn_trajectory_files,
    imn_sorted_legs_from_df,
    legs_from_imn_trips,
)
from src.metrics.equal_window import TRAJ_COLS  # noqa: E402
from src.io.imn_loading import read_imn  # noqa: E402
from src.spatial.mapping import _parallel_edge_key  # noqa: E402
from src.spatial.resources import (  # noqa: E402
    SPEED_CORRECTION_FACTOR,
    _apply_speed_correction,
    _graph_cache_paths,
    resolve_city_timezone,
)
from src.spatial.routing_backends import HAS_SCIPY  # noqa: E402
from src.spatial.scipy_routing import (  # noqa: E402
    clear_graph_index_cache,
    get_sssp_computations_count,
    precompute_routes_by_origin,
    reset_sssp_stats,
)

EdgeId = Tuple[int, int, Any]
OdTrip = Dict[str, Any]
LocationKeyFn = Callable[[pd.DataFrame, int], List[Any]]

POLICY_NOTES = {
    "label": "OD-assigned road-load (shortest-path assigned traffic distribution)",
    "not_observed_traffic": True,
    "imn_native_routes": False,
    "imn_od_rule": "Each trajectory_id first/last GPS point is one OD trip.",
    "competitor_od_rule": (
        "Merge consecutive same-location samples into stays; emit one OD trip "
        "only when consecutive stays change location."
    ),
    "real_od_rule": "legs_from_imn_trips on mobility-quality real IMN loader + cohort.",
    "routing": "scipy travel_time SSSP via precompute_routes_by_origin",
    "edge_id": "(u, v, key) with min travel_time parallel-edge pick",
    "speed_correction_factor": SPEED_CORRECTION_FACTOR,
}


def _parse_csv_list(raw: str) -> Tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _default_data_dir() -> Path:
    return _REPO / "data" / "spatial"


def load_city_drive_graph(data_dir: Path, city: str):
    """Load cached city drive graph and apply in-memory speed correction."""
    import osmnx as ox

    if city not in CITY_CONFIGS:
        raise ValueError(f"Unknown city {city!r}")
    graphml_path, _meta, _bbox, bbox_fp = _graph_cache_paths(str(data_dir), city)
    graphml = Path(graphml_path)
    if not graphml.is_file():
        raise FileNotFoundError(
            f"Missing cached graph for {city}: {graphml} (bbox fp {bbox_fp})"
        )
    G = ox.load_graphml(str(graphml))
    _apply_speed_correction(G)
    return G, graphml


def _leg_to_od(leg: Dict[str, Any], *, user_id: Any, method: str) -> OdTrip:
    t_start = leg.get("t_start")
    hour = None
    if t_start is not None and hasattr(t_start, "hour"):
        hour = int(t_start.hour)
    return {
        "user_id": user_id,
        "method": method,
        "o_lat": float(leg["o_lat"]),
        "o_lon": float(leg["o_lon"]),
        "d_lat": float(leg["d_lat"]),
        "d_lon": float(leg["d_lon"]),
        "hour": hour,
        "day_date": leg.get("day_date"),
    }


def od_trips_from_imn_generated(
    traj_dir: Path,
    *,
    user_ids: Optional[Sequence[Any]] = None,
) -> Tuple[List[OdTrip], int]:
    """IMN: one OD trip per trajectory_id (start/end)."""
    files = sorted(discover_imn_trajectory_files(traj_dir), key=lambda x: str(x[0]))
    if user_ids is not None:
        keep = {str(u) for u in user_ids}
        files = [(uid, path) for uid, path in files if str(uid) in keep]
    trips: List[OdTrip] = []
    for uid, path in files:
        df = pd.read_csv(path, usecols=list(TRAJ_COLS), engine="c")
        for leg in imn_sorted_legs_from_df(df):
            # Skip degenerate GPS (identical endpoints) — counted later as same-node.
            trips.append(_leg_to_od(leg, user_id=uid, method="imn"))
    return trips, len(files)


def od_trips_from_real_imn(
    real_imn_file: Path,
    *,
    city: str,
    cohort_user_ids: Sequence[str],
    imns_cache: Optional[Dict[Any, Any]] = None,
) -> Tuple[List[OdTrip], int]:
    """Real: mobility-quality legs_from_imn_trips + cohort filter."""
    local_tz = resolve_city_timezone(city)
    imns = dict(imns_cache) if imns_cache is not None else read_imn(real_imn_file)
    filtered, _ = filter_imn_dict_to_cohort(
        imns,
        cohort_user_ids,
        real_imn_file=real_imn_file,
        label="real",
    )
    trips: List[OdTrip] = []
    for uid, imn in filtered.items():
        for leg in legs_from_imn_trips(imn, local_tz=local_tz):
            trips.append(_leg_to_od(leg, user_id=uid, method="real"))
    return trips, len(filtered)


def _merged_stay_ods_for_user(
    frame: pd.DataFrame,
    keys: Sequence[Any],
    *,
    user_id: Any,
    method: str,
) -> List[OdTrip]:
    """Consecutive stay changes only (no same-location repeats)."""
    if len(frame) == 0 or len(keys) != len(frame):
        return []
    d = frame.reset_index(drop=True)
    lats = d["lat"].to_numpy(float)
    lons = d["lon"].to_numpy(float)
    days = d["day_date"].astype(str).to_numpy()
    times = d["time"].to_numpy(float)

    stays: List[Tuple[Any, float, float, str, float]] = []
    run_key = keys[0]
    run_lat = float(lats[0])
    run_lon = float(lons[0])
    run_day = str(days[0])
    run_time = float(times[0])
    for i in range(1, len(keys)):
        if keys[i] == run_key:
            continue
        stays.append((run_key, run_lat, run_lon, run_day, run_time))
        run_key = keys[i]
        run_lat = float(lats[i])
        run_lon = float(lons[i])
        run_day = str(days[i])
        run_time = float(times[i])
    stays.append((run_key, run_lat, run_lon, run_day, run_time))

    trips: List[OdTrip] = []
    for i in range(len(stays) - 1):
        _k0, o_lat, o_lon, day0, t0 = stays[i]
        _k1, d_lat, d_lon, _day1, _t1 = stays[i + 1]
        hour = int(t0 // 3600) % 24 if np.isfinite(t0) else None
        trips.append(
            {
                "user_id": user_id,
                "method": method,
                "o_lat": o_lat,
                "o_lon": o_lon,
                "d_lat": d_lat,
                "d_lon": d_lon,
                "hour": hour,
                "day_date": day0,
            }
        )
    return trips


def od_trips_from_competitor_csv(
    path: Path,
    *,
    method: str,
    round_decimals: int,
    max_users: Optional[int],
) -> Tuple[List[OdTrip], int]:
    """Competitors: OD only on consecutive stay location changes."""
    if method == "urban_epr":
        df = _read_urban_epr_frame(path)
        key_fn: LocationKeyFn = _location_keys_urban_epr
        key_decimals = round_decimals
    elif method == "smolak":
        df = _read_smolak_frame(path)
        key_fn = _location_keys_smolak
        has_cells = {"cell_x", "cell_y"}.issubset(df.columns)
        key_decimals = round_decimals if has_cells else 2
    else:
        raise ValueError(f"Unknown competitor method: {method!r}")

    user_ids = sorted(df["trajectory_id"].dropna().unique().tolist(), key=str)
    if max_users is not None:
        user_ids = user_ids[:max_users]

    trips: List[OdTrip] = []
    for uid in user_ids:
        frame = df[df["trajectory_id"] == uid].sort_values(["day_date", "time"])
        keys = key_fn(frame, key_decimals)
        trips.extend(
            _merged_stay_ods_for_user(frame, keys, user_id=uid, method=method)
        )
    return trips, len(user_ids)


def _snap_trips_to_nodes(
    G,
    trips: Sequence[OdTrip],
) -> Tuple[List[Tuple[int, int]], List[Optional[int]], Counter]:
    """Map OD lat/lon to nearest graph nodes. Returns node pairs + hours + fail reasons."""
    import osmnx as ox

    fail_reasons: Counter = Counter()
    node_pairs: List[Tuple[int, int]] = []
    hours: List[Optional[int]] = []

    o_lons = np.asarray([t["o_lon"] for t in trips], dtype=float)
    o_lats = np.asarray([t["o_lat"] for t in trips], dtype=float)
    d_lons = np.asarray([t["d_lon"] for t in trips], dtype=float)
    d_lats = np.asarray([t["d_lat"] for t in trips], dtype=float)

    try:
        o_nodes = ox.distance.nearest_nodes(G, o_lons, o_lats)
        d_nodes = ox.distance.nearest_nodes(G, d_lons, d_lats)
    except Exception as exc:  # noqa: BLE001
        # Fallback: per-trip (slower).
        fail_reasons["nearest_nodes_batch_error"] += 1
        o_nodes = []
        d_nodes = []
        for lon, lat in zip(o_lons, o_lats):
            try:
                o_nodes.append(ox.distance.nearest_nodes(G, float(lon), float(lat)))
            except Exception:
                o_nodes.append(None)
                fail_reasons["origin_snap_failed"] += 1
        for lon, lat in zip(d_lons, d_lats):
            try:
                d_nodes.append(ox.distance.nearest_nodes(G, float(lon), float(lat)))
            except Exception:
                d_nodes.append(None)
                fail_reasons["dest_snap_failed"] += 1
        # annotate batch error detail once
        fail_reasons[f"nearest_nodes_batch_error:{type(exc).__name__}"] += 0

    for i, trip in enumerate(trips):
        o = int(o_nodes[i]) if o_nodes[i] is not None else None
        d = int(d_nodes[i]) if d_nodes[i] is not None else None
        if o is None or d is None:
            fail_reasons["snap_failed"] += 1
            node_pairs.append((-1, -1))
            hours.append(trip.get("hour"))
            continue
        if o not in G or d not in G:
            fail_reasons["node_missing_from_graph"] += 1
            node_pairs.append((-1, -1))
            hours.append(trip.get("hour"))
            continue
        node_pairs.append((o, d))
        hours.append(trip.get("hour"))
    return node_pairs, hours, fail_reasons


def _path_to_edges(G, path: Sequence[int]) -> List[EdgeId]:
    edges: List[EdgeId] = []
    for u, v in zip(path[:-1], path[1:]):
        key = _parallel_edge_key(G, u, v)
        edges.append((int(u), int(v), key))
    return edges


def route_and_count_edges(
    G,
    trips: Sequence[OdTrip],
) -> Tuple[Counter, Counter, Dict[str, int], Counter]:
    """Route OD trips; return edge counts, hourly edge counts, stats, fail reasons."""
    if not trips:
        return Counter(), Counter(), {
            "n_trips": 0,
            "n_routed": 0,
            "n_failed": 0,
            "n_same_node": 0,
            "n_unique_od_nodes": 0,
            "n_edges_touched": 0,
            "total_edge_traversals": 0,
        }, Counter()

    node_pairs, hours, fail_reasons = _snap_trips_to_nodes(G, trips)
    valid_ods: List[Tuple[int, int]] = []
    for o, d in node_pairs:
        if o < 0 or d < 0:
            continue
        if o == d:
            continue
        valid_ods.append((o, d))

    if not HAS_SCIPY:
        raise RuntimeError(
            "scipy is required for TD routing (HAS_SCIPY=False). "
            "Install scipy in the venv; do not fall back to NetworkX."
        )

    unique_ods = list({(o, d) for o, d in valid_ods})
    reset_sssp_stats()
    routes = precompute_routes_by_origin(G, unique_ods) if unique_ods else {}
    n_sssp = int(get_sssp_computations_count())

    edge_counts: Counter = Counter()
    hourly_counts: Counter = Counter()  # (hour, edge_id) -> count
    n_routed = 0
    n_failed = 0
    n_same_node = 0

    for (o, d), hour in zip(node_pairs, hours):
        if o < 0 or d < 0:
            n_failed += 1
            continue
        if o == d:
            n_same_node += 1
            n_routed += 1
            continue
        path = routes.get((o, d))
        if not path or len(path) < 2:
            n_failed += 1
            fail_reasons["no_shortest_path"] += 1
            continue
        edges = _path_to_edges(G, path)
        if not edges:
            n_same_node += 1
            n_routed += 1
            continue
        n_routed += 1
        edge_counts.update(edges)
        if hour is not None:
            for e in edges:
                hourly_counts[(int(hour), e)] += 1

    stats = {
        "n_trips": len(trips),
        "n_routed": n_routed,
        "n_failed": n_failed,
        "n_same_node": n_same_node,
        "n_unique_od_nodes": len(unique_ods),
        "n_edges_touched": len(edge_counts),
        "total_edge_traversals": int(sum(edge_counts.values())),
        "routing_backend": "scipy_csgraph_dijkstra_travel_time",
        "n_scipy_sssp": n_sssp,
        "has_scipy": True,
    }
    return edge_counts, hourly_counts, stats, fail_reasons


def _edge_id_str(e: EdgeId) -> str:
    return f"{e[0]}_{e[1]}_{e[2]}"


def counts_to_frame(counts: Counter) -> pd.DataFrame:
    if not counts:
        return pd.DataFrame(columns=["u", "v", "key", "edge_id", "count", "probability"])
    total = float(sum(counts.values()))
    rows = []
    for (u, v, key), c in counts.most_common():
        rows.append(
            {
                "u": int(u),
                "v": int(v),
                "key": key,
                "edge_id": _edge_id_str((u, v, key)),
                "count": int(c),
                "probability": float(c) / total if total > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def hourly_counts_to_frame(hourly: Counter) -> pd.DataFrame:
    if not hourly:
        return pd.DataFrame(
            columns=["hour", "u", "v", "key", "edge_id", "count", "probability"]
        )
    by_hour: Dict[int, Counter] = defaultdict(Counter)
    for (hour, edge), c in hourly.items():
        by_hour[int(hour)][edge] += int(c)
    rows = []
    for hour, counts in sorted(by_hour.items()):
        total = float(sum(counts.values()))
        for (u, v, key), c in counts.most_common():
            rows.append(
                {
                    "hour": hour,
                    "u": int(u),
                    "v": int(v),
                    "key": key,
                    "edge_id": _edge_id_str((u, v, key)),
                    "count": int(c),
                    "probability": float(c) / total if total > 0 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def jsd_edge_distributions(method_counts: Counter, real_counts: Counter) -> float:
    keys = sorted(set(method_counts) | set(real_counts), key=lambda e: (e[0], e[1], str(e[2])))
    if not keys:
        return float("nan")
    a = np.asarray([method_counts.get(k, 0) for k in keys], dtype=float)
    b = np.asarray([real_counts.get(k, 0) for k in keys], dtype=float)
    return jsd_from_histograms(a, b)


def mean_hourly_jsd(method_hourly: Counter, real_hourly: Counter) -> float:
    method_by: Dict[int, Counter] = defaultdict(Counter)
    real_by: Dict[int, Counter] = defaultdict(Counter)
    for (hour, edge), c in method_hourly.items():
        method_by[int(hour)][edge] += int(c)
    for (hour, edge), c in real_hourly.items():
        real_by[int(hour)][edge] += int(c)
    hours = sorted(set(method_by) | set(real_by))
    vals = []
    for h in hours:
        vals.append(jsd_edge_distributions(method_by.get(h, Counter()), real_by.get(h, Counter())))
    finite = [v for v in vals if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def discover_city_inputs(
    run_root: Path,
    city: str,
    *,
    methods: Sequence[str],
) -> Dict[str, Any]:
    datasets, cfg_path, raw = _load_datasets_safe(run_root)
    info: Dict[str, Any] = {
        "city": city,
        "config_path": str(cfg_path) if cfg_path else None,
        "methods": {},
    }
    traj_dir = _trajectories_dir(run_root, city, city)
    info["methods"]["imn"] = {
        "required": "imn" in methods,
        "path": str(traj_dir),
        "exists": traj_dir.is_dir(),
        "n_files": len(list(traj_dir.glob("user_*_*_trajectory.csv"))) if traj_dir.is_dir() else 0,
    }
    try:
        real_imn = _resolve_real_imn(city, datasets, cfg_path or (run_root / "resolved_config.yaml"))
        info["methods"]["real"] = {
            "required": "real" in methods,
            "path": str(real_imn),
            "exists": real_imn.is_file(),
        }
    except FileNotFoundError as exc:
        info["methods"]["real"] = {
            "required": "real" in methods,
            "path": None,
            "exists": False,
            "error": str(exc),
        }
    try:
        epr, smolak = _competitor_csvs(run_root, city)
        info["methods"]["urban_epr"] = {
            "required": "urban_epr" in methods,
            "path": str(epr),
            "exists": epr.is_file(),
        }
        info["methods"]["smolak"] = {
            "required": "smolak" in methods,
            "path": str(smolak),
            "exists": smolak.is_file(),
        }
    except (FileNotFoundError, FileExistsError) as exc:
        info["methods"]["urban_epr"] = {
            "required": "urban_epr" in methods,
            "exists": False,
            "error": str(exc),
        }
        info["methods"]["smolak"] = {
            "required": "smolak" in methods,
            "exists": False,
            "error": str(exc),
        }
    info["run_seed"] = None
    try:
        info["run_seed"] = run_seed_from_config(raw)
    except CohortResolutionError:
        pass
    return info


def _load_datasets_safe(run_root: Path) -> Tuple[Dict[str, Dict], Optional[Path], Dict[str, Any]]:
    try:
        raw, cfg_path = load_run_config(run_root)
        return raw.get("datasets") or {}, cfg_path, raw
    except CohortResolutionError:
        return {}, None, {}


def process_city(
    *,
    run_root: Path,
    city: str,
    methods: Sequence[str],
    data_dir: Path,
    out_root: Path,
    max_users: Optional[int],
    round_decimals: int,
    dry_run: bool,
) -> Dict[str, Any]:
    t_city0 = time.perf_counter()
    coverage = discover_city_inputs(run_root, city, methods=methods)
    graphml_path_str = None
    G = None
    graph_load_s = 0.0

    # Resolve graph path even in dry-run.
    try:
        graphml_path, _meta, _bbox, bbox_fp = _graph_cache_paths(str(data_dir), city)
        graphml_path_str = str(graphml_path)
        graph_exists = Path(graphml_path).is_file()
    except Exception as exc:  # noqa: BLE001
        graph_exists = False
        bbox_fp = None
        coverage["graph_error"] = str(exc)

    city_report: Dict[str, Any] = {
        "city": city,
        "graph_path": graphml_path_str,
        "graph_exists": graph_exists,
        "bbox_fingerprint": bbox_fp,
        "speed_correction_factor": SPEED_CORRECTION_FACTOR,
        "policy": POLICY_NOTES,
        "coverage": coverage,
        "methods": {},
        "dry_run": dry_run,
    }

    if not graph_exists:
        city_report["error"] = f"Missing graph cache: {graphml_path_str}"
        return city_report

    if dry_run:
        # Do not load the MultiDiGraph or route — path check is enough.
        city_report["graph_path"] = graphml_path_str
        city_report["graph_load_s"] = 0.0
        G = None
        graphml = Path(graphml_path_str)
    else:
        t0 = time.perf_counter()
        G, graphml = load_city_drive_graph(data_dir, city)
        clear_graph_index_cache()
        graph_load_s = time.perf_counter() - t0
        city_report["graph_path"] = str(graphml)
        city_report["graph_nodes"] = int(G.number_of_nodes())
        city_report["graph_edges"] = int(G.number_of_edges())
        city_report["graph_load_s"] = graph_load_s

    datasets, cfg_path, raw = _load_datasets_safe(run_root)
    run_seed = coverage.get("run_seed")
    if run_seed is None:
        run_seed = run_seed_from_config(raw)

    traj_dir = _trajectories_dir(run_root, city, city)
    real_imn = _resolve_real_imn(city, datasets, cfg_path or (run_root / "resolved_config.yaml"))
    epr_csv, smolak_csv = _competitor_csvs(run_root, city)

    cohort = resolve_trajectory_real_reference(
        source_city=city,
        target_city=city,
        generated_trajectories_dir=traj_dir,
        real_imn_file=real_imn,
        run_seed=int(run_seed),
        max_users=max_users,
    )

    # Load real IMN once for this city.
    real_imns = read_imn(real_imn)

    method_results: Dict[str, Dict[str, Any]] = {}
    edge_counts_by_method: Dict[str, Counter] = {}
    hourly_by_method: Dict[str, Counter] = {}

    for method in methods:
        t_m0 = time.perf_counter()
        method_out: Dict[str, Any] = {"method": method, "city": city}
        try:
            if method == "imn":
                trips, n_users = od_trips_from_imn_generated(
                    traj_dir, user_ids=cohort.generated_user_ids
                )
                method_out["source_path"] = str(traj_dir)
                method_out["od_rule"] = POLICY_NOTES["imn_od_rule"]
            elif method == "real":
                trips, n_users = od_trips_from_real_imn(
                    real_imn,
                    city=city,
                    cohort_user_ids=cohort.real_cohort_user_ids,
                    imns_cache=real_imns,
                )
                method_out["source_path"] = str(real_imn)
                method_out["od_rule"] = POLICY_NOTES["real_od_rule"]
            elif method == "urban_epr":
                trips, n_users = od_trips_from_competitor_csv(
                    epr_csv,
                    method="urban_epr",
                    round_decimals=round_decimals,
                    max_users=max_users,
                )
                method_out["source_path"] = str(epr_csv)
                method_out["od_rule"] = POLICY_NOTES["competitor_od_rule"]
            elif method == "smolak":
                trips, n_users = od_trips_from_competitor_csv(
                    smolak_csv,
                    method="smolak",
                    round_decimals=round_decimals,
                    max_users=max_users,
                )
                method_out["source_path"] = str(smolak_csv)
                method_out["od_rule"] = POLICY_NOTES["competitor_od_rule"]
            else:
                raise ValueError(f"Unknown method {method!r}")

            method_out["n_users"] = n_users
            method_out["n_trips"] = len(trips)
            method_out["routing"] = POLICY_NOTES["routing"]
            method_out["imn_used_native_paths"] = False

            if dry_run:
                # Lightweight check only: trip inventory + paths; no SP routing.
                method_out["n_routed"] = None
                method_out["n_failed"] = None
                method_out["n_same_node"] = None
                method_out["n_edges_touched"] = None
                method_out["total_edge_traversals"] = None
                method_out["n_scipy_sssp"] = None
                method_out["routing_backend"] = None
                method_out["fail_reasons"] = {}
                method_out["dry_run_note"] = (
                    "Routing skipped in --dry-run; reports trip counts and coverage only."
                )
                method_out["elapsed_s"] = time.perf_counter() - t_m0
            else:
                edge_counts, hourly_counts, stats, fail_reasons = route_and_count_edges(
                    G, trips
                )
                method_out.update(stats)
                method_out["fail_reasons"] = dict(fail_reasons)
                method_out["elapsed_s"] = time.perf_counter() - t_m0

                edge_counts_by_method[method] = edge_counts
                hourly_by_method[method] = hourly_counts

                cell_dir = out_root / city / method
                cell_dir.mkdir(parents=True, exist_ok=True)
                counts_to_frame(edge_counts).to_csv(cell_dir / "edge_counts.csv", index=False)
                hourly_counts_to_frame(hourly_counts).to_csv(
                    cell_dir / "edge_counts_hourly.csv", index=False
                )
                meta = {
                    **method_out,
                    "graph_path": str(graphml),
                    "policy": POLICY_NOTES,
                    "cohort": {
                        "generated_user_count": cohort.generated_user_count,
                        "real_cohort_user_count": cohort.selected_real_user_count,
                        "evaluation_mode": cohort.evaluation_mode,
                    },
                }
                (cell_dir / "metadata.json").write_text(
                    json.dumps(meta, indent=2, default=str), encoding="utf-8"
                )
        except Exception as exc:  # noqa: BLE001
            method_out["error"] = f"{type(exc).__name__}: {exc}"
            method_out["elapsed_s"] = time.perf_counter() - t_m0

        method_results[method] = method_out
        print(
            f"  [{city}/{method}] trips={method_out.get('n_trips')} "
            f"routed={method_out.get('n_routed')} failed={method_out.get('n_failed')} "
            f"same_node={method_out.get('n_same_node')} "
            f"edges={method_out.get('n_edges_touched')} "
            f"sssp={method_out.get('n_scipy_sssp')} "
            f"({method_out.get('elapsed_s', 0):.1f}s)"
            + (
                f" fails={method_out.get('fail_reasons')}"
                if method_out.get("fail_reasons")
                else ""
            )
            + (f" ERROR={method_out['error']}" if "error" in method_out else ""),
            flush=True,
        )

    # Comparisons vs real (full compute only)
    comparison_rows: List[Dict[str, Any]] = []
    if not dry_run:
        real_counts = edge_counts_by_method.get("real", Counter())
        real_hourly = hourly_by_method.get("real", Counter())
        for method, mres in method_results.items():
            if "error" in mres:
                comparison_rows.append(
                    {
                        "city": city,
                        "method": method,
                        "jsd_vs_real": None,
                        "mean_hourly_jsd_vs_real": None,
                        "error": mres["error"],
                    }
                )
                continue
            jsd = (
                float("nan")
                if method == "real"
                else jsd_edge_distributions(
                    edge_counts_by_method.get(method, Counter()), real_counts
                )
            )
            h_jsd = (
                float("nan")
                if method == "real"
                else mean_hourly_jsd(
                    hourly_by_method.get(method, Counter()), real_hourly
                )
            )
            row = {
                "city": city,
                "method": method,
                "jsd_vs_real": jsd,
                "mean_hourly_jsd_vs_real": h_jsd,
                "n_trips": mres.get("n_trips"),
                "n_routed": mres.get("n_routed"),
                "n_failed": mres.get("n_failed"),
                "n_same_node": mres.get("n_same_node"),
                "n_users": mres.get("n_users"),
                "n_edges_touched": mres.get("n_edges_touched"),
                "total_edge_traversals": mres.get("total_edge_traversals"),
                "graph_path": str(graphml),
            }
            comparison_rows.append(row)
            method_results[method]["jsd_vs_real"] = jsd
            method_results[method]["mean_hourly_jsd_vs_real"] = h_jsd

    city_report["methods"] = method_results
    city_report["comparison"] = comparison_rows
    city_report["elapsed_s"] = time.perf_counter() - t_city0

    if not dry_run:
        city_dir = out_root / city
        city_dir.mkdir(parents=True, exist_ok=True)
        (city_dir / "td_summary.json").write_text(
            json.dumps(
                {
                    "city": city,
                    "graph_path": str(graphml),
                    "policy": POLICY_NOTES,
                    "methods": method_results,
                    "comparison": comparison_rows,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        pd.DataFrame(comparison_rows).to_csv(city_dir / "td_comparison.csv", index=False)
    # Free graph index between cities
    if G is not None:
        clear_graph_index_cache()
        del G
    return city_report


def process_imn_transfer(
    *,
    run_root: Path,
    source: str,
    target: str,
    data_dir: Path,
    out_root: Path,
    max_users: Optional[int],
    dry_run: bool,
    traj_dir: Optional[Path] = None,
    method_key: Optional[str] = None,
    experiment: str = "exp2",
) -> Dict[str, Any]:
    """IMN-only OD→SP road-load on the *target* city drive graph.

    Used for Exp2 single-source transfers and Exp3 multi-source mixes.
    """
    t0 = time.perf_counter()
    method_key = method_key or f"imn_from_{source}"
    traj_dir = traj_dir or _trajectories_dir(run_root, source, target)
    report: Dict[str, Any] = {
        "city": target,
        "source": source,
        "target": target,
        "experiment": experiment,
        "methods": {},
        "dry_run": dry_run,
        "transfer": True,
    }
    if not traj_dir.is_dir():
        report["error"] = f"Missing {experiment} trajectories: {traj_dir}"
        report["methods"][method_key] = {"error": report["error"]}
        return report

    graphml_path, _meta, _bbox, bbox_fp = _graph_cache_paths(str(data_dir), target)
    report["graph_path"] = graphml_path
    report["bbox_fingerprint"] = bbox_fp
    if not Path(graphml_path).is_file():
        report["error"] = f"Missing graph: {graphml_path}"
        report["methods"][method_key] = {"error": report["error"]}
        return report

    # Cohort = generated users in this transfer/mix cell (capped).
    from src.metrics.imn_cloning_cohort import (
        apply_max_users_limit,
        discover_cohort_from_trajectory_dir,
    )

    gen_ids_full = discover_cohort_from_trajectory_dir(traj_dir)
    gen_ids, _n_before, n_after = apply_max_users_limit(gen_ids_full, max_users)
    if n_after == 0:
        report["error"] = f"No users under {traj_dir}"
        report["methods"][method_key] = {"error": report["error"]}
        return report

    trips, n_users = od_trips_from_imn_generated(traj_dir, user_ids=gen_ids)
    method_out: Dict[str, Any] = {
        "method": method_key,
        "city": target,
        "source_city": source,
        "experiment": experiment,
        "source_path": str(traj_dir),
        "od_rule": POLICY_NOTES["imn_od_rule"],
        "n_users": n_users,
        "n_trips": len(trips),
        "imn_used_native_paths": False,
        "routing": POLICY_NOTES["routing"],
    }

    if dry_run:
        method_out["dry_run_note"] = "Routing skipped in --dry-run"
        method_out["elapsed_s"] = time.perf_counter() - t0
        report["methods"][method_key] = method_out
        print(
            f"  [{target}/{method_key}] trips={len(trips)} users={n_users} (dry-run)",
            flush=True,
        )
        return report

    G, graphml = load_city_drive_graph(data_dir, target)
    clear_graph_index_cache()
    report["graph_path"] = str(graphml)
    report["graph_nodes"] = int(G.number_of_nodes())
    report["graph_edges"] = int(G.number_of_edges())

    edge_counts, hourly_counts, stats, fail_reasons = route_and_count_edges(G, trips)
    method_out.update(stats)
    method_out["fail_reasons"] = dict(fail_reasons)
    method_out["elapsed_s"] = time.perf_counter() - t0

    cell_dir = out_root / target / method_key
    cell_dir.mkdir(parents=True, exist_ok=True)
    counts_to_frame(edge_counts).to_csv(cell_dir / "edge_counts.csv", index=False)
    hourly_counts_to_frame(hourly_counts).to_csv(
        cell_dir / "edge_counts_hourly.csv", index=False
    )
    (cell_dir / "metadata.json").write_text(
        json.dumps(
            {**method_out, "graph_path": str(graphml), "policy": POLICY_NOTES},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    report["methods"][method_key] = method_out
    report["elapsed_s"] = time.perf_counter() - t0
    print(
        f"  [{target}/{method_key}] trips={method_out.get('n_trips')} "
        f"routed={method_out.get('n_routed')} failed={method_out.get('n_failed')} "
        f"edges={method_out.get('n_edges_touched')} sssp={method_out.get('n_scipy_sssp')} "
        f"({method_out.get('elapsed_s', 0):.1f}s)"
        + (f" fails={fail_reasons}" if fail_reasons else ""),
        flush=True,
    )
    clear_graph_index_cache()
    del G
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Compute OD-assigned road-load (TD) for one generation run."
    )
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument(
        "--cities",
        type=str,
        default=",".join(FINAL_THREE),
        help="Comma-separated target cities (Exp1 diagonal).",
    )
    p.add_argument(
        "--methods",
        type=str,
        default="imn,real,urban_epr,smolak",
    )
    p.add_argument(
        "--output-root",
        type=str,
        default="road_load_td",
        help="Directory name under run-root (not overwritten outside this folder).",
    )
    p.add_argument("--data-dir", type=Path, default=None, help="OSM graph cache dir")
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--round-decimals", type=int, default=5)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Lightweight coverage check only: resolve graphs/paths and count OD trips; "
            "do NOT run shortest-path routing or write edge CSVs."
        ),
    )
    p.add_argument(
        "--exp2-cells",
        type=str,
        default="",
        help=(
            "Comma-separated Exp2 cells source__target (e.g. milan__zurich). "
            "Computes IMN-only OD→SP road-load on the *target* graph; writes "
            "under <output-root>/<target>/imn_from_<source>/."
        ),
    )
    p.add_argument(
        "--exp2-only",
        action="store_true",
        help="Skip Exp1 diagonal; only process --exp2-cells.",
    )
    p.add_argument(
        "--exp3-only",
        action="store_true",
        help=(
            "Skip Exp1/Exp2; process Exp3 multi-source mixes under "
            "exp3_multi_source/ (IMN-only OD→SP on each mix target graph). "
            "Writes <output-root>/<target>/imn_exp3/."
        ),
    )
    args = p.parse_args(argv)

    run_root = args.run_root.resolve()
    if not run_root.is_dir():
        print(f"ERROR: run-root not found: {run_root}", file=sys.stderr)
        return 2
    from src.config.runtime_config import apply_run_runtime_config

    apply_run_runtime_config(run_root)

    cities = _parse_csv_list(args.cities)
    methods = _parse_csv_list(args.methods)
    exp2_cells = _parse_csv_list(args.exp2_cells)
    data_dir = (args.data_dir or _default_data_dir()).resolve()
    out_root = (run_root / args.output_root).resolve()
    if not HAS_SCIPY:
        print(
            "ERROR: scipy is required (HAS_SCIPY=False). Aborting; no NetworkX fallback.",
            file=sys.stderr,
        )
        return 2

    if args.exp2_only and args.exp3_only:
        print("ERROR: choose at most one of --exp2-only / --exp3-only", file=sys.stderr)
        return 2
    if args.exp2_only and not exp2_cells:
        print("ERROR: --exp2-only requires --exp2-cells", file=sys.stderr)
        return 2

    exp3_cells = []
    if args.exp3_only:
        from scripts.exp3_cells import discover_exp3_cells

        exp3_cells = discover_exp3_cells(run_root)
        if not exp3_cells:
            print(
                f"ERROR: --exp3-only but no Exp3 mixes under {run_root}/exp3_multi_source",
                file=sys.stderr,
            )
            return 2

    print("=" * 72, flush=True)
    print("OD-assigned road-load (TD)", flush=True)
    print(f"  run_root   = {run_root}", flush=True)
    print(f"  data_dir   = {data_dir}", flush=True)
    print(f"  output     = {out_root}", flush=True)
    print(f"  cities     = {cities}", flush=True)
    print(f"  methods    = {methods}", flush=True)
    print(f"  exp2_cells = {exp2_cells}", flush=True)
    print(f"  exp2_only  = {args.exp2_only}", flush=True)
    print(f"  exp3_only  = {args.exp3_only}", flush=True)
    if args.exp3_only:
        print(
            f"  exp3_mixes = {[c.mix_id for c in exp3_cells]}",
            flush=True,
        )
    print(f"  max_users  = {args.max_users}", flush=True)
    print(f"  dry_run    = {args.dry_run}", flush=True)
    print(f"  routing    = scipy csgraph.dijkstra (travel_time SSSP)", flush=True)
    print(f"  HAS_SCIPY  = {HAS_SCIPY}", flush=True)
    print(f"  policy     = {POLICY_NOTES['label']}", flush=True)
    print("=" * 72, flush=True)

    reports: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    run_exp1 = (not args.exp2_only) and (not args.exp3_only) and bool(cities)

    if run_exp1:
        for city in cities:
            print(f"\n=== city={city} (Exp1) ===", flush=True)
            report = process_city(
                run_root=run_root,
                city=city,
                methods=methods,
                data_dir=data_dir,
                out_root=out_root,
                max_users=args.max_users,
                round_decimals=args.round_decimals,
                dry_run=args.dry_run,
            )
            reports.append(report)

    if not args.exp3_only:
        for cell in exp2_cells:
            if "__" not in cell:
                print(
                    f"ERROR: bad --exp2-cells entry {cell!r}; expected source__target",
                    flush=True,
                )
                return 2
            source, target = cell.split("__", 1)
            source, target = source.strip(), target.strip()
            print(f"\n=== Exp2 IMN transfer {source} → {target} ===", flush=True)
            reports.append(
                process_imn_transfer(
                    run_root=run_root,
                    source=source,
                    target=target,
                    data_dir=data_dir,
                    out_root=out_root,
                    max_users=args.max_users,
                    dry_run=args.dry_run,
                    experiment="exp2",
                )
            )

    for cell in exp3_cells:
        print(
            f"\n=== Exp3 IMN multi-source {cell.mix_id} → {cell.target_city} ===",
            flush=True,
        )
        reports.append(
            process_imn_transfer(
                run_root=run_root,
                source=cell.mix_id,
                target=cell.target_city,
                data_dir=data_dir,
                out_root=out_root,
                max_users=args.max_users,
                dry_run=args.dry_run,
                traj_dir=cell.traj_dir,
                method_key="imn_exp3",
                experiment="exp3",
            )
        )

    summary = {
        "run_root": str(run_root),
        "data_dir": str(data_dir),
        "output_root": str(out_root),
        "cities": list(cities),
        "methods": list(methods),
        "max_users": args.max_users,
        "dry_run": args.dry_run,
        "exp3_only": bool(args.exp3_only),
        "exp3_mixes": [c.mix_id for c in exp3_cells],
        "policy": POLICY_NOTES,
        "elapsed_s": time.perf_counter() - t0,
        "cities_reports": reports,
    }

    out_root.mkdir(parents=True, exist_ok=True)
    if args.exp3_only:
        report_name = "exp3_dry_run_report.json" if args.dry_run else "exp3_transfer_summary.json"
        fail_name = "exp3_dry_fail_report.json" if args.dry_run else "exp3_fail_report.json"
        fail_csv = "exp3_fail_report.csv"
    elif args.exp2_only:
        report_name = "exp2_dry_run_report.json" if args.dry_run else "exp2_transfer_summary.json"
        fail_name = "exp2_dry_fail_report.json" if args.dry_run else "exp2_fail_report.json"
        fail_csv = "exp2_fail_report.csv"
    else:
        report_name = "dry_run_report.json" if args.dry_run else "run_summary.json"
        fail_name = "dry_fail_report.json" if args.dry_run else "fail_report.json"
        fail_csv = "fail_report.csv"
    report_path = out_root / report_name
    report_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Compact coverage table to stdout
    print("\n=== COVERAGE / COUNTS ===", flush=True)
    print(
        f"{'city':<14} {'method':<10} {'trips':>8} {'routed':>8} {'failed':>8} "
        f"{'same':>6} {'edges':>8} {'sssp':>8} graph",
        flush=True,
    )
    fail_rows: List[Dict[str, Any]] = []
    for rep in reports:
        g = rep.get("graph_path") or "?"
        g_short = Path(g).name if g else "?"
        for method, mres in (rep.get("methods") or {}).items():
            print(
                f"{rep['city']:<14} {method:<10} "
                f"{mres.get('n_trips', '-'):>8} "
                f"{mres.get('n_routed', '-'):>8} "
                f"{mres.get('n_failed', '-'):>8} "
                f"{mres.get('n_same_node', '-'):>6} "
                f"{mres.get('n_edges_touched', '-'):>8} "
                f"{mres.get('n_scipy_sssp', '-'):>8} "
                f"{g_short}"
                + (f" ERR={mres.get('error')}" if mres.get("error") else ""),
                flush=True,
            )
            n_trips = int(mres.get("n_trips") or 0)
            n_failed = int(mres.get("n_failed") or 0)
            fail_rows.append(
                {
                    "city": rep["city"],
                    "method": method,
                    "graph_path": g,
                    "routing_backend": mres.get("routing_backend"),
                    "n_scipy_sssp": mres.get("n_scipy_sssp"),
                    "n_trips": n_trips,
                    "n_routed": mres.get("n_routed"),
                    "n_failed": n_failed,
                    "fail_rate": (float(n_failed) / n_trips) if n_trips else None,
                    "n_same_node": mres.get("n_same_node"),
                    "fail_reasons": mres.get("fail_reasons"),
                    "jsd_vs_real": mres.get("jsd_vs_real"),
                    "error": mres.get("error"),
                }
            )
        if rep.get("error"):
            print(f"{rep['city']:<14} {'(city)':<10} ERROR {rep['error']}", flush=True)

    fail_path = out_root / fail_name
    fail_path.write_text(json.dumps(fail_rows, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(fail_rows).to_csv(out_root / fail_csv, index=False)

    print("\n=== FAIL SUMMARY ===", flush=True)
    for row in fail_rows:
        rate = row["fail_rate"]
        rate_s = f"{100.0 * rate:.2f}%" if rate is not None else "n/a"
        print(
            f"  {row['city']}/{row['method']}: failed={row['n_failed']}/{row['n_trips']} "
            f"({rate_s}) reasons={row['fail_reasons']}"
            + (f" ERROR={row['error']}" if row.get("error") else ""),
            flush=True,
        )

    print(f"\nWrote {report_path}", flush=True)
    print(f"Wrote {fail_path}", flush=True)
    print(f"Total elapsed: {summary['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
