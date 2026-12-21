from typing import Dict, Tuple, Any, Optional, List, Union
import hashlib
import numpy as np
import osmnx as ox

from .route_artifact import OdCacheKey, RouteArtifact

# Travel-time shortest-path artifacts keyed by (origin_node, dest_node).
# Edge ``travel_time`` values are speed-corrected in resources.ensure_spatial_resources.
route_artifact_cache: Dict[OdCacheKey, Optional[RouteArtifact]] = {}

# Parallel-edge selection and routing both use corrected ``travel_time``.
EDGE_PICK_WEIGHT = "travel_time"


def user_id_to_seed(user_id: Union[int, str, float, None]) -> int:
    """Stable integer seed from numeric or string user ids (e.g. MOBIS alphanumeric uids)."""
    if user_id is None:
        return 0
    if isinstance(user_id, bool):
        return int(user_id)
    if isinstance(user_id, int):
        return abs(user_id) % (2**31)
    if isinstance(user_id, float):
        return int(abs(user_id)) % (2**31)
    s = str(user_id).strip()
    if s.lstrip("-").isdigit():
        return abs(int(s)) % (2**31)
    digest = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31)


def clear_route_caches() -> None:
    """Reset per-job route caches (diagnostics / tests)."""
    from .scipy_routing import reset_sssp_stats

    route_artifact_cache.clear()
    reset_sssp_stats()


def _parallel_edge_key(G, u: int, v: int, edge_pick_weight: str = EDGE_PICK_WEIGHT) -> Any:
    """Pick one parallel edge; production uses min corrected ``travel_time``."""
    return min(G[u][v].items(), key=lambda item: item[1][edge_pick_weight])[0]


def _materialize_route_artifact(
    G,
    route: List[int],
    edge_pick_weight: str = EDGE_PICK_WEIGHT,
    timing=None,
) -> RouteArtifact:
    """Materialize route hops using the same edge attribute as shortest-path routing."""
    import time as _time

    from src.synthetic.sim_timing import acc, inc

    t0 = _time.perf_counter()
    edge_travel_times: List[float] = []
    road_segments_osmid: List[Any] = []
    for u, v in zip(route[:-1], route[1:]):
        key = _parallel_edge_key(G, u, v, edge_pick_weight)
        data = G[u][v][key]
        edge_travel_times.append(float(data.get("travel_time", 0.0)))
        road_segments_osmid.append((u, v, key))
    gps_points = [(G.nodes[node]["y"], G.nodes[node]["x"]) for node in route]
    total = float(sum(edge_travel_times))
    if timing is not None:
        elapsed = _time.perf_counter() - t0
        acc(timing, "ct_materialize_edges_s", elapsed)
        acc(timing, "ct_route_to_gdf_s", elapsed)
        inc(timing, "ct_materialize_calls")
    return RouteArtifact(
        route_nodes=tuple(route),
        gps_points=tuple(gps_points),
        edge_travel_times=tuple(edge_travel_times),
        road_segments_osmid=tuple(road_segments_osmid),
        total_duration=total,
        is_same_node=False,
    )


def _same_node_artifact(G, node_id: int) -> RouteArtifact:
    """Same origin/destination: stationary 60s two-point GPS trace at one node."""
    lat, lon = G.nodes[node_id]["y"], G.nodes[node_id]["x"]
    return RouteArtifact(
        route_nodes=(node_id, node_id),
        gps_points=((lat, lon), (lat, lon)),
        edge_travel_times=(),
        road_segments_osmid=(),
        total_duration=60.0,
        is_same_node=True,
    )


def precompute_user_routes(
    G,
    od_pairs: List[Tuple[int, int]],
    timing: Optional[Dict[str, Any]] = None,
) -> int:
    """One SciPy SSSP per origin for all user OD pairs; fill route_artifact_cache."""
    import time as _time

    from src.synthetic.sim_timing import acc, inc
    from .scipy_routing import get_sssp_computations_count, precompute_routes_by_origin

    sssp_before = get_sssp_computations_count()
    t0 = _time.perf_counter()
    routes = precompute_routes_by_origin(G, od_pairs)
    for (_origin, _dest), route in routes.items():
        key: OdCacheKey = (_origin, _dest)
        if route is None:
            route_artifact_cache[key] = None
        else:
            route_artifact_cache[key] = _materialize_route_artifact(G, route)
    if timing is not None:
        elapsed = _time.perf_counter() - t0
        acc(timing, "ct_sssp_s", elapsed)
        acc(timing, "ct_dijkstra_s", elapsed)
        inc(timing, "ct_sssp_computations", get_sssp_computations_count() - sssp_before)
    return len(routes)


def _shortest_path_nodes(G, node_origin: int, node_destination: int) -> Optional[List[int]]:
    from .scipy_routing import shortest_path_nodes

    return shortest_path_nodes(G, node_origin, node_destination)


def resolve_route(
    G,
    node_origin: int,
    node_destination: int,
    use_cache: bool = True,
    timing=None,
) -> Optional[RouteArtifact]:
    """Travel-time shortest path + edge materialization, cached by (origin, dest)."""
    import time as _time

    from src.synthetic.sim_timing import acc, inc

    key: OdCacheKey = (node_origin, node_destination)

    if node_origin == node_destination:
        if timing is not None:
            inc(timing, "ct_same_node_calls")
        return _same_node_artifact(G, node_origin)

    if use_cache and key in route_artifact_cache:
        artifact = route_artifact_cache[key]
        if timing is not None:
            inc(timing, "ct_artifact_cache_hits")
            inc(timing, "ct_cache_hits")
        return artifact

    if timing is not None:
        inc(timing, "ct_artifact_cache_misses")
        inc(timing, "ct_cache_misses")

    t0 = _time.perf_counter()
    route = _shortest_path_nodes(G, node_origin, node_destination)
    if timing is not None:
        acc(timing, "ct_dijkstra_s", _time.perf_counter() - t0)

    if route is None:
        if use_cache:
            route_artifact_cache[key] = None
        return None

    artifact = _materialize_route_artifact(G, route, timing=timing)
    if timing is not None:
        inc(timing, "ct_route_nodes_total", len(route))

    if use_cache:
        route_artifact_cache[key] = artifact

    return artifact


def instantiate_trajectory(
    artifact: RouteArtifact,
    start_time: float,
    slow_factor: float = 1.0,
    timing=None,
) -> Tuple[Optional[List[Tuple[float, float, int]]], Optional[float], Optional[List[Any]]]:
    """Expand cached route geometry into integer GPS timestamps.

    ``slow_factor`` scales cumulative travel time at instantiation only (e.g. diagnostics).
    It is not part of the corrected edge-speed model in ``resources.py``; production uses 1.
    """
    import time as _time

    from src.synthetic.sim_timing import acc

    t0 = _time.perf_counter()
    trajectory, duration, segments = artifact.instantiate(start_time, slow_factor=slow_factor)
    if timing is not None:
        elapsed = _time.perf_counter() - t0
        acc(timing, "ct_instantiate_s", elapsed)
        acc(timing, "ct_build_gps_s", elapsed)
    return trajectory, duration, segments


def create_trajectory(
    G,
    node_origin,
    node_destination,
    start_time,
    slow_factor: float = 1.0,
    use_cache=True,
    timing=None,
):
    """Resolve travel-time shortest path (cached), then expand GPS timestamps.

    Routing always uses corrected graph ``travel_time`` (see ``resources.py``).
    ``slow_factor`` applies only when building timestamps; main pipeline uses 1.
    Same-node OD returns a 60s stationary two-point trace (see ``_same_node_artifact``).
    """
    from src.synthetic.sim_timing import acc, inc
    import time as _time

    if timing is not None:
        inc(timing, "ct_calls")

    if node_origin == node_destination:
        t0 = _time.perf_counter()
        artifact = resolve_route(G, node_origin, node_destination, use_cache=use_cache, timing=timing)
        out = instantiate_trajectory(artifact, start_time, slow_factor=slow_factor, timing=timing)
        if timing is not None:
            acc(timing, "ct_same_node_s", _time.perf_counter() - t0)
        return out

    artifact = resolve_route(G, node_origin, node_destination, use_cache=use_cache, timing=timing)
    if artifact is None:
        return None, None, None
    return instantiate_trajectory(artifact, start_time, slow_factor=slow_factor, timing=timing)


def validate_edge_lookup_vs_route_to_gdf(
    G,
    route: List[int],
    edge_pick_weight: str = EDGE_PICK_WEIGHT,
    rtol: float = 1e-6,
) -> Tuple[bool, str]:
    """Compare direct edge lookup artifact to ``ox.routing.route_to_gdf``.

    Default ``edge_pick_weight`` matches production (``travel_time``).
    Pass ``edge_pick_weight=\"length\"`` to compare against OSMnx length-based legacy behavior.
    """
    if len(route) < 2:
        return True, "ok"
    try:
        gdf = ox.routing.route_to_gdf(G, route, weight=edge_pick_weight)
        ref_times = list(gdf["travel_time"].values)
        ref_index = list(gdf[["osmid"]].index)
    except Exception as exc:
        return False, f"route_to_gdf failed: {exc}"
    artifact = _materialize_route_artifact(G, route, edge_pick_weight=edge_pick_weight)
    if len(ref_times) != len(artifact.edge_travel_times):
        return False, f"time len {len(ref_times)} vs {len(artifact.edge_travel_times)}"
    if not np.allclose(ref_times, artifact.edge_travel_times, rtol=rtol, atol=1e-6):
        return False, "travel_time mismatch"
    if list(artifact.road_segments_osmid) != ref_index:
        return False, "edge index mismatch"
    return True, "ok"


from .mapping_context import (
    TargetMappingContext,
    build_mapping_context,
    build_node_to_population_mapping,
    haversine_rad,
)


def map_imn_to_osm(
    imn,
    target_osm,
    n_trials=10,
    gdf_cumulative_p=None,
    activity_pools=None,
    random_seed=None,
    population_mix: float = 0.5,
    mapping_context: Optional[TargetMappingContext] = None,
    timing: Optional[Dict[str, Any]] = None,
    trace: Optional[Dict[str, Any]] = None,
    stop_before_loc_id: Any = None,
    urban_context_pair=None,
    urban_context_log=None,
    user_id: Any = None,
    source_city: Optional[str] = None,
    target_city: Optional[str] = None,
    mapping_strategy: str = "legacy",
):
    """
    Map IMN locations from source city to OSM nodes in target city.
    
    Uses activity-aware mapping to preserve both semantic meaning (activity types)
    and spatial structure (relative distances between locations).
    
    Args:
        imn: Individual Mobility Network with 'locations', 'home', 'work'
        target_osm: OSM graph of target city
        n_trials: Number of candidate samples per location
        gdf_cumulative_p: Population-weighted node sampling (fallback and for population weighting)
        activity_pools: Dict[activity_label -> List[osm_node_id]] for activity-aware sampling
        random_seed: Random seed for deterministic results
        population_mix: Mixing parameter for population-weighted sampling (0.0 = uniform, 1.0 = fully weighted)
                       Default 0.5 means 50% population-weighted, 50% uniform sampling
        urban_context_pair: Optional UrbanContextPair; when enabled, reranks geometry shortlist
        mapping_strategy: Named mapping strategy (default ``legacy`` production mapper).
            ``samp_all_k90`` is also production code under ``src.spatial.map_imn_strategies``.
            Other non-legacy names may dispatch to diagnose experimental mappers.
        
    Returns:
        (map_loc, rmse) where:
            map_loc: Dict[imn_location_id -> osm_node_id]
            rmse: Root mean square error of pairwise distance preservation (km)

    Optional ``timing`` keys (seconds): ``map_prep_s``, ``map_population_density_s``,
    ``map_candidate_sampling_s``, ``map_home_work_s``, ``map_remaining_s``,
    ``map_urban_context_s``, ``map_total_s``.
    """
    from .mapping_strategy import map_imn_to_osm_with_strategy

    return map_imn_to_osm_with_strategy(
        imn,
        target_osm,
        mapping_strategy=mapping_strategy,
        n_trials=n_trials,
        gdf_cumulative_p=gdf_cumulative_p,
        activity_pools=activity_pools,
        random_seed=random_seed,
        population_mix=population_mix,
        mapping_context=mapping_context,
        timing=timing,
        trace=trace,
        stop_before_loc_id=stop_before_loc_id,
        urban_context_pair=urban_context_pair,
        urban_context_log=urban_context_log,
        user_id=user_id,
        source_city=source_city,
        target_city=target_city,
    )
