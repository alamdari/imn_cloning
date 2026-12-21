"""
Local assignment for ``unknown`` stays during IMN→OSM mapping and spatial simulation.

``unknown`` is not a semantic activity class with a city-wide pool. It means a
nearby generic place: graph nodes within a local radius that lie near OSM POIs.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from src.spatial.activity_pools import DEFAULT_PROXIMITY_M

if TYPE_CHECKING:
    from src.spatial.mapping_context import TargetMappingContext

# Primary local radius: POI-proximity nodes near the spatial anchor.
UNKNOWN_LOCAL_RADIUS_M = max(DEFAULT_PROXIMITY_M * 2.5, 500.0)
# Wider local search on the same POI-proximity node set.
UNKNOWN_LOCAL_FALLBACK_RADIUS_M = max(DEFAULT_PROXIMITY_M * 7.5, 1500.0)
# Last resort: any graph nodes near anchor (still not city-wide).
UNKNOWN_EMERGENCY_RADIUS_M = max(DEFAULT_PROXIMITY_M * 15.0, 3000.0)

LogFn = Callable[[str], None]


def _default_log(message: str) -> None:
    print(message)


def _log_unknown_assignment(
    kind: str,
    *,
    log_fn: LogFn = _default_log,
    **details: Any,
) -> None:
    parts = [f"unknown assignment [{kind}]"]
    for key, value in details.items():
        parts.append(f"{key}={value}")
    log_fn("  " + " | ".join(parts))


def nearest_graph_node_to_coords(
    ctx: "TargetMappingContext",
    lon_deg: float,
    lat_deg: float,
) -> int:
    """Return the graph node nearest to ``(lon_deg, lat_deg)``."""
    from src.spatial.mapping_context import haversine_deg_scalar_to_nodes

    dists = haversine_deg_scalar_to_nodes(
        lon_deg, lat_deg, ctx.lon_rad, ctx.lat_rad
    )
    idx = int(np.argmin(dists))
    return int(ctx.idx_to_node[idx])


def filter_nodes_within_radius_m(
    ctx: "TargetMappingContext",
    anchor_node: int,
    candidate_nodes: Sequence[int] | np.ndarray,
    radius_m: float,
) -> List[int]:
    if candidate_nodes is None:
        return []
    if isinstance(candidate_nodes, np.ndarray):
        if candidate_nodes.size == 0:
            return []
        candidates = [int(n) for n in candidate_nodes.tolist()]
    elif not candidate_nodes:
        return []
    else:
        candidates = [int(n) for n in candidate_nodes]
    return ctx.filter_within_radius_m(anchor_node, candidates, radius_m)


def _query_poi_local_tier(
    ctx: "TargetMappingContext",
    anchor_node: int,
    local_radius_m: Optional[float],
) -> Tuple[List[int], str, float]:
    """POI-proximity nodes at primary radius, then widened fallback (indexed)."""
    primary_r = float(local_radius_m or UNKNOWN_LOCAL_RADIUS_M)
    local = ctx.query_poi_proximity_within_radius(anchor_node, primary_r)
    if local:
        return local, "unknown_local", primary_r
    fallback_r = float(UNKNOWN_LOCAL_FALLBACK_RADIUS_M)
    local = ctx.query_poi_proximity_within_radius(anchor_node, fallback_r)
    if local:
        return local, "unknown_local_fallback", fallback_r
    return [], "no_poi_local", primary_r


def _sample_from_nodes(
    nodes: Sequence[int],
    n: int,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    if not nodes:
        return []
    arr = np.asarray(nodes, dtype=np.int64)
    size = min(n, arr.size)
    replace = size > arr.size
    if rng is not None:
        pick = rng.choice(arr, size=size, replace=replace)
    else:
        pick = np.random.choice(arr, size=size, replace=replace)
    return [int(x) for x in pick]


def _population_local_sample(
    ctx: "TargetMappingContext",
    local_nodes: Sequence[int],
    n: int,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    """Population-weighted sample restricted to ``local_nodes``."""
    if not local_nodes:
        return []
    idx = np.array([ctx.node_to_idx[int(node)] for node in local_nodes], dtype=np.int64)
    dens = ctx.density_by_idx[idx]
    if float(dens.sum()) <= 0 or ctx.population_mix <= 0:
        return _sample_from_nodes(local_nodes, n, rng=rng)
    probs = dens / float(dens.sum())
    size = min(n, len(local_nodes))
    replace = size > len(local_nodes)
    if rng is not None:
        pick_idx = rng.choice(len(local_nodes), size=size, replace=replace, p=probs)
    else:
        pick_idx = np.random.choice(len(local_nodes), size=size, replace=replace, p=probs)
    return [int(local_nodes[i]) for i in pick_idx]


def assign_unknown_stay_node(
    ctx: "TargetMappingContext",
    anchor_node: int,
    *,
    n: int = 1,
    local_radius_m: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
    log_fn: LogFn = _default_log,
    log_details: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], str]:
    """
    Sample ``n`` target graph node(s) for an ``unknown`` stay near ``anchor_node``.

    Returns ``(nodes, assignment_kind)`` where ``assignment_kind`` is one of:
    ``unknown_local``, ``unknown_local_fallback``, ``unknown_emergency_fallback``.
    """
    details = dict(log_details or {})
    details.setdefault("anchor_node", anchor_node)
    local_poi, kind, radius_used = _query_poi_local_tier(
        ctx, anchor_node, local_radius_m
    )
    if local_poi:
        _log_unknown_assignment(
            kind,
            log_fn=log_fn,
            local_radius_m=radius_used,
            n_candidates=len(local_poi),
            **details,
        )
        return _sample_from_nodes(local_poi, n, rng=rng), kind

    emergency_local = filter_nodes_within_radius_m(
        ctx, anchor_node, ctx.nodes, UNKNOWN_EMERGENCY_RADIUS_M
    )
    if emergency_local:
        _log_unknown_assignment(
            "unknown_emergency_fallback",
            log_fn=log_fn,
            local_radius_m=UNKNOWN_EMERGENCY_RADIUS_M,
            n_candidates=len(emergency_local),
            reason="no_poi_nodes_within_local_radii",
            **details,
        )
        return _population_local_sample(ctx, emergency_local, n, rng=rng), (
            "unknown_emergency_fallback"
        )

    _log_unknown_assignment(
        "unknown_emergency_fallback",
        log_fn=log_fn,
        local_radius_m=0,
        n_candidates=1,
        reason="anchor_only_last_resort",
        **details,
    )
    return [int(anchor_node)], "unknown_emergency_fallback"


def build_unknown_mapping_candidates(
    ctx: "TargetMappingContext",
    anchor_node: int,
    *,
    n: int,
    local_radius_m: Optional[float] = None,
    log_details: Optional[Dict[str, Any]] = None,
    log_fn: LogFn = _default_log,
) -> Tuple[List[int], str]:
    """
    Build a candidate list for mapping an unknown IMN location.

    Local POI-proximity set is queried once (indexed); repeated samples are
    drawn from that fixed set. Samples are deduplicated while preserving order.
    """
    target = max(n, 1)
    seen: set[int] = set()
    ordered: List[int] = []
    details = dict(log_details or {})
    details.setdefault("anchor_node", anchor_node)

    local_poi, kind, radius_used = _query_poi_local_tier(
        ctx, anchor_node, local_radius_m
    )
    if local_poi:
        _log_unknown_assignment(
            kind,
            log_fn=log_fn,
            local_radius_m=radius_used,
            n_candidates=len(local_poi),
            **details,
        )
        attempts = 0
        max_attempts = max(5, (target // 3) + 1)
        while len(ordered) < target and attempts < max_attempts:
            batch = _sample_from_nodes(
                local_poi, min(10, target - len(ordered))
            )
            attempts += 1
            for node in batch:
                if node not in seen:
                    seen.add(node)
                    ordered.append(node)
        return ordered, kind

    emergency_local = filter_nodes_within_radius_m(
        ctx, anchor_node, ctx.nodes, UNKNOWN_EMERGENCY_RADIUS_M
    )
    if emergency_local:
        _log_unknown_assignment(
            "unknown_emergency_fallback",
            log_fn=log_fn,
            local_radius_m=UNKNOWN_EMERGENCY_RADIUS_M,
            n_candidates=len(emergency_local),
            reason="no_poi_nodes_within_local_radii",
            **details,
        )
        attempts = 0
        max_attempts = max(5, (target // 3) + 1)
        while len(ordered) < target and attempts < max_attempts:
            batch = _population_local_sample(
                ctx,
                emergency_local,
                min(10, target - len(ordered)),
            )
            attempts += 1
            for node in batch:
                if node not in seen:
                    seen.add(node)
                    ordered.append(node)
        return ordered, "unknown_emergency_fallback"

    _log_unknown_assignment(
        "unknown_emergency_fallback",
        log_fn=log_fn,
        local_radius_m=0,
        n_candidates=1,
        reason="anchor_only_last_resort",
        **details,
    )
    return [int(anchor_node)], "unknown_emergency_fallback"
