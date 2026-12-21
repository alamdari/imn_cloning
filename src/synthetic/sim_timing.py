"""Optional wall-clock accumulators for simulate_synthetic_trips / create_trajectory."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional


def new_simulate_timing() -> Dict[str, Any]:
    """Fresh timing bucket for one simulate_synthetic_trips call."""
    return {
        # simulate_synthetic_trips
        "sim_total_s": 0.0,
        "sim_setup_s": 0.0,
        "sim_diversity_prep_s": 0.0,
        "sim_assign_stays_s": 0.0,
        "sim_assign_home_work_s": 0.0,
        "sim_assign_loc_id_s": 0.0,
        "sim_assign_loc_id_random_fallback_s": 0.0,
        "sim_assign_label_diversity_s": 0.0,
        "sim_assign_pool_fallback_s": 0.0,
        "sim_assign_random_fallback_s": 0.0,
        "sim_route_legs_s": 0.0,
        "sim_route_append_s": 0.0,
        "sim_n_stays": 0,
        "sim_n_assign_home_work": 0,
        "sim_n_assign_loc_id": 0,
        "sim_n_assign_label_diversity": 0,
        "sim_n_assign_pool_fallback": 0,
        "sim_n_assign_random_fallback": 0,
        "sim_n_legs_attempted": 0,
        "sim_n_legs_routed_ok": 0,
        "sim_n_legs_failed": 0,
        "sim_n_legs_time_retry": 0,
        # create_trajectory (aggregated over all legs in this simulate call)
        "ct_calls": 0,
        "ct_same_node_calls": 0,
        "ct_same_node_s": 0.0,
        "ct_cache_hits": 0,
        "ct_cache_misses": 0,
        "ct_artifact_cache_hits": 0,
        "ct_artifact_cache_misses": 0,
        "ct_dijkstra_s": 0.0,
        "ct_route_to_gdf_s": 0.0,
        "ct_materialize_edges_s": 0.0,
        "ct_build_gps_s": 0.0,
        "ct_instantiate_s": 0.0,
        "ct_materialize_calls": 0,
        "ct_route_nodes_total": 0,
        "ct_sssp_s": 0.0,
        "ct_sssp_computations": 0,
    }


def acc(timing: Optional[Dict[str, Any]], key: str, delta: float) -> None:
    if timing is not None:
        timing[key] = float(timing.get(key, 0.0)) + float(delta)


def inc(timing: Optional[Dict[str, Any]], key: str, n: int = 1) -> None:
    if timing is not None:
        timing[key] = int(timing.get(key, 0)) + int(n)


@contextmanager
def timed_block(timing: Optional[Dict[str, Any]], key: str) -> Iterator[None]:
    if timing is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        acc(timing, key, time.perf_counter() - t0)


_COUNT_SUFFIXES = (
    "_calls",
    "_hits",
    "_misses",
    "_nodes_total",
)


def _is_count_key(key: str) -> bool:
    if key.startswith("sim_n_"):
        return True
    if key.startswith("ct_") and any(key.endswith(s) for s in _COUNT_SUFFIXES):
        return True
    return key in {
        "ct_calls",
        "ct_same_node_calls",
        "ct_cache_hits",
        "ct_cache_misses",
        "ct_artifact_cache_hits",
        "ct_artifact_cache_misses",
        "ct_materialize_calls",
        "ct_route_nodes_total",
        "ct_sssp_computations",
    }


def count_keys_from(timing: Dict[str, Any]) -> list[str]:
    """Non-duration keys from a timing dict."""
    return [k for k in timing if _is_count_key(k)]


def merge_timing(into: Dict[str, Any], part: Dict[str, Any]) -> None:
    """Sum numeric fields from part into into (for per-day → per-user rollup)."""
    for k, v in part.items():
        if _is_count_key(k):
            into[k] = int(into.get(k, 0)) + int(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            into[k] = float(into.get(k, 0.0)) + float(v)
