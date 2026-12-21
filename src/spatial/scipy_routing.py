"""SciPy single-source shortest paths (travel_time) with per-origin batching."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

from .routing_backends import CollapsedGraphIndex, HAS_SCIPY, reconstruct_path_from_predecessors

if HAS_SCIPY:
    from scipy.sparse import csgraph

# Per-graph-id CollapsedGraphIndex cache (CSR built from edge travel_time at first use).
# Assumes G is immutable after get_collapsed_index(G): if travel_time or topology change,
# call clear_graph_index_cache() and rebuild via get_collapsed_index(G).
_graph_index: Dict[int, CollapsedGraphIndex] = {}
_sssp_computations_total = 0


def get_sssp_computations_count() -> int:
    """Return cumulative SciPy Dijkstra invocations (diagnostics only)."""
    return _sssp_computations_total


def reset_sssp_stats() -> None:
    """Reset SSSP invocation counters only; does not clear cached graph indexes."""
    global _sssp_computations_total
    _sssp_computations_total = 0


def clear_graph_index_cache() -> None:
    """Drop all cached CollapsedGraphIndex entries (e.g. after graph edge weights change)."""
    _graph_index.clear()


def get_collapsed_index(G: nx.MultiDiGraph) -> CollapsedGraphIndex:
    """Return a cached min-travel_time CSR index for ``G`` (build once per graph object id).

    The cached CSR snapshot is fixed at first call. If ``G`` edge ``travel_time`` values or
    topology are modified later, call ``clear_graph_index_cache()`` before routing again.
    """
    gid = id(G)
    if gid not in _graph_index:
        _graph_index[gid] = CollapsedGraphIndex.from_multigraph(G, path_weight="travel_time")
    return _graph_index[gid]


def shortest_path_nodes(
    G: nx.MultiDiGraph, origin: int, dest: int
) -> Optional[List[int]]:
    """Point-to-point travel_time shortest path via SciPy (fallback)."""
    if not HAS_SCIPY:
        raise ImportError("scipy is required for shortest_path_nodes")
    if origin == dest:
        return [origin]
    index = get_collapsed_index(G)
    if origin not in index.node_to_idx or dest not in index.node_to_idx:
        return None
    src_idx = index.node_to_idx[origin]
    dst_idx = index.node_to_idx[dest]
    global _sssp_computations_total
    dist, predecessors = csgraph.dijkstra(
        index.csr, directed=True, indices=src_idx, return_predecessors=True
    )
    _sssp_computations_total += 1
    if not np.isfinite(dist[dst_idx]):
        return None
    idx_path = reconstruct_path_from_predecessors(predecessors, src_idx, dst_idx)
    if idx_path is None:
        return None
    return [index.idx_to_node[i] for i in idx_path]


def precompute_routes_by_origin(
    G: nx.MultiDiGraph,
    od_pairs: List[Tuple[int, int]],
) -> Dict[Tuple[int, int], Optional[List[int]]]:
    """One SciPy SSSP per origin; return {(o,d): node path}."""
    global _sssp_computations_total
    if not HAS_SCIPY:
        raise ImportError("scipy is required for precompute_routes_by_origin")

    origin_dests: Dict[int, Set[int]] = defaultdict(set)
    for origin, dest in od_pairs:
        if origin != dest:
            origin_dests[origin].add(dest)

    index = get_collapsed_index(G)
    routes: Dict[Tuple[int, int], Optional[List[int]]] = {}

    for origin, dests in origin_dests.items():
        if origin not in index.node_to_idx:
            for d in dests:
                routes[(origin, d)] = None
            continue
        src_idx = index.node_to_idx[origin]
        dist, predecessors = csgraph.dijkstra(
            index.csr, directed=True, indices=src_idx, return_predecessors=True
        )
        _sssp_computations_total += 1
        for d in dests:
            if d not in index.node_to_idx:
                routes[(origin, d)] = None
                continue
            d_idx = index.node_to_idx[d]
            if not np.isfinite(dist[d_idx]):
                routes[(origin, d)] = None
                continue
            idx_path = reconstruct_path_from_predecessors(predecessors, src_idx, d_idx)
            if idx_path is None:
                routes[(origin, d)] = None
            else:
                routes[(origin, d)] = [index.idx_to_node[i] for i in idx_path]

    return routes
