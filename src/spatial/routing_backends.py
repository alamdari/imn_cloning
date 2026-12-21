"""CSR graph index and optional shortest-path backends for diagnostics.

Production routing uses ``scipy_routing.py``, which depends only on
``CollapsedGraphIndex``, ``HAS_SCIPY``, and ``reconstruct_path_from_predecessors``.
The ``*Backend`` classes and ``get_sp_backend`` / ``sp_backend_from_env`` are for
benchmarking and backend comparisons (e.g. via ``IMN_SP_BACKEND``), not the main pipeline.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

try:
    from scipy import sparse
    from scipy.sparse import csgraph

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@dataclass
class CollapsedGraphIndex:
    """Min travel_time per (u,v) collapsed to a SciPy CSR + node id maps.

    Parallel edges between the same (u, v) are collapsed by minimum ``travel_time``.
    Assumes edge ``travel_time`` on ``G`` is already speed-corrected (see ``resources.py``).
    """

    G: nx.MultiDiGraph
    node_to_idx: Dict[int, int]
    idx_to_node: List[int]
    csr: "sparse.csr_matrix"
    path_weight: str = "travel_time"

    @classmethod
    def from_multigraph(cls, G: nx.MultiDiGraph, path_weight: str = "travel_time") -> "CollapsedGraphIndex":
        if not HAS_SCIPY:
            raise ImportError("scipy is required for CollapsedGraphIndex")
        nodes = list(G.nodes())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []
        for u in G.nodes():
            ui = node_to_idx[u]
            for v in G.successors(u):
                weights = [float(d.get(path_weight, float("inf"))) for d in G[u][v].values()]
                wt = min(weights)
                if wt < float("inf"):
                    rows.append(ui)
                    cols.append(node_to_idx[v])
                    data.append(wt)
        n = len(nodes)
        csr = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
        return cls(G=G, node_to_idx=node_to_idx, idx_to_node=nodes, csr=csr, path_weight=path_weight)

    def route_duration(self, route: Sequence[int]) -> float:
        total = 0.0
        for u, v in zip(route[:-1], route[1:]):
            weights = [float(d.get(self.path_weight, float("inf"))) for d in self.G[u][v].values()]
            total += min(weights)
        return total


def reconstruct_path_from_predecessors(
    predecessors: np.ndarray, source_idx: int, dest_idx: int
) -> Optional[List[int]]:
    if source_idx == dest_idx:
        return [source_idx]
    if dest_idx < 0 or dest_idx >= len(predecessors):
        return None
    path = [dest_idx]
    while path[-1] != source_idx:
        pred = int(predecessors[path[-1]])
        if pred < 0 or pred == path[-1]:
            return None
        path.append(pred)
        if len(path) > len(predecessors):
            return None
    return list(reversed(path))


class ShortestPathBackend(ABC):
    name: str = "base"

    @abstractmethod
    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        ...


class NetworkXPointToPointBackend(ShortestPathBackend):
    name = "nx_point_to_point"

    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        if origin == dest:
            return [origin]
        try:
            return nx.shortest_path(G, origin, dest, weight=path_weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None


class NetworkXBatchByOriginBackend(ShortestPathBackend):
    """One single_source_dijkstra_path per origin; paths extracted for all dests."""

    name = "nx_batch_by_origin"

    def __init__(self) -> None:
        self._paths_by_origin: Dict[int, Dict[int, List[int]]] = {}
        self._origin_dests: Dict[int, List[int]] = defaultdict(list)

    def register_od(self, origin: int, dest: int) -> None:
        if origin != dest and dest not in self._origin_dests[origin]:
            self._origin_dests[origin].append(dest)

    def precompute(self, G: nx.MultiDiGraph, path_weight: str = "travel_time") -> None:
        self._paths_by_origin.clear()
        for origin, dests in self._origin_dests.items():
            try:
                all_paths = nx.single_source_dijkstra_path(G, origin, weight=path_weight)
            except Exception:
                all_paths = {}
            self._paths_by_origin[origin] = {
                d: all_paths[d] for d in dests if d in all_paths
            }

    @property
    def sp_invocations(self) -> int:
        return len(self._origin_dests)

    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        if origin == dest:
            return [origin]
        if origin not in self._paths_by_origin:
            self.register_od(origin, dest)
            self.precompute(G, path_weight)
        return self._paths_by_origin.get(origin, {}).get(dest)


class NetworkXHybridBackend(ShortestPathBackend):
    name = "nx_hybrid"

    def __init__(self, batch_threshold: int = 2) -> None:
        self.batch_threshold = batch_threshold
        self._ptp = NetworkXPointToPointBackend()
        self._batch = NetworkXBatchByOriginBackend()
        self._origin_dests: Dict[int, List[int]] = defaultdict(list)
        self._precomputed = False
        self.sp_invocations = 0

    def register_od(self, origin: int, dest: int) -> None:
        if origin != dest and dest not in self._origin_dests[origin]:
            self._origin_dests[origin].append(dest)

    def precompute(self, G: nx.MultiDiGraph, path_weight: str = "travel_time") -> None:
        self._precomputed = True
        self.sp_invocations = 0
        for origin, dests in self._origin_dests.items():
            if len(dests) >= self.batch_threshold:
                batch = NetworkXBatchByOriginBackend()
                for d in dests:
                    batch.register_od(origin, d)
                batch.precompute(G, path_weight)
                self._batch._paths_by_origin[origin] = batch._paths_by_origin.get(origin, {})
                self.sp_invocations += 1
            else:
                self.sp_invocations += len(dests)

    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        if origin == dest:
            return [origin]
        if origin not in self._origin_dests:
            self.register_od(origin, dest)
        if not self._precomputed:
            self.precompute(G, path_weight)
        if len(self._origin_dests[origin]) >= self.batch_threshold:
            return self._batch._paths_by_origin.get(origin, {}).get(dest)
        return self._ptp.shortest_path_nodes(G, origin, dest, path_weight)


class ScipyBatchByOriginBackend(ShortestPathBackend):
    name = "scipy_batch_by_origin"

    def __init__(self, index: CollapsedGraphIndex) -> None:
        self.index = index
        self._paths_by_origin: Dict[int, Dict[int, List[int]]] = {}
        self._origin_dests: Dict[int, List[int]] = defaultdict(list)
        self.sp_invocations = 0

    def register_od(self, origin: int, dest: int) -> None:
        if origin != dest and dest not in self._origin_dests[origin]:
            self._origin_dests[origin].append(dest)

    def precompute(self, G: nx.MultiDiGraph, path_weight: str = "travel_time") -> None:
        self._paths_by_origin.clear()
        self.sp_invocations = 0
        for origin, dests in self._origin_dests.items():
            if origin not in self.index.node_to_idx:
                continue
            src_idx = self.index.node_to_idx[origin]
            dist, predecessors = csgraph.dijkstra(
                self.index.csr,
                directed=True,
                indices=src_idx,
                return_predecessors=True,
            )
            self.sp_invocations += 1
            origin_paths: Dict[int, List[int]] = {}
            for d in dests:
                if d not in self.index.node_to_idx:
                    continue
                d_idx = self.index.node_to_idx[d]
                if not np.isfinite(dist[d_idx]):
                    continue
                idx_path = reconstruct_path_from_predecessors(predecessors, src_idx, d_idx)
                if idx_path is not None:
                    origin_paths[d] = [self.index.idx_to_node[i] for i in idx_path]
            self._paths_by_origin[origin] = origin_paths

    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        if origin == dest:
            return [origin]
        if origin not in self._paths_by_origin:
            self.register_od(origin, dest)
            self.precompute(G, path_weight)
        return self._paths_by_origin.get(origin, {}).get(dest)


class ScipyPointToPointBackend(ShortestPathBackend):
    name = "scipy_point_to_point"

    def __init__(self, index: CollapsedGraphIndex) -> None:
        self.index = index
        self.sp_invocations = 0

    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        if origin == dest:
            return [origin]
        if origin not in self.index.node_to_idx or dest not in self.index.node_to_idx:
            return None
        src_idx = self.index.node_to_idx[origin]
        dst_idx = self.index.node_to_idx[dest]
        self.sp_invocations += 1
        dist, predecessors = csgraph.dijkstra(
            self.index.csr,
            directed=True,
            indices=src_idx,
            return_predecessors=True,
        )
        if not np.isfinite(dist[dst_idx]):
            return None
        idx_path = reconstruct_path_from_predecessors(predecessors, src_idx, dst_idx)
        if idx_path is None:
            return None
        return [self.index.idx_to_node[i] for i in idx_path]


class ScipyHybridBackend(ShortestPathBackend):
    name = "scipy_hybrid"

    def __init__(self, index: CollapsedGraphIndex, batch_threshold: int = 2) -> None:
        self.index = index
        self.batch_threshold = batch_threshold
        self._ptp = ScipyPointToPointBackend(index)
        self._batch = ScipyBatchByOriginBackend(index)
        self._origin_dests: Dict[int, List[int]] = defaultdict(list)
        self._precomputed = False
        self.sp_invocations = 0

    def register_od(self, origin: int, dest: int) -> None:
        if origin != dest and dest not in self._origin_dests[origin]:
            self._origin_dests[origin].append(dest)

    def precompute(self, G: nx.MultiDiGraph, path_weight: str = "travel_time") -> None:
        self._precomputed = True
        self.sp_invocations = 0
        self._batch._paths_by_origin.clear()
        for origin, dests in self._origin_dests.items():
            if len(dests) >= self.batch_threshold:
                batch = ScipyBatchByOriginBackend(self.index)
                for d in dests:
                    batch.register_od(origin, d)
                batch.precompute(G, path_weight)
                self._batch._paths_by_origin[origin] = batch._paths_by_origin.get(origin, {})
                self.sp_invocations += batch.sp_invocations
            else:
                self.sp_invocations += len(dests)

    def shortest_path_nodes(
        self, G: nx.MultiDiGraph, origin: int, dest: int, path_weight: str = "travel_time"
    ) -> Optional[List[int]]:
        if origin == dest:
            return [origin]
        if origin not in self._origin_dests:
            self.register_od(origin, dest)
        if not self._precomputed:
            self.precompute(G, path_weight)
        if len(self._origin_dests[origin]) >= self.batch_threshold:
            return self._batch._paths_by_origin.get(origin, {}).get(dest)
        return self._ptp.shortest_path_nodes(G, origin, dest, path_weight)


def get_sp_backend(name: str, G: nx.MultiDiGraph, index: Optional[CollapsedGraphIndex] = None):
    """Factory for diagnostic / benchmark backends."""
    key = (name or "networkx").strip().lower()
    if key in ("networkx", "nx", "nx_point_to_point"):
        return NetworkXPointToPointBackend()
    if key in ("nx_batch", "nx_batch_by_origin"):
        b = NetworkXBatchByOriginBackend()
        return b
    if key.startswith("nx_hybrid"):
        parts = key.split("_")
        thresh = int(parts[-1]) if parts[-1].isdigit() else 2
        return NetworkXHybridBackend(batch_threshold=thresh)
    if not HAS_SCIPY:
        raise ImportError("scipy required for SciPy backends")
    if index is None:
        index = CollapsedGraphIndex.from_multigraph(G)
    if key in ("scipy", "scipy_point_to_point"):
        return ScipyPointToPointBackend(index)
    if key in ("scipy_batch", "scipy_batch_by_origin"):
        return ScipyBatchByOriginBackend(index)
    if key.startswith("scipy_hybrid"):
        parts = key.split("_")
        thresh = int(parts[-1]) if parts[-1].isdigit() else 2
        return ScipyHybridBackend(index, batch_threshold=thresh)
    raise ValueError(f"Unknown SP backend: {name}")


def sp_backend_from_env(G: nx.MultiDiGraph) -> Tuple[ShortestPathBackend, Optional[CollapsedGraphIndex]]:
    """Read IMN_SP_BACKEND env var (default networkx)."""
    name = os.environ.get("IMN_SP_BACKEND", "networkx")
    index = None
    if name.lower().startswith("scipy") and HAS_SCIPY:
        index = CollapsedGraphIndex.from_multigraph(G)
    backend = get_sp_backend(name, G, index=index)
    return backend, index
