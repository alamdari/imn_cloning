"""Reusable target-city data for fast ``map_imn_to_osm`` (built once per graph/city)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

EARTH_RADIUS_M = 6371000.0
Rng = Union[np.random.Generator, np.random.RandomState, None]


def _normalize_population_mix(population_mix: float) -> float:
    mix = float(population_mix)
    if 0.0 <= mix <= 1.0:
        return mix
    clamped = max(0.0, min(1.0, mix))
    print(
        f"  WARNING: population_mix={population_mix} outside [0, 1]; "
        f"clamped to {clamped}"
    )
    return clamped


def _rng_choice(
    rng: Rng,
    a: np.ndarray,
    *,
    size: int,
    replace: bool,
    p: Optional[np.ndarray] = None,
) -> np.ndarray:
    if rng is not None:
        return rng.choice(a, size=size, replace=replace, p=p)
    return np.random.choice(a, size=size, replace=replace, p=p)


def _rng_uniform(rng: Rng) -> float:
    if rng is None:
        return float(np.random.random())
    return float(rng.random())


def _rng_randint(rng: Rng, high: int) -> int:
    if high <= 0:
        return 0
    if rng is None:
        return int(np.random.randint(high))
    if isinstance(rng, np.random.Generator):
        return int(rng.integers(high))
    return int(rng.randint(high))


def build_node_to_population_mapping(gdf_cumulative_p) -> Dict[int, float]:
    """
    Build a mapping from OSM node ID to population density weight.

    Reconstructs cell probabilities from cumulative_p and assigns the maximum
    probability to each node (if a node intersects multiple cells, use the highest density).
    """
    node_to_density: Dict[int, float] = {}
    node_to_cells: Dict[int, List[float]] = defaultdict(list)

    prev_cumulative = 0.0
    for _, row in gdf_cumulative_p.iterrows():
        cell_prob = row["cumulative_p"] - prev_cumulative
        prev_cumulative = row["cumulative_p"]
        for node_id in row["intersecting_nodes"]:
            node_to_cells[node_id].append(cell_prob)

    for node_id, probs in node_to_cells.items():
        node_to_density[node_id] = max(probs) if probs else 0.0

    return node_to_density


def find_in_cumulative(df, p_r):
    idx = np.searchsorted(df["cumulative_p"], p_r, side="left")
    if idx < len(df):
        return df.iloc[idx]["intersecting_nodes"]
    return None


def haversine_rad(
    lon1: np.ndarray,
    lat1: np.ndarray,
    lon2: np.ndarray,
    lat2: np.ndarray,
) -> np.ndarray:
    """Great-circle distance (m). Inputs in radians; broadcastable."""
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * (np.sin(dlon / 2.0) ** 2)
    )
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_deg_scalar_to_nodes(
    lon_deg: float,
    lat_deg: float,
    node_lon_rad: np.ndarray,
    node_lat_rad: np.ndarray,
) -> np.ndarray:
    """Distances (m) from one (lon, lat) in degrees to many nodes."""
    lon1 = np.radians(lon_deg)
    lat1 = np.radians(lat_deg)
    return haversine_rad(lon1, lat1, node_lon_rad, node_lat_rad)


def _lonlat_rad_to_unit_xyz(lon_rad: np.ndarray, lat_rad: np.ndarray) -> np.ndarray:
    cl = np.cos(lat_rad)
    return np.column_stack([cl * np.cos(lon_rad), cl * np.sin(lon_rad), np.sin(lat_rad)])


class PoiProximitySpatialIndex:
    """cKDTree over unit-sphere coords of POI-proximity nodes; exact haversine verify."""

    def __init__(self, ctx: "TargetMappingContext", poi_nodes: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        self._ctx = ctx
        self.node_ids = np.asarray(poi_nodes, dtype=np.int64)
        pool_idx = np.array(
            [ctx.node_to_idx[int(n)] for n in self.node_ids], dtype=np.int64
        )
        self._pool_idx = pool_idx
        lon = ctx.lon_rad[pool_idx]
        lat = ctx.lat_rad[pool_idx]
        self._unit_xyz = _lonlat_rad_to_unit_xyz(lon, lat)
        self._tree = cKDTree(self._unit_xyz)

    def query_radius_m(self, anchor_node: int, radius_m: float) -> List[int]:
        if self.node_ids.size == 0 or radius_m <= 0:
            return []
        c_idx = self._ctx.node_to_idx[int(anchor_node)]
        anchor_xyz = _lonlat_rad_to_unit_xyz(
            np.array([self._ctx.lon_rad[c_idx]]),
            np.array([self._ctx.lat_rad[c_idx]]),
        )[0]
        theta_max = float(radius_m) / EARTH_RADIUS_M
        chord_max = 2.0 * np.sin(theta_max / 2.0) + 1e-12
        hit_positions = self._tree.query_ball_point(anchor_xyz, chord_max)
        if not hit_positions:
            return []
        hit_positions = np.asarray(hit_positions, dtype=np.int64)
        clon, clat = self._ctx.lon_rad[c_idx], self._ctx.lat_rad[c_idx]
        hit_pool_idx = self._pool_idx[hit_positions]
        dists = haversine_rad(
            clon,
            clat,
            self._ctx.lon_rad[hit_pool_idx],
            self._ctx.lat_rad[hit_pool_idx],
        )
        keep = dists <= radius_m
        return [int(self.node_ids[hit_positions[i]]) for i in np.nonzero(keep)[0]]


def _spot_check_poi_proximity_index(
    ctx: "TargetMappingContext",
    index: PoiProximitySpatialIndex,
    *,
    n_anchors: int = 3,
    radii_m: Tuple[float, ...] = (500.0, 1500.0),
) -> None:
    """Silent when OK; one warning if indexed query disagrees with brute-force filter."""
    if index.node_ids.size == 0:
        return
    poi_list = [int(n) for n in index.node_ids.tolist()]
    rng = np.random.default_rng(0)
    anchor_choices = rng.choice(
        index.node_ids,
        size=min(n_anchors, index.node_ids.size),
        replace=False,
    )
    for anchor in anchor_choices:
        for radius_m in radii_m:
            indexed = set(index.query_radius_m(int(anchor), radius_m))
            brute = set(ctx.filter_within_radius_m(int(anchor), poi_list, radius_m))
            if indexed != brute:
                print(
                    "  WARNING: POI-proximity spatial index mismatch at build "
                    f"(anchor={int(anchor)}, radius_m={radius_m}); "
                    f"only_in_index={len(indexed - brute)}, "
                    f"only_in_filter={len(brute - indexed)}"
                )
                return


@dataclass
class ActivityPoolSampler:
    """Precomputed activity pool + optional population-mixed probabilities."""

    pool_nodes: np.ndarray
    pool_probs: Optional[np.ndarray] = None
    use_probs: bool = False

    @classmethod
    def from_pool(
        cls,
        pool: List[int],
        density_by_idx: np.ndarray,
        node_to_idx: Dict[int, int],
        population_mix: float,
    ) -> "ActivityPoolSampler":
        """
        Build sampling probabilities over the full activity pool.

        - population_mix=0: uniform over full valid pool
        - population_mix=1: population-weighted over valid pool (zero-density nodes -> 0)
        - 0<mix<1: mix * pop_probs + (1-mix) * uniform over valid pool

        Pool nodes not present in ``node_to_idx`` (stale/mismatched pools) are dropped.
        """
        original_size = len(pool)
        valid_nodes = [int(n) for n in pool if int(n) in node_to_idx]
        if len(valid_nodes) < original_size:
            print(
                "  WARNING: activity pool contains stale/mismatched node IDs not in the "
                f"target graph; kept {len(valid_nodes)}/{original_size} nodes."
            )
        pool_nodes = np.asarray(valid_nodes, dtype=np.int64)
        if pool_nodes.size == 0:
            return cls(pool_nodes=pool_nodes, use_probs=False)

        if population_mix <= 0:
            return cls(pool_nodes=pool_nodes, use_probs=False)

        idx = np.array([node_to_idx[int(n)] for n in pool_nodes], dtype=np.int64)
        dens = density_by_idx[idx]
        uniform_probs = np.full(pool_nodes.size, 1.0 / pool_nodes.size, dtype=np.float64)

        total = float(dens.sum())
        if total <= 0:
            return cls(pool_nodes=pool_nodes, use_probs=False)

        pop_probs = dens / total
        mixed = population_mix * pop_probs + (1.0 - population_mix) * uniform_probs
        mixed_sum = float(mixed.sum())
        if mixed_sum <= 0:
            return cls(pool_nodes=pool_nodes, use_probs=False)
        mixed /= mixed_sum
        return cls(pool_nodes=pool_nodes, pool_probs=mixed, use_probs=True)

    def sample(
        self,
        n: int,
        gdf_cumulative_p,
        all_nodes: List[int],
        rng: Rng = None,
    ) -> List[int]:
        """Match legacy ``get_activity_candidates`` sampling semantics."""
        if self.pool_nodes.size == 0:
            return _select_random_nodes(
                gdf_cumulative_p, n=n, all_nodes=all_nodes, rng=rng
            )

        pool = self.pool_nodes
        replace = n >= pool.size
        if self.use_probs and self.pool_probs is not None:
            return list(
                _rng_choice(
                    rng,
                    pool,
                    size=n,
                    replace=replace,
                    p=self.pool_probs,
                )
            )
        return list(_rng_choice(rng, pool, size=n, replace=replace))


def _select_random_nodes(
    gdf_cumulative_p,
    n: int = 10,
    all_nodes: Optional[List[int]] = None,
    rng: Rng = None,
) -> List[int]:
    node_list: List[int] = []
    for _ in range(n):
        pr = _rng_uniform(rng)
        candidates = find_in_cumulative(gdf_cumulative_p, pr)
        if candidates is None or len(candidates) == 0:
            if all_nodes:
                node_list.append(all_nodes[_rng_randint(rng, len(all_nodes))])
        else:
            node_list.append(candidates[_rng_randint(rng, len(candidates))])
    return node_list


@dataclass
class TargetMappingContext:
    """Graph-wide arrays and per-activity samplers (reuse across users)."""

    nodes: List[int]
    node_to_idx: Dict[int, int]
    idx_to_node: np.ndarray
    x_deg: np.ndarray
    y_deg: np.ndarray
    lon_rad: np.ndarray
    lat_rad: np.ndarray
    density_by_idx: np.ndarray
    node_to_density: Dict[int, float]
    activity_samplers: Dict[str, ActivityPoolSampler]
    gdf_cumulative_p: Any
    population_mix: float
    poi_proximity_nodes: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.int64)
    )
    poi_proximity_index: Optional["PoiProximitySpatialIndex"] = None
    build_prep_s: float = 0.0

    def query_poi_proximity_within_radius(
        self,
        anchor_node: int,
        radius_m: float,
    ) -> List[int]:
        """POI-proximity nodes within ``radius_m`` of ``anchor_node`` (indexed)."""
        if self.poi_proximity_index is not None:
            return self.poi_proximity_index.query_radius_m(anchor_node, radius_m)
        if self.poi_proximity_nodes.size == 0:
            return []
        return self.filter_within_radius_m(
            anchor_node,
            [int(n) for n in self.poi_proximity_nodes.tolist()],
            radius_m,
        )

    def sample_activity(
        self,
        activity_label: str,
        n: int,
        rng: Rng = None,
    ) -> List[int]:
        if activity_label == "unknown":
            return []
        if activity_label in self.activity_samplers:
            return self.activity_samplers[activity_label].sample(
                n, self.gdf_cumulative_p, self.nodes, rng=rng
            )
        return _select_random_nodes(
            self.gdf_cumulative_p, n=n, all_nodes=self.nodes, rng=rng
        )

    def node_lonlat_deg(self, node_id: int) -> Tuple[float, float]:
        i = self.node_to_idx[node_id]
        return float(self.x_deg[i]), float(self.y_deg[i])

    def nodes_lonlat_deg(self, node_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.array([self.node_to_idx[int(n)] for n in node_ids], dtype=np.int64)
        return self.x_deg[idx], self.y_deg[idx]

    def nodes_rad(self, node_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.array([self.node_to_idx[int(n)] for n in node_ids], dtype=np.int64)
        return self.lon_rad[idx], self.lat_rad[idx]

    def filter_within_radius_m(
        self,
        center_node: int,
        candidate_nodes: List[int],
        max_radius_m: float,
    ) -> List[int]:
        if not candidate_nodes:
            return []
        c_idx = self.node_to_idx[center_node]
        clon, clat = self.lon_rad[c_idx], self.lat_rad[c_idx]
        cand = np.asarray(candidate_nodes, dtype=np.int64)
        cand_idx = np.array([self.node_to_idx[int(n)] for n in cand], dtype=np.int64)
        dists = haversine_rad(
            clon,
            clat,
            self.lon_rad[cand_idx],
            self.lat_rad[cand_idx],
        )
        keep = dists <= max_radius_m
        return [int(cand[i]) for i in np.nonzero(keep)[0]]


_context_cache: Dict[Tuple[Any, ...], TargetMappingContext] = {}


def _fingerprint_activity_pools(
    activity_pools: Optional[Dict[str, List[int]]],
) -> bytes:
    """Stable content fingerprint of activity_pools (full node IDs, every label).

    Unlike summarizing by ``(label, first_3_nodes, len)``, this incorporates
    every node ID in every pool so two pools that differ only in their
    middle/tail entries are not treated as equal cache hits.

    Cost is O(sum of pool sizes); blake2b on packed int64 bytes is fast
    enough (microseconds at typical Milan pool sizes) and avoids relying
    on Python ``hash()`` collision resistance for cache correctness.
    """
    if not activity_pools:
        return b""
    h = hashlib.blake2b(digest_size=16)
    for label in sorted(activity_pools.keys()):
        pool = activity_pools[label]
        h.update(label.encode("utf-8"))
        h.update(b"\x00")
        h.update(len(pool).to_bytes(8, "little", signed=False))
        if pool:
            h.update(np.ascontiguousarray(pool, dtype=np.int64).tobytes())
        h.update(b"\xff")
    return h.digest()


def build_mapping_context(
    target_osm,
    gdf_cumulative_p,
    activity_pools: Optional[Dict[str, List[int]]],
    population_mix: float = 0.5,
    *,
    poi_proximity_nodes: Optional[List[int]] = None,
    use_cache: bool = True,
) -> TargetMappingContext:
    """Precompute node coordinates, density weights, and activity sampling tables.

    The in-process ``_context_cache`` is keyed by:
      - ``id(target_osm)`` and ``id(gdf_cumulative_p)`` — these are large
        objects (OSM graph, GeoDataFrame) that we treat as immutable singletons
        per run; building a fresh object intentionally invalidates the cache
        even if its contents match a prior one.
      - ``population_mix`` rounded to a stable float.
      - A **full content** blake2b fingerprint of ``activity_pools`` (every node
        in every pool). This replaces the earlier ``(label, first_3, len)``
        summary which could collide across pools that share a prefix and length.
    """
    import time as _time

    population_mix = _normalize_population_mix(population_mix)
    pools_fp = _fingerprint_activity_pools(activity_pools)
    prox_fp = b""
    if poi_proximity_nodes:
        h = hashlib.blake2b(digest_size=16)
        arr = np.ascontiguousarray(poi_proximity_nodes, dtype=np.int64)
        h.update(arr.tobytes())
        prox_fp = h.digest()

    cache_key = (
        id(target_osm),
        id(gdf_cumulative_p),
        float(population_mix),
        pools_fp,
        prox_fp,
    )
    if use_cache and cache_key in _context_cache:
        return _context_cache[cache_key]

    t0 = _time.perf_counter()
    nodes = list(target_osm.nodes())
    n_nodes = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    idx_to_node = np.asarray(nodes, dtype=np.int64)
    x_deg = np.empty(n_nodes, dtype=np.float64)
    y_deg = np.empty(n_nodes, dtype=np.float64)
    for i, node in enumerate(nodes):
        data = target_osm.nodes[node]
        x_deg[i] = float(data["x"])
        y_deg[i] = float(data["y"])
    lon_rad = np.radians(x_deg)
    lat_rad = np.radians(y_deg)

    node_to_density: Dict[int, float] = {}
    eff_mix = population_mix
    if population_mix > 0:
        try:
            node_to_density = build_node_to_population_mapping(gdf_cumulative_p)
        except Exception as exc:
            print(
                "  WARNING: population mapping failed; cannot apply population-weighted "
                f"sampling (population_mix={population_mix}). "
                f"Falling back to uniform activity-pool sampling. Error: {exc}"
            )
            node_to_density = {}
            eff_mix = 0.0

    density_by_idx = np.zeros(n_nodes, dtype=np.float64)
    for node_id, d in node_to_density.items():
        j = node_to_idx.get(node_id)
        if j is not None:
            density_by_idx[j] = d

    activity_samplers: Dict[str, ActivityPoolSampler] = {}
    if activity_pools:
        for label, pool in activity_pools.items():
            if label == "unknown":
                continue
            if pool:
                activity_samplers[label] = ActivityPoolSampler.from_pool(
                    pool, density_by_idx, node_to_idx, eff_mix
                )

    if poi_proximity_nodes is None and activity_pools:
        from src.spatial.activity_pools import derive_poi_proximity_nodes

        poi_proximity_nodes = derive_poi_proximity_nodes(activity_pools)
    prox_arr = (
        np.asarray(poi_proximity_nodes, dtype=np.int64)
        if poi_proximity_nodes
        else np.array([], dtype=np.int64)
    )
    # Keep only nodes present in the target graph.
    if prox_arr.size:
        prox_arr = np.asarray(
            [int(n) for n in prox_arr if int(n) in node_to_idx],
            dtype=np.int64,
        )

    prep_s = _time.perf_counter() - t0
    ctx = TargetMappingContext(
        nodes=nodes,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        x_deg=x_deg,
        y_deg=y_deg,
        lon_rad=lon_rad,
        lat_rad=lat_rad,
        density_by_idx=density_by_idx,
        node_to_density=node_to_density,
        activity_samplers=activity_samplers,
        gdf_cumulative_p=gdf_cumulative_p,
        population_mix=eff_mix,
        poi_proximity_nodes=prox_arr,
        build_prep_s=prep_s,
    )
    if prox_arr.size:
        ctx.poi_proximity_index = PoiProximitySpatialIndex(ctx, prox_arr)
        _spot_check_poi_proximity_index(ctx, ctx.poi_proximity_index)
    if use_cache:
        _context_cache[cache_key] = ctx
    return ctx


def clear_mapping_context_cache() -> None:
    _context_cache.clear()
