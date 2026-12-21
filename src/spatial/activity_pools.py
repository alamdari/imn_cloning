"""
Activity-aware OSM node pools for spatial mapping.

Amenity/POI features come from the shared classified OSM context
(``src.spatial.osm_context``). Home/work landuse features are queried separately
(Overpass via OSMnx, or local Geofabrik PBF via ``osm_backend='pbf'``).

This module maps those features to road-graph node IDs: for each feature, the
**nearest graph node within proximity_m**.

Home/work pools intentionally mix OSM landuse tags with a configurable random
subset of all graph nodes because residential/work tags are unreliable in many
cities.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import osmnx as ox

from src.config.activity_taxonomy import (
    ACTIVITY_LABELS,
    ACTIVITY_TAGS,
    ordered_tag_rules,
)
from src.spatial.osm_context import (
    activity_tags_hash,
    classified_features_for_activity_pools,
    ensure_osm_context,
    load_osm_context,
    osm_context_id,
)

ACTIVITY_POOL_CACHE_SUBDIR = "activity_pool_cache"
METADATA_FILENAME = "metadata.json"
FINAL_POOLS_FILENAME = "activity_pools.pkl"
POI_PROXIMITY_NODES_FILENAME = "poi_proximity_nodes.pkl"
DEFAULT_PROXIMITY_M = 200
DEFAULT_ACTIVITY_POOL_SEED = 42
DEFAULT_HOME_WORK_AUGMENTATION_FRACTION = 0.5
EARTH_RADIUS_M = 6371000.0


@dataclass
class WarningStats:
    osm_amenity_query_failed: int = 0
    residential_query_failed: int = 0
    work_query_failed: int = 0
    feature_geometry_failed: int = 0
    nearest_node_lookup_failed: int = 0
    balltree_unavailable: int = 0
    geojson_save_failed: int = 0
    cache_metadata_mismatch: int = 0
    messages: List[str] = field(default_factory=list)

    def bump(self, category: str, message: Optional[str] = None, *, log: bool = False) -> None:
        if hasattr(self, category):
            setattr(self, category, int(getattr(self, category)) + 1)
        if message:
            self.messages.append(message)
        if log and message:
            print(message)

    def record(self, category: str, message: str) -> None:
        self.bump(category, message, log=True)


def _activity_tags_hash() -> str:
    # Shared with source-side osm_context so cache compatibility uses one taxonomy hash.
    return activity_tags_hash()


def _ordered_tag_rules() -> List[Tuple[str, str, str]]:
    # Kept for urban_context/features.py and any callers still using first-match labeling.
    return ordered_tag_rules(ACTIVITY_TAGS)


def _feature_tag_values(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        items = raw
    else:
        items = [raw]
    out: List[str] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, float) and math.isnan(item):
            continue
        out.append(str(item))
    return sorted(out)


def label_feature_activity(
    feature,
    ordered_rules: Sequence[Tuple[str, str, str]],
) -> Optional[str]:
    """
    Deterministic activity label: first matching rule in ACTIVITY_TAGS order wins.
    """
    for key, value, activity in ordered_rules:
        if key not in feature:
            continue
        feat_vals = _feature_tag_values(feature.get(key))
        if value in feat_vals:
            return activity
    return None


def activity_pool_cache_leaf(
    city_name: str,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    """Cache leaf under ``activity_pool_cache/`` (Overpass keeps historical ``<city>``)."""
    backend = str(osm_backend or "pbf").strip().lower()
    if backend == "overpass":
        return str(city_name)
    if backend != "pbf":
        raise ValueError(f"Unknown osm_backend={osm_backend!r}; expected 'overpass' or 'pbf'")
    proc = str(pbf_processing_mode or "osmium_extract").strip().lower()
    return f"{city_name}__pbf_{proc}"


def activity_pool_cache_dir(
    cache_dir: str,
    city_name: str,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    """``<cache_dir>/activity_pool_cache/<leaf>/`` (created if missing)."""
    leaf = activity_pool_cache_leaf(
        city_name, osm_backend=osm_backend, pbf_processing_mode=pbf_processing_mode
    )
    path = os.path.join(cache_dir, ACTIVITY_POOL_CACHE_SUBDIR, leaf)
    os.makedirs(path, exist_ok=True)
    return path


def final_activity_pools_pickle_path(
    cache_dir: str,
    city_name: str,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    return os.path.join(
        activity_pool_cache_dir(
            cache_dir,
            city_name,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        ),
        FINAL_POOLS_FILENAME,
    )


def legacy_activity_pools_pickle_path(cache_dir: str, city_name: str) -> str:
    """Deprecated top-level cache path (ignored unless explicitly migrated)."""
    return os.path.join(cache_dir, f"{city_name}_activity_pools.pkl")


def activity_pool_metadata_path(
    cache_dir: str,
    city_name: str,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    return os.path.join(
        activity_pool_cache_dir(
            cache_dir,
            city_name,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        ),
        METADATA_FILENAME,
    )


def graph_bbox(G) -> List[float]:
    nodes_gdf = ox.graph_to_gdfs(G, nodes=True, edges=False)
    return [float(x) for x in nodes_gdf.total_bounds]


def build_pool_metadata_expectation(
    G,
    *,
    city_name: str,
    proximity_m: float = DEFAULT_PROXIMITY_M,
    home_work_augmentation_fraction: float = DEFAULT_HOME_WORK_AUGMENTATION_FRACTION,
    activity_pool_seed: Optional[int] = DEFAULT_ACTIVITY_POOL_SEED,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_region_id: Optional[str] = None,
) -> Dict[str, Any]:
    return _expected_metadata(
        city_name=city_name,
        proximity_m=proximity_m,
        home_work_augmentation_fraction=home_work_augmentation_fraction,
        activity_pool_seed=activity_pool_seed,
        bbox=graph_bbox(G),
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
        pbf_feature_mode=pbf_feature_mode,
        pbf_region_id=pbf_region_id,
    )


def _cache_dir_for_city(
    cache_dir: str,
    city_name: str,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    return activity_pool_cache_dir(
        cache_dir,
        city_name,
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
    )


def _expected_metadata(
    *,
    city_name: str,
    proximity_m: float,
    home_work_augmentation_fraction: float,
    activity_pool_seed: Optional[int],
    bbox: Sequence[float],
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_region_id: Optional[str] = None,
) -> Dict[str, Any]:
    backend = str(osm_backend or "pbf").strip().lower()
    ctx_kwargs: Dict[str, Any] = {"osm_backend": backend}
    if backend == "pbf":
        ctx_kwargs.update(
            {
                "pbf_feature_mode": pbf_feature_mode,
                "pbf_processing_mode": pbf_processing_mode,
                "pbf_region_id": pbf_region_id,
            }
        )
    return {
        "city_name": city_name,
        "proximity_m": float(proximity_m),
        "home_work_augmentation_fraction": float(home_work_augmentation_fraction),
        "activity_pool_seed": activity_pool_seed,
        "activity_tags_hash": _activity_tags_hash(),
        # Invalidate pools built with the former per-pool amenity Overpass path.
        "amenities_source": "osm_context_classified",
        "landuse_source": "pbf" if backend == "pbf" else "overpass_ox",
        "osm_backend": backend,
        "pbf_processing_mode": (
            str(pbf_processing_mode) if backend == "pbf" else None
        ),
        "pbf_feature_mode": str(pbf_feature_mode) if backend == "pbf" else None,
        "pbf_region_id": (
            str(pbf_region_id).strip() if (backend == "pbf" and pbf_region_id) else None
        ),
        "osm_context_id": osm_context_id(bbox, **ctx_kwargs),
        "graph_bbox": [float(x) for x in bbox],
        "nearest_node_policy": "nearest graph node within proximity_m (not all nodes in disk)",
    }


def _load_metadata(cache_path: str) -> Optional[Dict[str, Any]]:
    meta_path = os.path.join(cache_path, METADATA_FILENAME)
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_metadata(cache_path: str, metadata: Dict[str, Any]) -> None:
    meta_path = os.path.join(cache_path, METADATA_FILENAME)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def metadata_mismatches(
    cached: Optional[Dict[str, Any]],
    expected: Dict[str, Any],
) -> List[str]:
    if cached is None:
        return [f"{METADATA_FILENAME} missing"]

    mismatches: List[str] = []
    for key in (
        "city_name",
        "proximity_m",
        "home_work_augmentation_fraction",
        "activity_pool_seed",
        "activity_tags_hash",
        "amenities_source",
        "landuse_source",
        "osm_backend",
        "pbf_processing_mode",
        "pbf_feature_mode",
        "pbf_region_id",
        "osm_context_id",
    ):
        if cached.get(key) != expected.get(key):
            mismatches.append(f"{key}: cached={cached.get(key)!r} current={expected.get(key)!r}")

    cached_bbox = cached.get("graph_bbox") or []
    expected_bbox = expected.get("graph_bbox") or []
    if len(cached_bbox) == len(expected_bbox) == 4:
        if any(abs(float(a) - float(b)) > 1e-6 for a, b in zip(cached_bbox, expected_bbox)):
            mismatches.append(f"graph_bbox: cached={cached_bbox} current={expected_bbox}")
    elif cached_bbox != expected_bbox:
        mismatches.append(f"graph_bbox: cached={cached_bbox} current={expected_bbox}")
    return mismatches


def _metadata_compatible(
    cached: Optional[Dict[str, Any]],
    expected: Dict[str, Any],
    stats: WarningStats,
) -> bool:
    mismatches = metadata_mismatches(cached, expected)
    if not mismatches:
        return True
    if cached is None:
        stats.record(
            "cache_metadata_mismatch",
            f"  WARNING: no {METADATA_FILENAME} in activity pool cache; "
            "OSM feature caches will be rebuilt if missing.",
        )
    else:
        stats.record(
            "cache_metadata_mismatch",
            "  WARNING: activity pool cache metadata does not match current parameters:\n    "
            + "\n    ".join(mismatches)
            + "\n    Incompatible OSM feature caches will not be reused.",
        )
    return False


def log_cached_pool_fallbacks(metadata: Dict[str, Any]) -> None:
    fallback = metadata.get("fallback_to_all_nodes") or {}
    labels = [label for label, used in fallback.items() if used]
    if labels:
        print(
            "  WARNING: cached activity pools used all-node fallback for: "
            + ", ".join(labels)
        )


def derive_poi_proximity_nodes(activity_pools: Dict[str, List[int]]) -> List[int]:
    """
    Fallback when ``poi_proximity_nodes.pkl`` is missing: union of semantic pools.

    Excludes home/work (may contain landuse augmentation) and unknown.
    """
    skip = {"home", "work", "unknown"}
    nodes: set[int] = set()
    for label, pool in activity_pools.items():
        if label in skip:
            continue
        nodes.update(int(n) for n in pool)
    return sorted(nodes)


def save_poi_proximity_nodes(
    cache_dir: str,
    city_name: str,
    nodes: List[int],
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    path = os.path.join(
        activity_pool_cache_dir(
            cache_dir,
            city_name,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        ),
        POI_PROXIMITY_NODES_FILENAME,
    )
    with open(path, "wb") as f:
        pickle.dump(nodes, f)
    return path


def load_poi_proximity_nodes(
    cache_dir: str,
    city_name: str,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> Optional[List[int]]:
    path = os.path.join(
        activity_pool_cache_dir(
            cache_dir,
            city_name,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        ),
        POI_PROXIMITY_NODES_FILENAME,
    )
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def save_final_activity_pools(
    cache_dir: str,
    city_name: str,
    pools: Dict[str, List[int]],
    poi_proximity_nodes: Optional[List[int]] = None,
    *,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    path = final_activity_pools_pickle_path(
        cache_dir,
        city_name,
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
    )
    with open(path, "wb") as f:
        pickle.dump(pools, f)
    if poi_proximity_nodes is not None:
        prox_path = save_poi_proximity_nodes(
            cache_dir,
            city_name,
            poi_proximity_nodes,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        )
        print(f"  ✓ Cached POI-proximity nodes ({len(poi_proximity_nodes)}): {prox_path}")
    return path


def try_load_final_activity_pools(
    G,
    *,
    cache_dir: str,
    city_name: str,
    proximity_m: float = DEFAULT_PROXIMITY_M,
    home_work_augmentation_fraction: float = DEFAULT_HOME_WORK_AUGMENTATION_FRACTION,
    activity_pool_seed: Optional[int] = DEFAULT_ACTIVITY_POOL_SEED,
    osm_backend: str = "pbf",
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_region_id: Optional[str] = None,
) -> Optional[Tuple[Dict[str, List[int]], List[int]]]:
    """
    Load final activity pools from cache when pickle + metadata match current parameters.
    Returns None if cache is missing or incompatible (caller should rebuild).
    """
    cache_path = activity_pool_cache_dir(
        cache_dir,
        city_name,
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
    )
    pools_path = os.path.join(cache_path, FINAL_POOLS_FILENAME)
    expected = build_pool_metadata_expectation(
        G,
        city_name=city_name,
        proximity_m=proximity_m,
        home_work_augmentation_fraction=home_work_augmentation_fraction,
        activity_pool_seed=activity_pool_seed,
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
        pbf_feature_mode=pbf_feature_mode,
        pbf_region_id=pbf_region_id,
    )
    cached_meta = _load_metadata(cache_path)
    mismatches = metadata_mismatches(cached_meta, expected)

    if not os.path.isfile(pools_path):
        if mismatches:
            print(
                "  → Final activity pools cache missing/incompatible "
                f"({'; '.join(mismatches)}); will rebuild."
            )
        return None

    if mismatches:
        print(
            "  WARNING: final activity pools pickle exists but metadata does not match; "
            "rebuilding.\n    "
            + "\n    ".join(mismatches)
        )
        return None

    with open(pools_path, "rb") as f:
        pools = pickle.load(f)
    prox = load_poi_proximity_nodes(
        cache_dir,
        city_name,
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
    )
    if prox is None:
        prox = derive_poi_proximity_nodes(pools)
        print(
            f"  WARNING: {POI_PROXIMITY_NODES_FILENAME} missing; "
            f"derived {len(prox)} POI-proximity nodes from semantic activity pools."
        )
    print(
        f"  ✓ Loaded final activity pools from cache ({len(pools)} activity types):\n"
        f"    {pools_path}"
    )
    print(f"  ✓ POI-proximity nodes for local unknown assignment: {len(prox)}")
    if cached_meta:
        log_cached_pool_fallbacks(cached_meta)
        sizes = cached_meta.get("pool_sizes") or {}
        if sizes:
            print("  Cached pool sizes:")
            for label in ACTIVITY_LABELS:
                if label in sizes:
                    fb = ""
                    fallback = cached_meta.get("fallback_to_all_nodes") or {}
                    if fallback.get(label):
                        fb = " [FALLBACK: all nodes]"
                    print(f"    {label}: {sizes[label]}{fb}")
    return pools, prox


def _nearest_node_within_radius(
    *,
    G,
    tree,
    node_ids: np.ndarray,
    lat: float,
    lon: float,
    proximity_m: float,
    radius_rad: float,
    stats: WarningStats,
) -> Optional[int]:
    """Return nearest road node if great-circle distance <= proximity_m, else None."""
    try:
        if tree is not None:
            q = np.array([[math.radians(lat), math.radians(lon)]])
            dist_rad, idxs = tree.query(q, k=1)
            if dist_rad.size and dist_rad[0, 0] <= radius_rad:
                candidate = int(node_ids[idxs[0, 0]])
                node_data = G.nodes[candidate]
                dist_m = ox.distance.great_circle(lat, lon, node_data['y'], node_data['x'])
                if dist_m <= proximity_m:
                    return candidate
            return None

        nearby_nodes = ox.nearest_nodes(G, lon, lat, return_dist=False)
        candidates = nearby_nodes if isinstance(nearby_nodes, (list, tuple)) else [nearby_nodes]
        for node in candidates:
            node_data = G.nodes[node]
            dist = ox.distance.great_circle(lat, lon, node_data['y'], node_data['x'])
            if dist <= proximity_m:
                return int(node)
        return None
    except Exception as exc:
        stats.bump(
            "nearest_node_lookup_failed",
            f"nearest-node lookup failed at ({lat:.5f}, {lon:.5f}): {exc}",
        )
        return None


def _augment_home_work_pools(
    activity_pools: Dict[str, set],
    all_nodes: List[int],
    *,
    home_work_augmentation_fraction: float,
    activity_pool_seed: Optional[int],
) -> None:
    """
    Broaden home/work pools with independent random subsets of all graph nodes.

    OSM residential/work landuse tags are unreliable; this intentional augmentation
    keeps home/work sampling from collapsing to a tiny tagged subset.
    """
    if activity_pool_seed is None:
        print(
            "  WARNING: activity_pool_seed=None; home/work augmentation sampling is "
            "NONDETERMINISTIC"
        )
    else:
        print(
            f"  Using activity_pool_seed={activity_pool_seed} for home/work augmentation "
            f"(fraction={home_work_augmentation_fraction})"
        )

    rng = np.random.default_rng(activity_pool_seed)
    n_extra = int(len(all_nodes) * home_work_augmentation_fraction)
    n_extra = max(0, min(n_extra, len(all_nodes)))
    if n_extra == 0:
        return
    extra_home = rng.choice(all_nodes, size=n_extra, replace=False)
    extra_work = rng.choice(all_nodes, size=n_extra, replace=False)
    activity_pools['home'].update(int(x) for x in extra_home)
    activity_pools['work'].update(int(x) for x in extra_work)
    print(
        f"  Augmented home/work pools with independent {n_extra}-node samples each "
        f"({home_work_augmentation_fraction:.0%} of {len(all_nodes)} nodes)"
    )


def build_activity_node_pools(
    G,
    *,
    city_name: str,
    proximity_m: float = 200,
    cache_dir: str = "data",
    activity_pool_seed: Optional[int] = DEFAULT_ACTIVITY_POOL_SEED,
    home_work_augmentation_fraction: float = DEFAULT_HOME_WORK_AUGMENTATION_FRACTION,
    force_osm_context: bool = False,
    osm_context_root: Optional[str] = None,
    osm_overpass_cache_dir: Optional[str] = None,
    osm_backend: str = "pbf",
    pbf_cache_dir: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    osmium_bin: Optional[str] = None,
) -> Tuple[Dict[str, List[int]], List[int]]:
    """
    Build activity-aware candidate node pools based on OSM features.

    Amenity/POI features are loaded from the shared classified OSM context
    (``src.spatial.osm_context``). Home/work landuse queries remain target-only
    in this module (PBF by default, or Overpass).

    For each classified amenity feature, maps to the **nearest road-graph node
    within proximity_m**. Home/work pools additionally include independent
    reproducible random subsets of all graph nodes (default seed 42).

    Default ``osm_backend='pbf'`` (official paper path). ``osmium_extract``
    requires ``--osmium-bin`` or ``OSMIUM_BIN``. Failures raise; no Overpass fallback.

    Returns:
        Dictionary mapping activity labels to lists of candidate OSM node IDs
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import multiprocessing as mp

    if not city_name:
        raise ValueError("city_name is required for activity pool construction")

    backend = str(osm_backend or "pbf").strip().lower()
    if backend not in {"overpass", "pbf"}:
        raise ValueError(f"Unknown osm_backend={osm_backend!r}; expected 'overpass' or 'pbf'")

    stats = WarningStats()
    print(
        f"  Building activity-aware node pools for {city_name} "
        f"(nearest node within {proximity_m}m, osm_backend={backend})..."
    )

    nodes_gdf = ox.graph_to_gdfs(G, nodes=True, edges=False)
    bbox = nodes_gdf.total_bounds  # [minx, miny, maxx, maxy]
    bbox_list = [float(x) for x in bbox]

    all_nodes = list(G.nodes())
    activity_pools: Dict[str, set] = defaultdict(set)
    poi_proximity_nodes: set[int] = set()

    node_ids = np.array(all_nodes)
    node_lats = np.array([G.nodes[n]['y'] for n in node_ids])
    node_lons = np.array([G.nodes[n]['x'] for n in node_ids])
    node_coords_rad = np.vstack([np.radians(node_lats), np.radians(node_lons)]).T
    tree = None
    radius_rad = proximity_m / EARTH_RADIUS_M
    try:
        from sklearn.neighbors import BallTree
        tree = BallTree(node_coords_rad, metric='haversine')
    except Exception as exc:
        stats.record(
            "balltree_unavailable",
            f"    WARNING: BallTree unavailable ({exc}); using per-feature nearest_nodes fallback",
        )

    cache_path = _cache_dir_for_city(
        cache_dir,
        city_name,
        osm_backend=backend,
        pbf_processing_mode=pbf_processing_mode,
    )
    expected_meta = _expected_metadata(
        city_name=city_name,
        proximity_m=proximity_m,
        home_work_augmentation_fraction=home_work_augmentation_fraction,
        activity_pool_seed=activity_pool_seed,
        bbox=bbox,
        osm_backend=backend,
        pbf_processing_mode=pbf_processing_mode,
        pbf_feature_mode=pbf_feature_mode,
        pbf_region_id=pbf_region_id,
    )
    cached_meta = _load_metadata(cache_path)
    cache_ok = _metadata_compatible(cached_meta, expected_meta, stats)

    residential_cache = os.path.join(cache_path, "residential.pkl")
    residential_geojson = os.path.join(cache_path, "residential.geojson")
    work_cache = os.path.join(cache_path, "work.pkl")
    work_geojson = os.path.join(cache_path, "work.geojson")

    t_start_total = time.time()
    timing_detail: Dict[str, Any] = {"osm_backend": backend}

    # --- amenity-tagged activities from shared OSM context ---
    context_root = osm_context_root or os.path.join(cache_dir, "osm_context")
    overpass_cache = osm_overpass_cache_dir or os.path.join(cache_dir, "osm_cache")
    pbf_cache = pbf_cache_dir or os.path.join(cache_dir, "pbf_cache")
    osm_alias = str(city_name).strip()
    ctx_id_kwargs: Dict[str, Any] = {"osm_backend": backend}
    if backend == "pbf":
        ctx_id_kwargs.update(
            {
                "pbf_feature_mode": pbf_feature_mode,
                "pbf_processing_mode": pbf_processing_mode,
                "pbf_region_id": pbf_region_id,
            }
        )
    ctx_id = osm_context_id(bbox_list, **ctx_id_kwargs)
    print(
        f"    Loading classified OSM context for activity pools "
        f"(alias={osm_alias!r}, context_id={ctx_id}, backend={backend}, "
        f"bbox={bbox_list})..."
    )
    t_amenities_query = time.time()
    ensure_kwargs: Dict[str, Any] = {
        "bbox": bbox_list,
        "output_dir": context_root,
        "area_name": osm_alias,
        "cache_dir": overpass_cache,
        "force": force_osm_context,
        "osm_backend": backend,
    }
    if backend == "pbf":
        ensure_kwargs.update(
            {
                "pbf_cache_dir": pbf_cache,
                "pbf_feature_mode": pbf_feature_mode,
                "pbf_allow_download": pbf_allow_download,
                "pbf_region_id": pbf_region_id,
                "pbf_processing_mode": pbf_processing_mode,
                "osmium_bin": osmium_bin,
            }
        )
    ctx_dir = ensure_osm_context(**ensure_kwargs)
    gdf_classified = load_osm_context(ctx_dir)
    gdf_amenities = classified_features_for_activity_pools(gdf_classified)
    amenities_context_s = time.time() - t_amenities_query
    print(
        f"    Classified OSM features: {len(gdf_classified)} total, "
        f"{len(gdf_amenities)} pool-eligible "
        f"(excluded other/unknown) from {ctx_dir}"
    )
    print(f"    Amenities context load time: {amenities_context_s:0.1f}s")
    timing_detail["amenities_context_s"] = float(amenities_context_s)
    expected_meta["osm_context_dir"] = str(ctx_dir)
    expected_meta["osm_context_id"] = ctx_id
    expected_meta["osm_context_area_name"] = osm_alias
    expected_meta["osm_context_n_classified"] = int(len(gdf_classified))
    expected_meta["osm_context_n_pool_eligible"] = int(len(gdf_amenities))

    print(
        f"    Processing {len(gdf_amenities)} classified amenities "
        f"(nearest node within {proximity_m}m, parallelized)..."
    )
    t_amenities_process = time.time()
    amenity_rows = list(gdf_amenities.iterrows())
    max_workers = min(mp.cpu_count(), 8)

    def process_feature_thread(feature_row):
        _idx, feature = feature_row
        activity_label = feature.get("activity_label")
        if activity_label is None:
            return None
        activity_label = str(activity_label)
        if activity_label in ("other", "unknown", ""):
            return None
        try:
            centroid = feature["geometry"].centroid
            feat_lat, feat_lon = centroid.y, centroid.x
        except Exception as exc:
            stats.bump(
                "feature_geometry_failed",
                f"amenity geometry failed for row {_idx}: {exc}",
            )
            return None

        node = _nearest_node_within_radius(
            G=G,
            tree=tree,
            node_ids=node_ids,
            lat=feat_lat,
            lon=feat_lon,
            proximity_m=proximity_m,
            radius_rad=radius_rad,
            stats=stats,
        )
        if node is None:
            return None
        poi_proximity_nodes.add(node)
        return activity_label, {node}

    processed = 0
    last_progress = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_feature_thread, row) for row in amenity_rows]
        for future in as_completed(futures):
            result = future.result()
            if result:
                activity_label, nearby_nodes = result
                activity_pools[activity_label].update(nearby_nodes)
            processed += 1
            if len(gdf_amenities):
                progress = int((processed / len(gdf_amenities)) * 100)
                if progress >= last_progress + 10:
                    print(
                        f"      {progress}% complete "
                        f"({processed}/{len(gdf_amenities)} amenities)"
                    )
                    last_progress = progress

    print(
        f"    ✓ Processed all {len(gdf_amenities)} classified amenities "
        f"(parallelized with {max_workers} threads)"
    )
    amenities_process_s = time.time() - t_amenities_process
    print(f"    Amenities processing time: {amenities_process_s:0.1f}s")
    timing_detail["amenities_process_s"] = float(amenities_process_s)

    # --- home/work landuse (Overpass or PBF) ---
    home_radius_m = proximity_m * 2
    home_radius_rad = home_radius_m / EARTH_RADIUS_M
    work_radius_m = proximity_m * 2
    work_radius_rad = work_radius_m / EARTH_RADIUS_M
    gdf_residential = None
    gdf_work = None
    landuse_meta: Dict[str, Any] = {}

    try:
        t_landuse_query = time.time()
        if (
            cache_ok
            and os.path.exists(residential_cache)
            and os.path.exists(work_cache)
        ):
            print("    Loading cached residential/work landuse areas...")
            with open(residential_cache, "rb") as f:
                gdf_residential = pickle.load(f)
            with open(work_cache, "rb") as f:
                gdf_work = pickle.load(f)
            print(
                f"    Loaded {len(gdf_residential)} residential + "
                f"{len(gdf_work)} work areas from cache"
            )
            landuse_meta = {"source": "pickle_cache", "cache_hit": True}
        elif backend == "pbf":
            from src.spatial.osm_pbf import retrieve_landuse_features_pbf

            print(
                "    Retrieving landuse from PBF "
                f"(processing={pbf_processing_mode})..."
            )
            gdf_residential, gdf_work, landuse_meta = retrieve_landuse_features_pbf(
                bbox_list,
                pbf_cache_dir=pbf_cache,
                feature_mode=pbf_feature_mode,
                allow_download=pbf_allow_download,
                region_id=pbf_region_id,
                processing_mode=pbf_processing_mode,
                osmium_bin=osmium_bin,
            )
            with open(residential_cache, "wb") as f:
                pickle.dump(gdf_residential, f)
            with open(work_cache, "wb") as f:
                pickle.dump(gdf_work, f)
            print(
                f"    Cached landuse: residential={len(gdf_residential)} "
                f"work={len(gdf_work)}"
            )
            for path, gdf in (
                (residential_geojson, gdf_residential),
                (work_geojson, gdf_work),
            ):
                try:
                    if len(gdf):
                        gdf.to_file(path, driver="GeoJSON")
                except Exception as exc:
                    stats.record(
                        "geojson_save_failed",
                        f"    WARNING: Could not save landuse GeoJSON {path}: {exc}",
                    )
        else:
            print("    Querying OSM landuse for home (residential) via Overpass...")
            gdf_residential = ox.features.features_from_bbox(
                bbox=bbox, tags={"landuse": "residential"}
            )
            print(f"    Retrieved {len(gdf_residential)} residential areas")
            print(
                "    Querying OSM landuse for work "
                "(commercial/industrial/retail) via Overpass..."
            )
            gdf_work = ox.features.features_from_bbox(
                bbox=bbox, tags={"landuse": ["commercial", "industrial", "retail"]}
            )
            print(f"    Retrieved {len(gdf_work)} work-related areas")
            with open(residential_cache, "wb") as f:
                pickle.dump(gdf_residential, f)
            with open(work_cache, "wb") as f:
                pickle.dump(gdf_work, f)
            landuse_meta = {"source": "overpass_ox", "cache_hit": False}
            for path, gdf in (
                (residential_geojson, gdf_residential),
                (work_geojson, gdf_work),
            ):
                try:
                    gdf.to_file(path, driver="GeoJSON")
                    print(f"    Saved portable GeoJSON to {path}")
                except Exception as exc:
                    stats.record(
                        "geojson_save_failed",
                        f"    WARNING: Could not save landuse GeoJSON {path}: {exc}",
                    )
        landuse_query_s = time.time() - t_landuse_query
        timing_detail["landuse_query_s"] = float(landuse_query_s)
        timing_detail["landuse"] = landuse_meta
        print(f"    Landuse query time: {landuse_query_s:0.1f}s")
        expected_meta["n_residential_features"] = int(len(gdf_residential))
        expected_meta["n_work_landuse_features"] = int(len(gdf_work))
    except Exception as exc:
        if backend == "pbf":
            raise RuntimeError(
                f"PBF landuse retrieval failed for {city_name} "
                f"(osm_backend='pbf'); not falling back to Overpass: {exc}"
            ) from exc
        stats.record(
            "residential_query_failed",
            f"    WARNING: landuse retrieval failed: {exc}",
        )
        stats.bump("work_query_failed")
        gdf_residential = None
        gdf_work = None

    if gdf_residential is not None:
        print(
            f"    Processing {len(gdf_residential)} residential areas "
            f"(nearest node within {home_radius_m}m)..."
        )
        t_res_process = time.time()
        total_residential = len(gdf_residential)
        for i, (_idx, area) in enumerate(gdf_residential.iterrows(), 1):
            try:
                centroid = area["geometry"].centroid
                lat, lon = centroid.y, centroid.x
            except Exception as exc:
                stats.bump("feature_geometry_failed", f"residential geometry failed: {exc}")
                continue
            node = _nearest_node_within_radius(
                G=G,
                tree=tree,
                node_ids=node_ids,
                lat=lat,
                lon=lon,
                proximity_m=home_radius_m,
                radius_rad=home_radius_rad,
                stats=stats,
            )
            if node is not None:
                activity_pools["home"].add(node)
            if total_residential and (
                i % max(1, total_residential // 10) == 0 or i == total_residential
            ):
                print(
                    f"      {int(100 * i / total_residential)}% complete "
                    f"({i}/{total_residential} residential areas)"
                )
        print("    ✓ Processed residential areas")
        print(f"    Residential processing time: {time.time() - t_res_process:0.1f}s")

    if gdf_work is not None:
        print(
            f"    Processing {len(gdf_work)} work areas "
            f"(nearest node within {work_radius_m}m)..."
        )
        t_work_process = time.time()
        total_work = len(gdf_work)
        for i, (_idx, area) in enumerate(gdf_work.iterrows(), 1):
            try:
                centroid = area["geometry"].centroid
                lat, lon = centroid.y, centroid.x
            except Exception as exc:
                stats.bump("feature_geometry_failed", f"work geometry failed: {exc}")
                continue
            node = _nearest_node_within_radius(
                G=G,
                tree=tree,
                node_ids=node_ids,
                lat=lat,
                lon=lon,
                proximity_m=work_radius_m,
                radius_rad=work_radius_rad,
                stats=stats,
            )
            if node is not None:
                activity_pools["work"].add(node)
            if total_work and (i % max(1, total_work // 10) == 0 or i == total_work):
                print(
                    f"      {int(100 * i / total_work)}% complete ({i}/{total_work} work areas)"
                )
        print("    ✓ Processed work areas")
        print(f"    Work processing time: {time.time() - t_work_process:0.1f}s")

    _augment_home_work_pools(
        activity_pools,
        all_nodes,
        home_work_augmentation_fraction=home_work_augmentation_fraction,
        activity_pool_seed=activity_pool_seed,
    )

    fallback_labels: List[str] = []
    result: Dict[str, List[int]] = {}
    poi_proximity_list = sorted(poi_proximity_nodes)
    for activity in ACTIVITY_LABELS:
        if activity == "unknown":
            result[activity] = []
            print(
                "  unknown: no city-wide pool "
                f"(local assignment from {len(poi_proximity_list)} POI-proximity nodes)"
            )
            continue
        if activity in activity_pools and len(activity_pools[activity]) > 0:
            result[activity] = list(activity_pools[activity])
        else:
            fallback_labels.append(activity)
            result[activity] = all_nodes.copy()
            print(
                f"  WARNING: activity pool for {activity} is empty; "
                "using all OSM nodes as fallback."
            )

    total_s = time.time() - t_start_total
    timing_detail["total_s"] = float(total_s)
    metadata = {
        **expected_meta,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pool_sizes": {label: len(result[label]) for label in ACTIVITY_LABELS},
        "poi_proximity_node_count": len(poi_proximity_list),
        "fallback_to_all_nodes": {label: label in fallback_labels for label in ACTIVITY_LABELS},
        "timing_detail": timing_detail,
        "warning_counts": {
            "osm_amenity_query_failed": stats.osm_amenity_query_failed,
            "residential_query_failed": stats.residential_query_failed,
            "work_query_failed": stats.work_query_failed,
            "feature_geometry_failed": stats.feature_geometry_failed,
            "nearest_node_lookup_failed": stats.nearest_node_lookup_failed,
            "balltree_unavailable": stats.balltree_unavailable,
            "geojson_save_failed": stats.geojson_save_failed,
            "cache_metadata_mismatch": stats.cache_metadata_mismatch,
        },
    }
    _write_metadata(cache_path, metadata)

    print("  Final activity pool sizes:")
    for activity in ACTIVITY_LABELS:
        fb = " [FALLBACK: all nodes]" if activity in fallback_labels else ""
        print(f"    {activity}: {len(result[activity])} candidate nodes{fb}")
    if fallback_labels:
        print(f"  WARNING: pools using all-node fallback: {', '.join(fallback_labels)}")

    print("  Warning summary:")
    print(f"    osm_amenity_query_failed: {stats.osm_amenity_query_failed}")
    print(f"    residential_query_failed: {stats.residential_query_failed}")
    print(f"    work_query_failed: {stats.work_query_failed}")
    print(f"    feature_geometry_failed: {stats.feature_geometry_failed}")
    print(f"    nearest_node_lookup_failed: {stats.nearest_node_lookup_failed}")
    print(f"    balltree_unavailable: {stats.balltree_unavailable}")
    print(f"    geojson_save_failed: {stats.geojson_save_failed}")
    print(f"    cache_metadata_mismatch: {stats.cache_metadata_mismatch}")

    print(f"  Total pool build time: {total_s:0.1f}s")
    return result, poi_proximity_list


def sample_from_activity_pool(
    activity_label: str,
    activity_pools: Dict[str, List[int]],
    n: int = 1,
    all_nodes: Optional[List[int]] = None,
    rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
) -> List[int]:
    """
    Sample n nodes from the activity-specific candidate pool.

    ``unknown`` never uses a city-wide fallback; return ``[]`` and let the caller
    assign locally via :mod:`src.spatial.unknown_assignment`.
    """
    if activity_label == "unknown":
        return []

    pool = activity_pools.get(activity_label, [])

    if not pool:
        if all_nodes:
            pool = all_nodes
        else:
            return []

    chooser = rng.choice if rng is not None else np.random.choice
    replace = n >= len(pool)
    return list(chooser(pool, size=n, replace=replace))
