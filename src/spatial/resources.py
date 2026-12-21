import hashlib
import json
import os
import pickle
import time
import requests
import osmnx as ox
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
import pytz

from src.config.cities import (
    CITY_CONFIGS,
    city_bbox_for_osmnx,
    city_short_code,
    city_study_bbox_fingerprint,
    get_city_bbox,
    legacy_spatial_cache_city_keys,
    list_city_keys,
    study_bbox_city_key,
)

# Spatial constants/resources
SEDAC_TIFF_URL = "https://data.ghg.center/sedac-popdensity-yeargrid5yr-v4.11/gpw_v4_population_density_rev11_2020_30_sec_2020.tif"
POPULATION_TIFF_BASENAME = "gpw_v4_population_density_rev11_2020_30_sec_2020.tif"
# Unified cache root: city files are prefixed by target_city; global raster lives under shared/.
DEFAULT_SPATIAL_DATA_DIR = "data/spatial"
SHARED_SPATIAL_SUBDIR = "shared"

# Multiply edge speed_kph by this factor (and scale travel_time inversely) after graph load.
# Values < 1.0 increase travel times vs. raw speed-limit routing.
# Applied in-memory on every run; cached GraphML stays uncorrected (raw OSMnx speeds).
SPEED_CORRECTION_FACTOR = 0.75
GRAPH_CACHE_METADATA_VERSION = 1
POPULATION_CACHE_METADATA_VERSION = 2

# Optional Overpass endpoint override (e.g. https://overpass.osm.ch/api/interpreter).
OSMNX_OVERPASS_URL_ENV = "OSMNX_OVERPASS_URL"


def apply_osmnx_overpass_url_from_env() -> Optional[str]:
    """If ``OSMNX_OVERPASS_URL`` is set, apply it to ``ox.settings.overpass_url``.

    Returns the applied URL, or ``None`` when the env var is unset/empty (default
    OSMnx endpoint unchanged). Does not affect cache identities.
    """
    raw = os.environ.get(OSMNX_OVERPASS_URL_ENV)
    if raw is None or not str(raw).strip():
        return None
    url = str(raw).strip().rstrip("/")
    ox.settings.overpass_url = url
    print(f"  OSMnx overpass_url (from {OSMNX_OVERPASS_URL_ENV}) = {url}")
    return url


def osmnx_has_graph_from_pbf() -> bool:
    """True when installed OSMnx exposes ``ox.graph.graph_from_pbf`` (OSMnx ≥ 2.2)."""
    graph_mod = getattr(ox, "graph", None)
    fn = getattr(graph_mod, "graph_from_pbf", None) if graph_mod is not None else None
    return callable(fn)


def require_osmnx_graph_from_pbf():
    """Return ``ox.graph.graph_from_pbf`` or raise a clear upgrade error."""
    if not osmnx_has_graph_from_pbf():
        ver = getattr(ox, "__version__", "unknown")
        raise RuntimeError(
            "Road-graph build with osm_backend='pbf' requires OSMnx >= 2.2.0 "
            f"with ox.graph.graph_from_pbf (installed osmnx={ver!r}). "
            "Upgrade with: pip install 'osmnx[pbf]>=2.2.0' "
            "(pyosmium/osmium must also be installed)."
        )
    return ox.graph.graph_from_pbf


def truncate_graph_to_osmnx_bbox(
    G: Any,
    bbox_lonlat: Tuple[float, float, float, float],
    *,
    truncate_by_edge: bool = False,
) -> Any:
    """Clip a graph to ``(min_lon, min_lat, max_lon, max_lat)``.

    Matches ``ox.graph_from_bbox`` default clipping
    (``truncate_by_edge=False``): osmium complete-way extracts can retain
    nodes outside the requested bbox; ``graph_from_pbf`` does not clip them.
    """
    return ox.truncate.truncate_graph_bbox(
        G, bbox_lonlat, truncate_by_edge=truncate_by_edge
    )


def retain_largest_weakly_connected_component(G: Any) -> Any:
    """Keep only the largest weakly connected component (OSMnx ``retain_all=False``)."""
    return ox.truncate.largest_component(G, strongly=False)


def finalize_pbf_graph_to_bbox(
    G: Any,
    bbox_lonlat: Tuple[float, float, float, float],
    *,
    truncate_by_edge: bool = False,
) -> Any:
    """Clip then retain largest WCC — same end state as ``graph_from_bbox``.

    Order matches OSMnx 2.2 ``graph_from_bbox(..., retain_all=False,
    truncate_by_edge=False)``: bbox truncate first, then largest weakly
    connected component (clipping can disconnect the graph).
    """
    G = truncate_graph_to_osmnx_bbox(
        G, bbox_lonlat, truncate_by_edge=truncate_by_edge
    )
    return retain_largest_weakly_connected_component(G)


def build_drive_graph_from_pbf(
    *,
    bbox_lonlat: Tuple[float, float, float, float],
    pbf_cache_dir: str,
    osmium_bin: Optional[str] = None,
    allow_download: bool = True,
    region_id: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Build an OSMnx drive graph from Geofabrik PBF via osmium bbox extract.

    Reuses the same regional / ``bbox.osm.pbf`` cache layout as amenity labelling
    (``ensure_regional_and_bbox_pbf``). Does not call Overpass.

    After ``graph_from_pbf``, clips to ``bbox_lonlat`` with
    ``truncate_by_edge=False`` and retains the largest weakly connected
    component so the result matches ``graph_from_bbox(..., retain_all=False,
    truncate_by_edge=False)``. Load uses ``retain_all=True`` so a pre-clip
    WCC filter cannot drop in-bbox components before truncation.
    """
    from pathlib import Path

    from src.spatial.osm_pbf import ensure_regional_and_bbox_pbf

    t_build0 = time.perf_counter()
    graph_from_pbf = require_osmnx_graph_from_pbf()
    t_extract0 = time.perf_counter()
    extract = ensure_regional_and_bbox_pbf(
        bbox_lonlat,
        pbf_cache_dir=Path(pbf_cache_dir),
        osmium_bin=osmium_bin,
        allow_download=allow_download,
        region_id=region_id,
        reuse_existing_extract=True,
    )
    ensure_bbox_pbf_s = float(time.perf_counter() - t_extract0)
    bbox_pbf = str(extract["bbox_pbf"])
    print(
        f"  → Building drive graph from local PBF via ox.graph.graph_from_pbf: "
        f"{bbox_pbf}",
        flush=True,
    )
    try:
        t_gfp0 = time.perf_counter()
        G = graph_from_pbf(
            bbox_pbf,
            network_type="drive",
            simplify=False,
            retain_all=True,
        )
        graph_from_pbf_s = float(time.perf_counter() - t_gfp0)
    except Exception as exc:
        raise RuntimeError(
            f"Road-graph build via ox.graph.graph_from_pbf failed for "
            f"PBF={bbox_pbf!r}. No Overpass fallback. "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
    # Equivalence with graph_from_bbox(..., retain_all=False, truncate_by_edge=False):
    # osmium complete-way extracts retain endpoints beyond the clip box; clipping
    # can disconnect the graph, so re-select the largest WCC after truncate.
    t_fin0 = time.perf_counter()
    G = finalize_pbf_graph_to_bbox(
        G, bbox_lonlat, truncate_by_edge=False
    )
    finalize_bbox_wcc_s = float(time.perf_counter() - t_fin0)
    build_total_s = float(time.perf_counter() - t_build0)
    print(
        f"  ✓ PBF→drive graph timings: graph_from_pbf={graph_from_pbf_s:.1f}s, "
        f"bbox_extract={ensure_bbox_pbf_s:.1f}s, "
        f"clip+WCC={finalize_bbox_wcc_s:.1f}s, total={build_total_s:.1f}s",
        flush=True,
    )
    osmium_extract = extract.get("osmium_extract")
    osmium_extract = osmium_extract if isinstance(osmium_extract, dict) else {}
    meta = {
        "source": "pbf",
        "bbox_pbf": bbox_pbf,
        "bbox_lonlat": [float(x) for x in bbox_lonlat],
        "truncate_by_edge": False,
        "retain_all": False,
        "geofabrik_region": extract.get("geofabrik_region"),
        "osmium_extract": extract.get("osmium_extract"),
        "regional_pbf": extract.get("regional_pbf"),
        "derived_dir": extract.get("derived_dir"),
        "timing": {
            "ensure_bbox_pbf_s": ensure_bbox_pbf_s,
            "graph_from_pbf_s": graph_from_pbf_s,
            "finalize_bbox_wcc_s": finalize_bbox_wcc_s,
            "build_total_s": build_total_s,
            "bbox_extract_cache_hit": osmium_extract.get("cache_hit"),
            "bbox_extract_elapsed_s": osmium_extract.get("elapsed_s"),
        },
    }
    return G, meta


def build_or_download_drive_graph_on_cache_miss(
    *,
    osm_backend: str,
    target_city: str,
    display_name: str,
    study_bbox: Tuple[float, float, float, float],
    osmnx_bbox: Tuple[float, float, float, float],
    graphml_path: str,
    pbf_cache_dir: str,
    osmium_bin: Optional[str] = None,
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Build drive graph when GraphML cache misses.

    Default ``osm_backend='pbf'`` uses Geofabrik + osmium bbox extract +
    ``ox.graph.graph_from_pbf`` (no Overpass). ``osm_backend='overpass'`` uses
    ``ox.graph_from_bbox``. Failures raise loudly with no silent cross-backend
    fallback.

    Returns ``(G, road_graph_meta)`` including a ``timing`` dict (e.g.
    ``graph_from_pbf_s`` on the PBF path).
    """
    backend = normalize_osm_backend(osm_backend)
    if backend == "pbf":
        print(
            f"  → Building OSM graph for {display_name} from Geofabrik PBF "
            f"(bbox lon/lat {osmnx_bbox})...",
            flush=True,
        )
        try:
            G, meta = build_drive_graph_from_pbf(
                bbox_lonlat=osmnx_bbox,
                pbf_cache_dir=pbf_cache_dir,
                osmium_bin=osmium_bin,
                allow_download=pbf_allow_download,
                region_id=pbf_region_id,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Road-graph build via local PBF failed for "
                f"city={target_city!r} (graph cache miss at {graphml_path}). "
                f"No Overpass fallback when osm_backend='pbf'. "
                f"Underlying error: {type(exc).__name__}: {exc}"
            ) from exc
        meta = dict(meta)
        meta["graph_cache"] = "miss_built"
        return G, meta

    apply_osmnx_overpass_url_from_env()
    print(
        f"  → Downloading OSM graph for {display_name} "
        f"(bbox lat/lon {study_bbox})...",
        flush=True,
    )
    try:
        t0 = time.perf_counter()
        G = ox.graph_from_bbox(
            osmnx_bbox,
            network_type="drive",
            simplify=False,
        )
        graph_from_bbox_s = float(time.perf_counter() - t0)
    except Exception as exc:
        raise RuntimeError(
            f"Road-graph download via Overpass/OSMnx failed for "
            f"city={target_city!r} (graph cache miss at {graphml_path}). "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
    print(
        f"  ✓ Overpass→drive graph timing: graph_from_bbox={graph_from_bbox_s:.1f}s",
        flush=True,
    )
    return G, {
        "source": "overpass",
        "graph_cache": "miss_built",
        "timing": {"graph_from_bbox_s": graph_from_bbox_s},
    }


def normalize_osm_backend(osm_backend: Optional[str]) -> str:
    backend = str(osm_backend or "pbf").strip().lower()
    if backend not in {"overpass", "pbf"}:
        raise ValueError(f"Unknown osm_backend={osm_backend!r}; expected 'overpass' or 'pbf'")
    return backend


def validate_pbf_spatial_options(
    *,
    osm_backend: str,
    pbf_processing_mode: str = "osmium_extract",
    osmium_bin: Optional[str] = None,
    pbf_allow_download: bool = True,
) -> str:
    """Validate PBF options early; raise loudly (no Overpass fallback)."""
    backend = normalize_osm_backend(osm_backend)
    if backend != "pbf":
        return backend
    from src.spatial.osm_pbf import normalize_pbf_processing_mode, resolve_osmium_bin

    proc = normalize_pbf_processing_mode(pbf_processing_mode)
    if proc == "osmium_extract":
        resolve_osmium_bin(osmium_bin)
    if not pbf_allow_download:
        print("  PBF: download disabled (regional PBF must already be cached)")
    return backend


def activity_pool_kwargs_from_options(
    *,
    osm_backend: str = "pbf",
    pbf_cache_dir: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    osmium_bin: Optional[str] = None,
    force_osm_context: bool = False,
) -> Dict[str, Any]:
    """Kwargs shared by ``ensure_spatial_resources`` / pool builders."""
    backend = validate_pbf_spatial_options(
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
        osmium_bin=osmium_bin,
        pbf_allow_download=pbf_allow_download,
    )
    return {
        "force_osm_context": bool(force_osm_context),
        "osm_backend": backend,
        "pbf_cache_dir": pbf_cache_dir,
        "pbf_processing_mode": str(pbf_processing_mode),
        "pbf_feature_mode": str(pbf_feature_mode),
        "pbf_allow_download": bool(pbf_allow_download),
        "pbf_region_id": pbf_region_id,
        "osmium_bin": osmium_bin,
    }


def load_activity_pool_resource_meta(
    data_dir: str,
    target_city: str,
    *,
    osm_backend: str = "pbf",
    pbf_cache_dir: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    osmium_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize activity-pool / PBF cache identity for generation metadata."""
    from src.spatial.activity_pools import (
        activity_pool_cache_dir,
        activity_pool_metadata_path,
    )

    backend = normalize_osm_backend(osm_backend)
    resolved_pbf_cache = pbf_cache_dir or os.path.join(data_dir, "pbf_cache")
    pool_leaf = activity_pool_cache_dir(
        data_dir,
        target_city,
        osm_backend=backend,
        pbf_processing_mode=pbf_processing_mode,
    )
    meta_path = activity_pool_metadata_path(
        data_dir,
        target_city,
        osm_backend=backend,
        pbf_processing_mode=pbf_processing_mode,
    )
    pool_meta: Dict[str, Any] = {}
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            pool_meta = json.load(f)

    timing = pool_meta.get("timing_detail") or {}
    landuse = timing.get("landuse") if isinstance(timing, dict) else None
    landuse = landuse if isinstance(landuse, dict) else {}
    regional = landuse.get("regional_pbf") if isinstance(landuse.get("regional_pbf"), dict) else {}
    extract = (
        landuse.get("osmium_extract") if isinstance(landuse.get("osmium_extract"), dict) else {}
    )
    tags_filter = (
        landuse.get("osmium_tags_filter")
        if isinstance(landuse.get("osmium_tags_filter"), dict)
        else {}
    )

    return {
        "osm_backend": backend,
        "pbf_processing_mode": (
            str(pbf_processing_mode) if backend == "pbf" else None
        ),
        "pbf_feature_mode": str(pbf_feature_mode) if backend == "pbf" else None,
        "pbf_cache_dir": str(resolved_pbf_cache) if backend == "pbf" else None,
        "osmium_bin": str(osmium_bin) if (backend == "pbf" and osmium_bin) else None,
        "pbf_region_id": (
            str(pbf_region_id).strip() if (backend == "pbf" and pbf_region_id) else None
        ),
        "pbf_allow_download": bool(pbf_allow_download) if backend == "pbf" else None,
        "activity_pool_cache_dir": pool_leaf,
        "activity_pool_metadata_path": meta_path if os.path.isfile(meta_path) else None,
        "landuse_source": pool_meta.get("landuse_source"),
        "amenities_source": pool_meta.get("amenities_source"),
        "osm_context_id": pool_meta.get("osm_context_id"),
        "osm_context_dir": pool_meta.get("osm_context_dir"),
        "n_residential_features": pool_meta.get("n_residential_features"),
        "n_work_landuse_features": pool_meta.get("n_work_landuse_features"),
        "pool_sizes": pool_meta.get("pool_sizes"),
        "fallback_to_all_nodes": pool_meta.get("fallback_to_all_nodes"),
        "warning_counts": pool_meta.get("warning_counts"),
        "pbf_cache_reuse": (
            {
                "regional_pbf_path": regional.get("path"),
                "regional_cache_hit": regional.get("cache_hit"),
                "bbox_extract_path": extract.get("path"),
                "bbox_extract_cache_hit": extract.get("cache_hit"),
                "landuse_tags_filter_path": tags_filter.get("path"),
                "landuse_tags_filter_cache_hit": tags_filter.get("cache_hit"),
                "geofabrik_region_id": (landuse.get("geofabrik_region") or {}).get("id")
                if isinstance(landuse.get("geofabrik_region"), dict)
                else None,
            }
            if backend == "pbf"
            else None
        ),
        "timing_detail": timing or None,
    }


# Re-export city config for backward compatibility (prefer src.config.cities).
__all__ = [
    "CITY_CONFIGS",
    "DEFAULT_SPATIAL_DATA_DIR",
    "OSMNX_OVERPASS_URL_ENV",
    "POPULATION_TIFF_BASENAME",
    "SEDAC_TIFF_URL",
    "SHARED_SPATIAL_SUBDIR",
    "SPEED_CORRECTION_FACTOR",
    "apply_osmnx_overpass_url_from_env",
    "city_short_code",
    "ensure_spatial_resources",
    "list_city_keys",
    "resolve_city_timezone",
    "resolve_population_tiff_path",
]


def _population_metadata_path(pop_pickle: str) -> str:
    return pop_pickle.replace(".pkl", ".metadata.json")


def _graph_cache_paths(
    data_dir: str, target_city: str
) -> Tuple[str, str, Tuple[float, float, float, float], str]:
    """Return (graphml_path, metadata_path, study_bbox, bbox_fingerprint).

    Prefers the active city prefix. For Shenzhen, falls back to existing
    ``shenzhen20km_drive_bbox<fp>.*`` caches without renaming them.
    """
    study_bbox = get_city_bbox(target_city)
    fp = city_study_bbox_fingerprint(target_city)
    chosen_graphml = None
    chosen_meta = None
    for cache_city in legacy_spatial_cache_city_keys(target_city):
        base = f"{cache_city}_drive_bbox{fp}"
        graphml_path = os.path.join(data_dir, f"{base}.graphml")
        metadata_path = os.path.join(data_dir, f"{base}.metadata.json")
        if chosen_graphml is None:
            chosen_graphml = graphml_path
            chosen_meta = metadata_path
        if os.path.isfile(graphml_path):
            return graphml_path, metadata_path, study_bbox, fp
    assert chosen_graphml is not None and chosen_meta is not None
    return chosen_graphml, chosen_meta, study_bbox, fp


def _population_cache_pickle_path(data_dir: str, target_city: str) -> str:
    """Prefer active-city pickle; fall back to legacy Shenzhen alias files."""
    preferred = None
    for cache_city in legacy_spatial_cache_city_keys(target_city):
        path = os.path.join(data_dir, f"{cache_city}_population_cumulative.pkl")
        if preferred is None:
            preferred = path
        if os.path.isfile(path):
            return path
    assert preferred is not None
    return preferred


def _legacy_graphml_path(data_dir: str, target_city: str) -> str:
    return os.path.join(data_dir, f"{target_city}_drive.graphml")


def _expected_graph_cache_metadata(
    target_city: str, study_bbox: Tuple[float, float, float, float], fp: str
) -> Dict[str, Any]:
    return {
        "version": GRAPH_CACHE_METADATA_VERSION,
        "target_city": target_city,
        "study_bbox": [float(x) for x in study_bbox],
        "bbox_format": "min_lat,min_lon,max_lat,max_lon",
        "bbox_fingerprint": fp,
    }


def _graph_cache_metadata_mismatches(
    cached: Optional[Dict[str, Any]], expected: Dict[str, Any]
) -> List[str]:
    if cached is None:
        return ["graph metadata file missing"]
    mismatches: List[str] = []
    for key in ("version", "target_city", "bbox_fingerprint"):
        if cached.get(key) != expected.get(key):
            mismatches.append(
                f"{key}: cached={cached.get(key)!r} current={expected.get(key)!r}"
            )
    cached_bbox = cached.get("study_bbox") or []
    expected_bbox = expected.get("study_bbox") or []
    if len(cached_bbox) == len(expected_bbox) == 4:
        if any(abs(float(a) - float(b)) > 1e-6 for a, b in zip(cached_bbox, expected_bbox)):
            mismatches.append(f"study_bbox: cached={cached_bbox} current={expected_bbox}")
    elif cached_bbox != expected_bbox:
        mismatches.append(f"study_bbox: cached={cached_bbox} current={expected_bbox}")
    return mismatches


def _graph_fingerprint(G) -> Dict[str, Any]:
    """Lightweight graph identity for population-cache validation."""
    nodes_gdf = ox.graph_to_gdfs(G, nodes=True, edges=False)
    bounds = tuple(float(x) for x in nodes_gdf.total_bounds)
    node_count = int(G.number_of_nodes())
    edge_count = int(G.number_of_edges())
    digest = hashlib.sha256(f"{node_count}:{edge_count}:{bounds}".encode()).hexdigest()[:16]
    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "bbox": [float(x) for x in bounds],
        "fingerprint": digest,
    }


def _expected_population_metadata(
    target_city: str,
    G,
    tiff_path: str,
    study_bbox: Tuple[float, float, float, float],
    bbox_fingerprint: str,
) -> Dict[str, Any]:
    return {
        "version": POPULATION_CACHE_METADATA_VERSION,
        "target_city": target_city,
        "population_tiff_basename": os.path.basename(tiff_path),
        "study_bbox": [float(x) for x in study_bbox],
        "bbox_fingerprint": bbox_fingerprint,
        **_graph_fingerprint(G),
    }


def _population_metadata_mismatches(
    cached: Optional[Dict[str, Any]], expected: Dict[str, Any]
) -> List[str]:
    if cached is None:
        return ["metadata file missing"]
    mismatches: List[str] = []
    for key in (
        "version",
        "target_city",
        "population_tiff_basename",
        "bbox_fingerprint",
        "node_count",
        "fingerprint",
    ):
        if cached.get(key) != expected.get(key):
            mismatches.append(
                f"{key}: cached={cached.get(key)!r} current={expected.get(key)!r}"
            )
    return mismatches


def _population_map_has_stale_nodes(gdf_cumulative_p, G) -> bool:
    graph_nodes: Set[int] = set(G.nodes())
    for nodes_list in gdf_cumulative_p["intersecting_nodes"]:
        for nid in nodes_list:
            if nid not in graph_nodes:
                return True
    return False


def _load_population_metadata(metadata_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(metadata_path):
        return None
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_population_metadata(metadata_path: str, metadata: Dict[str, Any]) -> None:
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def _apply_speed_correction(G) -> None:
    """Apply SPEED_CORRECTION_FACTOR in-memory; never persist to GraphML."""
    if G.graph.get("speed_correction_applied"):
        return
    print(f"  → Applying speed correction (factor: {SPEED_CORRECTION_FACTOR})...")
    for _u, _v, _k, data in G.edges(keys=True, data=True):
        if "speed_kph" in data:
            data["speed_kph"] *= SPEED_CORRECTION_FACTOR
        if "travel_time" in data:
            data["travel_time"] /= SPEED_CORRECTION_FACTOR
    G.graph["speed_correction_applied"] = True
    print(
        f"  ✓ Speed correction applied in-memory "
        f"(speeds reduced to {SPEED_CORRECTION_FACTOR * 100:.0f}% of limits)"
    )


def resolve_population_tiff_path(data_dir: str) -> str:
    """Path to the global SEDAC population TIFF (shared across all cities).

    Prefers ``{data_dir}/shared/<basename>``. Falls back to a legacy copy at
    ``{data_dir}/<basename>`` if present (older per-city ``*_fresh`` layouts).
    New downloads always go to the shared location.
    """
    shared_dir = os.path.join(data_dir, SHARED_SPATIAL_SUBDIR)
    shared_path = os.path.join(shared_dir, POPULATION_TIFF_BASENAME)
    legacy_path = os.path.join(data_dir, POPULATION_TIFF_BASENAME)
    if os.path.isfile(shared_path):
        return shared_path
    if os.path.isfile(legacy_path):
        return legacy_path
    return shared_path


# ** Prepare OSM graph and population raster (used for node sampling)
def ensure_spatial_resources(
    data_dir: str,
    generate_cumulative_map_fn,
    target_city: str,
    *,
    force_osm_context: bool = False,
    osm_backend: str = "pbf",
    pbf_cache_dir: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    osmium_bin: Optional[str] = None,
    out_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[object, pd.DataFrame, Dict[str, List[int]], List[int]]:
    """
    Load/build spatial resources: OSM graph, population map, and activity-aware node pools.

    Cached ``{target_city}_drive_bbox<fp>.graphml`` is stored as downloaded from OSMnx (uncorrected).
    ``SPEED_CORRECTION_FACTOR`` is applied in-memory after load/download on every call;
    corrected weights are not written back to disk.

    Amenity/POI features for activity pools come from the shared classified OSM
    context under ``{data_dir}/osm_context/`` (identity ``ctx_<context_id>``,
    with compatible legacy dirs reused when present). Home/work landuse and
    road-graph builds use local Geofabrik PBF by default (``osm_backend='pbf'``):
    the same osmium bbox extract as labelling, then ``ox.graph.graph_from_pbf``
    (``retain_all=True``), then ``truncate_graph_bbox(..., truncate_by_edge=False)``
    and largest weakly connected component so the end state matches
    ``graph_from_bbox(..., retain_all=False, truncate_by_edge=False)``.
    Overpass remains available via ``osm_backend='overpass'``.

    When ``osm_backend='pbf'``, GraphML cache misses never fall back to Overpass
    (failures raise loudly). Existing GraphML caches are reused unchanged.

    Args:
        data_dir: Directory for caching spatial resources
        generate_cumulative_map_fn: Function to generate population cumulative map
        target_city: City key in ``CITY_CONFIGS`` (required).
        force_osm_context: Rebuild shared classified OSM context even if present.
        osm_backend: ``pbf`` (default, official paper path) or ``overpass``.
        out_meta: Optional dict filled with pool/PBF identity for run metadata.

    Returns:
        Tuple of (G, gdf_cumulative_p, activity_pools, poi_proximity_nodes)
    """
    # Active study key is public ``shenzhen``; legacy ``shenzhen20km`` caches still resolve.
    resource_city = study_bbox_city_key(target_city)
    if resource_city not in CITY_CONFIGS:
        raise ValueError(
            f"Unknown target city: {target_city}. Available: {list(CITY_CONFIGS.keys())}"
        )
    target_city = resource_city

    osm_backend = validate_pbf_spatial_options(
        osm_backend=osm_backend,
        pbf_processing_mode=pbf_processing_mode,
        osmium_bin=osmium_bin,
        pbf_allow_download=pbf_allow_download,
    )
    resolved_pbf_cache = pbf_cache_dir or os.path.join(data_dir, "pbf_cache")
    if osm_backend == "pbf":
        print(
            f"  OSM backend: pbf "
            f"(road graph + activity/landuse; processing={pbf_processing_mode}, "
            f"cache={resolved_pbf_cache})"
        )
    else:
        print("  OSM backend: overpass (road graph + activity/landuse)")

    city_config = CITY_CONFIGS[target_city]
    graphml_path, graph_meta_path, study_bbox, bbox_fp = _graph_cache_paths(
        data_dir, target_city
    )
    osmnx_bbox = city_bbox_for_osmnx(target_city)
    legacy_graphml = _legacy_graphml_path(data_dir, target_city)
    
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, SHARED_SPATIAL_SUBDIR), exist_ok=True)
    tiff_path = resolve_population_tiff_path(data_dir)
    pop_pickle = _population_cache_pickle_path(data_dir, target_city)

    if os.path.exists(legacy_graphml) and not os.path.exists(graphml_path):
        print(
            f"  WARNING: ignoring legacy graph cache without bbox fingerprint "
            f"(will rebuild): {legacy_graphml}"
        )

    expected_graph_meta = _expected_graph_cache_metadata(
        target_city, study_bbox, bbox_fp
    )
    G = None
    road_graph_meta: Dict[str, Any] = {
        "graphml_path": graphml_path,
        "graph_cache": "miss",
    }
    if os.path.exists(graphml_path):
        cached_graph_meta = _load_population_metadata(graph_meta_path)
        graph_mismatches = _graph_cache_metadata_mismatches(
            cached_graph_meta, expected_graph_meta
        )
        if not graph_mismatches:
            print(
                f"  → Loading cached OSM graph for {city_config['display_name']} "
                f"(bbox fp {bbox_fp})..."
            )
            t_load0 = time.perf_counter()
            G = ox.load_graphml(graphml_path)
            graphml_load_s = float(time.perf_counter() - t_load0)
            print(
                f"  ✓ GraphML cache load: {graphml_load_s:.1f}s ({graphml_path})",
                flush=True,
            )
            road_graph_meta = {
                "source": "graphml_cache",
                "graph_cache": "hit",
                "graphml_path": graphml_path,
                "timing": {"graphml_load_s": graphml_load_s},
            }
        else:
            print(
                "  WARNING: graph cache metadata mismatch; rebuilding OSM graph:\n    "
                + "\n    ".join(graph_mismatches)
            )

    if G is None:
        G, built_meta = build_or_download_drive_graph_on_cache_miss(
            osm_backend=osm_backend,
            target_city=target_city,
            display_name=city_config["display_name"],
            study_bbox=study_bbox,
            osmnx_bbox=osmnx_bbox,
            graphml_path=graphml_path,
            pbf_cache_dir=resolved_pbf_cache,
            osmium_bin=osmium_bin,
            pbf_allow_download=pbf_allow_download,
            pbf_region_id=pbf_region_id,
        )
        t_attr0 = time.perf_counter()
        G = ox.routing.add_edge_speeds(G)
        G = ox.routing.add_edge_travel_times(G)
        add_routing_attrs_s = float(time.perf_counter() - t_attr0)
        t_save0 = time.perf_counter()
        ox.save_graphml(G, graphml_path)
        graphml_save_s = float(time.perf_counter() - t_save0)
        _write_population_metadata(graph_meta_path, expected_graph_meta)
        print(f"  ✓ OSM graph cached to {graphml_path}")
        road_graph_meta = dict(built_meta)
        road_graph_meta["graphml_path"] = graphml_path
        timing = dict(road_graph_meta.get("timing") or {})
        timing["add_routing_attrs_s"] = add_routing_attrs_s
        timing["graphml_save_s"] = graphml_save_s
        road_graph_meta["timing"] = timing

    _apply_speed_correction(G)

    # TIFF (global raster, shared across all target cities)
    if not os.path.exists(tiff_path):
        print(f"  → Downloading global population density data to {tiff_path}...")
        os.makedirs(os.path.dirname(tiff_path), exist_ok=True)
        resp = requests.get(SEDAC_TIFF_URL)
        resp.raise_for_status()
        with open(tiff_path, 'wb') as f:
            f.write(resp.content)
        print(f"  ✓ Population data downloaded")
    else:
        legacy_tiff = os.path.join(data_dir, POPULATION_TIFF_BASENAME)
        if tiff_path == legacy_tiff:
            print(
                f"  → Using legacy population TIFF at {legacy_tiff} "
                f"(consider moving to {os.path.join(data_dir, SHARED_SPATIAL_SUBDIR)}/)"
            )

    # Cumulative population map (pickle + sidecar metadata tied to graph identity)
    pop_metadata_path = _population_metadata_path(pop_pickle)
    expected_pop_metadata = _expected_population_metadata(
        target_city, G, tiff_path, study_bbox, bbox_fp
    )
    gdf_cumulative_p = None
    if os.path.exists(pop_pickle):
        cached_pop_metadata = _load_population_metadata(pop_metadata_path)
        mismatches = _population_metadata_mismatches(
            cached_pop_metadata, expected_pop_metadata
        )
        if not mismatches:
            print(f"  → Loading cached population map for {target_city}...")
            with open(pop_pickle, "rb") as f:
                gdf_cumulative_p = pickle.load(f)
            if _population_map_has_stale_nodes(gdf_cumulative_p, G):
                print(
                    "  WARNING: cached population map references node IDs not in the "
                    "current graph; rebuilding."
                )
                gdf_cumulative_p = None
        else:
            print(
                "  WARNING: population cache metadata mismatch; rebuilding cumulative map:\n    "
                + "\n    ".join(mismatches)
            )
    if gdf_cumulative_p is None:
        print(f"  → Generating population cumulative map for {target_city}...")
        gdf_cumulative_p = generate_cumulative_map_fn(tiff_path, G)
        with open(pop_pickle, "wb") as f:
            pickle.dump(gdf_cumulative_p, f)
        _write_population_metadata(pop_metadata_path, expected_pop_metadata)
        print(f"  ✓ Population map cached")

    # Activity-aware node pools (cached under activity_pool_cache/<city>/)
    from src.spatial.activity_pools import (
        DEFAULT_ACTIVITY_POOL_SEED,
        DEFAULT_HOME_WORK_AUGMENTATION_FRACTION,
        DEFAULT_PROXIMITY_M,
        build_activity_node_pools,
        derive_poi_proximity_nodes,
        final_activity_pools_pickle_path,
        legacy_activity_pools_pickle_path,
        load_poi_proximity_nodes,
        save_final_activity_pools,
        try_load_final_activity_pools,
    )

    legacy_pools_path = legacy_activity_pools_pickle_path(data_dir, target_city)
    if os.path.exists(legacy_pools_path):
        print(
            f"  WARNING: ignoring legacy activity pool cache (no metadata):\n"
            f"    {legacy_pools_path}\n"
            f"    Use {final_activity_pools_pickle_path(data_dir, target_city)} instead."
        )

    loaded = None
    for cache_city in legacy_spatial_cache_city_keys(target_city):
        loaded = try_load_final_activity_pools(
            G,
            cache_dir=data_dir,
            city_name=cache_city,
            proximity_m=DEFAULT_PROXIMITY_M,
            home_work_augmentation_fraction=DEFAULT_HOME_WORK_AUGMENTATION_FRACTION,
            activity_pool_seed=DEFAULT_ACTIVITY_POOL_SEED,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
            pbf_feature_mode=pbf_feature_mode,
            pbf_region_id=pbf_region_id,
        )
        if loaded is not None:
            if cache_city != target_city:
                print(
                    f"  → Reusing legacy activity-pool cache prefix {cache_city!r} "
                    f"for active city {target_city!r} (files left in place)."
                )
            break
    poi_proximity_nodes: List[int]
    if loaded is None:
        print(
            f"  → Building activity-aware node pools for {target_city} "
            f"(proximity={DEFAULT_PROXIMITY_M}m, seed={DEFAULT_ACTIVITY_POOL_SEED}, "
            f"home/work augmentation={DEFAULT_HOME_WORK_AUGMENTATION_FRACTION}, "
            f"osm_backend={osm_backend})..."
        )
        activity_pools, poi_proximity_nodes = build_activity_node_pools(
            G,
            city_name=target_city,
            proximity_m=DEFAULT_PROXIMITY_M,
            cache_dir=data_dir,
            activity_pool_seed=DEFAULT_ACTIVITY_POOL_SEED,
            home_work_augmentation_fraction=DEFAULT_HOME_WORK_AUGMENTATION_FRACTION,
            force_osm_context=force_osm_context,
            osm_backend=osm_backend,
            pbf_cache_dir=pbf_cache_dir,
            pbf_processing_mode=pbf_processing_mode,
            pbf_feature_mode=pbf_feature_mode,
            pbf_allow_download=pbf_allow_download,
            pbf_region_id=pbf_region_id,
            osmium_bin=osmium_bin,
        )
        pools_path = save_final_activity_pools(
            data_dir,
            target_city,
            activity_pools,
            poi_proximity_nodes,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        )
        print(
            f"  ✓ Built and cached final activity pools ({len(activity_pools)} activity types):\n"
            f"    {pools_path}"
        )
    else:
        activity_pools, poi_proximity_nodes = loaded
        if not poi_proximity_nodes:
            poi_proximity_nodes = derive_poi_proximity_nodes(activity_pools)
        pools_path = final_activity_pools_pickle_path(
            data_dir,
            target_city,
            osm_backend=osm_backend,
            pbf_processing_mode=pbf_processing_mode,
        )
        print(
            f"  ✓ Loaded cached activity pools ({len(activity_pools)} activity types):\n"
            f"    {pools_path}"
        )

    if out_meta is not None:
        summary = load_activity_pool_resource_meta(
            data_dir,
            target_city,
            osm_backend=osm_backend,
            pbf_cache_dir=pbf_cache_dir,
            pbf_processing_mode=pbf_processing_mode,
            pbf_feature_mode=pbf_feature_mode,
            pbf_allow_download=pbf_allow_download,
            pbf_region_id=pbf_region_id,
            osmium_bin=osmium_bin,
        )
        summary["activity_pools_loaded_from_cache"] = loaded is not None
        summary["road_graph"] = road_graph_meta
        out_meta.clear()
        out_meta.update(summary)

    return G, gdf_cumulative_p, activity_pools, poi_proximity_nodes


def resolve_city_timezone(city_key: str) -> Any:
    """Return a ``pytz`` timezone for *city_key* from ``CITY_CONFIGS``."""
    if city_key not in CITY_CONFIGS:
        raise ValueError(
            f"Unknown target city: {city_key}. Available: {list_city_keys()}"
        )
    tz_name = CITY_CONFIGS[city_key].get("timezone")
    if not tz_name:
        raise ValueError(
            f"City '{city_key}' has no 'timezone' in CITY_CONFIGS; add one in src/config/cities.py."
        )
    return pytz.timezone(tz_name)