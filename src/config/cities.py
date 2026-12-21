"""City study-area definitions (bbox-only spatial extent).

Each city entry uses ``bbox`` as ``(min_lat, min_lon, max_lat, max_lon)``.
OSM graph download, POI queries, and spatial filtering should use this bbox.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

CityBBox = Tuple[float, float, float, float]  # min_lat, min_lon, max_lat, max_lon

# Short codes (papers / experiment YAML):
#   MI = milan, SZ = shenzhen, ZH = zurich, BE = bern, GE = geneva
#
# Active Shenzhen study key is public ``shenzhen``. The former larger Shenzhen
# admin-ish bbox was replaced by the exact online-generation study bbox that
# used to live only under the legacy ``shenzhen20km`` alias. Keep
# ``shenzhen20km`` as a same-bbox legacy alias for on-disk cache filenames and
# older scripts; do not treat it as a distinct study area.
CITY_CONFIGS: Dict[str, dict] = {
    "porto": {
        "display_name": "Porto, Portugal",
        "timezone": "Europe/Lisbon",
        # Former center (41.1494512, -8.6107884) + 10 km radius
        "bbox": (41.059361, -8.730431, 41.239541, -8.491146),
    },
    "milan": {
        "display_name": "Milan, Italy",
        "short_code": "MI",
        "timezone": "Europe/Rome",
        # Milan GPS extent + 1 km metric buffer.
        "bbox": (45.360634505246495, 9.037056094214105, 45.56933812654498, 9.293801238853076),
    },
    "shenzhen": {
        "display_name": "Shenzhen, China",
        "short_code": "SZ",
        "timezone": "Asia/Shanghai",
        # Exact online-generation / OD study bbox (formerly under shenzhen20km).
        "bbox": (22.438890, 113.855516, 22.730903, 114.257177),
    },
    "shenzhen20km": {
        "display_name": "Shenzhen (legacy alias), China",
        "short_code": "SZ",
        "timezone": "Asia/Shanghai",
        # Legacy alias of the active ``shenzhen`` study bbox (same coordinates).
        # Retained so existing ``shenzhen20km_*`` spatial caches keep resolving.
        "bbox": (22.438890, 113.855516, 22.730903, 114.257177),
        "legacy_alias_of": "shenzhen",
    },
    "quito": {
        "display_name": "Quito, Ecuador",
        "timezone": "America/Guayaquil",
        "bbox": (-0.401046, -78.608390, 0.037484, -78.250833),
    },
    "waterdown": {
        "display_name": "Waterdown, Canada",
        "timezone": "America/Toronto",
        # Former center (43.331075, -79.895593) + 2.4 km radius
        "bbox": (43.309453, -79.925317, 43.352697, -79.865869),
    },
    "zurich": {
        "display_name": "Zurich, Switzerland",
        "short_code": "ZH",
        "timezone": "Europe/Zurich",
        "bbox": (47.1757, 8.3386, 47.7467, 9.0198),
    },
    "bern": {
        "display_name": "Bern, Switzerland",
        "short_code": "BE",
        "timezone": "Europe/Zurich",
        # Bern-Mittelland selected region (swisstopo swissBOUNDARIES3D)
        "bbox": (46.670853, 7.082644, 47.122687, 7.732351),
    },
    "geneva": {
        "display_name": "Geneva, Switzerland",
        "short_code": "GE",
        "timezone": "Europe/Zurich",
        # Geneva canton selected region (OSM relation 1702419)
        "bbox": (46.128550, 5.955902, 46.364579, 6.310282),
    },
}


def study_bbox_city_key(city_key: str) -> str:
    """Active ``CITY_CONFIGS`` key for the study bbox used by online generation.

    Public and active Shenzhen key is ``shenzhen``. Legacy ``shenzhen20km``
    resolves to the same active key (identical study bbox). On-disk spatial
    caches may still use the legacy ``shenzhen20km_`` filename prefix; callers
    that load caches must fall back to that prefix without renaming files.
    """
    key = str(city_key or "").strip()
    if key == "shenzhen20km":
        return "shenzhen"
    return key


def legacy_spatial_cache_city_keys(city_key: str) -> List[str]:
    """Ordered city prefixes to try when resolving on-disk spatial caches.

    Prefer the active study key, then any legacy aliases that share the same
    study bbox. Does not rename or delete files.
    """
    active = study_bbox_city_key(city_key)
    out: List[str] = [active]
    if active == "shenzhen" and "shenzhen20km" not in out:
        out.append("shenzhen20km")
    return out


def get_city_bbox(city_key: str) -> CityBBox:
    """Return ``(min_lat, min_lon, max_lat, max_lon)`` for *city_key*."""
    if city_key not in CITY_CONFIGS:
        raise ValueError(
            f"Unknown target city: {city_key}. Available: {list_city_keys()}"
        )
    bbox = CITY_CONFIGS[city_key].get("bbox")
    if not bbox:
        raise ValueError(f"City '{city_key}' has no 'bbox' in CITY_CONFIGS.")
    min_lat, min_lon, max_lat, max_lon = (float(x) for x in bbox)
    if min_lat >= max_lat or min_lon >= max_lon:
        raise ValueError(f"Invalid bbox for city '{city_key}': {bbox!r}")
    return min_lat, min_lon, max_lat, max_lon


def city_bbox_lonlat(city_key: str) -> Tuple[float, float, float, float]:
    """Return ``(min_lon, min_lat, max_lon, max_lat)`` for raster / lon-first APIs."""
    min_lat, min_lon, max_lat, max_lon = get_city_bbox(city_key)
    return min_lon, min_lat, max_lon, max_lat


def study_city_bbox_lonlat(city_key: str) -> Tuple[float, float, float, float]:
    """Study-area lon/lat bbox for generation / OD filter (active study key)."""
    return city_bbox_lonlat(study_bbox_city_key(city_key))


def city_bbox_for_osmnx(city_key: str) -> Tuple[float, float, float, float]:
    """Return OSMnx ``graph_from_bbox`` tuple: ``(left, bottom, right, top)``."""
    return city_bbox_lonlat(city_key)


def study_bbox_fingerprint(bbox: CityBBox) -> str:
    """Stable short hash for a study bbox (cache filenames / metadata)."""
    normalized = ",".join(f"{float(x):.6f}" for x in bbox)
    return hashlib.sha256(normalized.encode()).hexdigest()[:12]


def city_study_bbox_fingerprint(city_key: str) -> str:
    return study_bbox_fingerprint(get_city_bbox(city_key))


def metric_grid_epsg_for_bbox(bbox_lonlat: Tuple[float, float, float, float]) -> int:
    """UTM EPSG code for a metric 1 km grid over a lon/lat bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0
    zone = int((center_lon + 180.0) / 6.0) + 1
    zone = max(1, min(60, zone))
    return (32600 if center_lat >= 0 else 32700) + zone


def city_metric_grid_epsg(city_key: str) -> int:
    return metric_grid_epsg_for_bbox(city_bbox_lonlat(city_key))


def city_short_code(city_key: str) -> str:
    """Paper-style tag (MI, ZH, …) or uppercase city_key if unset."""
    cfg = CITY_CONFIGS.get(city_key) or {}
    return str(cfg.get("short_code") or city_key).upper()


def list_city_keys() -> List[str]:
    return sorted(CITY_CONFIGS.keys())
