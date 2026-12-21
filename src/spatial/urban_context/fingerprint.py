"""City-relative fingerprint vectors (production; matches tested diagnostic method)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import CENTER_GRID_M, FINGERPRINT_RADIUS_M
from .features import (
    CONTEXT_GROUPS,
    EARTH_RADIUS_M,
    FINE_POI_CATEGORIES,
    NON_ROAD_GROUPS,
    ContextIndex,
    FinePOIIndex,
)

SEMANTIC_BASE_DIMS: Tuple[str, ...] = (
    "amenity_density",
    "commercial_mix",
    "residential_presence",
    "green_presence",
    "institutional_presence",
    "transit_access",
    "road_access",
    "centrality",
)

AMENITY_SAT_SCALE = 25.0
PRESENCE_SAT_SCALE = 4.0
TRANSIT_SAT_SCALE = 6.0
ROAD_ACCESS_HALFLIFE_M = 300.0
POI_SAT_SCALE = 8.0


def fingerprint_dim_names() -> Tuple[str, ...]:
    pct = tuple(f"pct_{d}" for d in SEMANTIC_BASE_DIMS)
    poi = tuple(f"poi_rw_{c}" for c in FINE_POI_CATEGORIES)
    pos = ("center_ring",)
    return pct + poi + pos


FINGERPRINT_DIMS: Tuple[str, ...] = fingerprint_dim_names()


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = np.radians((lat2 - lat1) / 2.0)
    dlon = np.radians((lon2 - lon1) / 2.0)
    a = (
        np.sin(dlat) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon) ** 2
    )
    return float(EARTH_RADIUS_M * 2 * np.arcsin(np.sqrt(a)))


def saturate_count(count: float, scale: float) -> float:
    if scale <= 0:
        raise ValueError(f"saturation scale must be positive, got {scale}")
    c = max(float(count), 0.0)
    return float(1.0 - np.exp(-c / scale))


def soft_distance_access(dist_m: float, half_life_m: float) -> float:
    if half_life_m <= 0:
        raise ValueError(f"half_life_m must be positive, got {half_life_m}")
    return float(np.exp(-max(float(dist_m), 0.0) / half_life_m))


def empirical_percentile(value: float, sorted_cutpoints: np.ndarray) -> float:
    arr = np.asarray(sorted_cutpoints, dtype=float)
    if arr.size == 0:
        raise ValueError("empirical_percentile requires non-empty cutpoints")
    k = int(np.searchsorted(arr, float(value), side="right"))
    return float(k / arr.size)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"cosine_similarity shape mismatch {a.shape} vs {b.shape}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _group_index(name: str) -> int:
    return CONTEXT_GROUPS.index(name)


def infer_commercial_transit_center(
    features: pd.DataFrame,
    *,
    bbox: Tuple[float, float, float, float],
    grid_m: float = CENTER_GRID_M,
) -> Tuple[float, float, Dict[str, Any]]:
    """Peak commercial+transit density cell (production uses 1 km grid)."""
    if features is None or features.empty:
        raise ValueError("Cannot infer urban center: features frame is empty")
    min_lat, min_lon, max_lat, max_lon = (float(x) for x in bbox)
    if min_lat >= max_lat or min_lon >= max_lon:
        raise ValueError(f"Invalid bbox for center inference: {bbox}")
    if grid_m <= 0:
        raise ValueError(f"grid_m must be positive, got {grid_m}")
    mid_lat = 0.5 * (min_lat + max_lat)
    dlat = float(grid_m) / 111_320.0
    cos_lat = float(np.cos(np.radians(mid_lat)))
    if cos_lat <= 1e-6:
        raise ValueError("Invalid latitude for center-inference grid")
    dlon = float(grid_m) / (111_320.0 * cos_lat)
    focus = features[features["context_group"].isin(["commercial", "transit"])]
    if focus.empty:
        raise ValueError("Cannot infer urban center: no commercial/transit features")
    lats = np.arange(min_lat + dlat / 2.0, max_lat, dlat)
    lons = np.arange(min_lon + dlon / 2.0, max_lon, dlon)
    if lats.size == 0 or lons.size == 0:
        raise ValueError("Cannot infer urban center: empty density grid")
    i_idx = np.floor((focus["lat"].to_numpy(dtype=float) - min_lat) / dlat).astype(int)
    j_idx = np.floor((focus["lon"].to_numpy(dtype=float) - min_lon) / dlon).astype(int)
    i_idx = np.clip(i_idx, 0, len(lats) - 1)
    j_idx = np.clip(j_idx, 0, len(lons) - 1)
    dens = np.zeros((len(lats), len(lons)), dtype=float)
    for ii, jj in zip(i_idx, j_idx):
        dens[ii, jj] += 1.0
    best = int(np.argmax(dens))
    bi, bj = divmod(best, dens.shape[1])
    peak = float(dens[bi, bj])
    if peak <= 0:
        raise ValueError("Cannot infer urban center: peak density is zero")
    center_lat = float(lats[bi])
    center_lon = float(lons[bj])
    meta = {
        "method": "max_commercial_transit_grid_cell",
        "grid_m": float(grid_m),
        "peak_commercial_transit_count": peak,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "n_commercial_transit_features": int(len(focus)),
    }
    return center_lat, center_lon, meta


def infer_subcenters(
    features: pd.DataFrame,
    *,
    bbox: Tuple[float, float, float, float],
    main_lat: float,
    main_lon: float,
    grid_m: float = CENTER_GRID_M,
    n_subcenters: int = 3,
    min_separation_m: float = 1500.0,
) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    min_lat, min_lon, max_lat, max_lon = (float(x) for x in bbox)
    mid_lat = 0.5 * (min_lat + max_lat)
    dlat = float(grid_m) / 111_320.0
    cos_lat = float(np.cos(np.radians(mid_lat)))
    if cos_lat <= 1e-6:
        raise ValueError("Invalid latitude for subcenter grid")
    dlon = float(grid_m) / (111_320.0 * cos_lat)
    focus = features[features["context_group"].isin(["commercial", "transit"])]
    if focus.empty:
        raise ValueError("Cannot infer subcenters: no commercial/transit features")
    lats = np.arange(min_lat + dlat / 2.0, max_lat, dlat)
    lons = np.arange(min_lon + dlon / 2.0, max_lon, dlon)
    if lats.size == 0 or lons.size == 0:
        raise ValueError("Cannot infer subcenters: empty density grid")
    i_idx = np.floor((focus["lat"].to_numpy(dtype=float) - min_lat) / dlat).astype(int)
    j_idx = np.floor((focus["lon"].to_numpy(dtype=float) - min_lon) / dlon).astype(int)
    i_idx = np.clip(i_idx, 0, len(lats) - 1)
    j_idx = np.clip(j_idx, 0, len(lons) - 1)
    dens = np.zeros((len(lats), len(lons)), dtype=float)
    for ii, jj in zip(i_idx, j_idx):
        dens[ii, jj] += 1.0
    flat = dens.reshape(-1)
    order = np.argsort(-flat)
    chosen: List[Tuple[float, float]] = []
    peaks: List[Dict[str, Any]] = []
    for idx in order:
        if flat[idx] <= 0:
            break
        bi, bj = divmod(int(idx), dens.shape[1])
        lat, lon = float(lats[bi]), float(lons[bj])
        if haversine_m(lat, lon, main_lat, main_lon) < min_separation_m:
            continue
        if any(
            haversine_m(lat, lon, clat, clon) < min_separation_m for clat, clon in chosen
        ):
            continue
        chosen.append((lat, lon))
        peaks.append({"lat": lat, "lon": lon, "count": float(flat[idx])})
        if len(chosen) >= n_subcenters:
            break
    if not chosen:
        raise ValueError(
            "Cannot infer subcenters: no secondary commercial+transit peaks "
            f"separated by >= {min_separation_m}m from main center/each other"
        )
    return chosen, {
        "method": "secondary_commercial_transit_grid_peaks",
        "grid_m": float(grid_m),
        "n_found": len(chosen),
        "peaks": peaks,
    }


def compute_poi_idf(features: pd.DataFrame) -> Dict[str, float]:
    sub = features[features["activity_label"].isin(FINE_POI_CATEGORIES)]
    if sub.empty:
        raise ValueError("compute_poi_idf: no fine POI features")
    n_total = float(len(sub))
    counts = sub["activity_label"].value_counts()
    idf: Dict[str, float] = {}
    for c in FINE_POI_CATEGORIES:
        if c not in counts.index:
            raise ValueError(f"compute_poi_idf: category {c!r} has zero citywide features")
        idf[c] = float(np.log((n_total + 1.0) / (float(counts[c]) + 1.0)) + 1.0)
    return idf


def semantic_base_from_counts(
    counts: np.ndarray,
    *,
    lat: float,
    lon: float,
    nearest_major_m: float,
    center_lat: float,
    center_lon: float,
    center_half_life_m: float,
) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (len(CONTEXT_GROUPS),):
        raise ValueError(f"counts shape {counts.shape} != ({len(CONTEXT_GROUPS)},)")
    commercial = float(counts[_group_index("commercial")])
    residential = float(counts[_group_index("residential")])
    transit = float(counts[_group_index("transit")])
    green = float(counts[_group_index("green_leisure")])
    institutional = float(counts[_group_index("institutional")])
    non_road = float(sum(counts[_group_index(g)] for g in NON_ROAD_GROUPS))
    amenity_density = saturate_count(non_road, AMENITY_SAT_SCALE)
    commercial_mix = (commercial / non_road) if non_road > 0 else 0.0
    residential_presence = saturate_count(residential, PRESENCE_SAT_SCALE)
    green_presence = saturate_count(green, PRESENCE_SAT_SCALE)
    institutional_presence = saturate_count(institutional, PRESENCE_SAT_SCALE)
    transit_access = saturate_count(transit, TRANSIT_SAT_SCALE)
    road_access = soft_distance_access(nearest_major_m, ROAD_ACCESS_HALFLIFE_M)
    dist_center = haversine_m(lat, lon, center_lat, center_lon)
    centrality = soft_distance_access(dist_center, center_half_life_m)
    return np.asarray(
        [
            amenity_density,
            commercial_mix,
            residential_presence,
            green_presence,
            institutional_presence,
            transit_access,
            road_access,
            centrality,
        ],
        dtype=float,
    )


@dataclass
class FingerprintPrior:
    radius_m: float
    percentile_cutpoints: Dict[str, np.ndarray]
    poi_idf: Dict[str, float]
    center_half_life_m: float
    center_lat: float
    center_lon: float
    dims: Tuple[str, ...] = FINGERPRINT_DIMS
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.percentile_cutpoints:
            raise ValueError("FingerprintPrior.percentile_cutpoints is empty")
        missing = [d for d in SEMANTIC_BASE_DIMS if d not in self.percentile_cutpoints]
        if missing:
            raise ValueError(f"FingerprintPrior missing percentile cutpoints for {missing}")
        for d, arr in self.percentile_cutpoints.items():
            a = np.asarray(arr, dtype=float)
            if a.size < 2:
                raise ValueError(f"Percentile cutpoints for {d} need >=2 samples, got {a.size}")
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite percentile cutpoints for {d}")
            self.percentile_cutpoints[d] = np.sort(a)
        for c in FINE_POI_CATEGORIES:
            if c not in self.poi_idf:
                raise ValueError(f"FingerprintPrior missing poi_idf for {c!r}")
        if self.center_half_life_m <= 0:
            raise ValueError("center_half_life_m must be positive")


def fingerprint_dict_to_vector(fp: Dict[str, float]) -> np.ndarray:
    missing = [d for d in FINGERPRINT_DIMS if d not in fp]
    if missing:
        raise KeyError(f"Fingerprint missing dims {missing}")
    return np.asarray([float(fp[d]) for d in FINGERPRINT_DIMS], dtype=float)


def compute_fingerprint_at_lonlat(
    lon: float,
    lat: float,
    *,
    context_index: ContextIndex,
    poi_index: FinePOIIndex,
    prior: FingerprintPrior,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute city-relative fingerprint at a geographic point."""
    radius_m = float(prior.radius_m)
    counts = context_index.query_counts(lat, lon, radius_m)
    nearest_major = context_index.nearest_major_road_m(lat, lon)
    base = semantic_base_from_counts(
        counts,
        lat=lat,
        lon=lon,
        nearest_major_m=nearest_major,
        center_lat=prior.center_lat,
        center_lon=prior.center_lon,
        center_half_life_m=prior.center_half_life_m,
    )
    out: Dict[str, float] = {}
    for i, d in enumerate(SEMANTIC_BASE_DIMS):
        out[f"pct_{d}"] = empirical_percentile(float(base[i]), prior.percentile_cutpoints[d])
    poi_counts = poi_index.query_counts(lat, lon, radius_m)
    for i, c in enumerate(FINE_POI_CATEGORIES):
        weighted = float(poi_counts[i]) * float(prior.poi_idf[c])
        out[f"poi_rw_{c}"] = saturate_count(weighted, POI_SAT_SCALE)
    dist_main = haversine_m(lat, lon, prior.center_lat, prior.center_lon)
    out["center_ring"] = float(
        np.clip(dist_main / (2.0 * prior.center_half_life_m), 0.0, 1.0)
    )
    return out, fingerprint_dict_to_vector(out)


def build_fingerprint_prior_from_samples(
    *,
    sample_lats: Sequence[float],
    sample_lons: Sequence[float],
    context_index: ContextIndex,
    features: pd.DataFrame,
    bbox: Tuple[float, float, float, float],
    radius_m: float = FINGERPRINT_RADIUS_M,
    center_grid_m: float = CENTER_GRID_M,
) -> FingerprintPrior:
    if len(sample_lats) != len(sample_lons):
        raise ValueError("sample_lats/lons length mismatch")
    if len(sample_lats) < 2:
        raise ValueError("Need >=2 sample points for fingerprint percentiles")
    center_lat, center_lon, center_meta = infer_commercial_transit_center(
        features, bbox=bbox, grid_m=center_grid_m
    )
    min_lat, min_lon, max_lat, max_lon = (float(x) for x in bbox)
    diag = haversine_m(min_lat, min_lon, max_lat, max_lon)
    if not np.isfinite(diag) or diag <= 0:
        raise ValueError(f"Invalid bbox diagonal: {diag}")
    half_life = max(diag / 3.0, 500.0)
    bases = []
    for lat, lon in zip(sample_lats, sample_lons):
        counts = context_index.query_counts(float(lat), float(lon), float(radius_m))
        nearest_major = context_index.nearest_major_road_m(float(lat), float(lon))
        bases.append(
            semantic_base_from_counts(
                counts,
                lat=float(lat),
                lon=float(lon),
                nearest_major_m=nearest_major,
                center_lat=center_lat,
                center_lon=center_lon,
                center_half_life_m=half_life,
            )
        )
    mat = np.vstack(bases)
    cutpoints: Dict[str, np.ndarray] = {}
    for i, d in enumerate(SEMANTIC_BASE_DIMS):
        vals = mat[:, i]
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite semantic samples for {d}")
        cutpoints[d] = np.sort(vals.astype(float))
    poi_idf = compute_poi_idf(features)
    meta = {
        "fingerprint_radius_m": float(radius_m),
        "center_grid_m": float(center_grid_m),
        "center_meta": center_meta,
        "n_percentile_samples": int(len(bases)),
        "center_half_life_m": float(half_life),
        "dims": list(FINGERPRINT_DIMS),
        "note": (
            "Production fingerprint: city-relative semantic percentiles + "
            "rare-weighted POI + center_ring (1 km commercial+transit center). "
            "subcenter_access is not included."
        ),
    }
    return FingerprintPrior(
        radius_m=float(radius_m),
        percentile_cutpoints=cutpoints,
        poi_idf=poi_idf,
        center_half_life_m=float(half_life),
        center_lat=float(center_lat),
        center_lon=float(center_lon),
        meta=meta,
    )
