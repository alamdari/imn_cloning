"""Load/build per-city urban-context fingerprint resources for production mapping."""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.spatial.resources import _graph_cache_paths

from .config import (
    CENTER_GRID_M,
    FINGERPRINT_RADIUS_M,
    PERCENTILE_SAMPLE_SIZE,
    URBAN_CONTEXT_CACHE_VERSION,
    UrbanContextConfig,
)
from .features import (
    ContextIndex,
    FinePOIIndex,
    build_context_feature_points,
    load_pickle,
    require_feature_cache_paths,
)
from .fingerprint import (
    FINGERPRINT_DIMS,
    FingerprintPrior,
    build_fingerprint_prior_from_samples,
    compute_fingerprint_at_lonlat,
    cosine_similarity,
    fingerprint_dict_to_vector,
)


@dataclass
class CityUrbanContext:
    city: str
    bbox: Tuple[float, float, float, float]
    prior: FingerprintPrior
    context_index: ContextIndex
    poi_index: FinePOIIndex
    meta: Dict[str, Any]

    def fingerprint_at_lonlat(self, lon: float, lat: float):
        return compute_fingerprint_at_lonlat(
            lon,
            lat,
            context_index=self.context_index,
            poi_index=self.poi_index,
            prior=self.prior,
        )

    def fingerprint_at_node(self, G, node_id: int):
        n = G.nodes[int(node_id)]
        if "y" not in n or "x" not in n:
            raise KeyError(f"Graph node {node_id} missing x/y for urban-context fingerprint")
        return self.fingerprint_at_lonlat(float(n["x"]), float(n["y"]))


@dataclass
class UrbanContextPair:
    source: CityUrbanContext
    target: CityUrbanContext
    config: UrbanContextConfig

    def source_fingerprint(self, lon: float, lat: float):
        return self.source.fingerprint_at_lonlat(lon, lat)

    def target_node_fingerprint(self, G, node_id: int):
        return self.target.fingerprint_at_node(G, node_id)

    def context_similarity(
        self, source_vec: np.ndarray, target_vec: np.ndarray
    ) -> float:
        return cosine_similarity(source_vec, target_vec)


def _sha256_file(path: Path, max_bytes: int = 8_000_000) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        rem = max_bytes
        while rem > 0:
            chunk = f.read(min(1 << 20, rem))
            if not chunk:
                break
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()[:16]


def _cache_paths(data_dir: Path, city: str) -> Dict[str, Path]:
    from src.spatial.activity_pools import activity_pool_cache_dir

    pool_dir = Path(activity_pool_cache_dir(str(data_dir), city))
    return {
        "pool_dir": pool_dir,
        "bundle": pool_dir / f"urban_context_fingerprint_v{URBAN_CONTEXT_CACHE_VERSION}.pkl",
        "meta": pool_dir
        / f"urban_context_fingerprint_v{URBAN_CONTEXT_CACHE_VERSION}.metadata.json",
    }


def _source_fingerprint_meta(data_dir: Path, city: str, paths: Dict[str, Path]) -> Dict[str, Any]:
    graphml, _meta, bbox, fp = _graph_cache_paths(str(data_dir), city)
    feat_paths = require_feature_cache_paths(data_dir, city)
    return {
        "version": URBAN_CONTEXT_CACHE_VERSION,
        "city": city,
        "bbox_fingerprint": fp,
        "study_bbox": list(bbox),
        "fingerprint_radius_m": FINGERPRINT_RADIUS_M,
        "center_grid_m": CENTER_GRID_M,
        "dims": list(FINGERPRINT_DIMS),
        "graphml": {
            "path": str(Path(graphml).resolve()),
            "mtime": Path(graphml).stat().st_mtime if Path(graphml).is_file() else None,
            "size": Path(graphml).stat().st_size if Path(graphml).is_file() else None,
            "sha256_prefix": _sha256_file(Path(graphml)) if Path(graphml).is_file() else None,
        },
        "amenities": {
            "mtime": feat_paths["amenities"].stat().st_mtime,
            "size": feat_paths["amenities"].stat().st_size,
            "sha256_prefix": _sha256_file(feat_paths["amenities"]),
        },
        "residential": {
            "mtime": feat_paths["residential"].stat().st_mtime,
            "size": feat_paths["residential"].stat().st_size,
            "sha256_prefix": _sha256_file(feat_paths["residential"]),
        },
        "work": {
            "mtime": feat_paths["work"].stat().st_mtime,
            "size": feat_paths["work"].stat().st_size,
            "sha256_prefix": _sha256_file(feat_paths["work"]),
        },
    }


def _load_graph(graphml: Path):
    import osmnx as ox

    if not graphml.is_file():
        raise FileNotFoundError(
            f"Urban-context requires drive graph at {graphml}. "
            "Run ensure_spatial_resources for this city first."
        )
    return ox.load_graphml(str(graphml))


def build_city_urban_context(
    data_dir: Path,
    city: str,
    *,
    G=None,
    sample_size: int = PERCENTILE_SAMPLE_SIZE,
    rng: Optional[np.random.Generator] = None,
) -> CityUrbanContext:
    from sklearn.neighbors import BallTree

    t0 = time.perf_counter()
    feat_paths = require_feature_cache_paths(data_dir, city)
    graphml, _gmeta, bbox, bbox_fp = _graph_cache_paths(str(data_dir), city)
    if G is None:
        G = _load_graph(Path(graphml))
    amenities = load_pickle(feat_paths["amenities"])
    residential = load_pickle(feat_paths["residential"])
    work = load_pickle(feat_paths["work"])
    features, feature_meta = build_context_feature_points(
        amenities, residential, work, G
    )
    context_index = ContextIndex.from_feature_frame(features, BallTree)
    poi_index = FinePOIIndex.from_feature_frame(features, BallTree)

    nodes = list(G.nodes())
    if len(nodes) < 2:
        raise ValueError(f"Graph for {city} has too few nodes for fingerprint sampling")
    rng = rng or np.random.default_rng(42)
    n_sample = min(int(sample_size), len(nodes))
    chosen = rng.choice(nodes, size=n_sample, replace=False)
    sample_lats = []
    sample_lons = []
    for nid in chosen:
        n = G.nodes[int(nid)]
        if "y" not in n or "x" not in n:
            raise KeyError(f"Graph node {nid} missing x/y")
        sample_lats.append(float(n["y"]))
        sample_lons.append(float(n["x"]))

    prior = build_fingerprint_prior_from_samples(
        sample_lats=sample_lats,
        sample_lons=sample_lons,
        context_index=context_index,
        features=features,
        bbox=bbox,
        radius_m=FINGERPRINT_RADIUS_M,
        center_grid_m=CENTER_GRID_M,
    )
    meta = {
        "city": city,
        "bbox_fingerprint": bbox_fp,
        "build_s": float(time.perf_counter() - t0),
        "feature_meta": feature_meta,
        "prior_meta": prior.meta,
        "n_sample_nodes": int(n_sample),
    }
    return CityUrbanContext(
        city=city,
        bbox=bbox,
        prior=prior,
        context_index=context_index,
        poi_index=poi_index,
        meta=meta,
    )


def _try_load_cached_bundle(
    data_dir: Path, city: str, expected_meta: Dict[str, Any]
) -> Optional[CityUrbanContext]:
    cpaths = _cache_paths(data_dir, city)
    if not cpaths["bundle"].is_file() or not cpaths["meta"].is_file():
        return None
    cached_meta = json.loads(cpaths["meta"].read_text(encoding="utf-8"))
    # Compare identity fields used for staleness.
    for key in (
        "version",
        "city",
        "bbox_fingerprint",
        "fingerprint_radius_m",
        "center_grid_m",
        "dims",
        "graphml",
        "amenities",
        "residential",
        "work",
    ):
        if cached_meta.get(key) != expected_meta.get(key):
            raise RuntimeError(
                f"Stale urban-context fingerprint cache for {city} "
                f"({cpaths['bundle']}): field {key!r} mismatch.\n"
                f"  cached={cached_meta.get(key)!r}\n"
                f"  expected={expected_meta.get(key)!r}\n"
                "Delete the cache files or rebuild; refusing silent reuse."
            )
    with cpaths["bundle"].open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, CityUrbanContext):
        raise TypeError(
            f"Urban-context cache {cpaths['bundle']} is not a CityUrbanContext "
            f"(got {type(obj)!r})"
        )
    if obj.city != city:
        raise ValueError(f"Cached urban-context city={obj.city!r} != requested {city!r}")
    return obj


def _write_cached_bundle(
    data_dir: Path, city: str, bundle: CityUrbanContext, meta: Dict[str, Any]
) -> None:
    cpaths = _cache_paths(data_dir, city)
    cpaths["pool_dir"].mkdir(parents=True, exist_ok=True)
    with cpaths["bundle"].open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    cpaths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")


def ensure_city_urban_context(
    data_dir: Path,
    city: str,
    *,
    G=None,
    rebuild: bool = False,
) -> CityUrbanContext:
    expected = _source_fingerprint_meta(data_dir, city, require_feature_cache_paths(data_dir, city))
    if not Path(_graph_cache_paths(str(data_dir), city)[0]).is_file() and G is None:
        raise FileNotFoundError(
            f"Urban-context enabled but graph missing for {city}. "
            "Call ensure_spatial_resources first."
        )
    if not rebuild:
        try:
            loaded = _try_load_cached_bundle(data_dir, city, expected)
            if loaded is not None:
                print(f"  ✓ Loaded urban-context fingerprint cache for {city}")
                return loaded
        except RuntimeError:
            raise
    print(f"  → Building urban-context fingerprint resources for {city}...")
    bundle = build_city_urban_context(data_dir, city, G=G)
    _write_cached_bundle(data_dir, city, bundle, expected)
    print(
        f"  ✓ Urban-context ready for {city} "
        f"(center=({bundle.prior.center_lat:.5f},{bundle.prior.center_lon:.5f}), "
        f"build={bundle.meta.get('build_s', float('nan')):.1f}s)"
    )
    return bundle


def ensure_urban_context_pair(
    data_dir: Path,
    *,
    source_city: str,
    target_city: str,
    config: UrbanContextConfig,
    target_G=None,
) -> UrbanContextPair:
    if not config.enabled:
        raise ValueError("ensure_urban_context_pair called with urban context disabled")
    config.validate()
    source = ensure_city_urban_context(data_dir, source_city, G=None)
    target = ensure_city_urban_context(data_dir, target_city, G=target_G)
    return UrbanContextPair(source=source, target=target, config=config)
