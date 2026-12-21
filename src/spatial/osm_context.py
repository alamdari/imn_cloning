"""
Shared OSM feature retrieval and activity classification.

Given a bbox, retrieve OSM features once, classify them with the shared
activity taxonomy (``ACTIVITY_TAGS``), and persist a reusable classified
feature table (``classified_features.parquet`` + ``metadata.json``).

Context identity is ``bbox + activity_tags_hash + query settings`` (not
source/target role). Directory names are ``ctx_<context_id>``; ``area_name``
is human metadata/alias only. Compatible legacy dirs (e.g. ``milan/``) are
still reused when their metadata matches.

Source-side: build an R-tree over classified features and compute POI vectors
for IMN locations (``add_poi_to_imns``).

Target-side: activity pools load the same classified table via
``ensure_osm_context`` / ``classified_features_for_activity_pools``, then map
features to graph nodes (home/work landuse remains in ``activity_pools``).

This module does not build road graphs, population layers, or activity pools.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import pickle
import gc
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from osmnx import _overpass as ox_overpass
from osmnx import features as ox_features
from osmnx import utils_geo as ox_utils_geo
from osmnx._errors import InsufficientResponseError
from rtree import index

from src.config.activity_taxonomy import (
    ACTIVITY_TAGS,
    activity_label_from_poi_vector,
    classify_feature_row,
    poi_class_schema,
    tag_value_to_activity,
)
from src.spatial.resources import apply_osmnx_overpass_url_from_env

PathLike = Union[str, Path]

CLASSIFIED_FEATURES_FILENAME = "classified_features.parquet"
METADATA_FILENAME = "metadata.json"

REQUIRED_FEATURE_COLUMNS = ("geometry", "activity_label", "class_id")

# Non-tag columns kept on raw OSM frames: geometry plus the OSM identity used by
# the duplicate-id merge.
RAW_FEATURE_STRUCTURAL_COLUMNS = ("geometry", "element", "id")

# Labels that are not used as amenity→pool categories (home/work come from landuse).
POOL_EXCLUDED_ACTIVITY_LABELS = frozenset({"other", "unknown", ""})

# Bbox rounding for context_id stability (degrees; ~0.1 m at mid-latitudes).
BBOX_ID_DECIMALS = 6


def target_study_area_name(city_name: str) -> str:
    """
    Human alias for a target-city study area (metadata only).

    Not used as OSM context cache identity; identical bboxes reuse the same
    ``ctx_<context_id>`` directory regardless of this alias.
    """
    name = str(city_name).strip()
    if not name:
        raise ValueError("city_name must be a non-empty string")
    return f"{name}_study"


TAGS_ALL_AMENITIES = {"amenity": True}
TAGS_OTHER = {
    "shop": True,
    "leisure": True,
    "tourism": True,
    "healthcare": True,
    "public_transport": True,
    "railway": True,
    "highway": ["bus_stop", "bus_station"],
    "office": True,
    "man_made": True,
    "power": True,
    "aeroway": True,
}


def _as_path(path: PathLike) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _validate_bbox(bbox: Sequence[float]) -> List[float]:
    if bbox is None:
        raise ValueError("bbox is required: provide [min_lon, min_lat, max_lon, max_lat]")
    try:
        parts = [float(v) for v in bbox]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "bbox must be four numbers: min_lon, min_lat, max_lon, max_lat"
        ) from exc
    if len(parts) != 4:
        raise ValueError(
            "bbox must be four numbers: min_lon, min_lat, max_lon, max_lat"
        )
    min_lon, min_lat, max_lon, max_lat = parts
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError("bbox requires min_lon < max_lon and min_lat < max_lat")
    return [min_lon, min_lat, max_lon, max_lat]


def context_dir_for(output_dir: PathLike, area_name: str) -> Path:
    """
    Legacy path ``{output_dir}/{area_name}``.

    Prefer :func:`resolve_osm_context_dir` / :func:`osm_context_dirname` for
    identity-based layouts. Kept for callers that still pass explicit legacy dirs.
    """
    name = str(area_name).strip()
    if not name:
        raise ValueError("area_name must be a non-empty string")
    return _as_path(output_dir) / name


def classified_features_path(context_dir: PathLike) -> Path:
    return _as_path(context_dir) / CLASSIFIED_FEATURES_FILENAME


def metadata_path(context_dir: PathLike) -> Path:
    return _as_path(context_dir) / METADATA_FILENAME


def normalize_bbox_for_id(bbox: Sequence[float]) -> List[float]:
    """Validate and round bbox for stable context identity hashing."""
    return [round(v, BBOX_ID_DECIMALS) for v in _validate_bbox(bbox)]


def osm_context_id(
    bbox: Sequence[float],
    *,
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
    osm_backend: str = "overpass",
    pbf_feature_mode: str = "full",
    pbf_region_id: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
) -> str:
    """
    Deterministic context identity from bbox, taxonomy hash, and query settings.

    ``area_name`` / source-vs-target role are intentionally excluded.

    Overpass identity is unchanged from historical payloads (no ``backend`` key) so
    existing Overpass contexts keep working. PBF identity includes ``backend=pbf``
    so PBF/Overpass contexts cannot collide.

    Default PBF ``pbf_feature_mode='full'`` + ``pbf_processing_mode='osmium_extract'``
    keeps the historical PBF identity payload. Non-default modes are included so
    experimental contexts cannot collide with the default.
    """
    backend = str(osm_backend or "overpass").strip().lower()
    if backend == "overpass":
        payload = {
            "bbox": normalize_bbox_for_id(bbox),
            "activity_tags_hash": activity_tags_hash(),
            "tile_grid": int(tile_grid),
            "other_shards": int(other_shards),
            "other_per_key": bool(other_per_key),
        }
    elif backend == "pbf":
        from src.spatial.osm_pbf import (
            normalize_pbf_feature_mode,
            normalize_pbf_processing_mode,
        )

        mode = normalize_pbf_feature_mode(pbf_feature_mode)
        proc = normalize_pbf_processing_mode(pbf_processing_mode)
        payload = {
            "bbox": normalize_bbox_for_id(bbox),
            "activity_tags_hash": activity_tags_hash(),
            "backend": "pbf",
            "pbf_reader": "pyosmium_stream",
        }
        if mode != "full":
            payload["pbf_feature_mode"] = mode
        if proc != "python_stream":
            payload["pbf_processing_mode"] = proc
        # Manual region override only — auto-resolved regions keep historical ids.
        rid = str(pbf_region_id).strip() if pbf_region_id else ""
        if rid:
            payload["pbf_region_id"] = rid
    else:
        raise ValueError(
            f"Unknown osm_backend={osm_backend!r}; expected 'overpass' or 'pbf'"
        )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def osm_context_dirname(context_id: str) -> str:
    cid = str(context_id).strip()
    if not cid:
        raise ValueError("context_id must be a non-empty string")
    return f"ctx_{cid}"


def _is_complete_osm_context(context_dir: Path) -> bool:
    return (
        classified_features_path(context_dir).is_file()
        and metadata_path(context_dir).is_file()
    )


def resolve_osm_context_dir(
    output_dir: PathLike,
    bbox: Sequence[float],
    *,
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
    osm_backend: str = "overpass",
    pbf_feature_mode: str = "full",
    pbf_region_id: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
) -> Path:
    """
    Resolve the directory for a context identity.

    Prefers ``{output_dir}/ctx_<id>/``. If that is incomplete, scans sibling
    directories for a complete context whose metadata is compatible with the
    requested bbox/settings (legacy ``milan/`` etc.). If none match, returns
    the identity path for a new write (directory may not exist yet).

    Incompatible contexts are never reused (scan skips them; identity path
    fails later via :func:`assert_osm_context_compatible` when present).
    """
    root = _as_path(output_dir)
    loc_bbox = _validate_bbox(bbox)
    cid = osm_context_id(
        loc_bbox,
        tile_grid=tile_grid,
        other_shards=other_shards,
        other_per_key=other_per_key,
        osm_backend=osm_backend,
        pbf_feature_mode=pbf_feature_mode,
        pbf_region_id=pbf_region_id,
        pbf_processing_mode=pbf_processing_mode,
    )
    identity_dir = root / osm_context_dirname(cid)

    if _is_complete_osm_context(identity_dir):
        return identity_dir

    if root.is_dir():
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            if child.resolve() == identity_dir.resolve():
                continue
            if not _is_complete_osm_context(child):
                continue
            try:
                assert_osm_context_compatible(
                    child,
                    bbox=loc_bbox,
                    tile_grid=tile_grid,
                    other_shards=other_shards,
                    other_per_key=other_per_key,
                    osm_backend=osm_backend,
                    pbf_feature_mode=pbf_feature_mode,
                    pbf_region_id=pbf_region_id,
                    pbf_processing_mode=pbf_processing_mode,
                )
            except (ValueError, FileNotFoundError):
                continue
            return child

    return identity_dir


def _gdf_column_summary(gdf: Any) -> str:
    """Short column listing for error messages (safe for non-frames)."""
    try:
        cols = list(getattr(gdf, "columns", []))
    except Exception:
        return "columns=<unavailable>"
    if not cols:
        return "columns=[]"
    # Cap length so KeyError context stays readable.
    shown = cols[:40]
    suffix = "" if len(cols) <= 40 else f", ... (+{len(cols) - 40} more)"
    return f"columns={shown}{suffix}"


def _raise_osm_query_error(
    step: str,
    exc: BaseException,
    *,
    bbox: Any = None,
    cache_prefix: Optional[str] = None,
    shard_tags: Any = None,
    source: Optional[str] = None,
    cache_path: Optional[str] = None,
    tile_index: Optional[str] = None,
    gdf: Any = None,
) -> None:
    """Re-raise with OSM query/cache context; does not alter successful paths."""
    parts = [f"OSM context {step} failed: {type(exc).__name__}: {exc}"]
    if bbox is not None:
        parts.append(f"bbox={bbox}")
    if cache_prefix is not None:
        parts.append(f"cache_prefix={cache_prefix!r}")
    if tile_index is not None:
        parts.append(f"tile={tile_index}")
    if shard_tags is not None:
        try:
            keys = list(shard_tags.keys()) if hasattr(shard_tags, "keys") else list(shard_tags)
        except Exception:
            keys = repr(shard_tags)
        parts.append(f"shard_tag_keys={keys}")
    if source is not None:
        parts.append(f"source={source}")
    if cache_path is not None:
        parts.append(f"cache_path={cache_path}")
    if gdf is not None:
        try:
            n = len(gdf)
        except Exception:
            n = "?"
        parts.append(f"n_rows={n}")
        parts.append(_gdf_column_summary(gdf))
    raise RuntimeError(" | ".join(parts)) from exc


def _features_from_bbox_with_heartbeat(bbox, tags, heartbeat_s=10):
    """
    Run OSMnx features query with periodic heartbeat prints while waiting.

    Note: one call to ``features_from_bbox`` may perform many sequential HTTP
    requests to Overpass. Wall time can far exceed ``ox.settings.requests_timeout``.
    """
    holder = {"done": False, "result": None, "error": None, "no_elements": False}

    def _worker():
        try:
            holder["result"] = ox.features.features_from_bbox(bbox=bbox, tags=tags)
        except InsufficientResponseError:
            holder["result"] = gpd.GeoDataFrame()
            holder["no_elements"] = True
        except Exception as e:
            holder["error"] = e
        finally:
            holder["done"] = True

    t0 = time.time()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    while not holder["done"]:
        elapsed = time.time() - t0
        print(f"      ...still querying (elapsed {elapsed:0.1f}s)", flush=True)
        th.join(timeout=max(1, int(heartbeat_s)))

    if holder["error"] is not None:
        raise holder["error"]
    if holder.get("no_elements"):
        print(
            "      (Overpass returned no elements for this tile/tags; using empty result)",
            flush=True,
        )
    return holder["result"]


def _bbox_tiles(min_lon, min_lat, max_lon, max_lat, nx=1, ny=1):
    if nx < 1:
        nx = 1
    if ny < 1:
        ny = 1
    dx = (max_lon - min_lon) / nx
    dy = (max_lat - min_lat) / ny
    tiles = []
    for ix in range(nx):
        for iy in range(ny):
            x0 = min_lon + ix * dx
            x1 = max_lon if ix == nx - 1 else (x0 + dx)
            y0 = min_lat + iy * dy
            y1 = max_lat if iy == ny - 1 else (y0 + dy)
            tiles.append((x0, y0, x1, y1))
    return tiles


@lru_cache(maxsize=1)
def _relevant_raw_tag_keys() -> Tuple[str, ...]:
    """OSM tag columns that any downstream stage can read.

    Union of the classification taxonomy keys (``ACTIVITY_TAGS``) and the keys we
    actually query (``TAGS_ALL_AMENITIES`` / ``TAGS_OTHER``). Every other OSMnx tag
    column is inert for classification, POI labeling and activity pools.
    """
    keys = set(tag_value_to_activity(ACTIVITY_TAGS).keys())
    keys |= set(TAGS_ALL_AMENITIES.keys())
    keys |= set(TAGS_OTHER.keys())
    return tuple(sorted(str(k) for k in keys))


def _frame_mem_mb(df: Any) -> float:
    """Best-effort deep memory estimate for progress logs (MB)."""
    try:
        return float(df.memory_usage(deep=True).sum()) / (1024.0 ** 2)
    except Exception:
        return float("nan")


def _log_postprocess(stage: str, df: Any = None, **extra: Any) -> None:
    parts = [f"  [{stage}]"]
    if df is not None:
        try:
            parts.append(f"n={len(df)}")
            parts.append(f"cols={df.shape[1]}")
        except Exception:
            pass
        parts.append(f"est_mem_mb={_frame_mem_mb(df):.1f}")
    for key, value in extra.items():
        parts.append(f"{key}={value}")
    print(" ".join(parts), flush=True)


def _prune_raw_feature_columns(gdf, *, label: str, quiet: bool = False):
    """Drop OSM tag columns that no downstream stage reads.

    Overpass returns thousands of tag columns (~2.6k for Zurich); carrying them
    through concat and the duplicate merges costs tens of GB. Pruning keeps
    ``geometry`` / ``element`` / ``id`` plus every taxonomy and queried tag key, so
    the duplicate grouping keys, the coalesced values of kept columns and
    ``classify_feature_row`` output are all unchanged.
    """
    if len(gdf) == 0:
        return gdf

    if "geometry" not in gdf.columns:
        raise ValueError(
            f"Raw OSM features ({label}) are missing the required 'geometry' column; "
            f"got columns={list(gdf.columns)[:20]}"
        )

    structural = [c for c in RAW_FEATURE_STRUCTURAL_COLUMNS if c in gdf.columns]
    tag_cols = [c for c in _relevant_raw_tag_keys() if c in gdf.columns]
    keep = structural + [c for c in tag_cols if c not in structural]

    n_before = gdf.shape[1]
    if len(keep) == n_before:
        if not quiet:
            _log_postprocess(f"prune_raw_columns:{label}:noop", gdf, kept=len(keep))
        return gdf

    if not quiet:
        _log_postprocess(
            f"prune_raw_columns:{label}:before",
            gdf,
            keep_cols=len(keep),
            drop_cols=n_before - len(keep),
        )
    out = gdf[keep]
    if not isinstance(out, gpd.GeoDataFrame):
        out = gpd.GeoDataFrame(out, geometry="geometry")
    elif out.geometry.name != "geometry":
        out = out.set_geometry("geometry")
    if gdf.crs is not None and out.crs is None:
        out = out.set_crs(gdf.crs)
    if not quiet:
        _log_postprocess(
            f"prune_raw_columns:{label}:after",
            out,
            kept=",".join(keep),
            dropped=n_before - len(keep),
        )
    return out


def _merge_duplicate_geometries(gdf):
    """Merge rows with the same geometry by coalescing tag columns.

    Semantically matches the prior groupby(WKB).first() rule (first non-NA per
    column within each identical geometry). Avoids attaching a full WKB column to
    the wide frame and avoids repeated fragmented copies.
    """
    if len(gdf) == 0 or "geometry" not in gdf.columns:
        return gdf

    _log_postprocess("merge_duplicate_geometries:start", gdf)
    t0 = time.time()

    # Factorize geometry identity without storing WKB as a DataFrame column.
    wkb_keys: List[Optional[bytes]] = []
    for geom in gdf.geometry:
        if geom is None:
            wkb_keys.append(None)
        else:
            try:
                wkb_keys.append(geom.wkb)
            except Exception:
                wkb_keys.append(None)
    if all(k is None for k in wkb_keys):
        return gdf

    codes, _uniques = pd.factorize(
        pd.Series(wkb_keys, dtype=object), sort=False
    )
    del wkb_keys, _uniques
    gc.collect()

    n_before = len(gdf)
    # as_index=True avoids injecting the grouper as a wide column; first() keeps
    # the same non-NA coalescing behavior as the previous implementation.
    merged = gdf.groupby(codes, sort=False, dropna=False).first()
    del codes
    merged = merged.reset_index(drop=True)
    gc.collect()

    out = gpd.GeoDataFrame(
        merged, geometry="geometry", crs=getattr(gdf, "crs", None)
    )
    _log_postprocess(
        "merge_duplicate_geometries:done",
        out,
        n_before=n_before,
        n_removed=n_before - len(out),
        elapsed_s=f"{time.time() - t0:.1f}",
    )
    return out


def _normalize_osmnx_index(gdf):
    """Promote OSMnx MultiIndex ['element', 'id'] into columns when needed."""
    if hasattr(gdf, "index") and getattr(gdf.index, "names", None):
        names = [n for n in gdf.index.names if n is not None]
        if "element" in names and "id" in names and (
            "element" not in gdf.columns or "id" not in gdf.columns
        ):
            return gdf.reset_index()
    return gdf


def _merge_duplicate_osm_ids(gdf):
    """Merge duplicate rows that share the same OSM identity (element, id).

    Same coalescing rule as before (groupby.first = first non-NA per column).
    Uses one controlled defragmenting copy instead of repeated column inserts.
    """
    if len(gdf) == 0:
        return gdf
    if "element" not in gdf.columns or "id" not in gdf.columns:
        return gdf

    _log_postprocess("merge_duplicate_osm_ids:start", gdf)
    t0 = time.time()
    n_before = len(gdf)

    element = gdf["element"].astype(str)
    id_s = gdf["id"].astype(str)
    osm_uid = element + ":" + id_s

    # Single defragmented frame with string keys (avoids PerformanceWarning churn).
    work = gdf.copy()
    work["element"] = element.to_numpy()
    work["id"] = id_s.to_numpy()
    # Group by uid Series aligned to rows; do not append uid as a wide column.
    merged = work.groupby(osm_uid.to_numpy(), sort=False, dropna=False).first()
    del work, element, id_s, osm_uid
    merged = merged.reset_index(drop=True)
    gc.collect()

    out = gpd.GeoDataFrame(
        merged, geometry="geometry", crs=getattr(gdf, "crs", None)
    )
    _log_postprocess(
        "merge_duplicate_osm_ids:done",
        out,
        n_before=n_before,
        n_removed=n_before - len(out),
        elapsed_s=f"{time.time() - t0:.1f}",
    )
    return out


def _query_features_tiled(loc_bbox, tags, cache_prefix, cache_dir, tile_grid=1, tag_shards=None):
    os.makedirs(cache_dir, exist_ok=True)
    nx = max(1, int(tile_grid))
    ny = max(1, int(tile_grid))
    min_lon, min_lat, max_lon, max_lat = loc_bbox
    tiles = _bbox_tiles(min_lon, min_lat, max_lon, max_lat, nx=nx, ny=ny)
    pieces = []
    print(f"  Query mode: tiled ({nx}x{ny}={len(tiles)} tiles) for '{cache_prefix}'")
    t0 = time.time()
    shards = tag_shards if tag_shards else [tags]
    for i, tb in enumerate(tiles, 1):
        tile_t0 = time.time()
        tile_total_features = 0
        tile_parts = []
        for j, shard_tags in enumerate(shards, 1):
            tile_cache = os.path.join(
                cache_dir,
                f"{cache_prefix}_tile_{i:02d}_of_{len(tiles):02d}_shard_{j:02d}_of_{len(shards):02d}.pkl",
            )
            tile_label = f"{i}/{len(tiles)}|{j}/{len(shards)}"
            source = "cache" if os.path.exists(tile_cache) else "overpass"
            part = None
            try:
                if source == "cache":
                    with open(tile_cache, "rb") as f:
                        part = pickle.load(f)
                    part = _normalize_osmnx_index(part)
                    # Empty pickles are usually a bad Overpass mirror / regional
                    # extract (e.g. overpass.osm.ch for Milan), not a true miss.
                    # Discard so retries actually re-hit the network.
                    if part is None or len(part) == 0:
                        print(
                            f"    [{tile_label}] cache hit empty — discarding poison pickle",
                            flush=True,
                        )
                        try:
                            os.remove(tile_cache)
                        except OSError:
                            pass
                        source = "overpass"
                        part = None
                    else:
                        print(f"    [{tile_label}] cache hit ({len(part)} features)")
                if source == "overpass":
                    print(
                        f"    [{tile_label}] querying tile bbox={tb} "
                        f"tags={list(shard_tags.keys())} ..."
                    )
                    t_tile = time.time()
                    part = _features_from_bbox_with_heartbeat(
                        bbox=tb, tags=shard_tags, heartbeat_s=10
                    )
                    part = _normalize_osmnx_index(part)
                    # Only persist non-empty tiles. Empty "success" from a
                    # regional/broken mirror must not poison later attempts.
                    if part is not None and len(part) > 0:
                        with open(tile_cache, "wb") as f:
                            pickle.dump(part, f)
                        print(
                            f"      done in {time.time()-t_tile:0.1f}s "
                            f"({len(part)} features)"
                        )
                    else:
                        print(
                            f"      done in {time.time()-t_tile:0.1f}s "
                            f"(0 features; NOT cached)",
                            flush=True,
                        )
                # Tile pickles stay unpruned on disk; prune the in-memory copy so
                # accumulating many tiles/shards does not carry ~2.6k tag columns.
                part = _prune_raw_feature_columns(part, label=f"tile:{tile_label}", quiet=True)
            except Exception as exc:
                _raise_osm_query_error(
                    "tiled feature query/normalize",
                    exc,
                    bbox=tb,
                    cache_prefix=cache_prefix,
                    shard_tags=shard_tags,
                    source=source,
                    cache_path=tile_cache,
                    tile_index=tile_label,
                    gdf=part,
                )
            tile_total_features += len(part)
            tile_parts.append(part)
        print(
            f"    [{i}/{len(tiles)}] tile finished in {time.time()-tile_t0:0.1f}s "
            f"(raw shard-sum={tile_total_features})"
        )
        pieces.extend(tile_parts)

    non_empty = [p for p in pieces if len(p) > 0]
    del pieces
    if non_empty:
        sample = non_empty[0]
        try:
            _log_postprocess(
                "tiled concat:start",
                n_parts=len(non_empty),
                n_raw=sum(len(p) for p in non_empty),
                max_cols=max(p.shape[1] for p in non_empty),
                est_mem_parts_mb=f"{sum(_frame_mem_mb(p) for p in non_empty):.1f}",
            )
            gdf = pd.concat(non_empty, ignore_index=True, copy=False)
            del non_empty
            gc.collect()
            _log_postprocess("tiled concat:done", gdf)
            if not isinstance(gdf, gpd.GeoDataFrame):
                gdf = gpd.GeoDataFrame(gdf)
            gdf = _merge_duplicate_osm_ids(gdf)
            gc.collect()
            gdf = _merge_duplicate_geometries(gdf)
            gc.collect()
        except Exception as exc:
            _raise_osm_query_error(
                "tiled feature concat/merge",
                exc,
                bbox=loc_bbox,
                cache_prefix=cache_prefix,
                shard_tags=tags,
                source="postprocess",
                gdf=sample,
            )
    else:
        gdf = gpd.GeoDataFrame()
    print(f"  Tiled query '{cache_prefix}' finished in {time.time()-t0:0.1f}s (unique={len(gdf)})")
    return gdf


def _query_features_sharded_exact_union(loc_bbox, tags, cache_prefix, cache_dir, tag_shards):
    """
    Execute shard queries separately, then union raw Overpass elements and build
    one GeoDataFrame with combined tags to preserve monolithic query semantics.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{cache_prefix}_exact_union.pkl")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "rb") as f:
                gdf = pickle.load(f)
            print(f"  Exact-union cache hit ({len(gdf)} features)")
            return gdf
        except Exception as exc:
            _raise_osm_query_error(
                "exact-union cache load",
                exc,
                bbox=loc_bbox,
                cache_prefix=cache_prefix,
                shard_tags=tags,
                source="cache",
                cache_path=cache_file,
            )

    min_lon, min_lat, max_lon, max_lat = loc_bbox
    polygon = ox_utils_geo.bbox_to_poly((min_lon, min_lat, max_lon, max_lat))
    t0 = time.time()
    all_elements = []
    print(f"  Query mode: exact raw-union for '{cache_prefix}' with {len(tag_shards)} shards")
    for i, shard_tags in enumerate(tag_shards, 1):
        print(f"    [{i}/{len(tag_shards)}] querying raw shard tags={list(shard_tags.keys())} ...")
        t1 = time.time()
        try:
            response_jsons = ox_overpass._download_overpass_features(polygon, shard_tags)
        except Exception as exc:
            _raise_osm_query_error(
                "exact-union Overpass shard download",
                exc,
                bbox=loc_bbox,
                cache_prefix=cache_prefix,
                shard_tags=shard_tags,
                source="overpass",
                tile_index=f"{i}/{len(tag_shards)}",
            )
        shard_count = 0
        for rsp in response_jsons:
            elems = rsp.get("elements", [])
            shard_count += len(elems)
            all_elements.extend(elems)
        print(f"      done in {time.time() - t1:0.1f}s (raw elements={shard_count})")

    dedup = []
    seen = set()
    for e in all_elements:
        k = (e.get("type"), e.get("id"))
        if k in seen:
            continue
        seen.add(k)
        dedup.append(e)
    print(f"  Raw union elements: total={len(all_elements)} dedup={len(dedup)}")

    gdf = None
    try:
        gdf = ox_features._create_gdf([{"elements": dedup}], polygon, tags)
        if not isinstance(gdf, gpd.GeoDataFrame):
            gdf = gpd.GeoDataFrame(gdf)
        gdf = _normalize_osmnx_index(gdf)
        gdf = _prune_raw_feature_columns(gdf, label="exact_union")
        gdf = _merge_duplicate_osm_ids(gdf)
        gdf = _merge_duplicate_geometries(gdf)
    except Exception as exc:
        _raise_osm_query_error(
            "exact-union gdf create/normalize/merge",
            exc,
            bbox=loc_bbox,
            cache_prefix=cache_prefix,
            shard_tags=tags,
            source="overpass",
            cache_path=cache_file,
            gdf=gdf,
        )

    with open(cache_file, "wb") as f:
        pickle.dump(gdf, f)
    print(f"  Exact-union finished in {time.time() - t0:0.1f}s (unique={len(gdf)})")
    return gdf


def _other_tag_shards(other_shards: int = 1, other_per_key: bool = False):
    if other_per_key:
        shards = [{k: TAGS_OTHER[k]} for k in TAGS_OTHER.keys()]
        print(f"  Using per-tag mode: {len(shards)} separate queries per tile for other POI tags")
        return shards
    if other_shards > 1:
        keys = list(TAGS_OTHER.keys())
        n = max(1, int(other_shards))
        chunks = [keys[k::n] for k in range(n)]
        shards = []
        for chunk in chunks:
            shard = {k: TAGS_OTHER[k] for k in chunk}
            if shard:
                shards.append(shard)
        print(f"  Using {len(shards)} shards for other POI tags")
        return shards
    return None


def _retrieve_raw_osm_features(
    bbox: Sequence[float],
    cache_dir: PathLike,
    cache_key: str,
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
) -> gpd.GeoDataFrame:
    loc_bbox = _validate_bbox(bbox)
    cache_dir = str(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    amenities_cache = os.path.join(cache_dir, f"{cache_key}_all_amenities.pkl")
    other_cache = os.path.join(cache_dir, f"{cache_key}_other_features.pkl")
    shards = _other_tag_shards(other_shards=other_shards, other_per_key=other_per_key)

    t0 = time.time()
    gdf_all_amenities = None
    if os.path.exists(amenities_cache):
        print("  Loading cached amenities...")
        try:
            with open(amenities_cache, "rb") as f:
                gdf_all_amenities = pickle.load(f)
            if gdf_all_amenities is None or len(gdf_all_amenities) == 0:
                print(
                    "  Cached amenities empty — discarding poison pickle and re-querying",
                    flush=True,
                )
                try:
                    os.remove(amenities_cache)
                except OSError:
                    pass
                gdf_all_amenities = None
            else:
                print(f"  ✓ Loaded {len(gdf_all_amenities)} amenities from cache")
        except Exception as exc:
            _raise_osm_query_error(
                "amenities aggregate cache load",
                exc,
                bbox=loc_bbox,
                cache_prefix=f"{cache_key}_all_amenities",
                shard_tags=TAGS_ALL_AMENITIES,
                source="cache",
                cache_path=amenities_cache,
            )
    if gdf_all_amenities is None:
        print("  Querying all amenities...")
        print(f"  tags={list(TAGS_ALL_AMENITIES.keys())}, tile_grid={tile_grid}", flush=True)
        gdf_all_amenities = _query_features_tiled(
            loc_bbox=loc_bbox,
            tags=TAGS_ALL_AMENITIES,
            cache_prefix=f"{cache_key}_all_amenities",
            cache_dir=cache_dir,
            tile_grid=tile_grid,
        )
        if gdf_all_amenities is None or len(gdf_all_amenities) == 0:
            raise RuntimeError(
                "Overpass returned 0 amenities for a city bbox. Likely a regional "
                "or broken mirror (e.g. overpass.osm.ch has Switzerland-only data). "
                f"cache_key={cache_key!r} bbox={loc_bbox} "
                f"overpass_url={getattr(ox.settings, 'overpass_url', None)!r}"
            )
        with open(amenities_cache, "wb") as f:
            pickle.dump(gdf_all_amenities, f)
        print(f"  ✓ Retrieved {len(gdf_all_amenities)} amenities and cached")

    gdf_other = None
    if os.path.exists(other_cache):
        print("  Loading cached other POI features...")
        try:
            with open(other_cache, "rb") as f:
                gdf_other = pickle.load(f)
            if gdf_other is None or len(gdf_other) == 0:
                print(
                    "  Cached other POI features empty — discarding and re-querying",
                    flush=True,
                )
                try:
                    os.remove(other_cache)
                except OSError:
                    pass
                gdf_other = None
            else:
                print(f"  ✓ Loaded {len(gdf_other)} other POI features from cache")
        except Exception as exc:
            _raise_osm_query_error(
                "other-features aggregate cache load",
                exc,
                bbox=loc_bbox,
                cache_prefix=f"{cache_key}_other_features",
                shard_tags=TAGS_OTHER,
                source="cache",
                cache_path=other_cache,
            )
    if gdf_other is None:
        print("  Querying other POI tag types...")
        print(
            f"  tags={list(TAGS_OTHER.keys())}, tile_grid={tile_grid}, "
            f"other_shards={other_shards}, other_per_key={other_per_key}",
            flush=True,
        )
        use_exact_union = (
            int(tile_grid) == 1 and shards is not None and len(shards) > 1
        )
        if use_exact_union:
            print(
                "  Using exact raw-union shard mode (tile-grid=1) for parity with monolithic query"
            )
            gdf_other = _query_features_sharded_exact_union(
                loc_bbox=loc_bbox,
                tags=TAGS_OTHER,
                cache_prefix=f"{cache_key}_other_features",
                cache_dir=cache_dir,
                tag_shards=shards,
            )
        else:
            gdf_other = _query_features_tiled(
                loc_bbox=loc_bbox,
                tags=TAGS_OTHER,
                cache_prefix=f"{cache_key}_other_features",
                cache_dir=cache_dir,
                tile_grid=tile_grid,
                tag_shards=shards,
            )
        if gdf_other is not None and len(gdf_other) > 0:
            with open(other_cache, "wb") as f:
                pickle.dump(gdf_other, f)
            print(f"  ✓ Retrieved {len(gdf_other)} other POI features and cached")
        else:
            print(
                "  ✓ Retrieved 0 other POI features (NOT cached; check Overpass mirror)",
                flush=True,
            )
    print(f"  Query/cache stage took {time.time() - t0:0.1f}s")

    try:
        # Prune before concat: aggregate caches written by older runs still carry
        # every OSMnx tag column, which made the concat frame ~20 GB for Zurich.
        gdf_all_amenities = _prune_raw_feature_columns(
            gdf_all_amenities, label="amenities"
        )
        gdf_other = _prune_raw_feature_columns(gdf_other, label="other_features")
        gc.collect()

        if len(gdf_all_amenities) > 0 and len(gdf_other) > 0:
            _log_postprocess(
                "concat amenities+other:start",
                extra_a=len(gdf_all_amenities),
                extra_o=len(gdf_other),
                est_mem_a_mb=f"{_frame_mem_mb(gdf_all_amenities):.1f}",
                est_mem_o_mb=f"{_frame_mem_mb(gdf_other):.1f}",
            )
            # copy=False avoids an immediate third full materialization when possible.
            gdf = pd.concat(
                [gdf_all_amenities, gdf_other], ignore_index=True, copy=False
            )
            del gdf_all_amenities, gdf_other
            gc.collect()
            _log_postprocess("concat amenities+other:done", gdf)
            if not isinstance(gdf, gpd.GeoDataFrame):
                gdf = gpd.GeoDataFrame(gdf)
            gdf = _merge_duplicate_geometries(gdf)
            gc.collect()
        elif len(gdf_all_amenities) > 0:
            gdf = gdf_all_amenities
            del gdf_other
        elif len(gdf_other) > 0:
            gdf = gdf_other
            del gdf_all_amenities
        else:
            gdf = gpd.GeoDataFrame()
            del gdf_all_amenities, gdf_other

        if not isinstance(gdf, gpd.GeoDataFrame):
            gdf = gpd.GeoDataFrame(gdf)
    except Exception as exc:
        _raise_osm_query_error(
            "amenities+other concat/merge",
            exc,
            bbox=loc_bbox,
            cache_prefix=cache_key,
            source="postprocess",
            gdf=None,
        )
    _log_postprocess("retrieve_raw_osm_features:done", gdf)
    print(f"  ✓ Total unique POI features: {len(gdf)}")
    return gdf


def _classify_features(gdf: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, List[str]]:
    """
    Attach activity_label / class_id using the shared taxonomy.

    Unmatched features become ``other`` (class_id 0), matching add_poi_to_imns behavior.
    Uses ``classify_feature_row`` unchanged; avoids a full pre-copy of ``gdf``.
    """
    if "geometry" not in getattr(gdf, "columns", []):
        raise ValueError("OSM feature table is missing required column: geometry")

    tag_map = tag_value_to_activity(ACTIVITY_TAGS)
    poi_classes, activity_to_class_id, _ = poi_class_schema(ACTIVITY_TAGS)

    _log_postprocess("classify_features:start", gdf)
    t0 = time.time()
    n = len(gdf)
    labels: List[str] = [""] * n
    # iterrows still creates row Series, but we no longer double the frame first.
    for i, (_, feature) in enumerate(gdf.iterrows()):
        labels[i] = classify_feature_row(feature, tag_map)
        if i > 0 and i % 50000 == 0:
            _log_postprocess(
                "classify_features:progress",
                done=i,
                total=n,
                elapsed_s=f"{time.time() - t0:.1f}",
            )
    class_ids = np.fromiter(
        (int(activity_to_class_id.get(lab, 0)) for lab in labels),
        dtype=np.int64,
        count=n,
    )
    out = gdf.assign(activity_label=labels, class_id=class_ids)
    del labels, class_ids
    gc.collect()

    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    _log_postprocess(
        "classify_features:done",
        out,
        elapsed_s=f"{time.time() - t0:.1f}",
    )
    return out, poi_classes


def _current_poi_classes() -> List[str]:
    poi_classes, _, _ = poi_class_schema(ACTIVITY_TAGS)
    return list(poi_classes)


def activity_tags_hash(activity_tags: Optional[Dict[str, Any]] = None) -> str:
    """
    Stable short hash of the activity taxonomy used to classify OSM features.

    Serializes ``ACTIVITY_TAGS`` deterministically so cache reuse can detect
    taxonomy edits that would not change ``poi_classes`` alone (e.g. tag lists).
    """
    tags = ACTIVITY_TAGS if activity_tags is None else activity_tags
    payload = json.dumps(tags, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _bboxes_match(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> bool:
    if len(a) != 4 or len(b) != 4:
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def assert_osm_context_compatible(
    context_dir: PathLike,
    *,
    bbox: Sequence[float],
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
    osm_backend: str = "overpass",
    pbf_feature_mode: str = "full",
    pbf_region_id: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
) -> Dict[str, Any]:
    """
    Validate an existing OSM context against the requested settings.

    Fails loudly on bbox / taxonomy / query-setting mismatches. Rebuild with
    ``force=True`` / ``--force-context``.
    """
    ctx_dir = _as_path(context_dir)
    features_file = classified_features_path(ctx_dir)
    meta_file = metadata_path(ctx_dir)
    if not features_file.is_file():
        raise FileNotFoundError(f"Missing classified feature table: {features_file}")
    if not meta_file.is_file():
        raise FileNotFoundError(f"Missing OSM context metadata: {meta_file}")

    meta = load_osm_context_metadata(ctx_dir)
    requested_bbox = _validate_bbox(bbox)
    backend = str(osm_backend or "overpass").strip().lower()
    mismatches: List[str] = []

    if "bbox" not in meta:
        mismatches.append("metadata is missing required field 'bbox'")
    else:
        try:
            saved_bbox = _validate_bbox(meta["bbox"])
        except ValueError as exc:
            mismatches.append(f"saved bbox is invalid: {exc}")
        else:
            if not _bboxes_match(saved_bbox, requested_bbox):
                mismatches.append(
                    f"bbox mismatch: saved={saved_bbox} requested={requested_bbox}"
                )

    expected_classes = _current_poi_classes()
    saved_classes = meta.get("poi_classes")
    if saved_classes is None:
        mismatches.append("metadata is missing required field 'poi_classes'")
    elif list(saved_classes) != expected_classes:
        mismatches.append(
            f"poi_classes / taxonomy mismatch: saved={list(saved_classes)} "
            f"current={expected_classes}"
        )

    expected_hash = activity_tags_hash()
    saved_hash = meta.get("activity_tags_hash")
    if saved_hash is None:
        mismatches.append("metadata is missing required field 'activity_tags_hash'")
    elif str(saved_hash) != expected_hash:
        mismatches.append(
            f"activity_tags_hash mismatch: saved={saved_hash!r} current={expected_hash!r}"
        )

    saved_backend = str(meta.get("osm_backend") or "overpass").strip().lower()
    if saved_backend != backend:
        mismatches.append(
            f"osm_backend mismatch: saved={saved_backend!r} requested={backend!r}"
        )

    if backend == "overpass":
        for key, requested in (
            ("tile_grid", int(tile_grid)),
            ("other_shards", int(other_shards)),
            ("other_per_key", bool(other_per_key)),
        ):
            if key not in meta:
                mismatches.append(f"metadata is missing required field '{key}'")
            elif meta[key] != requested:
                mismatches.append(
                    f"{key} mismatch: saved={meta[key]!r} requested={requested!r}"
                )
    expected_id = osm_context_id(
        requested_bbox,
        tile_grid=tile_grid,
        other_shards=other_shards,
        other_per_key=other_per_key,
        osm_backend=backend,
        pbf_feature_mode=pbf_feature_mode,
        pbf_region_id=pbf_region_id,
        pbf_processing_mode=pbf_processing_mode,
    )
    saved_id = meta.get("context_id")
    if saved_id is not None and str(saved_id) != expected_id:
        mismatches.append(
            f"context_id mismatch: saved={saved_id!r} current={expected_id!r}"
        )

    if backend == "pbf":
        from src.spatial.osm_pbf import (
            normalize_pbf_feature_mode,
            normalize_pbf_processing_mode,
        )

        req_mode = normalize_pbf_feature_mode(pbf_feature_mode)
        saved_mode = str(
            meta.get("pbf_feature_mode")
            or (meta.get("pbf") or {}).get("pbf_feature_mode")
            or "full"
        ).strip().lower()
        if saved_mode != req_mode:
            mismatches.append(
                f"pbf_feature_mode mismatch: saved={saved_mode!r} requested={req_mode!r}"
            )
        req_proc = normalize_pbf_processing_mode(pbf_processing_mode)
        saved_proc = str(
            meta.get("pbf_processing_mode")
            or (meta.get("pbf") or {}).get("pbf_processing_mode")
            or "python_stream"
        ).strip().lower()
        if saved_proc != req_proc:
            mismatches.append(
                f"pbf_processing_mode mismatch: saved={saved_proc!r} requested={req_proc!r}"
            )
        req_rid = str(pbf_region_id).strip() if pbf_region_id else ""
        saved_rid = str(
            meta.get("pbf_region_id")
            or (meta.get("pbf") or {}).get("requested_region_id")
            or ""
        ).strip()
        if req_rid != saved_rid:
            # Auto-resolved contexts store empty override; only mismatch when either side set.
            if req_rid or saved_rid:
                mismatches.append(
                    f"pbf_region_id mismatch: saved={saved_rid!r} requested={req_rid!r}"
                )

    if mismatches:
        details = "\n  - ".join(mismatches)
        raise ValueError(
            f"Existing OSM context at {ctx_dir} is incompatible with the requested "
            f"settings:\n  - {details}\n"
            "Rebuild with force=True / --force-context."
        )
    return meta


def prepare_osm_context(
    bbox: Sequence[float],
    output_dir: PathLike,
    area_name: str,
    cache_dir: Optional[PathLike] = None,
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
    cache_key: Optional[str] = None,
    force: bool = False,
    osm_backend: str = "overpass",
    pbf_cache_dir: Optional[PathLike] = None,
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    osmium_bin: Optional[PathLike] = None,
) -> Tuple[Path, bool]:
    """
    Retrieve OSM features for ``bbox``, classify them, and save a reusable table.

    Context identity is bbox + taxonomy hash + query settings (not ``area_name``).
    New writes go to ``{output_dir}/ctx_<context_id>/``. Compatible legacy
    directories under ``output_dir`` are reused when present.

    ``osm_backend='overpass'`` (default): OSMnx/Overpass path; raw cache keys default
    to ``context_id``. ``osm_backend='pbf'``: local Geofabrik PBF path (no Overpass
    fallback). PBF/Overpass context ids cannot collide.

    If a compatible context already exists, it is reused; an incompatible
    context at the identity path fails loudly unless ``force=True``.

    Returns ``(context_dir, reused)`` where ``reused=True`` means an existing
    classified context was loaded and no Overpass/PBF retrieval ran.
    """
    loc_bbox = _validate_bbox(bbox)
    alias = str(area_name).strip()
    if not alias:
        raise ValueError("area_name must be a non-empty string (human alias only)")
    backend = str(osm_backend or "overpass").strip().lower()
    if backend not in {"overpass", "pbf"}:
        raise ValueError(
            f"Unknown osm_backend={osm_backend!r}; expected 'overpass' or 'pbf'"
        )
    pbf_mode = "full"
    pbf_proc = "osmium_extract"
    pbf_rid = str(pbf_region_id).strip() if pbf_region_id else ""
    if backend == "pbf":
        from src.spatial.osm_pbf import (
            normalize_pbf_feature_mode,
            normalize_pbf_processing_mode,
        )

        pbf_mode = normalize_pbf_feature_mode(pbf_feature_mode)
        pbf_proc = normalize_pbf_processing_mode(pbf_processing_mode)

    cid = osm_context_id(
        loc_bbox,
        tile_grid=tile_grid,
        other_shards=other_shards,
        other_per_key=other_per_key,
        osm_backend=backend,
        pbf_feature_mode=pbf_mode,
        pbf_region_id=pbf_rid or None,
        pbf_processing_mode=pbf_proc,
    )
    identity_dir = _as_path(output_dir) / osm_context_dirname(cid)
    resolved = resolve_osm_context_dir(
        output_dir,
        loc_bbox,
        tile_grid=tile_grid,
        other_shards=other_shards,
        other_per_key=other_per_key,
        osm_backend=backend,
        pbf_feature_mode=pbf_mode,
        pbf_region_id=pbf_rid or None,
        pbf_processing_mode=pbf_proc,
    )

    ctx_dir = identity_dir if force else resolved
    ctx_dir.mkdir(parents=True, exist_ok=True)
    features_file = classified_features_path(ctx_dir)
    meta_file = metadata_path(ctx_dir)

    if features_file.is_file() and meta_file.is_file() and not force:
        assert_osm_context_compatible(
            ctx_dir,
            bbox=loc_bbox,
            tile_grid=tile_grid,
            other_shards=other_shards,
            other_per_key=other_per_key,
            osm_backend=backend,
            pbf_feature_mode=pbf_mode,
            pbf_region_id=pbf_rid or None,
            pbf_processing_mode=pbf_proc,
        )
        skip_msg = (
            "skipping PBF/pyosmium scan"
            if backend == "pbf"
            else "skipping Overpass retrieval"
        )
        if ctx_dir.resolve() != identity_dir.resolve():
            print(
                f"  Reusing existing OSM context at {ctx_dir} "
                f"(context_id={cid}; alias={alias!r}; "
                f"identity path would be {identity_dir.name}; {skip_msg})"
            )
        else:
            print(
                f"  Reusing existing OSM context at {ctx_dir} "
                f"(context_id={cid}; {skip_msg})"
            )
        return ctx_dir, True

    if (
        force
        and resolved.resolve() != identity_dir.resolve()
        and _is_complete_osm_context(resolved)
    ):
        print(
            f"  force=True: writing identity context at {identity_dir} "
            f"(leaving compatible dir untouched: {resolved})"
        )

    pbf_meta: Dict[str, Any] = {}
    if backend == "pbf":
        from src.spatial.osm_pbf import retrieve_raw_osm_features_pbf

        pbf_root = (
            _as_path(pbf_cache_dir)
            if pbf_cache_dir is not None
            else (_as_path(cache_dir) if cache_dir is not None else ctx_dir) / "pbf_cache"
        )
        print(
            f"Retrieving POI features from local PBF "
            f"(context_id={cid}, alias={alias!r}, mode={pbf_mode!r})..."
        )
        raw, pbf_meta = retrieve_raw_osm_features_pbf(
            loc_bbox,
            pbf_cache_dir=pbf_root,
            feature_mode=pbf_mode,
            allow_download=bool(pbf_allow_download),
            region_id=pbf_rid or None,
            processing_mode=pbf_proc,
            osmium_bin=osmium_bin,
        )
        raw = _prune_raw_feature_columns(raw, label="pbf_features")
        raw = _merge_duplicate_osm_ids(raw)
        raw = _merge_duplicate_geometries(raw)
    else:
        raw_cache = (
            _as_path(cache_dir) if cache_dir is not None else ctx_dir / "overpass_cache"
        )
        raw_cache.mkdir(parents=True, exist_ok=True)
        key = cache_key or cid

        print(
            f"Retrieving POI features from OSMnx (cached query; "
            f"context_id={cid}, alias={alias!r})..."
        )
        apply_osmnx_overpass_url_from_env()
        if ox.settings.overpass_rate_limit:
            print(
                "  (Overpass slot polling is ON; if a step pauses for hours, disable "
                "rate limiting via the CLI --no-overpass-rate-limit flag.)"
            )
        raw = _retrieve_raw_osm_features(
            bbox=loc_bbox,
            cache_dir=raw_cache,
            cache_key=key,
            tile_grid=tile_grid,
            other_shards=other_shards,
            other_per_key=other_per_key,
        )
    classified, poi_classes = _classify_features(raw)
    del raw
    gc.collect()

    # Drop unusable geometries before persistence.
    if len(classified) > 0:
        bad = classified["geometry"].isna() | ~classified["geometry"].is_valid
        n_bad = int(bad.sum())
        if n_bad:
            raise ValueError(
                f"{n_bad} OSM features have missing/invalid geometries and cannot be indexed"
            )

    _log_postprocess("parquet_write:start", classified, path=str(features_file))
    print(f"Saving classified OSM context to {ctx_dir}...")
    classified.to_parquet(features_file, index=False)
    _log_postprocess("parquet_write:done", classified, path=str(features_file))

    counts = classified["activity_label"].value_counts().to_dict() if len(classified) else {}
    meta: Dict[str, Any] = {
        "area_name": alias,
        "context_id": cid,
        "osm_backend": backend,
        "bbox": loc_bbox,
        "tile_grid": int(tile_grid),
        "other_shards": int(other_shards),
        "other_per_key": bool(other_per_key),
        "n_features": int(len(classified)),
        "poi_classes": poi_classes,
        "activity_tags_hash": activity_tags_hash(),
        "activity_counts": {str(k): int(v) for k, v in counts.items()},
        "classified_features": CLASSIFIED_FEATURES_FILENAME,
        "note": (
            "Classified OSM feature table shared by source POI vectors and "
            "target activity-pool amenity labeling. Cache identity is "
            "context_id (bbox + taxonomy + query/backend settings); area_name is alias only."
        ),
    }
    if backend == "pbf":
        meta["pbf"] = pbf_meta
        meta["pbf_feature_mode"] = pbf_mode
        meta["pbf_processing_mode"] = pbf_proc
        if pbf_rid:
            meta["pbf_region_id"] = pbf_rid
        meta["note"] += " Overpass tiling flags are unused for osm_backend=pbf."
    meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"  ✓ Saved {len(classified)} classified features")
    print("  Classification breakdown:")
    for activity in sorted(counts.keys()):
        count = counts[activity]
        pct = 100.0 * count / len(classified) if len(classified) else 0.0
        print(f"    {activity}: {count} ({pct:.1f}%)")
    return ctx_dir, False


def load_osm_context(context_dir: PathLike) -> gpd.GeoDataFrame:
    """Load the classified OSM feature table previously written by prepare_osm_context."""
    ctx_dir = _as_path(context_dir)
    features_file = classified_features_path(ctx_dir)
    if not features_file.is_file():
        raise FileNotFoundError(
            f"Missing classified feature table: {features_file}. "
            "Run prepare_osm_context first."
        )

    gdf = gpd.read_parquet(features_file)
    missing = [c for c in REQUIRED_FEATURE_COLUMNS if c not in gdf.columns]
    if missing:
        raise ValueError(
            f"Classified feature table at {features_file} is missing required columns: {missing}"
        )
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf


def load_osm_context_metadata(context_dir: PathLike) -> Dict[str, Any]:
    meta_file = metadata_path(context_dir)
    if not meta_file.is_file():
        raise FileNotFoundError(f"Missing OSM context metadata: {meta_file}")
    return json.loads(meta_file.read_text(encoding="utf-8"))


def ensure_osm_context(
    bbox: Sequence[float],
    output_dir: PathLike,
    area_name: str,
    *,
    cache_dir: Optional[PathLike] = None,
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
    cache_key: Optional[str] = None,
    force: bool = False,
    osm_backend: str = "overpass",
    pbf_cache_dir: Optional[PathLike] = None,
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    osmium_bin: Optional[PathLike] = None,
) -> Path:
    """
    Prepare a classified OSM context if missing, otherwise validate and reuse.

    ``area_name`` is a human alias only; directory identity is ``context_id``.
    Fails loudly on incompatible existing context unless ``force=True``.
    """
    ctx_dir, _reused = prepare_osm_context(
        bbox=bbox,
        output_dir=output_dir,
        area_name=area_name,
        cache_dir=cache_dir,
        tile_grid=tile_grid,
        other_shards=other_shards,
        other_per_key=other_per_key,
        cache_key=cache_key,
        force=force,
        osm_backend=osm_backend,
        pbf_cache_dir=pbf_cache_dir,
        pbf_feature_mode=pbf_feature_mode,
        pbf_allow_download=pbf_allow_download,
        pbf_region_id=pbf_region_id,
        pbf_processing_mode=pbf_processing_mode,
        osmium_bin=osmium_bin,
    )
    return ctx_dir


def classified_features_for_activity_pools(
    features: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Filter a classified OSM table to rows usable for activity-aware node pools.

    Drops ``other`` / ``unknown`` / empty labels. Home/work landuse polygons are
    still queried separately by ``activity_pools`` (target-only).
    """
    missing = [c for c in ("geometry", "activity_label") if c not in features.columns]
    if missing:
        raise ValueError(
            f"Classified features missing required columns for activity pools: {missing}"
        )
    labels = features["activity_label"].astype(str)
    keep = ~labels.isin(POOL_EXCLUDED_ACTIVITY_LABELS) & labels.notna()
    out = features.loc[keep].copy()
    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    return out


def build_poi_spatial_index(
    features: gpd.GeoDataFrame,
) -> Tuple[index.Index, List[str]]:
    """
    Build an in-memory R-tree over classified features.

    Rebuilding from the parquet table is cheap, so the index is not persisted.
    Each indexed item stores ``class_id`` as its object payload.
    """
    missing = [c for c in REQUIRED_FEATURE_COLUMNS if c not in features.columns]
    if missing:
        raise ValueError(f"features missing required columns: {missing}")

    poi_classes, _, _ = poi_class_schema(ACTIVITY_TAGS)
    idx = index.Index()
    n = 0
    for i, row in features.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            raise ValueError(f"Feature at row {i!r} has empty/missing geometry")
        if not geom.is_valid:
            raise ValueError(f"Feature at row {i!r} has invalid geometry: {geom.wkt[:120]}")
        try:
            bounds = geom.bounds
        except Exception as exc:
            raise ValueError(f"Feature at row {i!r} cannot provide bounds") from exc
        class_id = int(row["class_id"])
        idx.insert(n, bounds, obj=class_id)
        n += 1

    print(f"  ✓ Indexed {n} classified OSM features")
    return idx, poi_classes


def meters_to_degree_factor(bbox: Sequence[float]) -> float:
    """Local meters→degrees conversion used by the legacy POI buffer logic."""
    loc_bbox = _validate_bbox(bbox)
    xa, ya, xb, yb = loc_bbox
    meters_per_cent_degree = []
    for pt in [(xa, ya), (xa, yb), (xb, ya), (xb, yb)]:
        for delta in [(-0.001, 0), (0.001, 0), (0, -0.001), (0, 0.001)]:
            pt2 = (pt[0] + delta[0], pt[1] + delta[1])
            meters_per_cent_degree.append(
                ox.distance.great_circle(pt[1], pt[0], pt2[1], pt2[0])
            )
    meters_per_cent_degree = float(np.min(meters_per_cent_degree))
    if meters_per_cent_degree <= 0:
        raise ValueError("Failed to compute meters_to_degree conversion from bbox")
    return 1.0 / (meters_per_cent_degree / 0.001)


def _validate_imn(imn: Mapping[str, Any], index: int) -> None:
    if "uid" not in imn:
        raise ValueError(f"IMN at index {index} is missing required field 'uid'")
    if "location_prototype" not in imn:
        raise ValueError(
            f"IMN uid={imn.get('uid')!r} is missing required field 'location_prototype'"
        )
    loc_proto = imn["location_prototype"]
    if not isinstance(loc_proto, Mapping):
        raise ValueError(
            f"IMN uid={imn.get('uid')!r} has malformed location_prototype (expected mapping)"
        )
    for loc_id, xy in loc_proto.items():
        if not isinstance(xy, (list, tuple)) or len(xy) < 2:
            raise ValueError(
                f"IMN uid={imn.get('uid')!r} location {loc_id!r} has malformed coordinates {xy!r}"
            )


def compute_imn_poi_vectors(
    imns: Sequence[Mapping[str, Any]],
    spatial_index: index.Index,
    poi_classes: Sequence[str],
    bbox: Sequence[float],
    buffer_meters: float = 200.0,
) -> List[Dict[str, Any]]:
    """
    Count classified OSM features near each IMN location and materialize labels.

    Returns final-format records:
      ``{"uid", "poi_classes", "poi_freq", "activity_label"}``
    where ``poi_freq[loc_id]`` is a raw count vector aligned with ``poi_classes``
    and ``activity_label[loc_id]`` is assigned via ``activity_label_from_poi_vector``
    (same other/unknown rules + structural home/work override).
    """
    if not poi_classes:
        raise ValueError("poi_classes must be a non-empty sequence")
    loc_bbox = _validate_bbox(bbox)
    meters_to_degree = meters_to_degree_factor(loc_bbox)
    buffer_poi = float(buffer_meters) * meters_to_degree
    max_class_id = len(poi_classes) - 1
    poi_classes_list = list(poi_classes)

    print(f"Computing POI frequencies + activity labels (buffer={buffer_meters}m)...")
    out: List[Dict[str, Any]] = []
    for i, imn in enumerate(imns):
        _validate_imn(imn, i)
        home_id = str(imn["home"]) if "home" in imn else "0"
        work_id = str(imn["work"]) if "work" in imn else "1"
        poi_dict: Dict[str, Any] = {
            "uid": imn["uid"],
            "poi_classes": poi_classes_list,
            "poi_freq": {},
            "activity_label": {},
        }
        for loc_id, xy in imn["location_prototype"].items():
            loc_key = str(loc_id)
            x, y = float(xy[0]), float(xy[1])
            x0, y0, x1, y1 = x - buffer_poi, y - buffer_poi, x + buffer_poi, y + buffer_poi
            poi_vector = np.zeros(max_class_id + 1)
            for item in list(spatial_index.intersection((x0, y0, x1, y1), objects=True)):
                class_id = item.object
                if class_id is None or class_id < 0 or class_id > max_class_id:
                    continue
                bbox_item = item.bbox
                # Preserve legacy distance check against the feature bounds SW corner.
                if ox.distance.great_circle(y, x, bbox_item[1], bbox_item[0]) <= buffer_meters:
                    poi_vector[int(class_id)] += 1
            vec_list = poi_vector.tolist()
            poi_dict["poi_freq"][loc_key] = vec_list
            poi_dict["activity_label"][loc_key] = activity_label_from_poi_vector(
                vec_list,
                poi_classes_list,
                home_id=home_id,
                work_id=work_id,
                loc_id=loc_key,
            )
        out.append(poi_dict)
        if len(out) % 10 == 0:
            print(
                f"  ({len(out)}/{len(imns)}) uid: {imn['uid']}, "
                f"{len(poi_dict['poi_freq'])} locations processed"
            )
    return out


def write_poi_vectors(records: Sequence[Mapping[str, Any]], output_path: PathLike) -> Path:
    """Write JSONL.gz POI records with vectors and materialized activity_label."""
    out = _as_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    required = ("uid", "poi_classes", "poi_freq", "activity_label")
    with gzip.GzipFile(out, "w") as fout:
        for poi_dict in records:
            missing = [k for k in required if k not in poi_dict]
            if missing:
                raise ValueError(
                    f"Each POI record must contain {', '.join(required)}; "
                    f"missing {missing} for uid={poi_dict.get('uid')!r}"
                )
            labels = poi_dict["activity_label"]
            freqs = poi_dict["poi_freq"]
            if not isinstance(labels, dict) or not labels:
                raise ValueError(
                    f"POI uid={poi_dict.get('uid')!r} activity_label must be a "
                    "non-empty {{loc_id: label}} map"
                )
            if set(labels) != set(freqs):
                raise ValueError(
                    f"POI uid={poi_dict.get('uid')!r} activity_label keys "
                    f"{sorted(labels)!r} != poi_freq keys {sorted(freqs)!r}"
                )
            json_str = "%s\n" % json.dumps(poi_dict)
            fout.write(json_str.encode("utf-8"))
    print(f"✓ Saved {len(records)} POI records to {out}")
    return out


def read_imns_jsonl(path: PathLike) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with gzip.open(_as_path(path), "rt", encoding="utf-8") as f:
        for line_n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed IMN JSON on line {line_n} of {path}") from exc
            data.append(row)
            if line_n % 10 == 0:
                print(f"  Reading IMN n.{line_n}")
    return data


def bbox_from_imns(
    imns: Sequence[Mapping[str, Any]],
    *,
    robust_quantile: float = 0.01,
    robust_area_ratio_threshold: float = 20.0,
    use_raw: bool = False,
    pad: float = 0.001,
) -> List[float]:
    """Derive a bbox from IMN location prototypes (legacy auto-bbox behavior)."""
    if not imns:
        raise ValueError("Cannot derive bbox: IMN list is empty")

    all_x: List[float] = []
    all_y: List[float] = []
    for i, imn in enumerate(imns):
        _validate_imn(imn, i)
        for _, xy in imn["location_prototype"].items():
            all_x.append(float(xy[0]))
            all_y.append(float(xy[1]))
    if not all_x:
        raise ValueError("Cannot derive bbox: no IMN locations found")

    raw_bbox = [
        min(all_x) - pad,
        min(all_y) - pad,
        max(all_x) + pad,
        max(all_y) + pad,
    ]

    q = max(0.0, min(0.49, float(robust_quantile)))
    x_lo = float(np.quantile(all_x, q))
    x_hi = float(np.quantile(all_x, 1.0 - q))
    y_lo = float(np.quantile(all_y, q))
    y_hi = float(np.quantile(all_y, 1.0 - q))
    robust_bbox = [x_lo - pad, y_lo - pad, x_hi + pad, y_hi + pad]

    raw_area = max(1e-12, (raw_bbox[2] - raw_bbox[0]) * (raw_bbox[3] - raw_bbox[1]))
    robust_area = max(
        1e-12, (robust_bbox[2] - robust_bbox[0]) * (robust_bbox[3] - robust_bbox[1])
    )
    area_ratio = raw_area / robust_area

    if use_raw:
        print(f"  Raw bbox forced: {raw_bbox}")
        return raw_bbox
    if area_ratio > float(robust_area_ratio_threshold):
        print(f"  Raw bbox:    {raw_bbox}")
        print(f"  Robust bbox: {robust_bbox}")
        print(
            f"  Outlier warning: raw/robust area ratio={area_ratio:.1f} > "
            f"{robust_area_ratio_threshold}"
        )
        print("  Using robust bbox automatically.")
        return robust_bbox

    print(f"  BBox of data: {raw_bbox}")
    print(f"  Area ratio raw/robust: {area_ratio:.2f} (using raw)")
    return raw_bbox


def label_imns_with_osm_context(
    imns: Sequence[Mapping[str, Any]],
    context_dir: PathLike,
    buffer_meters: float = 200.0,
    bbox: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Load context, build index, and compute POI vectors for IMNs."""
    features = load_osm_context(context_dir)
    meta = load_osm_context_metadata(context_dir)
    loc_bbox = _validate_bbox(bbox if bbox is not None else meta["bbox"])
    spatial_index, poi_classes = build_poi_spatial_index(features)

    saved_classes = meta.get("poi_classes")
    if saved_classes is None:
        raise ValueError(
            f"OSM context metadata at {context_dir} is missing 'poi_classes'. "
            "Rebuild with force=True / --force-context."
        )
    if list(saved_classes) != list(poi_classes):
        raise ValueError(
            f"OSM context taxonomy mismatch at {context_dir}: "
            f"saved={list(saved_classes)} current={list(poi_classes)}. "
            "Rebuild with force=True / --force-context."
        )

    expected_hash = activity_tags_hash()
    saved_hash = meta.get("activity_tags_hash")
    if saved_hash is None:
        raise ValueError(
            f"OSM context metadata at {context_dir} is missing 'activity_tags_hash'. "
            "Rebuild with force=True / --force-context."
        )
    if str(saved_hash) != expected_hash:
        raise ValueError(
            f"OSM context activity_tags_hash mismatch at {context_dir}: "
            f"saved={saved_hash!r} current={expected_hash!r}. "
            "Rebuild with force=True / --force-context."
        )

    if bbox is not None and "bbox" in meta and not _bboxes_match(meta["bbox"], loc_bbox):
        raise ValueError(
            f"Requested bbox {list(loc_bbox)} does not match OSM context bbox "
            f"{list(meta['bbox'])} at {context_dir}. "
            "Rebuild with force=True / --force-context."
        )

    return compute_imn_poi_vectors(
        imns=imns,
        spatial_index=spatial_index,
        poi_classes=poi_classes,
        bbox=loc_bbox,
        buffer_meters=buffer_meters,
    )


def add_poi_to_imns(
    input_filename: PathLike,
    output_filename: PathLike,
    *,
    buffer: float = 200.0,
    bbox: Optional[Sequence[float]] = None,
    output_dir: Optional[PathLike] = None,
    area_name: Optional[str] = None,
    cache_dir: Optional[PathLike] = None,
    tile_grid: int = 1,
    other_shards: int = 1,
    other_per_key: bool = False,
    cache_key: Optional[str] = None,
    force_context: bool = False,
    bbox_robust_quantile: float = 0.01,
    bbox_robust_area_ratio_threshold: float = 20.0,
    use_raw_autobbox: bool = False,
    timing_json: Optional[PathLike] = None,
    osm_backend: str = "overpass",
    pbf_cache_dir: Optional[PathLike] = None,
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    pbf_processing_mode: str = "osmium_extract",
    osmium_bin: Optional[PathLike] = None,
) -> Path:
    """
    High-level source-side labeling entry point used by the CLI.

    1. Load IMNs
    2. Resolve bbox (required via argument preferred; otherwise derived from IMNs)
    3. prepare_osm_context (reuse only if metadata matches; else fail loudly)
    4. compute_imn_poi_vectors
    5. write JSONL.gz compatible with enrich.py

    When ``bbox`` is supplied it is used directly and IMN-based inference is skipped.

    If ``timing_json`` is set, write a JSON object with per-stage wall times (seconds)
    plus totals. Existing behavior is otherwise unchanged.
    """
    backend = str(osm_backend or "overpass").strip().lower()
    pbf_mode = "full"
    pbf_proc = "osmium_extract"
    pbf_rid = str(pbf_region_id).strip() if pbf_region_id else ""
    if backend == "pbf":
        from src.spatial.osm_pbf import (
            normalize_pbf_feature_mode,
            normalize_pbf_processing_mode,
        )

        pbf_mode = normalize_pbf_feature_mode(pbf_feature_mode)
        pbf_proc = normalize_pbf_processing_mode(pbf_processing_mode)
    timing: Dict[str, Any] = {
        "input_filename": str(input_filename),
        "output_filename": str(output_filename),
        "buffer_m": float(buffer),
        "tile_grid": int(tile_grid),
        "other_shards": int(other_shards),
        "other_per_key": bool(other_per_key),
        "osm_backend": backend,
        "pbf_feature_mode": pbf_mode if backend == "pbf" else None,
        "pbf_processing_mode": pbf_proc if backend == "pbf" else None,
        "pbf_region_id": pbf_rid or None,
        "osmium_bin": str(osmium_bin) if osmium_bin is not None else None,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "pbf_cache_dir": str(pbf_cache_dir) if pbf_cache_dir is not None else None,
        "context_dir": str(output_dir) if output_dir is not None else None,
    }
    t_total = time.perf_counter()

    print(f"Loading IMNs from {input_filename}...")
    t0 = time.perf_counter()
    imns = read_imns_jsonl(input_filename)
    timing["load_imns_s"] = time.perf_counter() - t0
    print(f"✓ Loaded {len(imns)} IMNs\n")
    if not imns:
        raise ValueError(f"No IMNs loaded from {input_filename}")
    timing["n_imns"] = len(imns)

    t0 = time.perf_counter()
    if bbox is not None:
        print("Using provided source bounding box...")
        loc_bbox = _validate_bbox(bbox)
        print(f"  BBox: {loc_bbox}\n")
        timing["bbox_source"] = "provided"
    else:
        print("Calculating bounding box from IMN locations...")
        loc_bbox = bbox_from_imns(
            imns,
            robust_quantile=bbox_robust_quantile,
            robust_area_ratio_threshold=bbox_robust_area_ratio_threshold,
            use_raw=use_raw_autobbox,
        )
        print()
        timing["bbox_source"] = "from_imns"
    timing["bbox_resolve_s"] = time.perf_counter() - t0
    timing["bbox"] = list(loc_bbox)

    out_name = area_name or cache_key or _as_path(output_filename).stem
    ctx_root = _as_path(output_dir) if output_dir is not None else (
        _as_path(cache_dir) if cache_dir is not None else _as_path("data") / "osm_context"
    )
    # Keep raw Overpass pickles under cache_dir when provided (legacy CLI behavior).
    raw_cache = cache_dir
    timing["area_name"] = out_name
    timing["context_root"] = str(ctx_root)

    t0 = time.perf_counter()
    ctx_dir, ctx_reused = prepare_osm_context(
        bbox=loc_bbox,
        output_dir=ctx_root,
        area_name=out_name,
        cache_dir=raw_cache,
        tile_grid=tile_grid,
        other_shards=other_shards,
        other_per_key=other_per_key,
        cache_key=cache_key,
        force=force_context,
        osm_backend=backend,
        pbf_cache_dir=pbf_cache_dir,
        pbf_feature_mode=pbf_mode,
        pbf_allow_download=bool(pbf_allow_download),
        pbf_region_id=pbf_rid or None,
        pbf_processing_mode=pbf_proc,
        osmium_bin=osmium_bin,
    )
    timing["prepare_osm_context_s"] = time.perf_counter() - t0
    timing["osm_context_dir"] = str(ctx_dir)
    timing["osm_context_reused"] = bool(ctx_reused)
    try:
        meta_reuse = load_osm_context_metadata(ctx_dir)
        timing["osm_context_id"] = meta_reuse.get("context_id")
        timing["osm_context_n_features"] = meta_reuse.get("n_features")
        # Surface PBF retrieve/extract evidence into poi_timing.json so fresh
        # benchmarks can prove regional download + no warm context reuse
        # without reading a side-channel file.
        if backend == "pbf" and isinstance(meta_reuse.get("pbf"), dict):
            pbf_block = meta_reuse["pbf"]
            timing["pbf"] = pbf_block
            regional = pbf_block.get("regional_pbf") or {}
            timing["pbf_regional_downloaded"] = regional.get("downloaded")
            timing["pbf_regional_cache_hit"] = regional.get("cache_hit")
            extract = pbf_block.get("osmium_extract") or {}
            timing["pbf_osmium_extract_cache_hit"] = extract.get("cache_hit")
    except Exception:
        pass
    if ctx_reused:
        print(
            "  Warm context reuse confirmed "
            f"(prepare_osm_context_s={timing['prepare_osm_context_s']:.3f}s; "
            "no Overpass/pyosmium retrieval)."
        )
    print()

    t0 = time.perf_counter()
    records = label_imns_with_osm_context(
        imns=imns,
        context_dir=ctx_dir,
        buffer_meters=buffer,
        bbox=loc_bbox,
    )
    timing["label_imns_s"] = time.perf_counter() - t0
    print()

    t0 = time.perf_counter()
    out_path = write_poi_vectors(records, output_filename)
    timing["write_poi_vectors_s"] = time.perf_counter() - t0
    timing["n_poi_records"] = len(records)
    timing["total_s"] = time.perf_counter() - t_total

    print("\n=== POI enrichment stage timings ===")
    for key in (
        "load_imns_s",
        "bbox_resolve_s",
        "prepare_osm_context_s",
        "label_imns_s",
        "write_poi_vectors_s",
        "total_s",
    ):
        print(f"  {key}: {timing[key]:.3f}s")

    if timing_json is not None:
        timing_path = _as_path(timing_json)
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        timing_path.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        print(f"  Timing JSON: {timing_path}")

    return out_path


def _prefer_ipv6_for_overpass_api_de(url: str) -> None:
    """No-op network tweak placeholder for overpass-api.de.

    Some hosts refuse IPv4 to overpass-api.de:443. Forcing AF_INET6-only
    via urllib3 can also fail with ``Address family for hostname not supported``
    depending on resolver state, so we do not mutate the address family here.
    Callers that need a working global mirror should pass an explicit
    ``--overpass-url``.
    """
    if "overpass-api.de" in str(url):
        print(
            "  Note: overpass-api.de IPv4 may be refused on this host; "
            "use a probed global mirror if queries fail"
        )


def configure_osmnx(
    *,
    requests_timeout: Optional[int] = None,
    overpass_url: Optional[str] = None,
    no_overpass_rate_limit: bool = False,
    verbose_osmnx: bool = False,
    cache_folder: Optional[PathLike] = None,
) -> None:
    if requests_timeout is not None:
        ox.settings.requests_timeout = int(requests_timeout)
        print(f"  OSMnx requests_timeout = {ox.settings.requests_timeout}s")
    if overpass_url:
        ox.settings.overpass_url = str(overpass_url).rstrip("/")
        print(f"  OSMnx overpass_url = {ox.settings.overpass_url}")
        _prefer_ipv6_for_overpass_api_de(ox.settings.overpass_url)
    else:
        # Allow OSMNX_OVERPASS_URL when CLI does not pass --overpass-url.
        applied = apply_osmnx_overpass_url_from_env()
        if applied:
            _prefer_ipv6_for_overpass_api_de(applied)
        else:
            # Default OSMnx endpoint is overpass-api.de — still prefer IPv6.
            _prefer_ipv6_for_overpass_api_de(
                getattr(ox.settings, "overpass_url", "") or "https://overpass-api.de/api"
            )
    if no_overpass_rate_limit:
        ox.settings.overpass_rate_limit = False
        print("  OSMnx overpass_rate_limit = False (Overpass /status slot wait disabled)")
    if verbose_osmnx:
        ox.settings.log_console = True
        ox.settings.log_level = logging.INFO
        print("  OSMnx log_console enabled (INFO)")
    if cache_folder is not None:
        # Keep OSMnx HTTP/response caches out of experiment spatial trees (e.g. data/spatial).
        folder = _as_path(cache_folder)
        folder.mkdir(parents=True, exist_ok=True)
        ox.settings.cache_folder = str(folder)
        print(f"  OSMnx cache_folder = {ox.settings.cache_folder}")
