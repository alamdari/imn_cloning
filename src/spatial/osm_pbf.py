"""Local Geofabrik PBF backend for OSM feature retrieval and road graphs.

Used by ``add_poi_to_imns`` / ``prepare_osm_context`` (source POI labelling) and
by target-side ``activity_pools`` (amenity context + home/work landuse) when
``osm_backend='pbf'``. Road-graph builds in ``ensure_spatial_resources`` reuse the
same regional/bbox PBF extracts via OSMnx ``graph.graph_from_pbf`` (OSMnx ≥ 2.2).

Processing modes:
  - ``python_stream``: stream the regional PBF with pyosmium only (no osmium CLI).
  - ``osmium_extract``: ``osmium extract`` bbox → ``osmium tags-filter`` → pyosmium
    on the small filtered file (requires an osmium-tool binary).

Feature modes (how pyosmium interprets objects; default ``full``):
  - ``full`` / ``no_area`` / ``nodes_only``

Tag profiles:
  - ``amenities``: Overpass-equivalent amenity/POI keys (source + activity pools).
  - ``landuse``: residential/commercial/industrial/retail for home/work pools.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.geometry.base import BaseGeometry

from src.spatial.osm_context import TAGS_ALL_AMENITIES, TAGS_OTHER, _validate_bbox

GEOFABRIK_INDEX_URL = "https://download.geofabrik.de/index-v1.json"

# Official paper path for osmium-tool when --osmium-bin is omitted.
OSMIUM_BIN_ENV = "OSMIUM_BIN"

PBF_FEATURE_MODES: Tuple[str, ...] = ("full", "no_area", "nodes_only")
DEFAULT_PBF_FEATURE_MODE = "full"

PBF_PROCESSING_MODES: Tuple[str, ...] = ("python_stream", "osmium_extract")
DEFAULT_PBF_PROCESSING_MODE = "osmium_extract"

# Expressions for ``osmium tags-filter`` matching Overpass amenity retrieval keys.
OSMIUM_TAGS_FILTER_EXPRS: Tuple[str, ...] = (
    "nwr/amenity",
    "nwr/shop",
    "nwr/leisure",
    "nwr/tourism",
    "nwr/healthcare",
    "nwr/public_transport",
    "nwr/railway",
    "nwr/highway=bus_stop",
    "nwr/highway=bus_station",
    "nwr/office",
    "nwr/man_made",
    "nwr/power",
    "nwr/aeroway",
)

# Target home/work landuse (Overpass: landuse=residential / commercial|industrial|retail).
OSMIUM_TAGS_FILTER_LANDUSE_EXPRS: Tuple[str, ...] = (
    "nwr/landuse=residential",
    "nwr/landuse=commercial",
    "nwr/landuse=industrial",
    "nwr/landuse=retail",
)

PBF_TAG_PROFILES: Tuple[str, ...] = ("amenities", "landuse")
DEFAULT_PBF_TAG_PROFILE = "amenities"

# Match Overpass retrieval semantics (amenities + TAGS_OTHER).
TAG_KEYS: Tuple[str, ...] = tuple(
    sorted(set(TAGS_ALL_AMENITIES.keys()) | set(TAGS_OTHER.keys()))
)
HIGHWAY_ALLOWED = frozenset({"bus_stop", "bus_station"})
LANDUSE_ALLOWED = frozenset({"residential", "commercial", "industrial", "retail"})
LANDUSE_TAG_KEYS: Tuple[str, ...] = ("landuse",)
WORK_LANDUSE_VALUES = frozenset({"commercial", "industrial", "retail"})


def normalize_pbf_tag_profile(profile: Optional[str]) -> str:
    p = str(profile or DEFAULT_PBF_TAG_PROFILE).strip().lower()
    if p not in PBF_TAG_PROFILES:
        raise ValueError(
            f"Unknown pbf_tag_profile={profile!r}; expected one of {PBF_TAG_PROFILES}"
        )
    return p


def normalize_pbf_feature_mode(mode: Optional[str]) -> str:
    m = str(mode or DEFAULT_PBF_FEATURE_MODE).strip().lower()
    if m not in PBF_FEATURE_MODES:
        raise ValueError(
            f"Unknown pbf_feature_mode={mode!r}; expected one of {PBF_FEATURE_MODES}"
        )
    return m


def normalize_pbf_processing_mode(mode: Optional[str]) -> str:
    m = str(mode or DEFAULT_PBF_PROCESSING_MODE).strip().lower()
    if m not in PBF_PROCESSING_MODES:
        raise ValueError(
            f"Unknown pbf_processing_mode={mode!r}; expected one of {PBF_PROCESSING_MODES}"
        )
    return m


def resolve_osmium_bin(osmium_bin: Optional[str | Path] = None) -> Path:
    """Resolve osmium-tool from an explicit path or ``OSMIUM_BIN``.

    Does not search ``PATH`` unless the value is the bare name ``osmium``.
    """
    raw: Optional[str]
    if osmium_bin is not None and str(osmium_bin).strip():
        raw = str(osmium_bin).strip()
    else:
        env = os.environ.get(OSMIUM_BIN_ENV)
        raw = str(env).strip() if env and str(env).strip() else None
    if not raw:
        raise RuntimeError(
            "pbf_processing_mode='osmium_extract' requires --osmium-bin or "
            f"environment variable {OSMIUM_BIN_ENV} "
            "(e.g. export OSMIUM_BIN=~/osmium-env/bin/osmium). "
            "No silent PATH search; PBF does not fall back to Overpass."
        )
    path = Path(raw).expanduser()
    if raw == "osmium":
        # Explicit bare name only: allow PATH lookup.
        import shutil

        found = shutil.which("osmium")
        if not found:
            raise FileNotFoundError(
                "osmium binary not found on PATH (requested bare name 'osmium')"
            )
        path = Path(found)
    if not path.is_file():
        raise FileNotFoundError(
            f"osmium binary not found: {path} "
            f"(set --osmium-bin or {OSMIUM_BIN_ENV})"
        )
    return path


def _run_osmium(cmd: Sequence[str], *, label: str) -> Dict[str, Any]:
    print(f"  [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(cmd),
        check=False,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"osmium command failed (rc={proc.returncode}, {label}, {elapsed:.1f}s): {err}"
        )
    if proc.stderr and proc.stderr.strip():
        # osmium often writes progress to stderr even on success
        for line in proc.stderr.strip().splitlines()[-5:]:
            print(f"    {line}", flush=True)
    print(f"  [{label}] done in {elapsed:.1f}s", flush=True)
    return {"cmd": list(cmd), "elapsed_s": float(elapsed), "returncode": 0}


def pbf_corrupt_cache_recovery_message(path: str | Path) -> str:
    """Safe, explicit recovery wording (never auto-deletes caches)."""
    return (
        f"Safe recovery (manual): remove ONLY this unusable file "
        f"({path}) and any derived extracts built from it under the same "
        f"pbf_cache/derived/ directory, then re-run with the same "
        f"osm_backend=pbf settings. Do not delete unrelated regional PBFs or "
        f"switch backends silently."
    )


def validate_osm_pbf_readable(
    path: str | Path,
    *,
    osmium_bin: Optional[str | Path] = None,
    label: str = "OSM PBF",
) -> Dict[str, Any]:
    """Reject missing/empty/header-unreadable PBF caches without deleting them.

    When an osmium binary is available, runs ``osmium fileinfo`` which reads the
    **file header only** (cheap; not a full-file integrity scan). Mid-file
    zlib/blob corruption is typically first detected later by ``osmium extract`` /
    ``osmium tags-filter`` or by a full pyosmium parse. Raises ``RuntimeError``
    with an explicit manual recovery procedure naming only this path.
    """
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(
            f"{label} missing: {p}. {pbf_corrupt_cache_recovery_message(p)}"
        )
    size = int(p.stat().st_size)
    if size <= 0:
        raise RuntimeError(
            f"{label} is empty (0 bytes) at {p}. "
            f"{pbf_corrupt_cache_recovery_message(p)}"
        )
    meta: Dict[str, Any] = {
        "path": str(p),
        "bytes": size,
        "validated": True,
        "method": "size_nonzero",
    }
    if osmium_bin is None and not str(os.environ.get("OSMIUM_BIN") or "").strip():
        # Size check only when osmium-tool is not configured; callers in the
        # osmium_extract path always pass a resolved binary.
        return meta
    try:
        bin_path = resolve_osmium_bin(osmium_bin)
        info = _run_osmium(
            [str(bin_path), "fileinfo", str(p)],
            label=f"fileinfo:{label}",
        )
        meta["method"] = "osmium_fileinfo"
        meta["fileinfo_s"] = info.get("elapsed_s")
    except RuntimeError as exc:
        raise RuntimeError(
            f"{label} failed readability check at {p} ({size} bytes): {exc}. "
            f"{pbf_corrupt_cache_recovery_message(p)}"
        ) from exc
    return meta


def osmium_extract_bbox(
    *,
    osmium_bin: Path,
    regional_pbf: Path,
    bbox: Sequence[float],
    out_pbf: Path,
    strategy: str = "smart",
) -> Dict[str, Any]:
    loc_bbox = _validate_bbox(bbox)
    out_pbf = Path(out_pbf)
    out_pbf.parent.mkdir(parents=True, exist_ok=True)
    bbox_arg = ",".join(str(x) for x in loc_bbox)
    meta = _run_osmium(
        [
            str(osmium_bin),
            "extract",
            f"--strategy={strategy}",
            "-b",
            bbox_arg,
            str(regional_pbf),
            "-o",
            str(out_pbf),
            "--overwrite",
        ],
        label="osmium extract",
    )
    meta.update(
        {
            "path": str(out_pbf),
            "bytes": int(out_pbf.stat().st_size) if out_pbf.is_file() else 0,
            "bbox": list(loc_bbox),
            "strategy": strategy,
        }
    )
    return meta


def osmium_tags_filter_pois(
    *,
    osmium_bin: Path,
    in_pbf: Path,
    out_pbf: Path,
    expressions: Sequence[str] = OSMIUM_TAGS_FILTER_EXPRS,
) -> Dict[str, Any]:
    out_pbf = Path(out_pbf)
    out_pbf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(osmium_bin),
        "tags-filter",
        str(in_pbf),
        "-o",
        str(out_pbf),
        *list(expressions),
        "--overwrite",
    ]
    meta = _run_osmium(cmd, label="osmium tags-filter")
    meta.update(
        {
            "path": str(out_pbf),
            "bytes": int(out_pbf.stat().st_size) if out_pbf.is_file() else 0,
            "expressions": list(expressions),
        }
    )
    return meta


def require_pyosmium() -> str:
    """Require the Python ``osmium`` package (pyosmium). No CLI dependency."""
    try:
        import osmium  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Python package 'osmium' (pyosmium) is not installed in this environment. "
            "Install with: python -m pip install osmium   # or: uv pip install osmium"
        ) from exc
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("osmium")
        except PackageNotFoundError:
            return version("pyosmium")
    except Exception:
        return "osmium (version unknown)"


def _bbox_polygon(bbox: Sequence[float]) -> BaseGeometry:
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    return box(min_lon, min_lat, max_lon, max_lat)


def _region_geometry(feature: Mapping[str, Any]) -> Optional[BaseGeometry]:
    geom = feature.get("geometry")
    if not geom:
        return None
    try:
        return shape(geom)
    except Exception:
        return None


def _region_area(geom: BaseGeometry) -> float:
    try:
        return float(geom.area)
    except Exception:
        return float("inf")


def cache_geofabrik_index(
    cache_dir: Path,
    *,
    index_url: str = GEOFABRIK_INDEX_URL,
    force: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / "geofabrik_index-v1.json"
    timing: Dict[str, Any] = {
        "index_path": str(out),
        "index_cache_hit": False,
        "index_download_s": 0.0,
        "index_load_s": 0.0,
    }
    if out.is_file() and not force:
        timing["index_cache_hit"] = True
        return out, timing
    part = out.with_suffix(out.suffix + ".part")
    print(f"  Downloading Geofabrik index: {index_url}", flush=True)
    t0 = time.perf_counter()
    with urllib.request.urlopen(index_url, timeout=120) as resp:
        data = resp.read()
    part.write_bytes(data)
    part.replace(out)
    timing["index_download_s"] = float(time.perf_counter() - t0)
    timing["index_cache_hit"] = False
    return out, timing


def _region_dict_from_props(
    props: Mapping[str, Any],
    *,
    area_deg2: float,
    index_path: Path,
    index_timing: Dict[str, Any],
    resolve_s: float,
    n_covering_regions: int,
    selection: str,
    requested_region_id: Optional[str] = None,
    covers_bbox: Optional[bool] = None,
) -> Dict[str, Any]:
    urls = props.get("urls") or {}
    region = {
        "id": props.get("id"),
        "name": props.get("name"),
        "parent": props.get("parent"),
        "pbf_url": urls.get("pbf"),
        "iso3166-1": props.get("iso3166-1"),
        "iso3166-2": props.get("iso3166-2"),
        "area_deg2": float(area_deg2),
        "index_path": str(index_path),
        "n_covering_regions": int(n_covering_regions),
        "index_timing": index_timing,
        "resolve_region_s": float(resolve_s),
        "selection": selection,
        "requested_region_id": requested_region_id,
        "covers_bbox": covers_bbox,
    }
    if not region["pbf_url"]:
        raise RuntimeError(f"Selected Geofabrik region missing pbf url: {region}")
    return region


def lookup_geofabrik_region_by_id(
    region_id: str,
    *,
    cache_dir: Path,
    index_url: str = GEOFABRIK_INDEX_URL,
    bbox: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Load a Geofabrik region by exact ``id`` (manual override; may not cover bbox)."""
    rid = str(region_id).strip()
    if not rid:
        raise ValueError("region_id must be a non-empty string")
    t_resolve0 = time.perf_counter()
    index_path, index_timing = cache_geofabrik_index(cache_dir, index_url=index_url)
    t_load0 = time.perf_counter()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    index_timing["index_load_s"] = float(time.perf_counter() - t_load0)
    features = payload.get("features") or []
    match = None
    for feat in features:
        props = feat.get("properties") or {}
        if str(props.get("id") or "") == rid:
            match = feat
            break
    if match is None:
        # Accept common aliases: 'europe/switzerland' ↔ 'switzerland', suffix matches.
        soft = []
        rid_tail = rid.split("/")[-1]
        for feat in features:
            props = feat.get("properties") or {}
            fid = str(props.get("id") or "")
            if (
                fid == rid
                or fid.endswith("/" + rid)
                or rid.endswith("/" + fid)
                or fid == rid_tail
            ):
                soft.append(feat)
        # de-dupe by id
        seen = set()
        uniq = []
        for feat in soft:
            fid = str((feat.get("properties") or {}).get("id") or "")
            if fid in seen:
                continue
            seen.add(fid)
            uniq.append(feat)
        if len(uniq) == 1:
            match = uniq[0]
        elif len(uniq) > 1:
            ids = [str((f.get("properties") or {}).get("id")) for f in uniq]
            raise RuntimeError(
                f"Ambiguous Geofabrik region_id={rid!r}; matches={ids}. "
                "Use the exact index id (e.g. 'switzerland')."
            )
    if match is None:
        raise RuntimeError(
            f"Geofabrik region id={rid!r} not found in {index_path}."
        )
    props = match.get("properties") or {}
    geom = _region_geometry(match)
    covers = None
    if bbox is not None and geom is not None:
        poly = _bbox_polygon(_validate_bbox(bbox))
        covers = bool(geom.covers(poly) or geom.contains(poly))
    region = _region_dict_from_props(
        props,
        area_deg2=_region_area(geom) if geom is not None else float("inf"),
        index_path=index_path,
        index_timing=index_timing,
        resolve_s=time.perf_counter() - t_resolve0,
        n_covering_regions=1 if covers else 0,
        selection="manual_override",
        requested_region_id=rid,
        covers_bbox=covers,
    )
    print(
        f"  Geofabrik region (manual override): id={region['id']!r} "
        f"name={region['name']!r} parent={region['parent']!r} "
        f"area_deg2={region['area_deg2']:.4f} covers_bbox={covers}",
        flush=True,
    )
    if covers is False:
        print(
            "  WARNING: overridden region does NOT fully cover the study bbox; "
            "POIs outside the extract will be missing.",
            flush=True,
        )
    return region


def resolve_geofabrik_region(
    bbox: Sequence[float],
    *,
    cache_dir: Path,
    index_url: str = GEOFABRIK_INDEX_URL,
    region_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Pick the smallest Geofabrik region whose geometry covers ``bbox``.

    If ``region_id`` is set, use that extract instead (manual override; not default).
    """
    if region_id:
        return lookup_geofabrik_region_by_id(
            region_id, cache_dir=cache_dir, index_url=index_url, bbox=bbox
        )

    loc_bbox = _validate_bbox(bbox)
    poly = _bbox_polygon(loc_bbox)
    t_resolve0 = time.perf_counter()
    index_path, index_timing = cache_geofabrik_index(cache_dir, index_url=index_url)
    t_load0 = time.perf_counter()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    index_timing["index_load_s"] = float(time.perf_counter() - t_load0)
    features = payload.get("features") or []
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for feat in features:
        props = feat.get("properties") or {}
        urls = props.get("urls") or {}
        pbf_url = urls.get("pbf")
        if not pbf_url:
            continue
        geom = _region_geometry(feat)
        if geom is None or geom.is_empty:
            continue
        if not (geom.covers(poly) or geom.contains(poly)):
            continue
        candidates.append((_region_area(geom), props))

    if not candidates:
        raise RuntimeError(
            f"No Geofabrik region in {index_path} covers bbox={loc_bbox}. "
            "Check the index or widen the bbox."
        )
    candidates.sort(key=lambda t: (t[0], str(t[1].get("id") or "")))
    props = candidates[0][1]
    region = _region_dict_from_props(
        props,
        area_deg2=float(candidates[0][0]),
        index_path=index_path,
        index_timing=index_timing,
        resolve_s=time.perf_counter() - t_resolve0,
        n_covering_regions=len(candidates),
        selection="smallest_cover",
        requested_region_id=None,
        covers_bbox=True,
    )
    print(
        f"  Geofabrik region: id={region['id']!r} name={region['name']!r} "
        f"parent={region['parent']!r} area_deg2={region['area_deg2']:.4f} "
        f"(covering={region['n_covering_regions']})",
        flush=True,
    )
    return region


def _download_file(url: str, dest: Path) -> Dict[str, Any]:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  PBF cache hit: {dest} ({dest.stat().st_size} bytes)", flush=True)
        return {
            "url": url,
            "path": str(dest),
            "bytes": int(dest.stat().st_size),
            "downloaded": False,
            "download_s": 0.0,
            "cache_hit": True,
        }
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    print(f"  Downloading PBF: {url}", flush=True)
    t0 = time.perf_counter()
    import shutil

    with urllib.request.urlopen(url, timeout=600) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    part.replace(dest)
    elapsed = time.perf_counter() - t0
    size = int(dest.stat().st_size)
    print(f"  ✓ Downloaded {size} bytes in {elapsed:.1f}s -> {dest}", flush=True)
    return {
        "url": url,
        "path": str(dest),
        "bytes": size,
        "downloaded": True,
        "download_s": float(elapsed),
        "cache_hit": False,
    }


def _feature_tags(
    tags: Any,
    *,
    tag_profile: str = DEFAULT_PBF_TAG_PROFILE,
) -> Optional[Dict[str, str]]:
    """Return relevant tag columns if the feature matches the active tag profile."""
    if tags is None:
        return None
    profile = normalize_pbf_tag_profile(tag_profile)
    if profile == "landuse":
        if "landuse" not in tags:
            return None
        val = str(tags["landuse"])
        if val not in LANDUSE_ALLOWED:
            return None
        return {"landuse": val}

    out: Dict[str, str] = {}
    matched = False
    for key in TAG_KEYS:
        if key not in tags:
            continue
        val = str(tags[key])
        if key == "highway" and val not in HIGHWAY_ALLOWED:
            continue
        out[key] = val
        matched = True
    return out if matched else None


def derived_bbox_dir(pbf_cache_dir: Path, region_id: str, bbox: Sequence[float]) -> Path:
    """Stable derived-dir for a regional extract keyed by bbox (shared across tag filters)."""
    loc_bbox = _validate_bbox(bbox)
    region_id_fs = str(region_id).replace("/", "_")
    bbox_key = hashlib.sha1(
        (",".join(f"{x:.7f}" for x in loc_bbox)).encode("utf-8")
    ).hexdigest()[:12]
    return Path(pbf_cache_dir) / "derived" / f"{region_id_fs}_{bbox_key}"


def ensure_regional_and_bbox_pbf(
    bbox: Sequence[float],
    *,
    pbf_cache_dir: Path,
    osmium_bin: Optional[str | Path] = None,
    allow_download: bool = True,
    region_id: Optional[str] = None,
    reuse_existing_extract: bool = True,
) -> Dict[str, Any]:
    """
    Resolve Geofabrik region, ensure regional PBF, and ensure bbox extract.

    Returns paths + timing metadata. Reuses ``bbox.osm.pbf`` when present and
    ``reuse_existing_extract`` is True (no silent region/bbox mismatch: directory
    key includes region id + bbox hash).
    """
    loc_bbox = _validate_bbox(bbox)
    cache_root = Path(pbf_cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    region = resolve_geofabrik_region(
        loc_bbox,
        cache_dir=cache_root / "geofabrik",
        region_id=region_id,
    )
    region_id_fs = str(region["id"]).replace("/", "_")
    regional_pbf = cache_root / "regional" / f"{region_id_fs}.osm.pbf"
    if not allow_download and not (regional_pbf.is_file() and regional_pbf.stat().st_size > 0):
        raise FileNotFoundError(
            f"Regional PBF cache miss (download disabled): {regional_pbf}"
        )
    if not allow_download:
        download_meta = {
            "url": str(region["pbf_url"]),
            "path": str(regional_pbf),
            "bytes": int(regional_pbf.stat().st_size),
            "downloaded": False,
            "download_s": 0.0,
            "cache_hit": True,
        }
        print(
            f"  PBF cache hit (download disabled): {regional_pbf} "
            f"({download_meta['bytes']} bytes)",
            flush=True,
        )
    else:
        download_meta = _download_file(str(region["pbf_url"]), regional_pbf)

    bin_path = resolve_osmium_bin(osmium_bin)
    # Validate regional cache/download before extract so corrupt files fail with
    # an actionable recovery message instead of a mid-extract zlib error.
    validate_osm_pbf_readable(
        regional_pbf,
        osmium_bin=bin_path,
        label=f"regional PBF ({region.get('id')})",
    )

    derived = derived_bbox_dir(cache_root, str(region["id"]), loc_bbox)
    derived.mkdir(parents=True, exist_ok=True)
    bbox_pbf = derived / "bbox.osm.pbf"
    extract_meta: Dict[str, Any]
    if (
        reuse_existing_extract
        and bbox_pbf.is_file()
        and bbox_pbf.stat().st_size > 0
    ):
        validate_osm_pbf_readable(
            bbox_pbf,
            osmium_bin=bin_path,
            label="bbox extract PBF",
        )
        extract_meta = {
            "path": str(bbox_pbf),
            "bytes": int(bbox_pbf.stat().st_size),
            "bbox": list(loc_bbox),
            "elapsed_s": 0.0,
            "cache_hit": True,
            "cmd": None,
        }
        print(
            f"  [osmium extract] cache hit: {bbox_pbf} ({extract_meta['bytes']} B)",
            flush=True,
        )
    else:
        extract_meta = osmium_extract_bbox(
            osmium_bin=bin_path,
            regional_pbf=regional_pbf,
            bbox=loc_bbox,
            out_pbf=bbox_pbf,
        )
        extract_meta["cache_hit"] = False
        validate_osm_pbf_readable(
            bbox_pbf,
            osmium_bin=bin_path,
            label="bbox extract PBF",
        )

    return {
        "geofabrik_region": region,
        "regional_pbf": download_meta,
        "osmium_extract": extract_meta,
        "derived_dir": str(derived),
        "bbox_pbf": str(bbox_pbf),
        "regional_pbf_path": str(regional_pbf),
    }


def _intersects_bbox(geom: BaseGeometry, bbox_poly: BaseGeometry) -> bool:
    try:
        return bool(geom.intersects(bbox_poly))
    except Exception:
        return False


def _margin_deg_for_buffer_m(bbox: Sequence[float], buffer_m: float) -> Tuple[float, float]:
    """Approximate lon/lat degrees for ``buffer_m`` at the bbox mid-latitude."""
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    import math

    mid_lat = 0.5 * (min_lat + max_lat)
    lat_deg = float(buffer_m) / 111_320.0
    cos_lat = max(0.2, abs(math.cos(math.radians(mid_lat))))
    lon_deg = float(buffer_m) / (111_320.0 * cos_lat)
    return lon_deg, lat_deg


def _aabb_intersects(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    bmin_lon: float,
    bmin_lat: float,
    bmax_lon: float,
    bmax_lat: float,
) -> bool:
    return not (
        max_lon < bmin_lon
        or min_lon > bmax_lon
        or max_lat < bmin_lat
        or min_lat > bmax_lat
    )


def _coords_aabb(coords: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float, float, float]]:
    if not coords:
        return None
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    return min(xs), min(ys), max(xs), max(ys)


def _area_outer_aabb(area_obj: Any) -> Optional[Tuple[float, float, float, float]]:
    """Cheap lon/lat AABB from assembled area outer rings (no Shapely/WKT)."""
    min_lon = min_lat = float("inf")
    max_lon = max_lat = float("-inf")
    ok = False
    try:
        for ring in area_obj.outer_rings():
            for node in ring:
                loc = node.location
                if not loc.valid():
                    continue
                lon = float(loc.lon)
                lat = float(loc.lat)
                if lon < min_lon:
                    min_lon = lon
                if lat < min_lat:
                    min_lat = lat
                if lon > max_lon:
                    max_lon = lon
                if lat > max_lat:
                    max_lat = lat
                ok = True
    except Exception:
        return None
    if not ok:
        return None
    return min_lon, min_lat, max_lon, max_lat


def _empty_parse_timings(feature_mode: str) -> Dict[str, Any]:
    return {
        "feature_mode": feature_mode,
        "apply_file_s": 0.0,
        "locations": None,
        "cheap_bbox_prefilter": True,
        # callback_*_n: all objects of that type; callback_*_s: tagged-work only
        "node_callback_s": 0.0,
        "node_callback_n": 0,
        "way_callback_s": 0.0,
        "way_callback_n": 0,
        "area_callback_s": 0.0,
        "area_callback_n": 0,
        "geom_construct_s": 0.0,
        "geom_construct_n": 0,
        "bbox_filter_s": 0.0,
        "bbox_filter_n": 0,
        "n_cheap_reject_node": 0,
        "n_cheap_reject_way": 0,
        "n_cheap_reject_area": 0,
        "n_shapely_built": 0,
        "gdf_create_s": 0.0,
        "n_seen": 0,
        "n_tag_keep": 0,
        "n_bbox_kept": 0,
        "n_rows_after_dedupe": 0,
        "area_assembly_note": (
            "With feature_mode=full, pyosmium still runs global area assembly for "
            "the regional PBF whenever an area() callback is registered; cheap AABB "
            "rejection only skips Shapely/WKT after assembly."
        ),
    }


def pbf_to_geodataframe(
    pbf_path: Path,
    bbox: Sequence[float],
    *,
    feature_mode: str = DEFAULT_PBF_FEATURE_MODE,
    buffer_m_for_margin: float = 200.0,
    tag_profile: str = DEFAULT_PBF_TAG_PROFILE,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Stream-parse a regional PBF with Python osmium.

    Keeps only features matching ``tag_profile`` whose geometry intersects
    ``bbox``. Default ``feature_mode='full'`` geometry policy:
      - node → Point
      - open way → LineString
      - closed way / multipolygon relation → Polygon/MultiPolygon (via areas)

    Cheap lon/lat AABB prefilters avoid Shapely construction for objects that
    cannot intersect ``bbox`` expanded by ``buffer_m_for_margin``. Exact keep
    still uses intersection with the original ``bbox``.

    ``no_area`` skips the area assembler and emits closed ways as simple Polygons.
    ``nodes_only`` keeps tagged nodes only (no way/area handlers; locations=False).
    """
    import osmium
    from osmium.geom import WKTFactory
    from shapely import wkt as shapely_wkt

    mode = normalize_pbf_feature_mode(feature_mode)
    profile = normalize_pbf_tag_profile(tag_profile)
    tag_columns: Tuple[str, ...] = (
        LANDUSE_TAG_KEYS if profile == "landuse" else TAG_KEYS
    )
    loc_bbox = _validate_bbox(bbox)
    min_lon, min_lat, max_lon, max_lat = loc_bbox
    bbox_poly = _bbox_polygon(loc_bbox)
    dlon, dlat = _margin_deg_for_buffer_m(loc_bbox, buffer_m_for_margin)
    # Expanded AABB for cheap reject only (exact keep uses bbox_poly).
    cmin_lon, cmin_lat = min_lon - dlon, min_lat - dlat
    cmax_lon, cmax_lat = max_lon + dlon, max_lat + dlat
    wkt_factory = WKTFactory()
    rows: List[Dict[str, Any]] = []
    timings = _empty_parse_timings(mode)
    timings["tag_profile"] = profile
    timings["cheap_reject_margin_m"] = float(buffer_m_for_margin)
    timings["cheap_reject_bbox"] = [cmin_lon, cmin_lat, cmax_lon, cmax_lat]

    n_seen = 0
    n_tag_keep = 0
    node_callback_s = 0.0
    node_callback_n = 0
    way_callback_s = 0.0
    way_callback_n = 0
    area_callback_s = 0.0
    area_callback_n = 0
    geom_construct_s = 0.0
    geom_construct_n = 0
    bbox_filter_s = 0.0
    bbox_filter_n = 0
    n_cheap_reject_node = 0
    n_cheap_reject_way = 0
    n_cheap_reject_area = 0
    n_shapely_built = 0

    # Timing note: do NOT wrap every osmium callback in perf_counter — DACH has
    # O(1e8–1e9) objects and that alone can dominate wall time. Counts are always
    # recorded; callback_*_s / geom / bbox timers only accumulate on tagged work.
    class Handler(osmium.SimpleHandler):
        def node(self, n):  # noqa: ANN001
            nonlocal n_seen, n_tag_keep
            nonlocal node_callback_s, node_callback_n
            nonlocal geom_construct_s, geom_construct_n, bbox_filter_s, bbox_filter_n
            nonlocal n_cheap_reject_node, n_shapely_built
            node_callback_n += 1
            n_seen += 1
            tags = _feature_tags(n.tags, tag_profile=profile)
            if not tags or not n.location.valid():
                return
            t_cb = time.perf_counter()
            n_tag_keep += 1
            lon = float(n.location.lon)
            lat = float(n.location.lat)
            if lon < cmin_lon or lon > cmax_lon or lat < cmin_lat or lat > cmax_lat:
                n_cheap_reject_node += 1
                node_callback_s += time.perf_counter() - t_cb
                return
            t_g = time.perf_counter()
            geom = Point(lon, lat)
            geom_construct_s += time.perf_counter() - t_g
            geom_construct_n += 1
            n_shapely_built += 1
            t_b = time.perf_counter()
            keep = _intersects_bbox(geom, bbox_poly)
            bbox_filter_s += time.perf_counter() - t_b
            bbox_filter_n += 1
            if keep:
                row = {"element": "node", "id": int(n.id), "geometry": geom}
                row.update(tags)
                rows.append(row)
            node_callback_s += time.perf_counter() - t_cb

        def way(self, w):  # noqa: ANN001
            nonlocal n_seen, n_tag_keep
            nonlocal way_callback_s, way_callback_n
            nonlocal geom_construct_s, geom_construct_n, bbox_filter_s, bbox_filter_n
            nonlocal n_cheap_reject_way, n_shapely_built
            if mode == "nodes_only":
                return
            way_callback_n += 1
            n_seen += 1
            tags = _feature_tags(w.tags, tag_profile=profile)
            if not tags:
                return
            t_cb = time.perf_counter()
            n_tag_keep += 1
            is_closed = bool(w.is_closed())
            if mode == "full" and is_closed:
                # Closed ways are emitted as areas (polygons) in full mode.
                way_callback_s += time.perf_counter() - t_cb
                return
            try:
                coords = [(float(n.lon), float(n.lat)) for n in w.nodes if n.location.valid()]
            except Exception:
                way_callback_s += time.perf_counter() - t_cb
                return
            aabb = _coords_aabb(coords)
            if aabb is None or not _aabb_intersects(*aabb, cmin_lon, cmin_lat, cmax_lon, cmax_lat):
                n_cheap_reject_way += 1
                way_callback_s += time.perf_counter() - t_cb
                return
            t_g = time.perf_counter()
            geom = None
            if is_closed:
                if len(coords) >= 3:
                    if coords[0] != coords[-1]:
                        coords = list(coords) + [coords[0]]
                    if len(coords) >= 4:
                        try:
                            geom = Polygon(coords)
                        except Exception:
                            geom = None
            else:
                if len(coords) >= 2:
                    geom = LineString(coords)
            geom_construct_s += time.perf_counter() - t_g
            geom_construct_n += 1
            if geom is None or geom.is_empty:
                way_callback_s += time.perf_counter() - t_cb
                return
            n_shapely_built += 1
            t_b = time.perf_counter()
            keep = _intersects_bbox(geom, bbox_poly)
            bbox_filter_s += time.perf_counter() - t_b
            bbox_filter_n += 1
            if keep:
                row = {"element": "way", "id": int(w.id), "geometry": geom}
                row.update(tags)
                rows.append(row)
            way_callback_s += time.perf_counter() - t_cb

        def area(self, a):  # noqa: ANN001
            nonlocal n_seen, n_tag_keep
            nonlocal area_callback_s, area_callback_n
            nonlocal geom_construct_s, geom_construct_n, bbox_filter_s, bbox_filter_n
            nonlocal n_cheap_reject_area, n_shapely_built
            if mode != "full":
                return
            area_callback_n += 1
            n_seen += 1
            tags = _feature_tags(a.tags, tag_profile=profile)
            if not tags:
                return
            t_cb = time.perf_counter()
            n_tag_keep += 1
            aabb = _area_outer_aabb(a)
            if aabb is None or not _aabb_intersects(*aabb, cmin_lon, cmin_lat, cmax_lon, cmax_lat):
                n_cheap_reject_area += 1
                area_callback_s += time.perf_counter() - t_cb
                return
            t_g = time.perf_counter()
            try:
                geom = shapely_wkt.loads(wkt_factory.create_multipolygon(a))
            except Exception:
                geom = None
            geom_construct_s += time.perf_counter() - t_g
            geom_construct_n += 1
            if geom is None or geom.is_empty:
                area_callback_s += time.perf_counter() - t_cb
                return
            n_shapely_built += 1
            t_b = time.perf_counter()
            keep = _intersects_bbox(geom, bbox_poly)
            bbox_filter_s += time.perf_counter() - t_b
            bbox_filter_n += 1
            if keep:
                try:
                    orig_id = int(a.orig_id())
                except Exception:
                    orig_id = int(a.id)
                try:
                    element = "way" if a.from_way() else "relation"
                except Exception:
                    element = "relation"
                row = {"element": element, "id": orig_id, "geometry": geom}
                row.update(tags)
                rows.append(row)
            area_callback_s += time.perf_counter() - t_cb

    # nodes_only: avoid building the global location index (major DACH cost).
    # no_area: still need locations for ways, but do not register area assembly
    # by using a handler subclass without area when mode != full.
    use_locations = mode != "nodes_only"
    timings["locations"] = use_locations

    if mode == "full":
        handler: osmium.SimpleHandler = Handler()
    elif mode == "no_area":

        class NoAreaHandler(osmium.SimpleHandler):
            node = Handler.node  # type: ignore[assignment]
            way = Handler.way  # type: ignore[assignment]

        handler = NoAreaHandler()
    else:

        class NodesOnlyHandler(osmium.SimpleHandler):
            node = Handler.node  # type: ignore[assignment]

        handler = NodesOnlyHandler()

    print(
        f"  Streaming PBF with Python osmium "
        f"(mode={mode!r}, locations={use_locations}, "
        f"cheap AABB prefilter margin_m={buffer_m_for_margin}): {pbf_path}",
        flush=True,
    )
    t_apply = time.perf_counter()
    if use_locations:
        handler.apply_file(str(pbf_path), locations=True, idx="flex_mem")
    else:
        handler.apply_file(str(pbf_path), locations=False)
    timings["apply_file_s"] = float(time.perf_counter() - t_apply)
    timings["node_callback_s"] = float(node_callback_s)
    timings["node_callback_n"] = int(node_callback_n)
    timings["way_callback_s"] = float(way_callback_s)
    timings["way_callback_n"] = int(way_callback_n)
    timings["area_callback_s"] = float(area_callback_s)
    timings["area_callback_n"] = int(area_callback_n)
    timings["geom_construct_s"] = float(geom_construct_s)
    timings["geom_construct_n"] = int(geom_construct_n)
    timings["bbox_filter_s"] = float(bbox_filter_s)
    timings["bbox_filter_n"] = int(bbox_filter_n)
    timings["n_cheap_reject_node"] = int(n_cheap_reject_node)
    timings["n_cheap_reject_way"] = int(n_cheap_reject_way)
    timings["n_cheap_reject_area"] = int(n_cheap_reject_area)
    timings["n_shapely_built"] = int(n_shapely_built)
    timings["n_seen"] = int(n_seen)
    timings["n_tag_keep"] = int(n_tag_keep)
    timings["n_bbox_kept"] = int(len(rows))

    print(
        f"  osmium stream done: mode={mode} apply_file_s={timings['apply_file_s']:.1f} "
        f"objects_seen≈{n_seen} tag_candidates={n_tag_keep} bbox_kept={len(rows)} "
        f"cheap_reject(n/w/a)={n_cheap_reject_node}/{n_cheap_reject_way}/{n_cheap_reject_area} "
        f"shapely_built={n_shapely_built} "
        f"(node_cb={node_callback_n}/{node_callback_s:.1f}s "
        f"way_cb={way_callback_n}/{way_callback_s:.1f}s "
        f"area_cb={area_callback_n}/{area_callback_s:.1f}s "
        f"geom={geom_construct_n}/{geom_construct_s:.1f}s "
        f"bbox={bbox_filter_n}/{bbox_filter_s:.1f}s)",
        flush=True,
    )

    t_gdf = time.perf_counter()
    if not rows:
        gdf = gpd.GeoDataFrame(
            columns=["element", "id", "geometry", *tag_columns],
            geometry="geometry",
            crs="EPSG:4326",
        )
    else:
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
        if "element" in gdf.columns and "id" in gdf.columns:
            gdf["_rank"] = gdf.geometry.geom_type.map(
                {
                    "Polygon": 0,
                    "MultiPolygon": 0,
                    "LineString": 1,
                    "MultiLineString": 1,
                    "Point": 2,
                }
            ).fillna(3)
            gdf = (
                gdf.sort_values(["element", "id", "_rank"])
                .drop_duplicates(subset=["element", "id"], keep="first")
                .drop(columns=["_rank"])
                .reset_index(drop=True)
            )
    timings["gdf_create_s"] = float(time.perf_counter() - t_gdf)
    timings["n_rows_after_dedupe"] = int(len(gdf))
    return gdf, timings


def retrieve_raw_osm_features_pbf(
    bbox: Sequence[float],
    *,
    pbf_cache_dir: Path,
    feature_mode: str = DEFAULT_PBF_FEATURE_MODE,
    allow_download: bool = True,
    region_id: Optional[str] = None,
    processing_mode: str = DEFAULT_PBF_PROCESSING_MODE,
    osmium_bin: Optional[str | Path] = None,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    End-to-end PBF retrieval → raw GeoDataFrame (+ metadata for context JSON).

    Does not fall back to Overpass.

    ``processing_mode='python_stream'``: pyosmium over the regional PBF.
    ``processing_mode='osmium_extract'``: osmium-tool extract+tags-filter, then
    pyosmium on the filtered bbox POI file (requires ``osmium_bin``).

    Set ``allow_download=False`` to fail if the regional PBF is missing.
    Optional ``region_id`` manually selects a Geofabrik extract (not default).
    """
    loc_bbox = _validate_bbox(bbox)
    mode = normalize_pbf_feature_mode(feature_mode)
    proc_mode = normalize_pbf_processing_mode(processing_mode)
    cache_root = Path(pbf_cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    pyosmium_version = require_pyosmium()
    print(f"  pyosmium package: {pyosmium_version}", flush=True)
    print(f"  pbf_feature_mode: {mode}", flush=True)
    print(f"  pbf_processing_mode: {proc_mode}", flush=True)
    if region_id:
        print(f"  pbf_region_id override: {region_id}", flush=True)

    extract_meta: Dict[str, Any] = {}
    tags_meta: Dict[str, Any] = {}
    parse_input = Path()
    osmium_bin_resolved: Optional[str] = None
    region: Dict[str, Any]
    download_meta: Dict[str, Any]

    if proc_mode == "osmium_extract":
        bin_path = resolve_osmium_bin(osmium_bin)
        osmium_bin_resolved = str(bin_path)
        print(f"  osmium-tool: {bin_path}", flush=True)
        base = ensure_regional_and_bbox_pbf(
            loc_bbox,
            pbf_cache_dir=cache_root,
            osmium_bin=bin_path,
            allow_download=allow_download,
            region_id=region_id,
            reuse_existing_extract=True,
        )
        region = base["geofabrik_region"]
        download_meta = base["regional_pbf"]
        extract_meta = base["osmium_extract"]
        derived = Path(base["derived_dir"])
        bbox_pbf = Path(base["bbox_pbf"])
        pois_pbf = derived / "bbox_pois.osm.pbf"
        if pois_pbf.is_file() and pois_pbf.stat().st_size > 0:
            validate_osm_pbf_readable(
                pois_pbf,
                osmium_bin=bin_path,
                label="bbox POI tags-filter PBF",
            )
            tags_meta = {
                "path": str(pois_pbf),
                "bytes": int(pois_pbf.stat().st_size),
                "expressions": list(OSMIUM_TAGS_FILTER_EXPRS),
                "elapsed_s": 0.0,
                "cache_hit": True,
                "cmd": None,
            }
            print(
                f"  [osmium tags-filter] cache hit: {pois_pbf} ({tags_meta['bytes']} B)",
                flush=True,
            )
        else:
            tags_meta = osmium_tags_filter_pois(
                osmium_bin=bin_path,
                in_pbf=bbox_pbf,
                out_pbf=pois_pbf,
                expressions=OSMIUM_TAGS_FILTER_EXPRS,
            )
            tags_meta["cache_hit"] = False
            validate_osm_pbf_readable(
                pois_pbf,
                osmium_bin=bin_path,
                label="bbox POI tags-filter PBF",
            )
        parse_input = pois_pbf
        print(
            f"  Derived PBFs: extract={extract_meta.get('bytes')} B, "
            f"tags-filter={tags_meta.get('bytes')} B → parse {parse_input}",
            flush=True,
        )
    else:
        region = resolve_geofabrik_region(
            loc_bbox,
            cache_dir=cache_root / "geofabrik",
            region_id=region_id,
        )
        region_id_fs = str(region["id"]).replace("/", "_")
        regional_pbf = cache_root / "regional" / f"{region_id_fs}.osm.pbf"
        if not allow_download and not (
            regional_pbf.is_file() and regional_pbf.stat().st_size > 0
        ):
            raise FileNotFoundError(
                f"Regional PBF cache miss (download disabled): {regional_pbf}"
            )
        if not allow_download:
            download_meta = {
                "url": str(region["pbf_url"]),
                "path": str(regional_pbf),
                "bytes": int(regional_pbf.stat().st_size),
                "downloaded": False,
                "download_s": 0.0,
                "cache_hit": True,
            }
            print(
                f"  PBF cache hit (download disabled): {regional_pbf} "
                f"({download_meta['bytes']} bytes)",
                flush=True,
            )
        else:
            download_meta = _download_file(str(region["pbf_url"]), regional_pbf)
        parse_input = regional_pbf

    t0 = time.perf_counter()
    gdf, parse_timings = pbf_to_geodataframe(
        parse_input, loc_bbox, feature_mode=mode, tag_profile="amenities"
    )
    parse_s = time.perf_counter() - t0
    print(
        f"  ✓ Parsed {len(gdf)} in-bbox tagged features in {parse_s:.1f}s "
        f"(feature_mode={mode}, processing={proc_mode})",
        flush=True,
    )

    if len(gdf) == 0:
        # A successful parse with zero matching features is not proof the PBF is
        # corrupt. Do not recommend deleting caches unless readability/extract
        # already failed with a data-error / unreadable diagnostic.
        raise RuntimeError(
            "PBF backend produced 0 POI features for bbox="
            f"{loc_bbox} region={region.get('id')!r} mode={mode!r} "
            f"processing={proc_mode!r}. Parsed input was {parse_input}. "
            "This is a valid empty match set for the configured tags/bbox, not "
            "by itself evidence of a corrupt PBF. Check tag filters, bbox, and "
            "region coverage before considering cache recovery. Not falling "
            "back to Overpass. Do not delete caches unless an earlier "
            "validate/extract/tags-filter step reported unreadable or corrupt data."
        )

    note = (
        "Streamed regional Geofabrik PBF with Python osmium; "
        "tag filter + bbox intersection applied in Python."
        if proc_mode == "python_stream"
        else (
            "osmium-tool extract (bbox) + tags-filter (POI keys), then pyosmium "
            "parse of the filtered file; same downstream classification."
        )
    )
    meta = {
        "backend": "pbf",
        "pyosmium_version": pyosmium_version,
        "pbf_feature_mode": mode,
        "pbf_processing_mode": proc_mode,
        "osmium_bin": osmium_bin_resolved,
        "requested_region_id": str(region_id).strip() if region_id else None,
        "geofabrik_region": region,
        "regional_pbf": download_meta,
        "osmium_extract": extract_meta or None,
        "osmium_tags_filter": tags_meta or None,
        "parse_input_pbf": str(parse_input),
        "parse_s": float(parse_s),
        "parse_timings": parse_timings,
        "extract_s": float(extract_meta.get("elapsed_s") or 0.0) if extract_meta else 0.0,
        "tags_filter_s": float(tags_meta.get("elapsed_s") or 0.0) if tags_meta else 0.0,
        "n_raw_features": int(len(gdf)),
        "tag_keys": list(TAG_KEYS),
        "highway_allowed": sorted(HIGHWAY_ALLOWED),
        "note": note,
    }
    return gdf, meta


def retrieve_landuse_features_pbf(
    bbox: Sequence[float],
    *,
    pbf_cache_dir: Path,
    feature_mode: str = DEFAULT_PBF_FEATURE_MODE,
    allow_download: bool = True,
    region_id: Optional[str] = None,
    processing_mode: str = "osmium_extract",
    osmium_bin: Optional[str | Path] = None,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Retrieve target home/work landuse polygons from Geofabrik PBF.

    Returns ``(residential_gdf, work_gdf, meta)`` where work is commercial |
    industrial | retail. Prefers ``osmium_extract`` (reuses bbox extract + a
    landuse-only tags-filter). ``python_stream`` scans the regional PBF with a
    landuse tag profile (slower; fallback when osmium-tool is unavailable).
    """
    loc_bbox = _validate_bbox(bbox)
    mode = normalize_pbf_feature_mode(feature_mode)
    proc_mode = normalize_pbf_processing_mode(processing_mode)
    cache_root = Path(pbf_cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    pyosmium_version = require_pyosmium()
    print(f"  [landuse] pyosmium={pyosmium_version} mode={mode} processing={proc_mode}", flush=True)

    extract_meta: Dict[str, Any] = {}
    tags_meta: Dict[str, Any] = {}
    osmium_bin_resolved: Optional[str] = None
    parse_input: Path

    if proc_mode == "osmium_extract":
        bin_path = resolve_osmium_bin(osmium_bin)
        osmium_bin_resolved = str(bin_path)
        base = ensure_regional_and_bbox_pbf(
            loc_bbox,
            pbf_cache_dir=cache_root,
            osmium_bin=bin_path,
            allow_download=allow_download,
            region_id=region_id,
            reuse_existing_extract=True,
        )
        region = base["geofabrik_region"]
        download_meta = base["regional_pbf"]
        extract_meta = base["osmium_extract"]
        derived = Path(base["derived_dir"])
        bbox_pbf = Path(base["bbox_pbf"])
        landuse_pbf = derived / "bbox_landuse.osm.pbf"
        if landuse_pbf.is_file() and landuse_pbf.stat().st_size > 0:
            validate_osm_pbf_readable(
                landuse_pbf,
                osmium_bin=bin_path,
                label="bbox landuse tags-filter PBF",
            )
            tags_meta = {
                "path": str(landuse_pbf),
                "bytes": int(landuse_pbf.stat().st_size),
                "expressions": list(OSMIUM_TAGS_FILTER_LANDUSE_EXPRS),
                "elapsed_s": 0.0,
                "cache_hit": True,
                "cmd": None,
            }
            print(
                f"  [osmium tags-filter landuse] cache hit: {landuse_pbf} "
                f"({tags_meta['bytes']} B)",
                flush=True,
            )
        else:
            tags_meta = osmium_tags_filter_pois(
                osmium_bin=bin_path,
                in_pbf=bbox_pbf,
                out_pbf=landuse_pbf,
                expressions=OSMIUM_TAGS_FILTER_LANDUSE_EXPRS,
            )
            tags_meta["cache_hit"] = False
            validate_osm_pbf_readable(
                landuse_pbf,
                osmium_bin=bin_path,
                label="bbox landuse tags-filter PBF",
            )
        parse_input = landuse_pbf
    else:
        region = resolve_geofabrik_region(
            loc_bbox,
            cache_dir=cache_root / "geofabrik",
            region_id=region_id,
        )
        region_id_fs = str(region["id"]).replace("/", "_")
        regional_pbf = cache_root / "regional" / f"{region_id_fs}.osm.pbf"
        if not allow_download and not (
            regional_pbf.is_file() and regional_pbf.stat().st_size > 0
        ):
            raise FileNotFoundError(
                f"Regional PBF cache miss (download disabled): {regional_pbf}"
            )
        download_meta = (
            {
                "url": str(region["pbf_url"]),
                "path": str(regional_pbf),
                "bytes": int(regional_pbf.stat().st_size),
                "downloaded": False,
                "download_s": 0.0,
                "cache_hit": True,
            }
            if not allow_download
            else _download_file(str(region["pbf_url"]), regional_pbf)
        )
        if not allow_download:
            print(
                f"  PBF cache hit (download disabled): {regional_pbf} "
                f"({download_meta['bytes']} bytes)",
                flush=True,
            )
        parse_input = regional_pbf

    t0 = time.perf_counter()
    gdf, parse_timings = pbf_to_geodataframe(
        parse_input, loc_bbox, feature_mode=mode, tag_profile="landuse"
    )
    parse_s = time.perf_counter() - t0
    print(
        f"  ✓ Parsed {len(gdf)} in-bbox landuse features in {parse_s:.1f}s",
        flush=True,
    )

    if len(gdf) == 0:
        residential = gdf.copy()
        work = gdf.copy()
    else:
        landuse_col = gdf["landuse"].astype(str)
        residential = gdf.loc[landuse_col == "residential"].copy()
        work = gdf.loc[landuse_col.isin(WORK_LANDUSE_VALUES)].copy()

    meta = {
        "backend": "pbf",
        "tag_profile": "landuse",
        "pyosmium_version": pyosmium_version,
        "pbf_feature_mode": mode,
        "pbf_processing_mode": proc_mode,
        "osmium_bin": osmium_bin_resolved,
        "requested_region_id": str(region_id).strip() if region_id else None,
        "geofabrik_region": region,
        "regional_pbf": download_meta,
        "osmium_extract": extract_meta or None,
        "osmium_tags_filter": tags_meta or None,
        "parse_input_pbf": str(parse_input),
        "parse_s": float(parse_s),
        "parse_timings": parse_timings,
        "extract_s": float(extract_meta.get("elapsed_s") or 0.0) if extract_meta else 0.0,
        "tags_filter_s": float(tags_meta.get("elapsed_s") or 0.0) if tags_meta else 0.0,
        "n_raw_features": int(len(gdf)),
        "n_residential": int(len(residential)),
        "n_work": int(len(work)),
        "landuse_allowed": sorted(LANDUSE_ALLOWED),
        "note": (
            "Landuse-only PBF retrieval for target home/work pools "
            "(residential vs commercial/industrial/retail)."
        ),
    }
    return residential, work, meta
