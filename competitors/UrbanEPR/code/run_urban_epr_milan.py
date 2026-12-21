"""
Wrapper to run the authors' Urban_EPR model on IMN-Cloning city grids.

Core Urban_EPR / od_matrix logic is kept unchanged. This adapter only:
  - Builds a regular km grid over the study bbox and aggregates the same GPW
    population raster IMN Cloning uses (intentional adaptation; not the paper's
    exact population source).
  - Builds a UO OD matrix via ``od_matrix.UO_od_matrix``.
  - Seeds NumPy and Python ``random`` before stochastic calls.
  - Runs ``Urban_EPR.move()`` and exports hourly trajectories on the project's
    intended evaluation calendars.
  - Validates that each user covers the full hourly horizon (no silent padding).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Project root (…/imn_cloning): allows `from src...` when run as a file under competitors/
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
import json
import os
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Mapping, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.mask import mask as raster_mask
from shapely.geometry import box

from Urban_EPR import Urban_EPR
from od_matrix import UO_od_matrix
from urban_epr_imn_adapter import (
    DEFAULT_CELL_SIZE_KM,
    DEFAULT_LOC,
    DEFAULT_N_USERS,
    DEFAULT_S,
    DEFAULT_SCALE,
    DEFAULT_UO_ALPHA,
    DEFAULT_UO_BETA,
    PUBLIC_TARGET_CITIES,
    SUPPORTED_TIME_STEP_MINUTES,
    RowTuple,
    bbox_city_key,
    city_evaluation_spec,
    city_study_bbox_lonlat_for_urban_epr,
    expected_steps_per_user,
    output_stem,
    prefer_gpw_tiff_path,
    public_city_label,
    seed_rngs,
    validate_model_trajectory,
    validate_trajectory_rows,
)

from src.config.cities import (
    CITY_CONFIGS,
    city_metric_grid_epsg,
)
from src.spatial.resources import (
    POPULATION_TIFF_BASENAME,
    SEDAC_TIFF_URL,
    resolve_population_tiff_path,
)

# Re-export adapter helpers for callers/tests that import this module.
__all__ = [
    "DEFAULT_CELL_SIZE_KM",
    "DEFAULT_LOC",
    "DEFAULT_N_USERS",
    "DEFAULT_S",
    "DEFAULT_SCALE",
    "DEFAULT_UO_ALPHA",
    "DEFAULT_UO_BETA",
    "PUBLIC_TARGET_CITIES",
    "SUPPORTED_TIME_STEP_MINUTES",
    "bbox_city_key",
    "build_city_population_grid",
    "city_evaluation_spec",
    "expected_steps_per_user",
    "output_stem",
    "public_city_label",
    "seed_rngs",
    "simulate_urban_epr_city",
    "validate_model_trajectory",
    "validate_trajectory_rows",
    "write_grid_sidecar",
    "write_run_metadata",
    "write_trajectories_csv",
]


def _read_masked_raster(
    tiff_path: str,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, rasterio.Affine, object]:
    """Crop raster to lon/lat bbox; return first band, transform, and CRS."""
    min_lon, min_lat, max_lon, max_lat = bbox
    bbox_geom = {
        "type": "Polygon",
        "coordinates": [
            [
                (min_lon, min_lat),
                (max_lon, min_lat),
                (max_lon, max_lat),
                (min_lon, max_lat),
                (min_lon, min_lat),
            ]
        ],
    }
    with rasterio.open(tiff_path) as src:
        out_image, out_transform = raster_mask(src, [bbox_geom], crop=True)
        crs = src.crs
    return out_image[0], out_transform, crs


def _aggregate_raster_to_km_grid(
    data: np.ndarray,
    transform: rasterio.Affine,
    crs: object,
    bbox: tuple[float, float, float, float],
    cell_size_km: float,
    grid_epsg: int,
) -> dict:
    """
    Build a regular cell_size_km × cell_size_km grid in projected metric coordinates,
    sum native raster values whose pixel centers fall in each cell, and place each
    location at the cell center in WGS-84.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    bounds_wgs = gpd.GeoDataFrame(
        geometry=[box(min_lon, min_lat, max_lon, max_lat)], crs="EPSG:4326"
    )
    bounds_utm = bounds_wgs.to_crs(epsg=grid_epsg)
    xmin, ymin, xmax, ymax = bounds_utm.total_bounds
    step_m = float(cell_size_km) * 1000.0
    if step_m <= 0:
        raise ValueError("cell_size_km must be positive.")

    rows, cols = np.where(np.isfinite(data) & (data > 0))
    if rows.size == 0:
        return {}

    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    xs = np.asarray(xs, dtype=np.float64).ravel()
    ys = np.asarray(ys, dtype=np.float64).ravel()
    vals = data[rows, cols].astype(np.float64).ravel()

    pts = gpd.GeoSeries(gpd.points_from_xy(xs, ys, crs=crs), crs=crs).to_crs(
        epsg=grid_epsg
    )
    easting = pts.x.to_numpy()
    northing = pts.y.to_numpy()

    ix = np.floor((easting - xmin) / step_m).astype(np.int64)
    iy = np.floor((northing - ymin) / step_m).astype(np.int64)
    nx = int(np.ceil((xmax - xmin) / step_m))
    ny = int(np.ceil((ymax - ymin) / step_m))
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    if not np.any(valid):
        return {}

    ix = ix[valid]
    iy = iy[valid]
    vals = vals[valid]

    df = pd.DataFrame({"ix": ix, "iy": iy, "v": vals})
    grouped = df.groupby(["ix", "iy"], sort=False)["v"].sum()

    to_wgs = Transformer.from_crs(f"EPSG:{grid_epsg}", "EPSG:4326", always_xy=True)

    spatial_tessellation: dict = {}
    for (i, j), mass in grouped.items():
        if mass <= 0:
            continue
        cx = xmin + (float(i) + 0.5) * step_m
        cy = ymin + (float(j) + 0.5) * step_m
        lon, lat = to_wgs.transform(cx, cy)
        spatial_tessellation[(int(i), int(j))] = {
            "lat": float(lat),
            "lng": float(lon),
            "relevance": float(mass),
            "grid_ix": int(i),
            "grid_iy": int(j),
        }

    return spatial_tessellation


def ensure_population_tiff(data_dir: str, *, allow_download: bool = True) -> str:
    """Reuse the configured/cached GPW raster; optionally download if missing."""
    # Prefer shared/legacy layout used by IMN Cloning.
    preferred = prefer_gpw_tiff_path(data_dir)
    if preferred.is_file():
        return str(preferred)
    tiff_path = resolve_population_tiff_path(data_dir)
    if os.path.isfile(tiff_path):
        return tiff_path
    if not allow_download:
        raise FileNotFoundError(
            f"GPW population raster not found under {data_dir} "
            f"(looked for {preferred}). Refusing to download."
        )
    os.makedirs(os.path.dirname(tiff_path) or ".", exist_ok=True)
    print(f"[UrbanEPR] Downloading population raster to {tiff_path} ...")
    resp = requests.get(SEDAC_TIFF_URL)
    resp.raise_for_status()
    with open(tiff_path, "wb") as f:
        f.write(resp.content)
    print("[UrbanEPR] Population raster downloaded.")
    return tiff_path


def build_city_population_grid(
    data_dir: str,
    target_city: str = "milan",
    cell_size_km: float = DEFAULT_CELL_SIZE_KM,
    *,
    allow_population_download: bool = True,
) -> Tuple[dict, Dict[str, Any]]:
    """
    Build a spatial tessellation for a city study bbox from the GPW raster.

    Active study key is public ``shenzhen`` (same bbox as online generation).
    """
    public = public_city_label(target_city)
    bbox_key = bbox_city_key(public)
    if bbox_key not in CITY_CONFIGS:
        raise ValueError(
            f"Unknown bbox city key: {bbox_key}. Available: {sorted(CITY_CONFIGS.keys())}"
        )
    bbox = city_study_bbox_lonlat_for_urban_epr(public)
    grid_epsg = city_metric_grid_epsg(bbox_key)

    tiff_path = ensure_population_tiff(
        data_dir, allow_download=allow_population_download
    )
    data, out_transform, crs = _read_masked_raster(tiff_path, bbox)
    spatial_tessellation = _aggregate_raster_to_km_grid(
        data,
        out_transform,
        crs,
        bbox,
        cell_size_km=cell_size_km,
        grid_epsg=grid_epsg,
    )

    if not spatial_tessellation:
        raise RuntimeError(
            "Spatial tessellation is empty after km aggregation (no positive raster "
            "pixels in bbox or none fell inside the grid)."
        )

    m_total = sum(d["relevance"] for d in spatial_tessellation.values())
    print(
        f"[UrbanEPR-{public}] Built {cell_size_km:g} km grid with "
        f"{len(spatial_tessellation)} nonempty cells, total relevance M={m_total:.2f} "
        f"(bbox_key={bbox_key}, grid EPSG:{grid_epsg})."
    )

    spatial_tessellation = _canonicalize_location_ids(spatial_tessellation)
    print(
        f"[UrbanEPR-{public}] Remapped location IDs to 0..{len(spatial_tessellation) - 1} "
        "(required for OD matrix + Urban_EPR indexing)."
    )
    pop_meta = {
        "population_source": "gpw_v4_rev11_2020_30_sec",
        "population_tiff_basename": POPULATION_TIFF_BASENAME,
        "population_tiff_path": os.path.abspath(tiff_path),
        "population_note": (
            "Same GPW raster as IMN Cloning (intentional adaptation for "
            "cross-method consistency; not claimed to reproduce the UrbanEPR "
            "paper population source exactly)."
        ),
        "public_city": public,
        "bbox_city_key": bbox_key,
        "bbox_lonlat": list(bbox),
        "grid_epsg": int(grid_epsg),
        "cell_size_km": float(cell_size_km),
        "n_cells": len(spatial_tessellation),
        "total_relevance": float(m_total),
    }
    return spatial_tessellation, pop_meta


def _assert_tessellation_od_aligned(tess: dict, od_matrix: np.ndarray) -> None:
    n = len(tess)
    if od_matrix.shape != (n, n):
        raise ValueError(
            f"Tessellation/OD mismatch: len(tess)={n}, od_matrix.shape={od_matrix.shape}"
        )
    keys = set(tess.keys())
    expected = set(range(n))
    if keys != expected:
        raise ValueError(
            f"Tessellation keys must be exactly 0..{n - 1}; "
            f"missing={sorted(expected - keys)[:20]}, extra={sorted(keys - expected)[:20]}"
        )


def _assert_od_rows_stochastic(od_matrix: np.ndarray, atol: float = 1e-6) -> None:
    row_sums = od_matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        dev = np.abs(row_sums - 1.0)
        bad = np.where(~np.isclose(row_sums, 1.0, atol=atol))[0]
        raise ValueError(
            "OD matrix rows are not normalized to 1 (required for np.random.choice). "
            f"max |sum-1|={float(np.nanmax(dev))}, "
            f"num bad rows={len(bad)}, first indices={bad[:20].tolist()}"
        )


def _canonicalize_location_ids(spatial_tessellation: dict) -> dict:
    old_keys = sorted(spatial_tessellation.keys())
    return {i: spatial_tessellation[k] for i, k in enumerate(old_keys)}


def build_od_matrix_from_population(
    spatial_tessellation: dict,
    alpha: float,
    beta: float,
) -> np.ndarray:
    M = sum(d["relevance"] for d in spatial_tessellation.values())
    return UO_od_matrix(spatial_tessellation, M, alpha=alpha, beta=beta)


def simulate_urban_epr_city(
    n_users: int,
    days: int,
    start_date: date,
    data_dir: str,
    target_city: str,
    cell_size_km: float,
    s: float,
    loc: float,
    scale: float,
    alpha: float,
    beta: float,
    seed: int,
    time_step_minutes: int = SUPPORTED_TIME_STEP_MINUTES,
    *,
    allow_population_download: bool = True,
) -> Tuple[List[RowTuple], dict, float, Dict[str, Any]]:
    """
    Run Urban_EPR over the configured city tessellation and OD matrix.

    Returns:
        (rows, tessellation, cell_size_km, run_meta) where each row is
        (trajectory_id, lat, lon, time_sec, day_date, cell_id).
    """
    if int(time_step_minutes) != SUPPORTED_TIME_STEP_MINUTES:
        raise ValueError(
            "Only hourly output is supported; refusing time_step_minutes="
            f"{time_step_minutes} (would require repeating hourly states)."
        )

    public = public_city_label(target_city)
    seed_rngs(seed)

    tess, pop_meta = build_city_population_grid(
        data_dir=data_dir,
        target_city=public,
        cell_size_km=cell_size_km,
        allow_population_download=allow_population_download,
    )
    od_matrix = build_od_matrix_from_population(tess, alpha=alpha, beta=beta)

    _assert_tessellation_od_aligned(tess, od_matrix)
    _assert_od_rows_stochastic(od_matrix)
    print(
        f"[UrbanEPR-{public}] Sanity checks OK: tessellation shape/keys and OD row sums ≈ 1."
    )

    simple_tess = {cell_id: d["relevance"] for cell_id, d in tess.items()}
    steps_per_day = 24
    expected_per_user = expected_steps_per_user(days, time_step_minutes)
    rows: List[RowTuple] = []

    for user_id in range(int(n_users)):
        model = Urban_EPR(s=s, loc=loc, scale=scale)
        traj_cells = model.move(
            spatial_tessellation=simple_tess,
            od_matrix=od_matrix,
            days=days,
        )
        traj_cells_out = validate_model_trajectory(
            traj_cells,
            days=days,
            user_id=user_id,
            time_step_minutes=time_step_minutes,
        )

        for t_idx, cell_id in enumerate(traj_cells_out):
            day_offset = t_idx // steps_per_day
            minute_of_day = (t_idx % steps_per_day) * time_step_minutes
            dt = datetime.combine(
                start_date + timedelta(days=day_offset), datetime.min.time()
            ) + timedelta(minutes=minute_of_day)
            time_sec = dt.hour * 3600 + dt.minute * 60 + dt.second
            day_date = dt.date().isoformat()
            lat = tess[int(cell_id)]["lat"]
            lon = tess[int(cell_id)]["lng"]
            rows.append(
                (
                    user_id,
                    lat,
                    lon,
                    float(time_sec),
                    day_date,
                    int(cell_id),
                )
            )

    calendar_meta = validate_trajectory_rows(
        rows,
        n_users=n_users,
        start_date=start_date,
        days=days,
        time_step_minutes=time_step_minutes,
    )
    run_meta = {
        "seed": int(seed),
        "n_users": int(n_users),
        "days": int(days),
        "start_date": start_date.isoformat(),
        "end_date": (start_date + timedelta(days=int(days) - 1)).isoformat(),
        "time_step_minutes": int(time_step_minutes),
        "expected_steps_per_user": expected_per_user,
        "parameters": {
            "s": float(s),
            "loc": float(loc),
            "scale": float(scale),
            "uo_alpha": float(alpha),
            "uo_beta": float(beta),
            "cell_size_km": float(cell_size_km),
        },
        "population": pop_meta,
        "calendar_validation": calendar_meta,
        "rng_seeded": {"numpy": True, "python_random": True},
    }
    return rows, tess, float(cell_size_km), run_meta


def write_trajectories_csv(rows: list, output_path: str) -> None:
    """Write trajectories in IMN-cloning CSV format plus ``cell_id``."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trajectory_id", "lat", "lon", "time", "day_date", "cell_id"])
        for traj_id, lat, lon, time_sec, day_date, cell_id in rows:
            w.writerow(
                [traj_id, f"{lat:.7f}", f"{lon:.7f}", f"{time_sec:.1f}", day_date, cell_id]
            )


def write_grid_sidecar(
    tess: dict,
    output_trajectory_path: str,
    *,
    target_city: str,
    cell_size_km: float,
) -> Path:
    """Write cell_id → centroid / population / grid index mapping next to trajectories."""
    out = Path(output_trajectory_path)
    sidecar_csv = out.with_name(f"{out.stem}_grid.csv")
    sidecar_meta = out.with_name(f"{out.stem}_grid_meta.json")

    bbox_key = bbox_city_key(target_city)
    grid_epsg = city_metric_grid_epsg(bbox_key)
    rows = []
    for cell_id in sorted(tess.keys()):
        d = tess[cell_id]
        rows.append(
            {
                "cell_id": int(cell_id),
                "lat": float(d["lat"]),
                "lon": float(d["lng"]),
                "relevance": float(d["relevance"]),
                "grid_ix": int(d.get("grid_ix", -1)),
                "grid_iy": int(d.get("grid_iy", -1)),
                "cell_size_km": float(cell_size_km),
            }
        )
    pd.DataFrame(rows).to_csv(sidecar_csv, index=False)

    meta = {
        "target_city": public_city_label(target_city),
        "bbox_city_key": bbox_key,
        "cell_size_km": float(cell_size_km),
        "grid_crs": f"EPSG:{grid_epsg}",
        "grid_description": "UTM metric indices (grid_ix, grid_iy); centroids in WGS84",
        "n_cells": len(rows),
        "sidecar_csv": sidecar_csv.name,
    }
    with sidecar_meta.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return sidecar_csv


def write_run_metadata(meta: Mapping[str, Any], output_trajectory_path: str) -> Path:
    out = Path(output_trajectory_path)
    meta_path = out.with_name(f"{out.stem}_meta.json")
    payload = dict(meta)
    payload["output_path"] = str(out.resolve())
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Urban_EPR on a configured city grid built from the IMN Cloning "
            "GPW population raster, and export hourly trajectories."
        )
    )
    parser.add_argument(
        "--target-city",
        type=str,
        default="milan",
        help="City label (milan/zurich/shenzhen; legacy shenzhen20km maps to shenzhen).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/spatial",
        help="Spatial data dir containing shared/ GPW TIFF (default: data/spatial).",
    )
    parser.add_argument(
        "--n-users",
        type=int,
        default=DEFAULT_N_USERS,
        help=f"Number of synthetic users (default: {DEFAULT_N_USERS}).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Override day count (default: intended evaluation calendar length).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Override start date YYYY-MM-DD (default: intended evaluation start).",
    )
    parser.add_argument(
        "--cell-size-km",
        type=float,
        default=DEFAULT_CELL_SIZE_KM,
        help=f"Grid cell size in km (default: {DEFAULT_CELL_SIZE_KM}).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output CSV path (default: "
            "results/urban_epr/<urban_epr_{city}_{n_users}_60m>.csv)."
        ),
    )
    parser.add_argument("--s", type=float, default=DEFAULT_S)
    parser.add_argument("--loc", type=float, default=DEFAULT_LOC)
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument("--alpha", type=float, default=DEFAULT_UO_ALPHA)
    parser.add_argument("--beta", type=float, default=DEFAULT_UO_BETA)
    parser.add_argument(
        "--time-step-minutes",
        type=int,
        default=SUPPORTED_TIME_STEP_MINUTES,
        help="Output interval minutes (only 60 / hourly is supported).",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    spec = city_evaluation_spec(args.target_city)
    start_date = (
        datetime.strptime(args.start_date, "%Y-%m-%d").date()
        if args.start_date
        else spec["start_date"]
    )
    days = int(args.days) if args.days is not None else int(spec["days"])
    output_path = args.output
    if not output_path:
        stem = output_stem(
            spec["public_city"], args.n_users, args.time_step_minutes
        )
        output_path = str(Path("results") / "urban_epr" / f"{stem}.csv")

    print(
        f"[UrbanEPR-{spec['public_city']}] Running with n_users={args.n_users}, "
        f"days={days}, start_date={start_date.isoformat()}, "
        f"cell_size_km={args.cell_size_km}, "
        f"time_step_minutes={args.time_step_minutes}, seed={args.seed}."
    )
    rows, tess, cell_size_km, run_meta = simulate_urban_epr_city(
        n_users=args.n_users,
        days=days,
        start_date=start_date,
        data_dir=args.data_dir,
        target_city=spec["public_city"],
        cell_size_km=args.cell_size_km,
        s=args.s,
        loc=args.loc,
        scale=args.scale,
        alpha=args.alpha,
        beta=args.beta,
        seed=args.seed,
        time_step_minutes=args.time_step_minutes,
    )
    print(f"[UrbanEPR-{spec['public_city']}] Generated {len(rows)} trajectory points.")

    write_trajectories_csv(rows, output_path)
    sidecar = write_grid_sidecar(
        tess,
        output_path,
        target_city=spec["public_city"],
        cell_size_km=cell_size_km,
    )
    meta_path = write_run_metadata(run_meta, output_path)
    print(f"[UrbanEPR-{spec['public_city']}] Wrote trajectories to {output_path}")
    print(f"[UrbanEPR-{spec['public_city']}] Wrote grid sidecar to {sidecar}")
    print(f"[UrbanEPR-{spec['public_city']}] Wrote metadata to {meta_path}")


if __name__ == "__main__":
    main()
