#!/usr/bin/env python3
"""Build Milan public IMNs and apply the border home/work filter (IMN-only).

Standalone Milan dataset builder: GPS prep, stay→IMN orchestration, and the
border home/work filter live in this script. Shared IMN algorithms remain in
``imn_generation.py`` / ``libs/`` (invoked as a subprocess for GPS→IMN).

Pipeline (no POI enrichment):
  1) GPS → IMN via ``generate_imns_from_milan`` in this file
     (stay segmentation: temporal_thr=20 min, spatial_thr=50 m;
      ``imn_generation.py`` for the shared stay/IMN core).
  2) Write intermediate full IMN + trajectories.
  3) Apply IMN-only border home/work filter (``filter_imn_only`` in this file).
  4) Write final experiment IMN + a preparation report.

Default (paper path):
  - Study bbox: CITY_CONFIGS["milan"] (GPS extent + 1 km metric buffer).
  - Border filter: both home (loc0) and work (loc1) within 1.5 km of that bbox.
  - Final IMN: ``data/milan_imn.json.gz``
  - Trajectories: ``data/milan_trajectories/``
  - Report: ``reports/milan_imn_build/``
  - Timing: ``reports/milan_imn_build/timing_summary.json``

Optional diagnostic: ``--bbox-mode fitted_gps_buffer`` recomputes GPS extent + buffer
(should match CITY_CONFIGS["milan"]).

Legacy oversized-bbox paper rule (optional):
  --bbox-mode legacy_15km --border-km 5.0
  → former center+15 km bbox + 5 km both-H/W filter
    (historical file: milano_2007_full_imns_no_border_hw_5km.json.gz).

Default inputs/outputs:
  - GPS:  data/Milano2007_ORIGINAL_combined.csv
  - full: data/milan_imn_full_unfiltered.json.gz
  - traj: data/milan_trajectories/
  - final: data/milan_imn.json.gz

Default (paper benchmark): one clean raw GPS → full IMN → border filter → final
IMN run. Refuses existing Milan outputs so timing cannot be silently resumed.
Use ``--overwrite`` to delete those outputs and rebuild from scratch.
``--skip-imn`` is debug-only (reuses full IMN; marks timing not paper-valid).

POI enrichment is separate (``add_poi_to_imns.py --timing-json`` →
``data/milan_imn_poi.json.gz``; that is the IMN labelling / POI stage).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, box

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.dataset_prep_timing import write_timing_summary  # noqa: E402
from src.config.cities import (  # noqa: E402
    city_bbox_lonlat,
    metric_grid_epsg_for_bbox,
)

# Former CITY_CONFIGS milan bbox (center + 15 km). Kept only for reproducing the
# historical 5 km paper filter; final builds use fitted GPS + 1 km.
LEGACY_MILAN_BBOX_15KM_LATLON = (45.329065, 8.997323, 45.599335, 9.382677)

# ---------------------------------------------------------------------------
# Milan-specific GPS prep + IMN orchestration (formerly load_milan_public).
# Shared stay segmentation / IMN core: imn_generation.py (subprocess).
# ---------------------------------------------------------------------------
_IMN_READY_COLS = ("id", "longitude", "latitude", "timestamp")


def _is_imn_ready_schema(columns) -> bool:
    cols = {str(c) for c in columns}
    return all(c in cols for c in _IMN_READY_COLS)


def load_and_prepare_milan_data(
    gps_file: str,
    start_date: str = None,
    end_date: str = None,
    num_users: int = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load Milan public GPS data and prepare it for IMN generation.

    Accepts either:
      - MilanoData-style: userid, datetime, lat, lon
      - Preprocessed / combined: id, longitude, latitude, timestamp
        (e.g. data/Milano2007_ORIGINAL_combined.csv)

    Args:
        gps_file: Path to GPS CSV
        start_date: Optional inclusive start datetime (MilanoData schema only)
        end_date: Optional exclusive end datetime (MilanoData schema only)
        num_users: Optional number of users to sample after date filtering
        seed: User-sampling seed

    Returns:
        Processed DataFrame ready for IMN generation
    """
    print("=" * 80)
    print("Milan Public Dataset Processing")
    print("=" * 80)
    print(f"\nLoading GPS data from: {gps_file}")

    print("  → Reading CSV file...")
    df = pd.read_csv(gps_file, low_memory=False)
    print(f"  ✓ Loaded {len(df):,} GPS points")

    # Already in imn_generation.py format (combined / preprocessed).
    if _is_imn_ready_schema(df.columns):
        if start_date is not None or end_date is not None:
            raise ValueError(
                "Date filtering requires MilanoData-style 'datetime' column; "
                f"input already has {_IMN_READY_COLS}"
            )
        df_processed = df[list(_IMN_READY_COLS)].copy()
        if num_users is not None:
            if num_users <= 0:
                raise ValueError("num_users must be positive")
            user_ids = sorted(df_processed["id"].dropna().unique())
            if num_users > len(user_ids):
                raise ValueError(
                    f"Requested {num_users} users, but only {len(user_ids)} are available"
                )
            selected_users = random.Random(seed).sample(list(user_ids), num_users)
            df_processed = df_processed[df_processed["id"].isin(selected_users)]
            print(f"  ✓ Sampled {num_users} users (seed={seed})")
        print("  ✓ Input already has id/longitude/latitude/timestamp; using as-is")
        if len(df_processed) > 0:
            min_ts = df_processed["timestamp"].min()
            max_ts = df_processed["timestamp"].max()
            min_dt = pd.to_datetime(min_ts, unit="s")
            max_dt = pd.to_datetime(max_ts, unit="s")
            print(f"  → Time range: {min_dt} to {max_dt}")
        unique_users = df_processed["id"].nunique()
        print(f"  ✓ Found {unique_users} unique users")
        return df_processed

    required_cols = ["userid", "datetime", "lat", "lon"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. Found: {list(df.columns)}. "
            f"Expected MilanoData ({required_cols}) or combined ({list(_IMN_READY_COLS)})."
        )

    print("  → Converting datetime to Unix timestamp...")
    df["datetime"] = pd.to_datetime(df["datetime"])

    if start_date:
        df = df[df["datetime"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["datetime"] < pd.Timestamp(end_date)]
    if df.empty:
        raise ValueError("No GPS points remain after date filtering")

    if num_users is not None:
        if num_users <= 0:
            raise ValueError("num_users must be positive")
        user_ids = sorted(df["userid"].dropna().unique())
        if num_users > len(user_ids):
            raise ValueError(
                f"Requested {num_users} users, but only {len(user_ids)} are available"
            )
        selected_users = random.Random(seed).sample(user_ids, num_users)
        df = df[df["userid"].isin(selected_users)]
        print(f"  ✓ Sampled {num_users} users (seed={seed})")

    df = df.copy()
    df["timestamp"] = (
        (df["datetime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    )
    print(f"  ✓ Converted {len(df)} timestamps")

    if len(df) > 0:
        min_ts = df["timestamp"].min()
        max_ts = df["timestamp"].max()
        min_dt = pd.to_datetime(min_ts, unit="s")
        max_dt = pd.to_datetime(max_ts, unit="s")
        print(f"  → Time range: {min_dt} to {max_dt}")

    df_processed = df[["userid", "lon", "lat", "timestamp"]].copy()
    df_processed.rename(
        columns={"userid": "id", "lon": "longitude", "lat": "latitude"},
        inplace=True,
    )

    print("  ✓ Renamed columns: userid→id, lon→longitude, lat→latitude")
    print(f"  ✓ Final columns: {list(df_processed.columns)}")

    unique_users = df_processed["id"].nunique()
    print(f"  ✓ Found {unique_users} unique users")

    return df_processed


def generate_imns_from_milan(
    gps_file: str,
    output_imns: str,
    trajectories_dir: str = None,
    temporal_thr: int = 20,
    spatial_thr: int = 50,
    start_date: str = None,
    end_date: str = None,
    num_users: int = None,
    seed: int = 42,
):
    """
    Generate IMNs from Milan public dataset.

    Args:
        gps_file: Path to MilanoData.csv
        output_imns: Path to output IMN json.gz file
        trajectories_dir: Directory to save trajectories (optional)
        temporal_thr: Temporal threshold in minutes (default: 20)
        spatial_thr: Spatial threshold in meters (default: 50)
        start_date: Optional inclusive start datetime
        end_date: Optional exclusive end datetime
        num_users: Optional number of users to sample
        seed: User-sampling seed
    """
    # Get absolute paths
    project_root = _REPO
    gps_file_abs = os.path.abspath(gps_file)
    output_imns_abs = os.path.abspath(output_imns)

    os.makedirs(os.path.dirname(output_imns_abs), exist_ok=True)
    if trajectories_dir:
        trajectories_dir_abs = os.path.abspath(trajectories_dir)
        os.makedirs(trajectories_dir_abs, exist_ok=True)
    else:
        trajectories_dir_abs = None

    # Peek schema: combined/preprocessed CSVs are already imn_generation-ready.
    peek = pd.read_csv(gps_file_abs, nrows=0)
    if (
        _is_imn_ready_schema(peek.columns)
        and start_date is None
        and end_date is None
        and num_users is None
    ):
        processed_csv = gps_file_abs
        print(
            f"\n  → Using preprocessed GPS as-is (id/longitude/latitude/timestamp): "
            f"{processed_csv}"
        )
        n_users = pd.read_csv(gps_file_abs, usecols=["id"]).nunique().iloc[0]
        print(f"  ✓ Found {int(n_users)} unique users")
    else:
        processed_csv = str(
            Path(gps_file_abs).with_name(f"{Path(gps_file_abs).stem}_processed.csv")
        )
        df_processed = load_and_prepare_milan_data(
            gps_file_abs,
            start_date=start_date,
            end_date=end_date,
            num_users=num_users,
            seed=seed,
        )
        print("\n  → Saving processed data...")
        df_processed.to_csv(processed_csv, index=False)
        print(f"  ✓ Saved to: {processed_csv}")

    # Prepare imn_generation.py command
    imn_gen_script = os.path.join(project_root, 'imn_generation.py')
    cmd = [
        sys.executable,
        imn_gen_script,
        processed_csv,
        output_imns_abs,
        '--temporal_thr', str(temporal_thr),
        '--spatial_thr', str(spatial_thr)
    ]

    if trajectories_dir_abs:
        cmd.extend(['--save_trajectories', trajectories_dir_abs])

    print(f"\n  → Calling imn_generation.py...")
    print(f"  Command: {' '.join(cmd)}")
    print()

    # Run imn_generation.py as subprocess
    subprocess.run(
        cmd,
        cwd=str(project_root),
        check=True
    )

    print()
    print("=" * 80)
    print("✓ IMN generation completed successfully!")
    print(f"✓ IMNs saved to: {output_imns_abs}")
    if trajectories_dir_abs:
        print(f"✓ Trajectories saved to: {trajectories_dir_abs}")
    print("=" * 80)

# ---------------------------------------------------------------------------
# Milan border home/work filter (IMN-only subset; formerly filter_border_…).
# ---------------------------------------------------------------------------
class FilterError(RuntimeError):
    """Fail-loud filter error (no silent fallbacks)."""


def _open_text(path: Path, mode: str = "rt"):
    if path.suffix == ".gz" or str(path).endswith(".json.gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def _uid_of(obj: Dict[str, Any], where: str) -> str:
    if "uid" in obj and obj["uid"] is not None:
        return str(obj["uid"])
    if "user_id" in obj and obj["user_id"] is not None:
        return str(obj["user_id"])
    raise FilterError(f"{where}: missing uid/user_id")


def _loc_lonlat(
    proto: Any, loc_id: str
) -> Tuple[Optional[float], Optional[float], str]:
    """Return (lon, lat, status) where status is ok|missing|invalid."""
    if not isinstance(proto, dict):
        return None, None, "invalid"
    raw = proto.get(loc_id)
    if raw is None and loc_id.isdigit():
        raw = proto.get(int(loc_id))
    if raw is None:
        return None, None, "missing"
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None, None, "invalid"
    try:
        lon = float(raw[0])
        lat = float(raw[1])
    except (TypeError, ValueError):
        return None, None, "invalid"
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None, None, "invalid"
    return lon, lat, "ok"


def _iter_jsonl_rows(path: Path) -> Iterator[Tuple[int, str, Dict[str, Any]]]:
    """Yield (1-based row index, original raw line with newline, parsed object)."""
    if not path.is_file():
        raise FilterError(f"File not found: {path}")
    with _open_text(path, "rt") as f:
        for i, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = line if line.endswith("\n") else (line + "\n")
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as e:
                raise FilterError(f"{path}:{i}: invalid JSON") from e
            if not isinstance(obj, dict):
                raise FilterError(f"{path}:{i}: expected JSON object")
            yield i, raw, obj


class BBoxBorderMetric:
    """Inside-bbox + distance-to-edge checks in a metric UTM projection.

    Construct from a ``CITY_CONFIGS`` city key (legacy) or an explicit lon/lat
    bbox ``(min_lon, min_lat, max_lon, max_lat)`` via ``bbox_lonlat=``.
    """

    def __init__(
        self,
        city_key: Optional[str] = None,
        border_km: float = 5.0,
        *,
        bbox_lonlat: Optional[Tuple[float, float, float, float]] = None,
        label: Optional[str] = None,
    ) -> None:
        if border_km <= 0:
            raise FilterError(f"--border-km must be > 0, got {border_km}")
        self.border_m = float(border_km) * 1000.0
        if bbox_lonlat is not None:
            if len(bbox_lonlat) != 4:
                raise FilterError(
                    "bbox_lonlat must be (min_lon, min_lat, max_lon, max_lat)"
                )
            self.min_lon, self.min_lat, self.max_lon, self.max_lat = (
                float(bbox_lonlat[0]),
                float(bbox_lonlat[1]),
                float(bbox_lonlat[2]),
                float(bbox_lonlat[3]),
            )
            self.city_key = label or city_key or "custom_bbox"
        elif city_key is not None:
            self.city_key = str(city_key)
            self.min_lon, self.min_lat, self.max_lon, self.max_lat = city_bbox_lonlat(
                city_key
            )
        else:
            raise FilterError("Provide city_key or bbox_lonlat")
        if not (
            self.min_lon < self.max_lon and self.min_lat < self.max_lat
        ):
            raise FilterError(
                f"Degenerate bbox lon/lat: "
                f"({self.min_lon}, {self.min_lat}, {self.max_lon}, {self.max_lat})"
            )
        self.epsg = metric_grid_epsg_for_bbox(
            (self.min_lon, self.min_lat, self.max_lon, self.max_lat)
        )
        self._to_metric = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{self.epsg}", always_xy=True
        )
        corners = [
            (self.min_lon, self.min_lat),
            (self.max_lon, self.min_lat),
            (self.max_lon, self.max_lat),
            (self.min_lon, self.max_lat),
        ]
        xy = [self._to_metric.transform(lon, lat) for lon, lat in corners]
        xs = [p[0] for p in xy]
        ys = [p[1] for p in xy]
        self._poly = box(min(xs), min(ys), max(xs), max(ys))
        self._boundary = self._poly.boundary

    @classmethod
    def from_lonlat_bbox(
        cls,
        bbox_lonlat: Tuple[float, float, float, float],
        border_km: float,
        *,
        label: str = "custom_bbox",
    ) -> "BBoxBorderMetric":
        return cls(
            city_key=None,
            border_km=border_km,
            bbox_lonlat=bbox_lonlat,
            label=label,
        )

    def inside_lonlat(self, lon: float, lat: float) -> bool:
        return (
            self.min_lon <= lon <= self.max_lon
            and self.min_lat <= lat <= self.max_lat
        )

    def distance_to_edge_m(self, lon: float, lat: float) -> float:
        x, y = self._to_metric.transform(float(lon), float(lat))
        pt = Point(x, y)
        return float(pt.distance(self._boundary))

    def is_border_location(self, lon: float, lat: float) -> Tuple[bool, float]:
        """Return (is_border, distance_to_bbox_edge_m)."""
        dist = self.distance_to_edge_m(lon, lat)
        if not self.inside_lonlat(lon, lat):
            return False, dist
        return dist <= self.border_m, dist

    @property
    def bbox_lonlat(self) -> Tuple[float, float, float, float]:
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    @property
    def bbox_latlon(self) -> Tuple[float, float, float, float]:
        return (self.min_lat, self.min_lon, self.max_lat, self.max_lon)


def _analyze_imn_user(
    obj: Dict[str, Any], border: BBoxBorderMetric, where: str
) -> Dict[str, Any]:
    uid = _uid_of(obj, where)
    proto = obj.get("location_prototype")
    h_lon, h_lat, h_status = _loc_lonlat(proto, "0")
    w_lon, w_lat, w_status = _loc_lonlat(proto, "1")

    home_border = False
    work_border = False
    home_dist: Optional[float] = None
    work_dist: Optional[float] = None

    if h_status == "ok":
        assert h_lon is not None and h_lat is not None
        home_border, home_dist = border.is_border_location(h_lon, h_lat)
    if w_status == "ok":
        assert w_lon is not None and w_lat is not None
        work_border, work_dist = border.is_border_location(w_lon, w_lat)

    remove = h_status == "ok" and w_status == "ok" and home_border and work_border
    return {
        "uid": uid,
        "home_lon": h_lon,
        "home_lat": h_lat,
        "work_lon": w_lon,
        "work_lat": w_lat,
        "home_status": h_status,
        "work_status": w_status,
        "home_border": home_border,
        "work_border": work_border,
        "home_distance_to_bbox_edge_m": home_dist,
        "work_distance_to_bbox_edge_m": work_dist,
        "remove": remove,
    }


def _empty_filter_counters() -> Dict[str, int]:
    return {
        "total_imn_users": 0,
        "total_poi_users": 0,
        "removed_users": 0,
        "kept_users": 0,
        "kept_poi_users": 0,
        "missing_loc0": 0,
        "missing_loc1": 0,
        "invalid_coordinates": 0,
        "duplicate_imn_uid_rows": 0,
        "duplicate_poi_uid_rows": 0,
    }


def filter_imn_only(
    imn_path: Path, border: BBoxBorderMetric
) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, int]]:
    """Filter an IMN JSONL gzip without requiring a POI file.

    Same remove rule as the row-aligned filter: drop users whose home (loc0)
    and work (loc1) both lie in the border band of ``border``.

    Returns (kept_imn_lines, removed_rows, counters).
    """
    kept_imn: List[str] = []
    removed_rows: List[Dict[str, Any]] = []
    seen_imn: Dict[str, int] = {}
    counters = _empty_filter_counters()

    for imn_i, imn_raw, imn_obj in _iter_jsonl_rows(imn_path):
        imn_uid = _uid_of(imn_obj, f"{imn_path}:{imn_i}")
        prev = seen_imn.get(imn_uid, 0)
        if prev > 0:
            counters["duplicate_imn_uid_rows"] += 1
        seen_imn[imn_uid] = prev + 1
        counters["total_imn_users"] += 1

        info = _analyze_imn_user(imn_obj, border, f"{imn_path}:{imn_i}")
        if info["home_status"] == "missing":
            counters["missing_loc0"] += 1
        if info["work_status"] == "missing":
            counters["missing_loc1"] += 1
        if info["home_status"] == "invalid" or info["work_status"] == "invalid":
            counters["invalid_coordinates"] += 1

        if info["remove"]:
            counters["removed_users"] += 1
            removed_rows.append(
                {
                    "uid": info["uid"],
                    "home_lon": info["home_lon"],
                    "home_lat": info["home_lat"],
                    "work_lon": info["work_lon"],
                    "work_lat": info["work_lat"],
                    "home_border": info["home_border"],
                    "work_border": info["work_border"],
                    "home_distance_to_bbox_edge_m": info[
                        "home_distance_to_bbox_edge_m"
                    ],
                    "work_distance_to_bbox_edge_m": info[
                        "work_distance_to_bbox_edge_m"
                    ],
                }
            )
        else:
            counters["kept_users"] += 1
            kept_imn.append(imn_raw)

    return kept_imn, removed_rows, counters

def _write_jsonl_gz(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for line in lines:
            f.write(line if line.endswith("\n") else line + "\n")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_REPO))
    except ValueError:
        return str(path.resolve())


def _assert_safe_output_paths(
    gps_csv: Path, outputs: List[Tuple[str, Path]]
) -> None:
    """Refuse outputs that collide with --gps-csv or with each other (even with --overwrite)."""
    gps_res = gps_csv.resolve()
    seen: Dict[Path, str] = {}
    for label, path in outputs:
        res = path.resolve()
        if res == gps_res:
            raise SystemExit(
                f"Refusing to use {label}={path} because it resolves to the same "
                f"path as --gps-csv ({gps_csv}). This is blocked even with --overwrite."
            )
        if res in seen:
            raise SystemExit(
                f"Refusing colliding output paths: {label}={path} and "
                f"{seen[res]} resolve to the same location ({res})."
            )
        seen[res] = label


def _count_jsonl_gz(path: Path) -> int:
    n = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _count_raw_users_and_records(gps_csv: Path) -> Tuple[int, int]:
    df = pd.read_csv(gps_csv, usecols=lambda c: c in {"id", "userid"}, low_memory=False)
    n_records = int(len(df))
    if "id" in df.columns:
        return int(df["id"].nunique()), n_records
    if "userid" in df.columns:
        return int(df["userid"].nunique()), n_records
    raise SystemExit(
        f"Cannot count raw users in {gps_csv}: need id or userid column"
    )


def _traj_nonempty(traj_dir: Path) -> bool:
    return traj_dir.is_dir() and any(traj_dir.iterdir())


def _milan_blocking_outputs(
    *,
    full_imn: Path,
    final_imn: Path,
    traj_dir: Path,
    report_dir: Path,
) -> List[str]:
    """Paths that make a default paper run ambiguous if already present."""
    blocking: List[str] = []
    if full_imn.is_file():
        blocking.append(f"full IMN: {full_imn}")
    if final_imn.is_file():
        blocking.append(f"final IMN: {final_imn}")
    if _traj_nonempty(traj_dir):
        blocking.append(f"non-empty traj dir: {traj_dir}")
    timing_path = report_dir / "timing_summary.json"
    if timing_path.is_file():
        blocking.append(f"timing summary: {timing_path}")
    return blocking


def _clear_milan_outputs(
    *,
    full_imn: Path,
    final_imn: Path,
    traj_dir: Path,
    report_dir: Path,
    clear_full_imn: bool,
) -> None:
    """Delete Milan builder outputs so the next run starts from raw GPS."""
    if clear_full_imn and full_imn.is_file():
        print(f"Removing {full_imn}", flush=True)
        full_imn.unlink()
    if final_imn.is_file():
        print(f"Removing {final_imn}", flush=True)
        final_imn.unlink()
    if traj_dir.is_dir() and clear_full_imn:
        print(f"Removing traj dir {traj_dir}", flush=True)
        shutil.rmtree(traj_dir)
    for name in (
        "timing_summary.json",
        "build_summary.json",
        "REPORT.md",
        "removed_border_hw_users.csv",
    ):
        path = report_dir / name
        if path.is_file():
            print(f"Removing {path}", flush=True)
            path.unlink()


def _gps_extent_lonlat(gps_csv: Path) -> Tuple[float, float, float, float]:
    """Return (min_lon, min_lat, max_lon, max_lat) from raw GPS points."""
    peek = pd.read_csv(gps_csv, nrows=0)
    cols = set(peek.columns)
    if {"longitude", "latitude"}.issubset(cols):
        lon_col, lat_col = "longitude", "latitude"
    elif {"lon", "lat"}.issubset(cols):
        lon_col, lat_col = "lon", "lat"
    else:
        raise SystemExit(
            f"Cannot compute GPS extent from {gps_csv}: need "
            f"longitude/latitude or lon/lat columns"
        )
    df = pd.read_csv(gps_csv, usecols=[lon_col, lat_col], low_memory=False)
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    valid = lon.notna() & lat.notna()
    if not valid.any():
        raise SystemExit(f"No valid lon/lat in {gps_csv}")
    min_lon = float(lon[valid].min())
    min_lat = float(lat[valid].min())
    max_lon = float(lon[valid].max())
    max_lat = float(lat[valid].max())
    if not (min_lon < max_lon and min_lat < max_lat):
        raise SystemExit(
            f"Degenerate GPS extent: ({min_lon}, {min_lat}, {max_lon}, {max_lat})"
        )
    return min_lon, min_lat, max_lon, max_lat


def expand_bbox_km_metric(
    bbox_lonlat: Tuple[float, float, float, float],
    buffer_km: float,
) -> Tuple[Tuple[float, float, float, float], int]:
    """Expand a lon/lat bbox by ``buffer_km`` in metric UTM space.

    Returns ((min_lon, min_lat, max_lon, max_lat), epsg).
    """
    if buffer_km < 0:
        raise SystemExit(f"--gps-buffer-km must be >= 0, got {buffer_km}")
    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    epsg = metric_grid_epsg_for_bbox((min_lon, min_lat, max_lon, max_lat))
    to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    corners = [
        (min_lon, min_lat),
        (max_lon, min_lat),
        (max_lon, max_lat),
        (min_lon, max_lat),
    ]
    xy = [to_m.transform(lon, lat) for lon, lat in corners]
    xs = [p[0] for p in xy]
    ys = [p[1] for p in xy]
    buf = float(buffer_km) * 1000.0
    poly = box(min(xs) - buf, min(ys) - buf, max(xs) + buf, max(ys) + buf)
    minx, miny, maxx, maxy = poly.bounds
    ll = [
        to_ll.transform(x, y)
        for x, y in ((minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy))
    ]
    lons = [p[0] for p in ll]
    lats = [p[1] for p in ll]
    fitted = (min(lons), min(lats), max(lons), max(lats))
    return fitted, epsg


def resolve_study_bbox(
    *,
    bbox_mode: str,
    gps_csv: Path,
    city: str,
    gps_buffer_km: float,
) -> Dict[str, Any]:
    """Resolve study bbox for the border filter (never mutates CITY_CONFIGS)."""
    if bbox_mode == "fitted_gps_buffer":
        if not gps_csv.is_file():
            raise SystemExit(
                f"fitted_gps_buffer mode requires GPS CSV to compute extent: {gps_csv}"
            )
        raw = _gps_extent_lonlat(gps_csv)
        fitted, epsg = expand_bbox_km_metric(raw, gps_buffer_km)
        return {
            "bbox_mode": bbox_mode,
            "gps_extent_lonlat": list(raw),
            "gps_buffer_km": float(gps_buffer_km),
            "bbox_lonlat": list(fitted),
            "metric_epsg_for_buffer": int(epsg),
            "city_config_key": None,
            "label": f"fitted_gps_plus_{gps_buffer_km:g}km",
        }
    if bbox_mode == "city_config":
        bbox = city_bbox_lonlat(city)
        return {
            "bbox_mode": bbox_mode,
            "gps_extent_lonlat": None,
            "gps_buffer_km": None,
            "bbox_lonlat": list(bbox),
            "metric_epsg_for_buffer": None,
            "city_config_key": city,
            "label": f"city_config:{city}",
        }
    if bbox_mode == "legacy_15km":
        min_lat, min_lon, max_lat, max_lon = LEGACY_MILAN_BBOX_15KM_LATLON
        bbox = (min_lon, min_lat, max_lon, max_lat)
        return {
            "bbox_mode": bbox_mode,
            "gps_extent_lonlat": None,
            "gps_buffer_km": None,
            "bbox_lonlat": list(bbox),
            "metric_epsg_for_buffer": None,
            "city_config_key": None,
            "label": "legacy_milan_center_plus_15km",
        }
    raise SystemExit(f"Unknown --bbox-mode: {bbox_mode}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gps-csv",
        type=Path,
        default=_REPO / "data" / "Milano2007_ORIGINAL_combined.csv",
    )
    p.add_argument(
        "--full-imn-out",
        type=Path,
        default=_REPO / "data" / "milan_imn_full_unfiltered.json.gz",
    )
    p.add_argument(
        "--traj-dir",
        type=Path,
        default=_REPO / "data" / "milan_trajectories",
    )
    p.add_argument(
        "--final-imn-out",
        type=Path,
        default=_REPO / "data" / "milan_imn.json.gz",
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=_REPO / "reports" / "milan_imn_build",
    )
    p.add_argument(
        "--bbox-mode",
        type=str,
        choices=("city_config", "fitted_gps_buffer", "legacy_15km"),
        default="city_config",
        help=(
            "Study bbox for the border filter. Default: CITY_CONFIGS[milan]. "
            "fitted_gps_buffer recomputes GPS extent + --gps-buffer-km (diagnostic). "
            "legacy_15km reproduces the old oversized bbox."
        ),
    )
    p.add_argument(
        "--gps-buffer-km",
        type=float,
        default=1.0,
        help="Metric buffer around raw GPS extent (fitted_gps_buffer mode only).",
    )
    p.add_argument(
        "--city",
        type=str,
        default="milan",
        help="CITY_CONFIGS key when --bbox-mode city_config (default: milan).",
    )
    p.add_argument(
        "--border-km",
        type=float,
        default=1.5,
        help=(
            "Both home+work border band (km). Default 1.5 for fitted bbox; "
            "use 5.0 with --bbox-mode legacy_15km for the old paper rule."
        ),
    )
    p.add_argument("--temporal-thr", type=int, default=20)
    p.add_argument("--spatial-thr", type=int, default=50)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete existing Milan full/final IMN, traj dir, and report timing "
            "artifacts, then rebuild from raw GPS (required if outputs exist)."
        ),
    )
    p.add_argument(
        "--skip-imn",
        action="store_true",
        help=(
            "Debug only: skip GPS→IMN; reuse existing --full-imn-out. "
            "Writes timing_valid_for_paper=false (not for paper benchmarks)."
        ),
    )
    args = p.parse_args()

    gps_csv = args.gps_csv.resolve()
    full_imn = args.full_imn_out.resolve()
    traj_dir = args.traj_dir.resolve()
    final_imn = args.final_imn_out.resolve()
    report_dir = args.report_dir.resolve()

    _assert_safe_output_paths(
        gps_csv,
        [
            ("--full-imn-out", full_imn),
            ("--traj-dir", traj_dir),
            ("--final-imn-out", final_imn),
            ("--report-dir", report_dir),
        ],
    )

    # Hard guard: never clobber the historical 5 km paper file unless requested.
    legacy_paper = (
        _REPO / "data" / "milano_2007_full_imns_no_border_hw_5km.json.gz"
    ).resolve()
    if final_imn == legacy_paper and not args.overwrite:
        raise SystemExit(
            f"Refusing to write the legacy paper final IMN without --overwrite:\n"
            f"  {legacy_paper}\n"
            f"Default corrected output is data/milan_imn.json.gz"
        )

    if not gps_csv.is_file() and not args.skip_imn:
        raise SystemExit(f"GPS CSV not found: {gps_csv}")
    if args.bbox_mode == "fitted_gps_buffer" and not gps_csv.is_file():
        raise SystemExit(
            f"fitted_gps_buffer requires GPS CSV even with --skip-imn: {gps_csv}"
        )

    blocking = _milan_blocking_outputs(
        full_imn=full_imn,
        final_imn=final_imn,
        traj_dir=traj_dir,
        report_dir=report_dir,
    )
    if args.skip_imn:
        if not full_imn.is_file():
            raise SystemExit(f"--skip-imn requires existing full IMN: {full_imn}")
        # May replace final/report; never delete the reused full IMN / traj.
        if args.overwrite:
            _clear_milan_outputs(
                full_imn=full_imn,
                final_imn=final_imn,
                traj_dir=traj_dir,
                report_dir=report_dir,
                clear_full_imn=False,
            )
        else:
            skip_blocking = [
                b
                for b in blocking
                if not b.startswith("full IMN:") and not b.startswith("non-empty traj")
            ]
            if skip_blocking:
                raise SystemExit(
                    "Existing Milan outputs would make --skip-imn timing ambiguous.\n"
                    + "\n".join(f"  - {b}" for b in skip_blocking)
                    + "\nPass --overwrite (with --skip-imn) to replace final/report only."
                )
    elif blocking:
        if not args.overwrite:
            raise SystemExit(
                "Refusing to run: existing Milan outputs would make IMN timing "
                "ambiguous (no implicit resume).\n"
                + "\n".join(f"  - {b}" for b in blocking)
                + "\nPass --overwrite to delete these and rebuild from raw GPS, "
                "or move them aside."
            )
        print("=== --overwrite: clearing Milan outputs before clean rebuild ===", flush=True)
        _clear_milan_outputs(
            full_imn=full_imn,
            final_imn=final_imn,
            traj_dir=traj_dir,
            report_dir=report_dir,
            clear_full_imn=True,
        )

    imn_build_reused = bool(args.skip_imn)
    timing_valid_for_paper = not imn_build_reused

    t_total0 = time.perf_counter()
    timing_s: Dict[str, Optional[float]] = {
        "load_raw": None,
        "selection_or_filter": None,
        "imn_build": None,
        "post_filter": None,
        "write_outputs": None,
        "total": None,
    }

    print("=== Milan public IMN preparation (no POI) ===", flush=True)
    print(
        f"  bbox_mode={args.bbox_mode} border_km={args.border_km} "
        f"gps_buffer_km={args.gps_buffer_km}",
        flush=True,
    )
    print(
        f"  imn_build_reused={imn_build_reused} "
        f"timing_valid_for_paper={timing_valid_for_paper}",
        flush=True,
    )

    raw_users: Optional[int] = None
    raw_records: Optional[int] = None
    t0 = time.perf_counter()
    if gps_csv.is_file():
        print(f"Counting raw users in {gps_csv} ...", flush=True)
        raw_users, raw_records = _count_raw_users_and_records(gps_csv)
        print(f"  raw_users={raw_users} raw_records={raw_records}", flush=True)
    timing_s["load_raw"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    study = resolve_study_bbox(
        bbox_mode=args.bbox_mode,
        gps_csv=gps_csv,
        city=args.city,
        gps_buffer_km=args.gps_buffer_km,
    )
    bbox_ll = tuple(study["bbox_lonlat"])
    timing_s["selection_or_filter"] = time.perf_counter() - t0
    print(
        f"  study bbox lon/lat ({study['label']}): "
        f"({bbox_ll[0]:.6f}, {bbox_ll[1]:.6f})–"
        f"({bbox_ll[2]:.6f}, {bbox_ll[3]:.6f})",
        flush=True,
    )
    if study["gps_extent_lonlat"] is not None:
        raw_ll = study["gps_extent_lonlat"]
        print(
            f"  raw GPS extent lon/lat: "
            f"({raw_ll[0]:.6f}, {raw_ll[1]:.6f})–"
            f"({raw_ll[2]:.6f}, {raw_ll[3]:.6f})",
            flush=True,
        )

    built_imn = False
    t0 = time.perf_counter()
    if args.skip_imn:
        print(f"Skipping IMN build; reusing {full_imn}", flush=True)
        timing_s["imn_build"] = 0.0
    else:
        print("=== 1) GPS → IMN (Milan builder) ===", flush=True)
        generate_imns_from_milan(
            gps_file=str(gps_csv),
            output_imns=str(full_imn),
            trajectories_dir=str(traj_dir),
            temporal_thr=args.temporal_thr,
            spatial_thr=args.spatial_thr,
        )
        built_imn = True
        timing_s["imn_build"] = time.perf_counter() - t0

    if not full_imn.is_file():
        raise SystemExit(f"Missing full IMN after build step: {full_imn}")

    n_before = _count_jsonl_gz(full_imn)
    print(f"Full IMN users (before border filter): {n_before}", flush=True)

    print("=== 2) Border home/work filter (IMN-only) ===", flush=True)
    t0 = time.perf_counter()
    if args.bbox_mode == "city_config":
        border = BBoxBorderMetric(args.city, args.border_km)
    else:
        border = BBoxBorderMetric.from_lonlat_bbox(
            bbox_ll,  # type: ignore[arg-type]
            args.border_km,
            label=str(study["label"]),
        )

    print(
        f"  label={border.city_key} border_km={args.border_km} epsg={border.epsg}\n"
        f"  filter bbox lon/lat: ({border.min_lon:.6f}, {border.min_lat:.6f})–"
        f"({border.max_lon:.6f}, {border.max_lat:.6f})",
        flush=True,
    )
    try:
        kept_lines, removed_rows, counters = filter_imn_only(full_imn, border)
    except FilterError as exc:
        raise SystemExit(f"Border filter failed: {exc}") from exc
    timing_s["post_filter"] = time.perf_counter() - t0

    n_final = int(counters["kept_users"])
    print(
        f"  final users after border filter: {n_final} "
        f"(removed={int(counters['removed_users'])})",
        flush=True,
    )

    # Write final outputs only after the full in-process pipeline succeeded.
    t0 = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl_gz(final_imn, kept_lines)
    n_final_file = _count_jsonl_gz(final_imn)
    if n_final_file != n_final:
        raise SystemExit(
            f"Final IMN count mismatch: file={n_final_file} kept={n_final}"
        )

    removed_df = pd.DataFrame(removed_rows)
    removed_path = report_dir / "removed_border_hw_users.csv"
    removed_df.to_csv(removed_path, index=False)

    summary: Dict[str, Any] = {
        "gps_csv": _rel(gps_csv),
        "raw_users": raw_users,
        "imn_built_this_run": built_imn,
        "imn_build_reused": imn_build_reused,
        "timing_valid_for_paper": timing_valid_for_paper,
        "full_imn": _rel(full_imn),
        "traj_dir": _rel(traj_dir),
        "n_imn_users_before_border_filter": int(n_before),
        "n_removed_border_home_work": int(counters["removed_users"]),
        "n_final_users": int(n_final),
        "final_imn": _rel(final_imn),
        "bbox_mode": study["bbox_mode"],
        "gps_extent_lonlat": study["gps_extent_lonlat"],
        "gps_buffer_km": study["gps_buffer_km"],
        "fitted_or_study_bbox_lonlat": study["bbox_lonlat"],
        "city_config_key": study["city_config_key"],
        "border_km": float(args.border_km),
        "metric_epsg": int(border.epsg),
        "temporal_thr_min": int(args.temporal_thr),
        "spatial_thr_m": int(args.spatial_thr),
        "poi_enrichment": False,
        "filter_mode": "imn_only",
        "missing_loc0": int(counters["missing_loc0"]),
        "missing_loc1": int(counters["missing_loc1"]),
        "invalid_coordinates": int(counters["invalid_coordinates"]),
        "duplicate_imn_uid_rows": int(counters["duplicate_imn_uid_rows"]),
    }
    (report_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    timing_s["write_outputs"] = time.perf_counter() - t0
    timing_s["total"] = time.perf_counter() - t_total0
    timing_path = write_timing_summary(
        report_dir,
        city="milan",
        script="scripts/build_imn_milan_no_border_hw.py",
        input_files={"gps_csv": _rel(gps_csv)},
        output_files={
            "full_imn": _rel(full_imn),
            "final_imn": _rel(final_imn),
            "traj_dir": _rel(traj_dir),
            "report_dir": _rel(report_dir),
        },
        counts={
            "raw_users": raw_users,
            "raw_records": raw_records,
            "selected_users": None,
            "imn_users_before_filter": int(n_before),
            "final_imn_users": int(n_final),
            "failed_imn_users": None,
            "removed_border_home_work": int(counters["removed_users"]),
        },
        timing_s={k: (None if v is None else round(float(v), 3)) for k, v in timing_s.items()},
        imn_build_reused=imn_build_reused,
        timing_valid_for_paper=timing_valid_for_paper,
        extra={
            "imn_built_this_run": built_imn,
            "bbox_mode": study["bbox_mode"],
            "border_km": float(args.border_km),
            "note": (
                "Paper-valid only when imn_build_reused=false and "
                "timing_valid_for_paper=true (full GPS→IMN in this process). "
                "imn_build = GPS→IMN; post_filter = border H/W filter; "
                "POI/labelling is separate via add_poi_to_imns.py --timing-json"
            ),
        },
    )

    bbox = study["bbox_lonlat"]
    lines = [
        "# Milan public IMN preparation (CITY_CONFIGS bbox border H/W, no POI)",
        "",
        "## Inputs",
        f"- GPS: `{summary['gps_csv']}`",
        f"- Raw users: **{raw_users if raw_users is not None else 'n/a'}**",
        f"- Stay segmentation: temporal_thr={args.temporal_thr} min, "
        f"spatial_thr={args.spatial_thr} m",
        "",
        "## IMN construction",
        f"- Full IMN: `{summary['full_imn']}`",
        f"- Trajectories: `{summary['traj_dir']}`",
        f"- Users with built IMNs (before border filter): **{n_before}**",
        f"- Built this run: **{built_imn}**",
        f"- imn_build_reused: **{imn_build_reused}**",
        f"- timing_valid_for_paper: **{timing_valid_for_paper}**",
        "",
        "## Study bbox",
        f"- Mode: `{args.bbox_mode}`",
    ]
    if study["gps_extent_lonlat"] is not None:
        g = study["gps_extent_lonlat"]
        lines.append(
            f"- Raw GPS extent lon/lat: `{g[0]},{g[1]},{g[2]},{g[3]}`"
        )
        lines.append(f"- Metric buffer: **{args.gps_buffer_km:g} km**")
    lines += [
        f"- Fitted/study bbox lon/lat: `{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}`",
        f"- CITY_CONFIGS key for filter: "
        f"**{args.city if args.bbox_mode == 'city_config' else 'n/a (' + args.bbox_mode + ')'}**",
        "",
        "## Border home/work filter (IMN-only)",
        f"- Border band: **{args.border_km:g} km** (both home and work)",
        f"- Removed (home+work both in border band): **{counters['removed_users']}**",
        f"- Final users: **{n_final}**",
        f"- Final IMN: `{summary['final_imn']}`",
        f"- Removed list: `{_rel(removed_path)}`",
        "",
        "## Timing",
        f"- Structured stages: `{_rel(timing_path)}`",
        f"- Total wall: **{timing_s['total']:.1f}s**",
        f"- timing_valid_for_paper: **{timing_valid_for_paper}**",
        f"- imn_build_reused: **{imn_build_reused}**",
        "",
        "## Notes",
        "- Default paper path: clean raw GPS → IMN → border filter (no implicit resume).",
        "- Default paper path uses CITY_CONFIGS[\"milan\"] + 1.5 km both-H/W border.",
        "- POI enrichment was **not** run by this script.",
        "- Filter uses in-builder `filter_imn_only` (no POI row-alignment requirement).",
        "- Diagnostic: `--bbox-mode fitted_gps_buffer` recomputes GPS+buffer.",
        "- Legacy oversized-bbox paper rule: "
        "`--bbox-mode legacy_15km --border-km 5.0` "
        "(historical file kept on disk; not the default).",
        "- Afterwards use `add_poi_to_imns.py --timing-json` → "
        "`data/milan_imn_poi.json.gz` (IMN labelling / POI stage).",
    ]
    report_md = report_dir / "REPORT.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"Done. raw={raw_users} → IMN={n_before} → "
        f"removed_border={counters['removed_users']} → final={n_final}",
        flush=True,
    )
    print(f"Wrote {final_imn}", flush=True)
    print(f"Wrote {report_md}", flush=True)
    print(f"Wrote {timing_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
