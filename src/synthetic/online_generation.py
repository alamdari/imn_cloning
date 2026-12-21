"""
Online-phase generation from offline source-model artifacts (paper Online I–IV).

Loads labeled IMNs, daily stays, and per-user + population duration/transition
models produced by ``src.synthetic.offline_model``. Does not recompute those
source-side temporal models. Missing required offline artifacts fail loudly.

Prepares target spatial resources with production code, then maps / reshapes /
assigns / routes using existing pipeline helpers. Default mapping strategy is
``samp_all_k90``.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.config.cities import (
    CITY_CONFIGS,
    city_bbox_lonlat,
    list_city_keys,
    study_bbox_city_key,
)
from src.io.paths import PathsConfig
from src.population.utils import generate_cumulative_map
from src.spatial.mapping_context import build_mapping_context
from src.spatial.resources import ensure_spatial_resources, resolve_city_timezone
from src.synthetic.offline_model import (
    LABELED_IMNS_FILENAME,
    METADATA_FILENAME,
    POPULATION_DURATION_FILENAME,
    POPULATION_TRANSITION_FILENAME,
    TIMELINES_FILENAME,
    TIMELINES_SCHEMA_VERSION,
    USER_DURATION_FILENAME,
    USER_TRANSITION_FILENAME,
    load_offline_metadata,
    materialize_stays_by_day,
    parse_start_date,
)
from src.synthetic.pipeline import (
    _generate_user_trajectories,
    _map_user_locations,
    _mark,
    _tick,
    _write_user_stage_timings,
)
from src.synthetic.stays import Stay
from src.synthetic.timelines import prepare_day_data

PathLike = Union[str, Path]

COMBINED_TRAJECTORIES_FILENAME = "synthetic_trajectories.csv"
PER_USER_TRAJECTORIES_DIRNAME = "synthetic_trajectories"
MAPPINGS_FILENAME = "transferred_imn_mappings.json.gz"
RUN_METADATA_FILENAME = "metadata.json"
TIMINGS_FILENAME = "pipeline_phase_timings.json"
# Alias written alongside TIMINGS_FILENAME for experiment-runner compatibility.
EXPERIMENT_TIMINGS_FILENAME = "pipeline_phases.json"

TRAJECTORY_OUTPUT_COMBINED = "combined"
TRAJECTORY_OUTPUT_PER_USER = "per_user"
TRAJECTORY_OUTPUT_MODES = (TRAJECTORY_OUTPUT_COMBINED, TRAJECTORY_OUTPUT_PER_USER)
# Matches IMN builders: no user_id column inside per-user files.
PER_USER_TRAJECTORY_COLUMNS = ("trajectory_id", "lat", "lon", "time", "day_date")

REQUIRED_OFFLINE_ARTIFACTS = (
    LABELED_IMNS_FILENAME,
    TIMELINES_FILENAME,
    USER_DURATION_FILENAME,
    USER_TRANSITION_FILENAME,
    POPULATION_TRANSITION_FILENAME,
    POPULATION_DURATION_FILENAME,
    METADATA_FILENAME,
)


def _as_path(path: PathLike) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    rows: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL in {path} line {line_n}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object in {path} line {line_n}")
            rows.append(row)
    return rows


def resolve_source_timezone(
    offline_metadata: Mapping[str, Any],
    *,
    source_city: Optional[str] = None,
    target_city: Optional[str] = None,
):
    """
    Prefer the timezone saved in offline metadata.

    Falls back to CITY_CONFIGS only when metadata has no timezone, using
    ``source_city``, then ``area_name``, then ``target_city``.
    """
    tz_name = offline_metadata.get("timezone")
    if tz_name:
        import pytz

        return pytz.timezone(str(tz_name))

    for key in (source_city, offline_metadata.get("area_name"), target_city):
        if key and key in CITY_CONFIGS:
            return resolve_city_timezone(str(key))

    raise ValueError(
        "Cannot resolve source timezone: offline metadata has no 'timezone', and "
        f"no CITY_CONFIGS entry for source_city={source_city!r}, "
        f"area_name={offline_metadata.get('area_name')!r}, target_city={target_city!r}."
    )


def validate_target_bbox(
    target_city: str,
    target_bbox: Sequence[float],
    *,
    tol: float = 1e-6,
) -> List[float]:
    """
    Require an explicit target bbox and verify it matches the study bbox.

    ``target_bbox`` format: ``[min_lon, min_lat, max_lon, max_lat]``.
    Production spatial caches are keyed by city study bbox; a mismatch fails loudly.
    Public label ``shenzhen`` (and legacy ``shenzhen20km``) validates against the
    active ``CITY_CONFIGS["shenzhen"]`` study bbox.
    """
    if study_bbox_city_key(target_city) not in CITY_CONFIGS and target_city not in CITY_CONFIGS:
        raise ValueError(
            f"Unknown target_city={target_city!r}. Available: {list_city_keys()}"
        )
    try:
        parts = [float(v) for v in target_bbox]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "target_bbox must be four numbers: min_lon,min_lat,max_lon,max_lat"
        ) from exc
    if len(parts) != 4:
        raise ValueError(
            "target_bbox must be four numbers: min_lon,min_lat,max_lon,max_lat"
        )
    min_lon, min_lat, max_lon, max_lat = parts
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError("target_bbox requires min_lon < max_lon and min_lat < max_lat")

    bbox_key = study_bbox_city_key(target_city)
    expected = list(city_bbox_lonlat(bbox_key))
    if any(abs(a - b) > tol for a, b in zip(parts, expected)):
        raise ValueError(
            f"target_bbox {parts} does not match CITY_CONFIGS[{bbox_key!r}] "
            f"lon/lat bbox {expected} (study bbox for target_city={target_city!r}). "
            "Production spatial resources use the city study bbox; fix the "
            "notebook bbox or update CITY_CONFIGS."
        )
    return parts


def load_labeled_imns(path: PathLike) -> Dict[Any, Dict[str, Any]]:
    """Load labeled IMNs into the production enriched-IMN dict shape."""
    out: Dict[Any, Dict[str, Any]] = {}
    for row in _read_jsonl_gz(_as_path(path)):
        if "uid" not in row:
            raise ValueError(f"labeled IMN row missing uid in {path}")
        uid = row["uid"]
        if uid in out:
            raise ValueError(f"Duplicate uid={uid!r} in labeled IMNs ({path})")
        for req in ("locations", "trips", "home", "work"):
            if req not in row:
                raise ValueError(f"uid={uid!r} labeled IMN missing field {req!r}")
        locations = {}
        for loc_id, loc in row["locations"].items():
            if "activity_label" not in loc or "coordinates" not in loc:
                raise ValueError(
                    f"uid={uid!r} location {loc_id!r} missing coordinates/activity_label"
                )
            locations[str(loc_id)] = {
                "coordinates": list(loc["coordinates"]),
                "frequency": float(loc.get("frequency", 0.0)),
                "activity_label": str(loc["activity_label"]),
            }
        trips = []
        for t in row["trips"]:
            if not isinstance(t, (list, tuple)) or len(t) != 4:
                raise ValueError(f"uid={uid!r} has malformed trip {t!r}")
            trips.append((str(t[0]), str(t[1]), int(t[2]), int(t[3])))
        out[uid] = {
            "locations": locations,
            "trips": trips,
            "home": str(row["home"]),
            "work": str(row["work"]),
        }
    if not out:
        raise ValueError(f"No labeled IMNs loaded from {path}")
    return out


def load_timelines(path: PathLike) -> Dict[Any, List[Dict[str, Any]]]:
    """Load date-free timeline rows: uid -> list of {day_offset, stays}."""
    out: Dict[Any, List[Dict[str, Any]]] = {}
    for row in _read_jsonl_gz(_as_path(path)):
        if "uid" not in row or "days" not in row:
            raise ValueError(f"timelines row missing uid/days in {path}")
        uid = row["uid"]
        if uid in out:
            raise ValueError(f"Duplicate uid={uid!r} in timelines ({path})")
        days = row["days"]
        if not isinstance(days, list) or not days:
            raise ValueError(f"uid={uid!r} has empty/invalid days in {path}")
        normalized: List[Dict[str, Any]] = []
        seen_offsets = set()
        for day in days:
            if not isinstance(day, dict) or "day_offset" not in day or "stays" not in day:
                raise ValueError(f"uid={uid!r} has malformed day entry in {path}")
            offset = int(day["day_offset"])
            if offset in seen_offsets:
                raise ValueError(f"uid={uid!r} duplicate day_offset={offset} in {path}")
            seen_offsets.add(offset)
            stays_in = day["stays"]
            if not isinstance(stays_in, list) or not stays_in:
                raise ValueError(
                    f"uid={uid!r} day_offset={offset} has empty stays in {path}"
                )
            stay_rows: List[Dict[str, Any]] = []
            for s in stays_in:
                for req in ("location_id", "activity_label", "start_s", "end_s"):
                    if req not in s:
                        raise ValueError(
                            f"uid={uid!r} day_offset={offset} stay missing {req!r}"
                        )
                start_s = int(s["start_s"])
                end_s = int(s["end_s"])
                if end_s < start_s:
                    raise ValueError(
                        f"uid={uid!r} day_offset={offset} has end_s < start_s"
                    )
                stay_rows.append(
                    {
                        "location_id": s["location_id"],
                        "activity_label": str(s["activity_label"]),
                        "start_s": start_s,
                        "end_s": end_s,
                        "duration_s": int(s.get("duration_s", end_s - start_s)),
                    }
                )
            normalized.append({"day_offset": offset, "stays": stay_rows})
        normalized.sort(key=lambda d: d["day_offset"])
        out[uid] = normalized
    if not out:
        raise ValueError(f"No timelines loaded from {path}")
    return out


def load_user_duration_distributions(
    path: PathLike,
) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    raw = _read_json(_as_path(path))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Empty/invalid user duration distributions in {path}")
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for uid, acts in raw.items():
        if not isinstance(acts, dict):
            raise ValueError(f"uid={uid!r} duration entry must be an object")
        converted: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for act, hb in acts.items():
            if not isinstance(hb, dict) or "hist" not in hb or "bins" not in hb:
                raise ValueError(
                    f"uid={uid!r} activity={act!r} missing hist/bins in {path}"
                )
            hist = np.asarray(hb["hist"], dtype=float)
            bins = np.asarray(hb["bins"], dtype=float)
            if hist.ndim != 1 or bins.ndim != 1 or len(bins) != len(hist) + 1:
                raise ValueError(
                    f"uid={uid!r} activity={act!r} has inconsistent hist/bins shapes"
                )
            converted[str(act)] = (hist, bins)
        out[str(uid)] = converted
    return out


def load_user_transition_distributions(
    path: PathLike,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    raw = _read_json(_as_path(path))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Empty/invalid user transition distributions in {path}")
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for uid, transitions in raw.items():
        if not isinstance(transitions, dict):
            raise ValueError(f"uid={uid!r} transition entry must be an object")
        out[str(uid)] = {
            str(src): {str(dst): float(p) for dst, p in dsts.items()}
            for src, dsts in transitions.items()
        }
    return out


def load_population_transition_distribution(
    path: PathLike,
) -> Dict[str, Dict[str, float]]:
    raw = _read_json(_as_path(path))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Empty/invalid population transition distribution in {path}")
    return {
        str(src): {str(dst): float(p) for dst, p in dsts.items()}
        for src, dsts in raw.items()
    }


def load_population_duration_distribution(
    path: PathLike,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    raw = _read_json(_as_path(path))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Empty/invalid population duration distribution in {path}")
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for act, hb in raw.items():
        if not isinstance(hb, dict) or "hist" not in hb or "bins" not in hb:
            raise ValueError(f"activity={act!r} missing hist/bins in {path}")
        hist = np.asarray(hb["hist"], dtype=float)
        bins = np.asarray(hb["bins"], dtype=float)
        if hist.ndim != 1 or bins.ndim != 1 or len(bins) != len(hist) + 1:
            raise ValueError(
                f"activity={act!r} has inconsistent hist/bins shapes in {path}"
            )
        out[str(act)] = (hist, bins)
    return out


def per_user_trajectory_filename(user_id: Any, target_city: str) -> str:
    """Filename expected by IMN builders: ``user_{uid}_{target_city}_trajectory.csv``."""
    return f"user_{user_id}_{target_city}_trajectory.csv"


def per_user_trajectory_path(
    results_dir: PathLike, user_id: Any, target_city: str
) -> Path:
    return (
        _as_path(results_dir)
        / PER_USER_TRAJECTORIES_DIRNAME
        / per_user_trajectory_filename(user_id, target_city)
    )


_PER_USER_TRAJECTORY_ROW_RE = re.compile(
    r"^[0-9]+,-?[0-9]+(?:\.[0-9]+)?,-?[0-9]+(?:\.[0-9]+)?,[0-9]+,[0-9]{4}-[0-9]{2}-[0-9]{2}$"
)


def _validate_per_user_trajectory_csv(path: Path) -> None:
    """Reject bit-flipped / malformed per-user trajectory CSVs after write."""
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ValueError(f"null bytes in trajectory CSV: {path}")
    text = raw.decode("utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "trajectory_id,lat,lon,time,day_date":
        raise ValueError(f"bad trajectory CSV header in {path}: {lines[:1]!r}")
    for i, line in enumerate(lines[1:], start=2):
        if not line:
            continue
        if not _PER_USER_TRAJECTORY_ROW_RE.match(line):
            raise ValueError(
                f"malformed trajectory row {i} in {path}: {line[:180]!r}"
            )


def _atomic_write_validated_trajectory_csv(
    df: pd.DataFrame, path: Path, *, retries: int = 3
) -> None:
    """Write per-user CSV via temp+fsync+replace, then read-back validate."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{attempt}")
        try:
            df.to_csv(tmp, index=False)
            with tmp.open("rb+") as fh:
                fh.flush()
                os.fsync(fh.fileno())
            _validate_per_user_trajectory_csv(tmp)
            os.replace(tmp, path)
            _validate_per_user_trajectory_csv(path)
            return
        except Exception as exc:
            last_err = exc
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            print(
                f"  ⚠ trajectory write attempt {attempt}/{retries} "
                f"failed for {path.name}: {exc}"
            )
    raise RuntimeError(
        f"failed atomic validated trajectory write for {path}: {last_err}"
    )


def write_trajectory_outputs(
    traj_frames: Sequence[pd.DataFrame],
    *,
    run_dir: PathLike,
    target_city: str,
    trajectory_output_mode: str,
) -> Dict[str, Any]:
    """Write combined and/or per-user trajectory CSVs under ``run_dir``.

    ``per_user`` mode writes IMN-builder layout::
        synthetic_trajectories/user_{uid}_{target_city}_trajectory.csv
    with columns ``trajectory_id,lat,lon,time,day_date`` (no ``user_id`` column).

    ``combined`` mode writes a single ``synthetic_trajectories.csv`` with ``user_id``.
    """
    mode = str(trajectory_output_mode or TRAJECTORY_OUTPUT_COMBINED).strip().lower()
    if mode not in TRAJECTORY_OUTPUT_MODES:
        raise ValueError(
            f"trajectory_output_mode must be one of {TRAJECTORY_OUTPUT_MODES}, got {mode!r}"
        )
    if not traj_frames:
        raise ValueError("write_trajectory_outputs requires at least one trajectory frame")

    root = _as_path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(list(traj_frames), ignore_index=True)
    if "user_id" not in combined.columns:
        raise ValueError("trajectory frames must include a user_id column")

    out: Dict[str, Any] = {
        "trajectory_output_mode": mode,
        "n_users": int(combined["user_id"].nunique()),
        "n_gps_points": int(len(combined)),
        "day_dates": sorted({str(d) for d in combined["day_date"].unique().tolist()}),
        "combined_path": None,
        "per_user_dir": None,
        "per_user_paths": [],
    }

    if mode == TRAJECTORY_OUTPUT_COMBINED:
        traj_path = root / COMBINED_TRAJECTORIES_FILENAME
        combined.to_csv(traj_path, index=False)
        out["combined_path"] = traj_path
        return out

    # per_user
    traj_dir = root / PER_USER_TRAJECTORIES_DIRNAME
    traj_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for uid, grp in combined.groupby("user_id", sort=False):
        path = traj_dir / per_user_trajectory_filename(uid, target_city)
        missing_cols = [c for c in PER_USER_TRAJECTORY_COLUMNS if c not in grp.columns]
        if missing_cols:
            raise ValueError(
                f"trajectory frame for user_id={uid!r} missing columns {missing_cols}"
            )
        _atomic_write_validated_trajectory_csv(
            grp.loc[:, list(PER_USER_TRAJECTORY_COLUMNS)], path
        )
        paths.append(path)
    out["per_user_dir"] = traj_dir
    out["per_user_paths"] = paths
    return out


def validate_offline_model_artifacts(
    offline_model_dir: PathLike,
    *,
    num_users: Optional[int] = None,
) -> Dict[str, Any]:
    """Lightweight preflight: required files exist and metadata user counts look usable.

    Does not load full labeled IMNs / stays (those are validated on generate).
    """
    model_dir = _as_path(offline_model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Offline model directory not found: {model_dir}")
    missing = [name for name in REQUIRED_OFFLINE_ARTIFACTS if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Required offline artifact(s) missing under {model_dir}: {missing}. "
            "Rebuild with scripts/build_offline_source_model.py."
        )
    meta = load_offline_metadata(model_dir)
    n_labeled = meta.get("n_labeled_imns")
    n_timelines = meta.get("n_users_with_timelines")
    try:
        n_labeled_i = int(n_labeled) if n_labeled is not None else None
    except (TypeError, ValueError):
        n_labeled_i = None
    try:
        n_timelines_i = int(n_timelines) if n_timelines is not None else None
    except (TypeError, ValueError):
        n_timelines_i = None
    if n_labeled_i is None or n_labeled_i <= 0:
        raise ValueError(
            f"Offline model {model_dir} metadata.n_labeled_imns invalid: {n_labeled!r}"
        )
    if n_timelines_i is None or n_timelines_i <= 0:
        raise ValueError(
            f"Offline model {model_dir} metadata.n_users_with_timelines invalid: "
            f"{n_timelines!r}"
        )
    if num_users is not None:
        if int(num_users) <= 0:
            raise ValueError(f"num_users must be positive, got {num_users}")
        pool = min(n_labeled_i, n_timelines_i)
        if int(num_users) > pool:
            raise ValueError(
                f"Requested num_users={num_users}, but offline model {model_dir} "
                f"only has n_labeled_imns={n_labeled_i}, "
                f"n_users_with_timelines={n_timelines_i}"
            )
    return {
        "model_dir": str(model_dir.resolve()),
        "area_name": meta.get("area_name"),
        "timezone": meta.get("timezone"),
        "n_labeled_imns": n_labeled_i,
        "n_users_with_timelines": n_timelines_i,
        "n_selected_users": meta.get("n_selected_users"),
        "artifacts_present": list(REQUIRED_OFFLINE_ARTIFACTS),
        "metadata": meta,
    }


def load_offline_model_bundle(offline_model_dir: PathLike) -> Dict[str, Any]:
    """Load all offline artifacts required for online generation.

    Required files (no backward-compatible fallbacks):
      labeled_imns.json.gz
      timelines.json.gz
      user_duration_distributions.json
      user_transition_distributions.json
      population_transition_distribution.json
      population_duration_distribution.json
      metadata.json

    Timelines are date-free. Callers must pass an explicit ``start_date`` to
    ``materialize_stays_by_day`` / ``generate_from_offline_model`` before
    temporal scheduling. Labeled IMN trip timestamps are loaded for location
    structure only and must not drive day/time placement.
    """
    model_dir = _as_path(offline_model_dir)
    # Fail with the same preflight checks before heavy loads.
    validate_offline_model_artifacts(model_dir)

    meta = load_offline_metadata(model_dir)
    schema_ver = meta.get("timelines_schema_version")
    if schema_ver is None:
        raise ValueError(
            f"Offline model {model_dir} metadata is missing timelines_schema_version; "
            "rebuild with the current offline builder (date-free timelines)."
        )
    if int(schema_ver) != int(TIMELINES_SCHEMA_VERSION):
        raise ValueError(
            f"Unsupported timelines_schema_version={schema_ver!r} in {model_dir} "
            f"(expected {TIMELINES_SCHEMA_VERSION})"
        )

    labeled = load_labeled_imns(model_dir / LABELED_IMNS_FILENAME)
    timelines = load_timelines(model_dir / TIMELINES_FILENAME)
    durations = load_user_duration_distributions(model_dir / USER_DURATION_FILENAME)
    transitions = load_user_transition_distributions(model_dir / USER_TRANSITION_FILENAME)
    population = load_population_transition_distribution(
        model_dir / POPULATION_TRANSITION_FILENAME
    )
    population_durations = load_population_duration_distribution(
        model_dir / POPULATION_DURATION_FILENAME
    )

    labeled_uids = set(labeled)
    timeline_uids = set(timelines)
    if labeled_uids != timeline_uids:
        raise ValueError(
            "Offline artifact uid mismatch between labeled_imns and timelines: "
            f"only_labeled={sorted(labeled_uids - timeline_uids)[:10]}, "
            f"only_timelines={sorted(timeline_uids - labeled_uids)[:10]}"
        )
    for uid in labeled_uids:
        uid_key = str(uid)
        if uid_key not in durations:
            raise ValueError(f"uid={uid!r} missing from user_duration_distributions")
        if uid_key not in transitions:
            raise ValueError(f"uid={uid!r} missing from user_transition_distributions")

    return {
        "model_dir": model_dir,
        "metadata": meta,
        "labeled_imns": labeled,
        "timelines": timelines,
        "user_duration_probs": durations,
        "user_transition_probs": transitions,
        "population_transition_probs": population,
        "population_duration_probs": population_durations,
    }


def select_generation_users(
    available_uids: Sequence[Any],
    num_users: Optional[int],
    seed: int,
) -> List[Any]:
    """Sample users like production: sorted population, preserve sample order."""
    uids = sorted(available_uids)
    if not uids:
        raise ValueError("No users available in offline model")
    if num_users is None:
        return uids
    if num_users <= 0:
        raise ValueError(f"num_users must be positive, got {num_users}")
    if num_users > len(uids):
        raise ValueError(
            f"Requested num_users={num_users}, but only {len(uids)} offline users exist"
        )
    return random.Random(seed).sample(uids, num_users)


def prepare_temporal_from_offline(
    uid: Any,
    enriched: Mapping[str, Any],
    stays_by_day: Dict[date, List[Stay]],
    duration_probs: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    transition_probs: Mapping[str, Mapping[str, float]],
    population_transition_probs: Mapping[str, Mapping[str, float]],
    spatial_randomness: float,
    source_tz: Any,
    population_duration_probs: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], Dict[date, List[Stay]], Dict]:
    """Build the production (enriched, stays_by_day, day_data) tuple from offline artifacts."""
    if not stays_by_day:
        raise ValueError(f"uid={uid!r} has empty stays_by_day")
    day_data = prepare_day_data(
        stays_by_day,
        dict(duration_probs),
        dict(transition_probs),
        spatial_randomness,
        source_tz,
        population_transition_probs=dict(population_transition_probs),
        population_duration_probs=(
            dict(population_duration_probs) if population_duration_probs is not None else None
        ),
        include_timeline_fields=False,
    )
    return dict(enriched), stays_by_day, day_data


def _write_jsonl_gz(records: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def generate_from_offline_model(
    offline_model_dir: PathLike,
    target_city: str,
    target_bbox: Sequence[float],
    output_dir: PathLike,
    *,
    start_date: Union[str, date],
    num_users: Optional[int] = None,
    seed: int = 42,
    spatial_randomness: float = 0.0,
    population_mix: float = 0.5,
    data_dir: PathLike = "data_new/spatial",
    source_city: Optional[str] = None,
    run_name: Optional[str] = None,
    mapping_strategy: str = "samp_all_k90",
    osm_backend: str = "pbf",
    pbf_cache_dir: Optional[PathLike] = None,
    pbf_processing_mode: str = "osmium_extract",
    pbf_feature_mode: str = "full",
    pbf_allow_download: bool = True,
    pbf_region_id: Optional[str] = None,
    osmium_bin: Optional[str] = None,
    trajectory_output_mode: str = TRAJECTORY_OUTPUT_COMBINED,
    results_dir: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """
    Run online I–IV using offline artifacts and production spatial/mapping/routing code.

    Source-side temporal models (per-user and population duration/transition) are
    loaded from the offline bundle; they are never recomputed here.

    ``start_date`` (YYYY-MM-DD) is required: it is the output calendar date for
    offline day_offset 0. Day gaps are preserved as offset deltas. Final stay
    clocks and ``day_date`` values use the target city's timezone.

    Output directory:
      - If ``results_dir`` is set, write directly there (experiment-runner layout).
      - Else write under ``{output_dir}/{run_name}/``.

    Trajectory layout (``trajectory_output_mode``):
      - ``combined`` (default): ``synthetic_trajectories.csv``
      - ``per_user``: ``synthetic_trajectories/user_{uid}_{target}_trajectory.csv``
        (IMN-builder consumable per-user CSV layout)
    Also writes: transferred_imn_mappings.json.gz, metadata.json,
    pipeline_phase_timings.json (+ pipeline_phases.json alias),
    user_stage_timings.jsonl, and user_stage_timings_summary.json.
    """
    mode = str(trajectory_output_mode or TRAJECTORY_OUTPUT_COMBINED).strip().lower()
    if mode not in TRAJECTORY_OUTPUT_MODES:
        raise ValueError(
            f"trajectory_output_mode must be one of {TRAJECTORY_OUTPUT_MODES}, got {mode!r}"
        )

    validated_bbox = validate_target_bbox(target_city, target_bbox)
    if start_date is None or (isinstance(start_date, str) and not str(start_date).strip()):
        raise ValueError(
            "start_date is required (YYYY-MM-DD). Online generation does not "
            "infer it from source IMN timestamps or city defaults."
        )
    start_date_parsed = parse_start_date(start_date)
    if target_city not in CITY_CONFIGS:
        raise ValueError(
            f"Unknown target_city={target_city!r}. Available: {list_city_keys()}"
        )
    target_tz = resolve_city_timezone(target_city)

    bundle = load_offline_model_bundle(offline_model_dir)
    offline_meta = bundle["metadata"]
    source_area = source_city or offline_meta.get("area_name") or target_city
    # Source timezone is retained for metadata only; temporal rebasing uses target_tz.
    source_tz = resolve_source_timezone(
        offline_meta,
        source_city=source_city,
        target_city=target_city,
    )

    selected = select_generation_users(
        list(bundle["labeled_imns"].keys()),
        num_users=num_users,
        seed=seed,
    )

    if run_name is None:
        # Include mapping_strategy so runs are not confused across strategies.
        run_name = (
            f"{source_area}_to_{target_city}_n{len(selected)}"
            f"_r{spatial_randomness}_seed{seed}_{mapping_strategy}"
        )
    if results_dir is not None:
        run_dir = _as_path(results_dir)
    else:
        run_dir = _as_path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)

    paths = PathsConfig(
        imn_path=str(_as_path(offline_model_dir) / LABELED_IMNS_FILENAME),
        target_city=target_city,
        source_city=source_area,
        results_dir=str(run_dir),
        num_users=len(selected),
        spatial_randomness=float(spatial_randomness),
        data_dir=str(data_dir),
        population_mix=float(population_mix),
        generate_visual_artifacts=False,
        mapping_strategy=mapping_strategy,
        osm_backend=str(osm_backend or "pbf"),
        pbf_cache_dir=str(pbf_cache_dir) if pbf_cache_dir is not None else None,
        pbf_processing_mode=str(pbf_processing_mode or "osmium_extract"),
        pbf_feature_mode=str(pbf_feature_mode or "full"),
        pbf_allow_download=bool(pbf_allow_download),
        pbf_region_id=pbf_region_id,
        osmium_bin=str(osmium_bin) if osmium_bin is not None else None,
    )
    if not (0.0 <= paths.spatial_randomness <= 1.0):
        raise ValueError(
            f"spatial_randomness must be in [0, 1], got {paths.spatial_randomness}"
        )
    if not (0.0 <= paths.population_mix <= 1.0):
        raise ValueError(f"population_mix must be in [0, 1], got {paths.population_mix}")

    timings: Dict[str, Any] = {}

    print("=" * 72)
    print("Online generation from offline model")
    print("=" * 72)
    print(f"  offline model: {bundle['model_dir']}")
    print(f"  source area:   {source_area} (tz={source_tz})")
    print(f"  target city:   {target_city} (tz={target_tz})")
    print(f"  start_date:    {start_date_parsed.isoformat()} (offline day_offset 0)")
    print(f"  target bbox:   {validated_bbox}")
    print(f"  users:         {len(selected)} (seed={seed})")
    print(f"  randomness:    {paths.spatial_randomness}")
    print(f"  pop mix:       {paths.population_mix}")
    print(f"  mapping:       {mapping_strategy}")
    print(f"  osm_backend:   {paths.osm_backend}")
    if str(paths.osm_backend).lower() == "pbf":
        print(f"  pbf_mode:      {paths.pbf_processing_mode}")
        print(f"  pbf_cache:     {paths.pbf_cache_dir or (paths.data_dir + '/pbf_cache')}")
        print(f"  osmium_bin:    {paths.osmium_bin}")
    print(f"  spatial data:  {paths.data_dir}")
    print(f"  output:        {run_dir}")
    print()

    t0 = time.perf_counter()
    print(f"Preparing spatial resources for {target_city.upper()}...")
    spatial_meta: Dict[str, Any] = {}
    G, gdf_cumulative_p, activity_pools, poi_proximity_nodes = ensure_spatial_resources(
        paths.data_dir,
        generate_cumulative_map,
        target_city=paths.target_city,
        out_meta=spatial_meta,
        **paths.spatial_osm_kwargs(),
    )
    if G is None:
        raise RuntimeError("ensure_spatial_resources returned no OSM graph")
    mapping_context = build_mapping_context(
        G,
        gdf_cumulative_p,
        activity_pools,
        paths.population_mix,
        poi_proximity_nodes=poi_proximity_nodes,
    )
    timings["spatial_resources_s"] = time.perf_counter() - t0
    timings["spatial_osm"] = spatial_meta
    print(f"✓ Spatial resources ready ({timings['spatial_resources_s']:.1f}s)\n")

    from src.spatial.mapping_strategy import (
        normalize_mapping_strategy,
        prepare_context_sampling_for_strategy,
        strategy_needs_context_sampling,
    )

    mapping_strategy = normalize_mapping_strategy(mapping_strategy)
    if strategy_needs_context_sampling(mapping_strategy):
        t_ctx = time.perf_counter()
        print(
            f"Preparing context sampling for mapping_strategy={mapping_strategy!r} "
            f"(source={source_area}, target={target_city})..."
        )
        prepare_context_sampling_for_strategy(
            mapping_strategy=mapping_strategy,
            G=G,
            activity_pools=activity_pools,
            mapping_context=mapping_context,
            data_dir=paths.data_dir,
            source_city=str(source_area),
            target_city=target_city,
            population_mix=float(paths.population_mix),
        )
        timings["context_sampling_prep_s"] = time.perf_counter() - t_ctx
        print(f"✓ Context sampling ready ({timings['context_sampling_prep_s']:.1f}s)\n")

    mapping_records: List[Dict[str, Any]] = []
    traj_frames: List[pd.DataFrame] = []
    failed: List[Dict[str, Any]] = []
    user_timings: List[Dict[str, Any]] = []
    n_days_total = 0
    t_users = time.perf_counter()

    for idx, uid in enumerate(selected, 1):
        print(f"[{idx}/{len(selected)}] user {uid}")
        # One silent timing row per attempted user. Stages are recorded only
        # after they run; a later failure keeps the partial timings.
        user_timing: Dict[str, Any] = {
            "user_id": uid,
            "source_city": str(source_area),
            "target_city": target_city,
            "status": "ok",
        }
        t_user = _tick()
        try:
            enriched = bundle["labeled_imns"][uid]
            # Temporal schedule from date-free timelines + start_date only.
            # Labeled IMN trip timestamps are not used for day/time placement.
            t_materialize = _tick()
            stays_by_day = materialize_stays_by_day(
                bundle["timelines"][uid],
                start_date=start_date_parsed,
                tz=target_tz,
            )
            _mark(user_timing, "materialize_stays_s", t_materialize)
            uid_key = str(uid)
            t_temporal = _tick()
            temporal = prepare_temporal_from_offline(
                uid=uid,
                enriched=enriched,
                stays_by_day=stays_by_day,
                duration_probs=bundle["user_duration_probs"][uid_key],
                transition_probs=bundle["user_transition_probs"][uid_key],
                population_transition_probs=bundle["population_transition_probs"],
                spatial_randomness=paths.spatial_randomness,
                source_tz=target_tz,
                population_duration_probs=bundle["population_duration_probs"],
            )
            # prepare_temporal_from_offline includes prepare_day_data.
            _mark(user_timing, "prepare_temporal_s", t_temporal)
            user_timing["prepare_inputs_s"] = round(
                float(user_timing.get("materialize_stays_s") or 0.0)
                + float(user_timing.get("prepare_temporal_s") or 0.0),
                6,
            )
            n_days_total += len(temporal[2])

            mapping = _map_user_locations(
                uid,
                temporal,
                paths,
                G,
                gdf_cumulative_p,
                activity_pools,
                paths.population_mix,
                mapping_context,
                timing=user_timing,
            )
            map_loc_imn, rmse, _fixed_home, _fixed_work = mapping
            mapping_records.append(
                {
                    "uid": uid,
                    "rmse": float(rmse),
                    "map_loc": {str(k): int(v) for k, v in map_loc_imn.items()},
                    "home": str(enriched["home"]),
                    "work": str(enriched["work"]),
                }
            )

            combined_traj, _per_day, any_success = _generate_user_trajectories(
                uid,
                temporal,
                mapping,
                paths,
                G,
                activity_pools,
                mapping_context,
                timing=user_timing,
            )
            if not any_success or not combined_traj:
                user_timing["status"] = "no_trajectory"
                failed.append({"uid": uid, "reason": "no successful routed days"})
                print(f"  ⚠ no trajectory produced for user {uid}")
                continue

            df = pd.DataFrame(
                combined_traj,
                columns=["trajectory_id", "lat", "lon", "time", "day_date"],
            )
            df.insert(0, "user_id", uid)
            traj_frames.append(df)
            print(f"  ✓ {len(df)} GPS points over {df['day_date'].nunique()} days")
        except Exception as exc:
            user_timing["status"] = f"error:{type(exc).__name__}"
            user_timing["error"] = str(exc)[:500]
            failed.append({"uid": uid, "reason": f"{type(exc).__name__}: {exc}"})
            print(f"  ✗ failed: {type(exc).__name__}: {exc}")
        finally:
            user_timing["total_user_s"] = round(_tick() - t_user, 6)
            user_timings.append(user_timing)

    timings["process_users_s"] = time.perf_counter() - t_users
    # Flush once, including the all-users-failed case, before any early exit.
    _write_user_stage_timings(paths, user_timings)

    if not traj_frames:
        raise RuntimeError(
            f"All {len(selected)} selected user(s) failed during online generation. "
            f"Failures: {failed[:5]}"
        )

    t_export = time.perf_counter()
    traj_write = write_trajectory_outputs(
        traj_frames,
        run_dir=run_dir,
        target_city=target_city,
        trajectory_output_mode=mode,
    )
    timings["trajectory_export_s"] = time.perf_counter() - t_export
    combined = pd.concat(traj_frames, ignore_index=True)
    traj_path: Path
    if mode == TRAJECTORY_OUTPUT_PER_USER:
        traj_path = Path(traj_write["per_user_dir"])
    else:
        traj_path = Path(traj_write["combined_path"])

    mappings_path = run_dir / MAPPINGS_FILENAME
    _write_jsonl_gz(mapping_records, mappings_path)

    timings_path = run_dir / TIMINGS_FILENAME
    timings_blob = json.dumps(timings, indent=2) + "\n"
    timings_path.write_text(timings_blob, encoding="utf-8")
    # Experiment runners / audits historically look for pipeline_phases.json.
    (run_dir / EXPERIMENT_TIMINGS_FILENAME).write_text(timings_blob, encoding="utf-8")

    if mode == TRAJECTORY_OUTPUT_PER_USER:
        layout_traj = {
            f"{PER_USER_TRAJECTORIES_DIRNAME}/": (
                "Per-user GPS CSVs named user_{uid}_{target_city}_trajectory.csv "
                f"with columns {','.join(PER_USER_TRAJECTORY_COLUMNS)}. "
                "Consumable by build_imns_from_generation_run.py / "
                "build_windowed_imns_from_generation_run.py."
            )
        }
        artifact_traj: Any = {
            "dir": PER_USER_TRAJECTORIES_DIRNAME,
            "pattern": f"user_*_{target_city}_trajectory.csv",
            "n_files": len(traj_write["per_user_paths"]),
        }
    else:
        layout_traj = {
            COMBINED_TRAJECTORIES_FILENAME: (
                "Combined multi-user GPS trajectories with columns "
                "user_id,trajectory_id,lat,lon,time,day_date."
            )
        }
        artifact_traj = COMBINED_TRAJECTORIES_FILENAME

    meta = {
        "run_name": run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "offline_model_dir": str(bundle["model_dir"]),
        "offline_metadata": {
            "area_name": offline_meta.get("area_name"),
            "timezone": offline_meta.get("timezone"),
            "n_labeled_imns": offline_meta.get("n_labeled_imns"),
            "n_users_with_timelines": offline_meta.get("n_users_with_timelines"),
        },
        "source_city": source_area,
        "target_city": target_city,
        "start_date": start_date_parsed.isoformat(),
        "target_bbox": validated_bbox,
        "seed": int(seed),
        "spatial_randomness": float(paths.spatial_randomness),
        "population_mix": float(paths.population_mix),
        "mapping_strategy": mapping_strategy,
        "trajectory_output_mode": mode,
        "data_dir": str(paths.data_dir),
        "spatial_osm": spatial_meta,
        "n_selected_users": len(selected),
        "n_users_generated": len(traj_frames),
        "n_failed_users": len(failed),
        "failed_users": failed[:50],
        "n_days_prepared": n_days_total,
        "n_gps_points": int(len(combined)),
        "day_dates": traj_write["day_dates"],
        "selected_user_ids": selected,
        "source_timezone": str(getattr(source_tz, "zone", source_tz)),
        "target_timezone": str(getattr(target_tz, "zone", target_tz)),
        "output_layout": {
            **layout_traj,
            "transferred_imn_mappings.json.gz": (
                "JSONL.gz of per-user IMN location → target OSM node mappings"
            ),
            "metadata.json": "Run configuration, counts, and artifact index",
            "pipeline_phase_timings.json": "Wall-clock timings for major phases",
            "pipeline_phases.json": "Alias of pipeline_phase_timings.json",
            "user_stage_timings.jsonl": (
                "One silent per-user stage-timing record per attempted user"
            ),
            "user_stage_timings_summary.json": (
                "Aggregate stage-timing statistics over attempted users"
            ),
        },
        "artifacts": {
            "synthetic_trajectories": artifact_traj,
            "transferred_imn_mappings": MAPPINGS_FILENAME,
            "pipeline_phase_timings": TIMINGS_FILENAME,
            "pipeline_phases": EXPERIMENT_TIMINGS_FILENAME,
            "user_stage_timings": "user_stage_timings.jsonl",
            "user_stage_timings_summary": "user_stage_timings_summary.json",
            "metadata": RUN_METADATA_FILENAME,
        },
        "behavior_notes": {
            "spatial_resources": (
                "ensure_spatial_resources + SPEED_CORRECTION_FACTOR=0.75 + "
                "build_mapping_context + activity pools; "
                f"osm_backend={paths.osm_backend} for road graph + amenity/landuse "
                "(pbf: Geofabrik/osmium bbox + ox.graph.graph_from_pbf → GraphML; "
                "overpass: ox.graph_from_bbox → GraphML)"
            ),
            "location_transfer": "map_imn_to_osm via pipeline._map_user_locations",
            "timeline_reshape": (
                "date-free timelines.json.gz materialized with start_date onto "
                "target-city local midnights; prepare_day_data from those stays "
                "+ offline distributions (not from labeled IMN trip timestamps)"
            ),
            "start_date": (
                "Required. Output calendar date for offline day_offset 0; "
                "gaps between offsets are preserved."
            ),
            "align_and_route": (
                "pipeline._generate_user_trajectories "
                "(simulate_synthetic_trips assign+route)"
            ),
            "source_timezone": (
                "Prefer offline metadata timezone; fall back to CITY_CONFIGS "
                "only if metadata timezone is missing"
            ),
            "no_source_poi": (
                "Does not read source POI files; does not recompute activity "
                "labels, stays, or population duration/transition models"
            ),
            "source_temporal_models": (
                "Loaded from offline artifacts: user_duration_distributions.json, "
                "user_transition_distributions.json, "
                "population_transition_distribution.json, "
                "population_duration_distribution.json (required; no fallback)"
            ),
        },
        "inputs": {
            "offline_model_only": True,
            "source_poi_file": None,
            "recompute_activity_labels": False,
            "recompute_source_stays": False,
            "recompute_population_models": False,
            "required_offline_population_duration": POPULATION_DURATION_FILENAME,
            "required_offline_population_transition": POPULATION_TRANSITION_FILENAME,
            "mapping_strategy_default": "samp_all_k90",
        },
    }
    meta_path = run_dir / RUN_METADATA_FILENAME
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print()
    print("=" * 72)
    print(
        f"✓ Generated {len(traj_frames)}/{len(selected)} users, "
        f"{len(combined)} GPS points → {traj_path}"
    )
    print("=" * 72)

    return {
        "run_dir": run_dir,
        "trajectories_path": traj_path,
        "mappings_path": mappings_path,
        "metadata_path": meta_path,
        "timings_path": timings_path,
        "metadata": meta,
        "trajectories": combined,
        "trajectory_write": traj_write,
    }
