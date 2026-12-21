"""IMN-Cloning-facing helpers for UrbanEPR (no authors' algorithm changes).

Pure calendar / validation / RNG seeding utilities used by the wrapper and
standalone runner. Intentionally avoids GIS imports so unit tests stay light.
"""

from __future__ import annotations

import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config.cities import (  # noqa: E402
    study_bbox_city_key,
    study_city_bbox_lonlat,
)
from src.config.evaluation_calendars import (  # noqa: E402
    canonical_evaluation_city,
    intended_evaluation_period,
)

SUPPORTED_TIME_STEP_MINUTES = 60
DEFAULT_N_USERS = 1000
DEFAULT_CELL_SIZE_KM = 1.0
DEFAULT_S = 1.2
DEFAULT_LOC = 0.0
DEFAULT_SCALE = 6.82
DEFAULT_UO_ALPHA = 0.0
DEFAULT_UO_BETA = 0.12
PUBLIC_TARGET_CITIES = ("milan", "zurich", "shenzhen")


def supported_public_cities() -> Tuple[str, ...]:
    """Paper cities plus any city registered with a bbox and evaluation calendar."""
    from src.config.cities import CITY_CONFIGS

    cities = list(PUBLIC_TARGET_CITIES)
    for key in intended_evaluation_cities():
        public = canonical_evaluation_city(key)
        if public in cities:
            continue
        if public in CITY_CONFIGS or key in CITY_CONFIGS:
            cities.append(public)
    return tuple(cities)


def intended_evaluation_cities() -> Tuple[str, ...]:
    from src.config.evaluation_calendars import INTENDED_EVALUATION_PERIODS

    return tuple(INTENDED_EVALUATION_PERIODS)


def is_supported_public_city(city: str) -> bool:
    return public_city_label(city) in supported_public_cities()
GPW_TIFF_BASENAME = "gpw_v4_population_density_rev11_2020_30_sec_2020.tif"

# Exact study bbox used by online generation (lon/lat order).
SHENZHEN_STUDY_BBOX_LONLAT = (113.855516, 22.438890, 114.257177, 22.730903)

RowTuple = Tuple[int, float, float, float, str, int]


def prefer_gpw_tiff_path(data_dir: str | Path) -> Path:
    """Prefer ``{data_dir}/shared/<gpw>``, else legacy ``{data_dir}/<gpw>``."""
    root = Path(data_dir)
    shared = root / "shared" / GPW_TIFF_BASENAME
    legacy = root / GPW_TIFF_BASENAME
    if shared.is_file():
        return shared
    if legacy.is_file():
        return legacy
    return shared


def public_city_label(city: str) -> str:
    """Public evaluation / output folder label (legacy ``shenzhen20km`` → ``shenzhen``)."""
    return canonical_evaluation_city(city)


def bbox_city_key(city: str) -> str:
    """Active CITY_CONFIGS study key (``shenzhen20km`` legacy → ``shenzhen``)."""
    return study_bbox_city_key(public_city_label(city))


def city_study_bbox_lonlat_for_urban_epr(city: str) -> Tuple[float, float, float, float]:
    """Study bbox for UrbanEPR / online-gen parity (lon/lat)."""
    return study_city_bbox_lonlat(public_city_label(city))


def output_stem(public_city: str, n_users: int, time_step_minutes: int = SUPPORTED_TIME_STEP_MINUTES) -> str:
    """Trajectory/sidecar basename using the actual user count."""
    return f"urban_epr_{public_city_label(public_city)}_{int(n_users)}_{int(time_step_minutes)}m"


def city_evaluation_spec(city: str) -> Dict[str, Any]:
    """Resolve public label, active bbox key, and exact intended evaluation period."""
    public = public_city_label(city)
    start, end = intended_evaluation_period(public)
    days = (end - start).days + 1
    bbox = city_study_bbox_lonlat_for_urban_epr(public)
    return {
        "public_city": public,
        "bbox_city_key": bbox_city_key(public),
        "bbox_lonlat": list(bbox),
        "start_date": start,
        "end_date": end,
        "days": int(days),
        "time_step_minutes": SUPPORTED_TIME_STEP_MINUTES,
        "expected_steps_per_user": int(days) * 24,
        "expected_dates": [
            (start + timedelta(days=i)).isoformat() for i in range(days)
        ],
    }


def seed_rngs(seed: int) -> None:
    """Seed both RNGs used by Urban_EPR (``random`` + NumPy) before model calls."""
    import numpy as np

    random.seed(int(seed))
    np.random.seed(int(seed))


def expected_steps_per_user(
    days: int, time_step_minutes: int = SUPPORTED_TIME_STEP_MINUTES
) -> int:
    if int(time_step_minutes) != SUPPORTED_TIME_STEP_MINUTES:
        raise ValueError(
            f"Only hourly output is supported (time_step_minutes="
            f"{SUPPORTED_TIME_STEP_MINUTES}); got {time_step_minutes}."
        )
    if int(days) <= 0:
        raise ValueError(f"days must be positive, got {days}")
    return int(days) * 24


def validate_model_trajectory(
    traj_cells: Sequence[Any],
    *,
    days: int,
    user_id: int,
    time_step_minutes: int = SUPPORTED_TIME_STEP_MINUTES,
) -> List[int]:
    """Defensive exact-horizon check.

    The authors' ``Urban_EPR.move`` accumulates hourly states until
    ``days * 24`` and slices to that length, so waiting-time overshoot is
    trimmed rather than producing short output. A short return is unexpected
    and indicates an integration/core anomaly; we refuse to pad.
    """
    expected = expected_steps_per_user(days, time_step_minutes)
    observed = len(traj_cells)
    if observed < expected:
        raise RuntimeError(
            "Urban_EPR.move returned fewer hourly steps than the requested "
            f"horizon for user_id={user_id}: observed={observed}, "
            f"expected={expected} (days={days}, interval_minutes={time_step_minutes}). "
            "The core normally trims overshoot to days*24; short output is "
            "unexpected. Refusing to pad missing model output."
        )
    return [int(x) for x in list(traj_cells[:expected])]


def validate_trajectory_rows(
    rows: Sequence[RowTuple],
    *,
    n_users: int,
    start_date: date,
    days: int,
    time_step_minutes: int = SUPPORTED_TIME_STEP_MINUTES,
) -> Dict[str, Any]:
    """Check dates and per-user row counts against the requested hourly horizon."""
    expected_per_user = expected_steps_per_user(days, time_step_minutes)
    expected_dates = [
        (start_date + timedelta(days=i)).isoformat() for i in range(int(days))
    ]
    expected_date_set = set(expected_dates)
    by_user: Dict[int, List[str]] = {}
    for traj_id, _lat, _lon, _time_sec, day_date, _cell_id in rows:
        by_user.setdefault(int(traj_id), []).append(str(day_date))

    if len(by_user) != int(n_users):
        raise RuntimeError(
            f"UrbanEPR row validation failed: expected {n_users} users, "
            f"found {len(by_user)}."
        )

    for uid in range(int(n_users)):
        dates = by_user.get(uid)
        if dates is None:
            raise RuntimeError(
                f"UrbanEPR row validation failed: missing user_id={uid}."
            )
        if len(dates) != expected_per_user:
            raise RuntimeError(
                f"UrbanEPR row validation failed for user_id={uid}: "
                f"observed_rows={len(dates)}, expected_rows={expected_per_user}."
            )
        observed_dates = sorted(set(dates))
        if observed_dates != expected_dates:
            raise RuntimeError(
                f"UrbanEPR row validation failed for user_id={uid}: "
                f"observed_dates={observed_dates}, expected_dates={expected_dates}."
            )
        unexpected = sorted(set(dates) - expected_date_set)
        if unexpected:
            raise RuntimeError(
                f"UrbanEPR row validation failed for user_id={uid}: "
                f"unexpected_dates={unexpected}."
            )

    return {
        "n_users": int(n_users),
        "n_rows": len(rows),
        "expected_rows_per_user": expected_per_user,
        "start_date": start_date.isoformat(),
        "days": int(days),
        "expected_dates": expected_dates,
        "time_step_minutes": int(time_step_minutes),
    }
