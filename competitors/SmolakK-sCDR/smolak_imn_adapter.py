"""IMN-Cloning-facing helpers for Smolak 3W (calendars, ticks, naming, TZ).

Kept free of sklearn so unit tests stay light.
"""

from __future__ import annotations

import csv
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config.cities import CITY_CONFIGS, study_bbox_city_key  # noqa: E402
from src.config.evaluation_calendars import (  # noqa: E402
    canonical_evaluation_city,
    intended_evaluation_period,
)

SUPPORTED_TIME_RES_MIN = 60
DEFAULT_N_SYN_USERS = 1000
DEFAULT_CELL_SIZE_KM = 1.0
PUBLIC_TARGET_CITIES = ("milan", "zurich", "shenzhen")


def supported_public_cities() -> Tuple[str, ...]:
    """Paper cities plus any city registered with a bbox and evaluation calendar."""
    from src.config.evaluation_calendars import INTENDED_EVALUATION_PERIODS

    cities = list(PUBLIC_TARGET_CITIES)
    for key in INTENDED_EVALUATION_PERIODS:
        public = canonical_evaluation_city(key)
        if public in cities:
            continue
        if public in CITY_CONFIGS or key in CITY_CONFIGS:
            cities.append(public)
    return tuple(cities)


def is_supported_public_city(city: str) -> bool:
    return public_city_label(city) in supported_public_cities()

# How trajectory-JSON epoch numbers should be decoded.
#   utc_instant: true UTC instant → convert to the city timezone.
#   naive_wall_as_epoch: preserve stored wall-clock digits (no city-TZ shift).
TIMESTAMP_EPOCH_CONVENTION: Dict[str, str] = {
    "zurich": "utc_instant",
    "milan": "utc_instant",
    "shenzhen": "utc_instant",
}

# Provenance notes (do not treat as confirmed local-vs-UTC rulings):
MILAN_TIMESTAMP_PROVENANCE = (
    "Verified: data/Milano2007_ORIGINAL_combined.csv timestamps are a "
    "digit-preserving encoding of data/Milano2007_ORIGINAL.csv naive "
    "Time-stamp strings via (wall - 1970-01-01) seconds (vehicle/lon/lat "
    "joins). build_imn_milan_no_border_hw.py passes the combined schema "
    "through unchanged. Assumed/unverified: whether those wall digits are "
    "Europe/Rome civil time or UTC — Octo Telematics / SoBigData only say "
    "“date and time”. Smolak preserves the digits (no Rome shift)."
)

SHENZHEN_TIMESTAMP_PROVENANCE = (
    "Verified: trajectories_from_trip_rows parses Attachment1 StartTime/"
    "StopTime with timezone-naive pd.to_datetime and stores "
    "Timestamp.value // 10**9 (wall digits as epoch). Assumed/unverified: "
    "whether StartTime is Asia/Shanghai civil time or UTC — the Attachment1 "
    "schema/docs available in-repo do not state a timezone. Smolak preserves "
    "the digits (no Shanghai shift). Raw Attachment1 CSV may be absent "
    "locally; encoding is established from the builder, not from a joined "
    "raw↔traj sample in this checkout."
)


def public_city_label(city: str) -> str:
    return canonical_evaluation_city(city)


def bbox_city_key(city: str) -> str:
    return study_bbox_city_key(public_city_label(city))


def city_timezone_name(city: str) -> str:
    key = bbox_city_key(city)
    if key not in CITY_CONFIGS:
        raise KeyError(f"Unknown city for timezone: {city!r}")
    tz = CITY_CONFIGS[key].get("timezone")
    if not tz:
        raise KeyError(f"CITY_CONFIGS[{key!r}] has no timezone")
    return str(tz)


def city_zoneinfo(city: str) -> ZoneInfo:
    return ZoneInfo(city_timezone_name(city))


def timestamp_epoch_convention(city: str) -> str:
    public = public_city_label(city)
    if public not in TIMESTAMP_EPOCH_CONVENTION:
        from src.config.runtime_config import TIMESTAMP_EPOCH_CONVENTIONS

        if public in TIMESTAMP_EPOCH_CONVENTIONS:
            return TIMESTAMP_EPOCH_CONVENTIONS[public]
    if public not in TIMESTAMP_EPOCH_CONVENTION:
        raise KeyError(
            f"No trajectory-epoch convention for city={city!r} "
            f"(public={public!r}). Known: {sorted(TIMESTAMP_EPOCH_CONVENTION)}"
        )
    return TIMESTAMP_EPOCH_CONVENTION[public]


def naive_wall_as_epoch_seconds(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> float:
    """Encode naive wall-clock *digits* as epoch seconds (host-TZ independent).

    Matches Milan combined / Shenzhen trip-row encoding arithmetic:
    subtract naive ``1970-01-01`` (or ``Timestamp.value // 10**9`` on naive
    datetimes). Does **not** assert that the wall is confirmed city-local time.
    """
    wall = datetime(year, month, day, hour, minute, second)
    return float((wall - datetime(1970, 1, 1)).total_seconds())


# Back-compat alias (name says "local"; prefer ``naive_wall_as_epoch_seconds``).
local_wall_as_epoch_seconds = naive_wall_as_epoch_seconds


def utc_instant_epoch_seconds(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> float:
    """Encode a true UTC instant as epoch seconds (host-TZ independent)."""
    return datetime(
        year, month, day, hour, minute, second, tzinfo=timezone.utc
    ).timestamp()


def decode_trajectory_epoch(epoch_s: float, city: str) -> datetime:
    """Decode a trajectory-JSON epoch into a naive wall-clock datetime.

    All three cities use ``utc_instant``: stored epochs are UTC instants and are
    converted to the city timezone before Smolak models local hours.
    """
    convention = timestamp_epoch_convention(city)
    if convention == "utc_instant":
        aware_utc = datetime.fromtimestamp(float(epoch_s), tz=timezone.utc)
        return aware_utc.astimezone(city_zoneinfo(city)).replace(tzinfo=None)
    if convention == "naive_wall_as_epoch":
        # Recover stored wall-clock digits (not a city-TZ conversion).
        return datetime.fromtimestamp(float(epoch_s), tz=timezone.utc).replace(
            tzinfo=None
        )
    raise ValueError(f"Unknown timestamp convention {convention!r} for city={city!r}")


def epoch_to_city_local_naive(epoch_s: float, city: str) -> datetime:
    """Alias for ``decode_trajectory_epoch``.

    For Zurich the result is confirmed city-local. For Milan/Shenzhen it is the
    preserved stored wall digits (civil TZ of that wall unverified).
    """
    return decode_trajectory_epoch(epoch_s, city)


def city_evaluation_spec(city: str) -> Dict[str, Any]:
    public = public_city_label(city)
    start, end = intended_evaluation_period(public)
    days = (end - start).days + 1
    return {
        "public_city": public,
        "bbox_city_key": bbox_city_key(public),
        "timezone": city_timezone_name(public),
        "start_date": start,
        "end_date": end,
        "days": int(days),
        "time_res_min": SUPPORTED_TIME_RES_MIN,
        "expected_ticks": int(days) * 24,
        "expected_dates": [
            (start + timedelta(days=i)).isoformat() for i in range(days)
        ],
    }


def output_stem(
    public_city: str,
    n_users: int,
    time_res_min: int = SUPPORTED_TIME_RES_MIN,
) -> str:
    return (
        f"synthetic_3w_{public_city_label(public_city)}_"
        f"{int(n_users)}_{int(time_res_min)}m"
    )


def build_intended_calendar_ticks(
    city: str,
    time_res_min: int = SUPPORTED_TIME_RES_MIN,
) -> List[datetime]:
    """Hourly naive ticks covering the intended evaluation period (24 per day)."""
    if int(time_res_min) != SUPPORTED_TIME_RES_MIN:
        raise ValueError(
            f"Only hourly ticks are supported (time_res_min={SUPPORTED_TIME_RES_MIN}); "
            f"got {time_res_min}."
        )
    spec = city_evaluation_spec(city)
    start: date = spec["start_date"]
    days = int(spec["days"])
    step = timedelta(minutes=int(time_res_min))
    ticks: List[datetime] = []
    for day_i in range(days):
        day = start + timedelta(days=day_i)
        t = datetime(day.year, day.month, day.day, 0, 0, 0)
        day_end = t + timedelta(days=1)
        while t < day_end:
            ticks.append(t)
            t += step
    return ticks


def validate_intended_calendar_ticks(
    ticks: Sequence[datetime],
    city: str,
    time_res_min: int = SUPPORTED_TIME_RES_MIN,
) -> Dict[str, Any]:
    expected = build_intended_calendar_ticks(city, time_res_min=time_res_min)
    if list(ticks) != expected:
        observed_dates = sorted({t.date().isoformat() for t in ticks})
        expected_dates = city_evaluation_spec(city)["expected_dates"]
        raise ValueError(
            f"Temporal reference ticks do not match intended evaluation calendar "
            f"for {public_city_label(city)!r}: observed_n={len(ticks)}, "
            f"expected_n={len(expected)}, observed_dates={observed_dates}, "
            f"expected_dates={expected_dates}."
        )
    return {
        "public_city": public_city_label(city),
        "n_ticks": len(expected),
        "expected_ticks": len(expected),
        "start": expected[0].isoformat(),
        "end": expected[-1].isoformat(),
        "time_res_min": int(time_res_min),
        "expected_dates": city_evaluation_spec(city)["expected_dates"],
        "source": "evaluation_calendar",
    }


def write_temporal_reference_csv(path: Path | str, ticks: Sequence[datetime]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp"])
        for ts in ticks:
            w.writerow([ts.isoformat()])
    return out


def load_and_validate_temporal_reference_csv(
    path: Path | str,
    city: str,
    time_res_min: int = SUPPORTED_TIME_RES_MIN,
) -> Tuple[List[datetime], Dict[str, Any]]:
    ticks: List[datetime] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        col = "timestamp" if "timestamp" in fieldnames else (fieldnames[0] if fieldnames else None)
        if col is None:
            raise ValueError(f"Temporal reference CSV is empty: {path}")
        for row in reader:
            raw = (row.get(col) or "").strip()
            if not raw:
                continue
            try:
                ticks.append(
                    datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
                )
            except ValueError:
                # Epoch values in a calendar file are unexpected; treat as UTC then
                # leave naive — runner-written files use ISO local calendar ticks.
                ticks.append(datetime.utcfromtimestamp(float(raw)))
    ticks = sorted(ticks)
    meta = validate_intended_calendar_ticks(ticks, city, time_res_min=time_res_min)
    meta["csv_path"] = str(Path(path))
    return ticks, meta
