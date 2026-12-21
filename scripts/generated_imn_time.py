"""Timestamp conventions for IMN construction from generation outputs.

IMN-Cloning CSVs and competitor CSVs store ``day_date`` and ``time`` as the
city's local civil clock (seconds from local midnight). Those values are
converted to UTC Unix seconds before an IMN is built.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config.evaluation_calendars import (
    canonical_evaluation_city,
    relcal_mix_id_from_windowed_job,
)
from src.spatial.resources import resolve_city_timezone

CLOCK_TARGET_LOCAL = "target_local_civil"
CLOCK_NAIVE_WALL_UTC = "naive_wall_as_utc"


def target_city_for_generated_job(job: str) -> str:
    """Return the city whose timezone governs generated trajectory clocks.

    Exp1 uses the city itself. Exp2 uses the target after ``__``. Relative
    calendar Exp3 uses the mix policy target. Legacy Exp3 uses the city after
    ``_to_``. Cross-city and multi-source jobs therefore follow the target,
    not the source.
    """
    label = str(job or "").strip()
    city = ""
    if label.startswith("exp1/"):
        city = label.split("/", 1)[1]
    elif label.startswith("exp2/"):
        cell = label.split("/", 1)[1]
        if "__" not in cell:
            raise ValueError(f"{job!r}: exp2 cell must be <source>__<target>")
        city = cell.split("__", 1)[1]
    elif label.startswith("exp3/"):
        mix = label.split("/", 1)[1]
        mix_id = relcal_mix_id_from_windowed_job(label)
        if mix_id:
            from src.synthetic.exp3_relative_calendar import get_mix_policy

            city = get_mix_policy(mix_id).target_city
        elif "_to_" in mix:
            city = mix.rsplit("_to_", 1)[-1]
    if not str(city or "").strip():
        raise ValueError(f"Cannot resolve target city for generated job {job!r}")
    return canonical_evaluation_city(city)


def city_timezone(city: str) -> Any:
    """Timezone object from ``CITY_CONFIGS`` via ``resolve_city_timezone``."""
    return resolve_city_timezone(canonical_evaluation_city(city))


def naive_wall_unix_seconds(df: pd.DataFrame) -> pd.Series:
    """Encode naive ``day_date`` + ``time`` digits as UTC Unix seconds.

    The civil digits are preserved and no city timezone offset is applied.
    Competitor IMN builders no longer use this clock; they localize the same
    civil digits with the city timezone.
    """
    if "timestamp" in df.columns and "day_date" not in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    else:
        base = pd.to_datetime(df["day_date"], errors="coerce")
        ts = base + pd.to_timedelta(df["time"].astype(float), unit="s")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    ts_utc = pd.to_datetime(ts, utc=True, errors="coerce")
    return ((ts_utc - epoch) / pd.Timedelta(seconds=1)).astype(float)


def target_local_civil_unix_seconds(df: pd.DataFrame, city: str) -> pd.Series:
    """Convert target-city local ``day_date`` + seconds-from-midnight to UTC.

    ``time`` is seconds from local midnight on ``day_date``. The civil time is
    localized with the city's configured timezone, then stored as UTC Unix
    seconds.
    """
    if "day_date" not in df.columns or "time" not in df.columns:
        raise ValueError("IMN-Cloning conversion needs day_date and time")
    tz = city_timezone(city)
    naive = pd.to_datetime(df["day_date"], errors="coerce") + pd.to_timedelta(
        df["time"].astype(float), unit="s"
    )
    localized = naive.dt.tz_localize(tz, ambiguous="raise", nonexistent="raise")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    utc = localized.dt.tz_convert("UTC")
    return ((utc - epoch) / pd.Timedelta(seconds=1)).astype(float)


def utc_unix_to_local_parts(unix_seconds: float, city: str) -> tuple[str, float]:
    """Recover local ``day_date`` and seconds-from-midnight from a UTC instant."""
    tz = city_timezone(city)
    local = pd.to_datetime(float(unix_seconds), unit="s", utc=True).tz_convert(tz)
    tod = float(local.hour * 3600 + local.minute * 60 + local.second) + (
        float(local.microsecond) / 1_000_000.0
    )
    return local.date().isoformat(), tod


def unix_seconds_for_clock(df: pd.DataFrame, *, clock: str, city: str | None) -> pd.Series:
    if clock == CLOCK_TARGET_LOCAL:
        if not city:
            raise ValueError("local-civil conversion requires the city")
        return target_local_civil_unix_seconds(df, city)
    if clock == CLOCK_NAIVE_WALL_UTC:
        return naive_wall_unix_seconds(df)
    raise ValueError(f"Unknown timestamp clock {clock!r}")
