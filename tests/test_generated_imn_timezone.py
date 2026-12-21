"""Timezone conventions used when generated trajectories become IMNs."""

from __future__ import annotations

import pandas as pd

from scripts.generated_imn_time import (
    CLOCK_NAIVE_WALL_UTC,
    CLOCK_TARGET_LOCAL,
    target_city_for_generated_job,
    unix_seconds_for_clock,
    utc_unix_to_local_parts,
)


def _frame(day: str, seconds: float) -> pd.DataFrame:
    return pd.DataFrame({"day_date": [day], "time": [seconds]})


def test_target_city_follows_the_destination():
    assert target_city_for_generated_job("exp1/shenzhen") == "shenzhen"
    assert target_city_for_generated_job("exp2/zurich__milan") == "milan"
    assert target_city_for_generated_job("exp2/milan__shenzhen20km") == "shenzhen"
    assert target_city_for_generated_job("exp3/relcal_zurich_shenzhen_to_milan") == "milan"
    assert target_city_for_generated_job("exp3/relcal_milan_zurich_to_shenzhen") == "shenzhen"
    assert target_city_for_generated_job("exp3/relcal_milan_shenzhen_to_zurich") == "zurich"


def test_local_midnight_round_trips_for_each_city():
    cases = (
        ("milan", "2007-04-01", 0.0, 2),
        ("zurich", "2019-11-01", 0.0, 1),
        ("shenzhen", "2024-05-01", 0.0, 8),
        ("milan", "2007-04-01", 86370.0, 2),
        ("zurich", "2019-11-26", 86000.0, 1),
        ("shenzhen", "2024-05-27", 86339.0, 8),
    )
    for city, day, seconds, offset_hours in cases:
        utc = float(
            unix_seconds_for_clock(
                _frame(day, seconds), clock=CLOCK_TARGET_LOCAL, city=city
            ).iloc[0]
        )
        wall = float(
            unix_seconds_for_clock(
                _frame(day, seconds), clock=CLOCK_NAIVE_WALL_UTC, city=None
            ).iloc[0]
        )
        assert wall - utc == offset_hours * 3600
        recovered_day, recovered_time = utc_unix_to_local_parts(utc, city)
        assert recovered_day == day
        assert recovered_time == seconds


def test_competitor_local_civil_clock_converts_to_utc():
    for city, day, offset_hours in (
        ("milan", "2007-04-01", 2),
        ("zurich", "2019-11-01", 1),
        ("shenzhen", "2024-05-01", 8),
    ):
        utc = float(
            unix_seconds_for_clock(
                _frame(day, 0.0), clock=CLOCK_TARGET_LOCAL, city=city
            ).iloc[0]
        )
        wall = float(
            unix_seconds_for_clock(
                _frame(day, 0.0), clock=CLOCK_NAIVE_WALL_UTC, city=None
            ).iloc[0]
        )
        assert wall - utc == offset_hours * 3600
        recovered_day, recovered_time = utc_unix_to_local_parts(utc, city)
        assert recovered_day == day
        assert recovered_time == 0.0
