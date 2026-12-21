"""HP timeseries stationary occupancy: count full same-cell adjacent runs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.metrics.spatial_flow_measures import (  # noqa: E402
    CityMetricGrid,
    hourly_hp_stationary_from_timeseries,
    hourly_hp_stationary_from_timeseries_interior3,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=["trajectory_id", "lat", "lon", "time", "day_date"])


@pytest.fixture
def grid() -> CityMetricGrid:
    return CityMetricGrid("milan", cell_km=1.0)


def test_short_stays_and_endpoints_are_counted(grid: CityMetricGrid):
    # Same cell for hours 0,1,2 then move — all three should count (old rule: only hour 1).
    cell_lat, cell_lon = 45.47, 9.18
    other_lat, other_lon = 45.50, 9.22
    frame = _frame(
        [
            (0, cell_lat, cell_lon, 0, "2020-01-01"),
            (0, cell_lat, cell_lon, 3600, "2020-01-01"),
            (0, cell_lat, cell_lon, 7200, "2020-01-01"),
            (0, other_lat, other_lon, 10800, "2020-01-01"),
            # length-1 stay
            (0, cell_lat, cell_lon, 14400, "2020-01-01"),
            # length-2 stay
            (0, other_lat, other_lon, 18000, "2020-01-01"),
            (0, other_lat, other_lon, 21600, "2020-01-01"),
        ]
    )
    hp_new, n_new = hourly_hp_stationary_from_timeseries(frame, grid)
    hp_old, n_old = hourly_hp_stationary_from_timeseries_interior3(frame, grid)

    assert n_old == 1  # only middle of the 3-hour run
    assert n_new == 7  # 3 + 1 + 2
    assert sum(sum(c.values()) for c in hp_new.values()) == 7
    assert sum(sum(c.values()) for c in hp_old.values()) == 1


def test_gap_breaks_run_but_both_sides_count(grid: CityMetricGrid):
    lat, lon = 45.47, 9.18
    # Hours 0,1 then gap (skip hour 2) then hours 3,4 — two length-2 runs.
    frame = _frame(
        [
            (1, lat, lon, 0, "2020-01-01"),
            (1, lat, lon, 3600, "2020-01-01"),
            (1, lat, lon, 10800, "2020-01-01"),
            (1, lat, lon, 14400, "2020-01-01"),
        ]
    )
    _hp, n = hourly_hp_stationary_from_timeseries(frame, grid)
    assert n == 4
    # Old interior-3 rule: no triple of adjacent hours → 0
    _hp_old, n_old = hourly_hp_stationary_from_timeseries_interior3(frame, grid)
    assert n_old == 0


def test_distinct_cells_with_same_rounded_latlon_use_metric_grid(grid: CityMetricGrid):
    # Sanity: function still maps via CityMetricGrid cells from lat/lon.
    frame = _frame([(2, 45.47, 9.18, 0, "2020-01-01")])
    hp, n = hourly_hp_stationary_from_timeseries(frame, grid)
    assert n == 1
    assert sum(len(c) for c in hp.values()) == 1
