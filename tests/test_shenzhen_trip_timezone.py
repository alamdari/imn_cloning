"""Shenzhen trip-row timezone conversion and backward-compatible default."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from imn_generation import trajectories_from_trip_rows
from scripts.build_imn_shenzhen import SHENZHEN_INPUT_TIMEZONE

# Synthetic trip rows. Coordinates are arbitrary and are not dataset samples.
SHENZHEN_0825_ROWS = pd.DataFrame(
    [
        {
            "ObjectID": 1,
            "StartTime": "2024/5/2 8:25",
            "StopTime": "2024/5/2 8:28",
            "StartLon": 114.10,
            "StartLat": 22.55,
            "StopLon": 114.11,
            "StopLat": 22.54,
        },
        {
            "ObjectID": 2,
            "StartTime": "2024/5/1 8:25",
            "StopTime": "2024/5/1 8:52",
            "StartLon": 114.02,
            "StartLat": 22.56,
            "StopLon": 114.03,
            "StopLat": 22.55,
        },
    ]
)

SHENZHEN_SAMPLE_ROWS = pd.DataFrame(
    [
        {
            "ObjectID": 3,
            "StartTime": "2024/5/18 22:24",
            "StopTime": "2024/5/18 23:10",
            "StartLon": 114.04,
            "StartLat": 22.53,
            "StopLon": 114.05,
            "StopLat": 22.52,
        },
        {
            "ObjectID": 4,
            "StartTime": "2024/5/13 18:34",
            "StopTime": "2024/5/13 18:42",
            "StartLon": 114.06,
            "StartLat": 22.51,
            "StopLon": 114.07,
            "StopLat": 22.50,
        },
    ]
)


def _legacy_unix(value: str) -> int:
    return int(pd.to_datetime(value, format="mixed").value // 10**9)


def _traj_times(trajs):
    return [
        (int(tr.start_time()), int(tr.end_time()), float(tr.duration()))
        for tr in trajs.values()
    ]


def test_builder_uses_shenzhen_city_timezone():
    assert SHENZHEN_INPUT_TIMEZONE == "Asia/Shanghai"


def test_default_call_matches_legacy_wall_digit_encoding():
    for _, row in SHENZHEN_SAMPLE_ROWS.iterrows():
        one = pd.DataFrame([row])
        trajs = trajectories_from_trip_rows(one, int(row["ObjectID"]))
        start, end, duration = _traj_times(trajs)[0]
        assert start == _legacy_unix(row["StartTime"])
        assert end == _legacy_unix(row["StopTime"])
        assert duration == float(end - start)


def test_shanghai_0825_stores_0025_utc_and_recovers_local():
    shanghai = ZoneInfo("Asia/Shanghai")
    for _, row in SHENZHEN_0825_ROWS.iterrows():
        one = pd.DataFrame([row])
        trajs = trajectories_from_trip_rows(
            one, int(row["ObjectID"]), input_timezone=SHENZHEN_INPUT_TIMEZONE
        )
        start, end, duration = _traj_times(trajs)[0]
        utc_start = datetime.fromtimestamp(start, tz=timezone.utc)
        local_start = utc_start.astimezone(shanghai)
        assert utc_start.strftime("%H:%M") == "00:25"
        assert local_start.strftime("%H:%M") == "08:25"
        legacy_duration = float(
            _legacy_unix(row["StopTime"]) - _legacy_unix(row["StartTime"])
        )
        assert duration == legacy_duration
        assert end - start == int(legacy_duration)


def test_timezone_conversion_keeps_sample_durations():
    for _, row in SHENZHEN_SAMPLE_ROWS.iterrows():
        one = pd.DataFrame([row])
        default = trajectories_from_trip_rows(one, int(row["ObjectID"]))
        converted = trajectories_from_trip_rows(
            one, int(row["ObjectID"]), input_timezone="Asia/Shanghai"
        )
        d_start, d_end, d_dur = _traj_times(default)[0]
        c_start, c_end, c_dur = _traj_times(converted)[0]
        assert d_dur == c_dur
        assert (d_end - d_start) == (c_end - c_start)
        assert c_start == d_start - 8 * 3600
        assert c_end == d_end - 8 * 3600
