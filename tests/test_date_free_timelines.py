"""Date-free offline timelines, Exp3 target-start gaps, and DST-safe civil times."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest
import pytz

from src.synthetic.offline_model import (
    civil_tod_to_unix_timestamp,
    materialize_stays_by_day,
    parse_start_date,
    resolve_timeline_day_zero,
    shared_day_zero,
    timeline_record,
    unix_to_civil_tod_s,
)
from src.synthetic.stays import Stay, extract_stays_by_day, read_stays_from_trips


def test_parse_start_date_iso():
    assert parse_start_date("2007-04-01") == date(2007, 4, 1)
    assert parse_start_date(date(2019, 11, 1)) == date(2019, 11, 1)


def test_day_offsets_preserve_calendar_gaps_with_civil_tod():
    tz = pytz.timezone("Europe/Rome")
    d0 = date(2007, 4, 1)
    d2 = date(2007, 4, 3)  # gap: April 2 has no stays
    mid0 = civil_tod_to_unix_timestamp(d0, 0, tz)
    mid2 = civil_tod_to_unix_timestamp(d2, 0, tz)
    stays = {
        d0: [Stay("0", "home", mid0 + 3600, mid0 + 7200)],
        d2: [Stay("1", "work", mid2 + 1000, mid2 + 5000)],
    }
    assert shared_day_zero([stays]) == d0
    rec = timeline_record(42, stays, d0, tz)
    assert [d["day_offset"] for d in rec["days"]] == [0, 2]
    assert rec["days"][0]["stays"][0]["start_s"] == 3600
    assert rec["days"][0]["stays"][0]["end_s"] == 7200
    assert "start_time" not in rec["days"][0]["stays"][0]

    mat = materialize_stays_by_day(rec["days"], "2007-04-01", tz)
    assert set(mat.keys()) == {date(2007, 4, 1), date(2007, 4, 3)}
    assert unix_to_civil_tod_s(mat[date(2007, 4, 1)][0].start_time, date(2007, 4, 1), tz) == 3600
    assert mat[date(2007, 4, 3)][0].activity_label == "work"
    assert unix_to_civil_tod_s(mat[date(2007, 4, 3)][0].start_time, date(2007, 4, 3), tz) == 1000


def test_exp3_target_start_anchor_preserves_leading_gap():
    """Earliest observation after target start must keep leading offsets.

    Offline day_zero = target evaluation start (in-memory only); first stay on
    start+2 → day_offset 2. Online start_date = same → day_date = start+2.
    """
    tz = pytz.timezone("Europe/Zurich")
    anchor = date(2019, 11, 1)  # Zurich evaluation start
    first = anchor + timedelta(days=2)
    midnight = civil_tod_to_unix_timestamp(first, 0, tz)
    stays = {
        first: [
            Stay("0", "home", midnight + 8 * 3600, midnight + 9 * 3600),
            Stay("1", "work", midnight + 10 * 3600, midnight + 12 * 3600),
        ]
    }
    assert shared_day_zero([stays]) == first
    day_zero = resolve_timeline_day_zero([stays], timeline_day_zero=anchor)
    assert day_zero == anchor
    rec = timeline_record("relcal_u1", stays, day_zero, tz)
    assert [d["day_offset"] for d in rec["days"]] == [2]
    # Absolute dates are not written into the timeline artifact payload.
    assert "2019" not in str(rec)

    mat = materialize_stays_by_day(rec["days"], anchor.isoformat(), tz)
    assert set(mat.keys()) == {first}
    assert unix_to_civil_tod_s(mat[first][0].start_time, first, tz) == 8 * 3600


def test_resolve_timeline_day_zero_rejects_anchor_after_observations():
    tz = pytz.timezone("Europe/Rome")
    d = date(2007, 4, 1)
    mid = civil_tod_to_unix_timestamp(d, 0, tz)
    stays = {d: [Stay("0", "home", mid + 100, mid + 200)]}
    with pytest.raises(ValueError, match="after the earliest observed day"):
        resolve_timeline_day_zero([stays], timeline_day_zero=date(2007, 4, 2))


@pytest.mark.parametrize(
    "tz_name,day_zero",
    [
        ("Europe/Zurich", date(2019, 11, 1)),
        ("Asia/Shanghai", date(2024, 5, 1)),
        ("Europe/Rome", date(2007, 4, 1)),
    ],
)
def test_first_origin_pad_clipped_to_local_midnight_with_tz(tz_name, day_zero):
    """Artificial 1h first-origin pad must not invent a day before target start.

    First trip at local 00:30 on day_zero: without tz the pad would start at
    23:30 the previous day. With tz=, the pad is clipped to local midnight.
    Remapped trips and other stays are unchanged; online materialization still
    maps offset 0 onto day_zero.
    """
    tz = pytz.timezone(tz_name)
    first_st = civil_tod_to_unix_timestamp(day_zero, 30 * 60, tz)
    first_et = first_st + 10 * 60
    trips = [("0", "1", first_st, first_et)]
    locations = {
        "0": {"activity_label": "home"},
        "1": {"activity_label": "work"},
    }

    # Without tz: pad crosses into the previous calendar day (the 2026-11-05 failure).
    raw = read_stays_from_trips(trips, locations)
    raw_by_day = extract_stays_by_day(raw, tz)
    assert (day_zero - timedelta(days=1)) in raw_by_day
    with pytest.raises(ValueError, match="after the earliest observed day"):
        resolve_timeline_day_zero([raw_by_day], timeline_day_zero=day_zero)

    # With tz: only the artificial pad is shortened; no pre-day_zero bucket.
    clipped_stays = read_stays_from_trips(trips, locations, tz=tz)
    assert clipped_stays[0].start_time == civil_tod_to_unix_timestamp(day_zero, 0, tz)
    assert clipped_stays[0].end_time == first_st
    by_day = extract_stays_by_day(clipped_stays, tz)
    assert (day_zero - timedelta(days=1)) not in by_day
    assert day_zero in by_day
    day_zero_resolved = resolve_timeline_day_zero([by_day], timeline_day_zero=day_zero)
    assert day_zero_resolved == day_zero
    rec = timeline_record("relcal_pad", by_day, day_zero_resolved, tz)
    assert rec["days"][0]["day_offset"] == 0
    mat = materialize_stays_by_day(rec["days"], day_zero.isoformat(), tz)
    assert min(mat.keys()) == day_zero


def test_first_origin_pad_preserves_full_hour_when_trip_after_0100():
    """Pad stays a full hour when it does not cross local midnight."""
    tz = pytz.timezone("Europe/Zurich")
    day_zero = date(2019, 11, 1)
    first_st = civil_tod_to_unix_timestamp(day_zero, 2 * 3600, tz)
    trips = [("0", "1", first_st, first_st + 600)]
    locations = {"0": {"activity_label": "home"}, "1": {"activity_label": "work"}}
    stays = read_stays_from_trips(trips, locations, tz=tz)
    assert stays[0].start_time == first_st - 3600
    assert stays[0].end_time == first_st
    by_day = extract_stays_by_day(stays, tz)
    assert set(by_day.keys()) == {day_zero}


def test_materialize_fails_on_nonexistent_dst_civil_time():
    """Europe/Rome spring-forward: 02:30 local does not exist."""
    tz = pytz.timezone("Europe/Rome")
    # 2024-03-31: clocks jump 02:00 → 03:00
    days = [
        {
            "day_offset": 0,
            "stays": [
                {
                    "location_id": "0",
                    "activity_label": "home",
                    "start_s": 2 * 3600 + 30 * 60,
                    "end_s": 3 * 3600,
                    "duration_s": 30 * 60,
                }
            ],
        }
    ]
    with pytest.raises(ValueError):
        materialize_stays_by_day(days, "2024-03-31", tz)
