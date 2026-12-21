"""Focused tests for Exp3 calendar alignment policies."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytz
import pytest

from pathlib import Path

from src.synthetic.exp3_calendar import (
    MIX_MILAN_SHENZHEN_TO_ZURICH,
    MIX_MILAN_ZURICH_TO_SHENZHEN,
    MIX_SHENZHEN_ZURICH_TO_MILAN,
    SHENZHEN_WEEK_SLOTS_2024,
    ZURICH_WEEK_SLOTS_2019,
    assert_dates_within_target_slots,
    assert_generated_trajectories_within_target_slots,
    assert_valid_exp3_day_mapping,
    assign_evenly_to_slots,
    collect_generated_trajectory_date_violations,
    mix_allowed_target_range,
    observation_days_from_tid_se_times,
    plan_day_mapping_for_user,
    remap_raw_imn_tid_times,
    remap_unix_wallclock,
)
from src.synthetic.online_generation import per_user_trajectory_filename


def test_assign_milan_slots_even_and_deterministic():
    uids = [f"u{i:03d}" for i in range(10)]
    a = assign_evenly_to_slots(uids, 4)
    b = assign_evenly_to_slots(list(reversed(uids)), 4)
    assert [len(s) for s in a] == [3, 3, 2, 2]
    assert a == b  # sort makes order irrelevant
    flat = [u for block in a for u in block]
    assert sorted(flat) == sorted(uids)
    assert len(set(flat)) == 10


def test_milan_sparse_offsets_preserved_into_zurich_slot():
    """Apr 2,3,6,7 must keep gaps — not compress to four consecutive days."""
    sparse = [
        date(2007, 4, 2),
        date(2007, 4, 3),
        date(2007, 4, 6),
        date(2007, 4, 7),
    ]
    result = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        src_days=sparse,
        week_slot_index=0,
    )
    assert result.rule_name == "milan_once_into_zurich_slot_offset"
    assert result.week_slot_start == ZURICH_WEEK_SLOTS_2019[0]
    assert result.day_map == {
        date(2007, 4, 2): date(2019, 11, 2),
        date(2007, 4, 3): date(2019, 11, 3),
        date(2007, 4, 6): date(2019, 11, 6),
        date(2007, 4, 7): date(2019, 11, 7),
    }
    assert list(result.day_map.values()) != [
        date(2019, 11, 1) + timedelta(days=i) for i in range(4)
    ]


def test_milan_day_outside_source_week_excluded():
    days = [
        date(2007, 4, 1),
        date(2007, 4, 7),
        date(2007, 4, 8),  # outside Milan week
    ]
    result = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN,
        source_key="milan",
        src_days=days,
        week_slot_index=3,
    )
    assert date(2007, 4, 8) not in result.day_map
    assert result.day_map[date(2007, 4, 1)] == date(2024, 5, 22)
    assert result.day_map[date(2007, 4, 7)] == date(2024, 5, 28)
    reasons = {e["day"]: e["reason"] for e in result.excluded_source_days}
    assert reasons["2007-04-08"] == "outside_allowed_source_interval"


def test_milan_shenzhen_to_zurich_shenzhen_offset_not_compressed():
    # Sparse Shenzhen days: May 1, 3, 27 — must map to Nov 1, 3, 27 (not Nov 1,2,3)
    sz_days = [date(2024, 5, 1), date(2024, 5, 3), date(2024, 5, 27), date(2024, 5, 28)]
    result = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen20km",
        src_days=sz_days,
    )
    assert result.rule_name == "shenzhen_may1_27_offset_onto_zurich_nov"
    assert result.day_map[date(2024, 5, 1)] == date(2019, 11, 1)
    assert result.day_map[date(2024, 5, 3)] == date(2019, 11, 3)
    assert result.day_map[date(2024, 5, 27)] == date(2019, 11, 27)
    assert date(2024, 5, 28) not in result.day_map
    fourth = [d for d in result.day_map.values() if d >= date(2019, 11, 22)]
    assert fourth == [date(2019, 11, 27)]


def test_milan_zurich_to_shenzhen_four_slots_only():
    zh_days = [
        date(2019, 11, 1),
        date(2019, 11, 15),
        date(2019, 11, 28),
        date(2019, 11, 29),  # outside four-week source window
        date(2019, 10, 31),  # before window
    ]
    result = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN,
        source_key="zurich",
        src_days=zh_days,
    )
    assert result.rule_name == "zurich_nov1_28_offset_onto_shenzhen_may"
    assert result.day_map[date(2019, 11, 1)] == date(2024, 5, 1)
    assert result.day_map[date(2019, 11, 15)] == date(2024, 5, 15)
    assert result.day_map[date(2019, 11, 28)] == date(2024, 5, 28)
    assert date(2019, 11, 29) not in result.day_map
    assert date(2019, 10, 31) not in result.day_map
    assert all(
        SHENZHEN_WEEK_SLOTS_2024[0]
        <= d
        <= SHENZHEN_WEEK_SLOTS_2024[0] + timedelta(days=27)
        for d in result.day_map.values()
    )
    excluded_days = {e["day"] for e in result.excluded_source_days}
    assert "2019-11-29" in excluded_days
    assert "2019-10-31" in excluded_days


def test_shenzhen_zurich_to_milan_first_calendar_week_only():
    # Observed dates that would be "first 7 observed" spanning beyond week 1
    days = [
        date(2019, 11, 5),
        date(2019, 11, 6),
        date(2019, 11, 7),
        date(2019, 11, 8),  # week 2 — must exclude
        date(2019, 11, 9),
        date(2019, 11, 10),
        date(2019, 11, 11),
        date(2019, 11, 12),
        date(2019, 11, 13),
        date(2019, 11, 14),
    ]
    result = plan_day_mapping_for_user(
        mix_id=MIX_SHENZHEN_ZURICH_TO_MILAN,
        source_key="zurich",
        src_days=days,
    )
    assert result.rule_name.startswith("zurich_first_calendar_week")
    assert result.week_slot_start == date(2007, 4, 1)
    assert result.day_map == {
        date(2019, 11, 5): date(2007, 4, 5),
        date(2019, 11, 6): date(2007, 4, 6),
        date(2019, 11, 7): date(2007, 4, 7),
    }
    assert len(result.day_map) == 3  # not first-7-observed compression to 7 days
    assert date(2019, 11, 8) not in result.day_map


def test_shenzhen_to_milan_first_week_offsets():
    days = [date(2024, 5, 1), date(2024, 5, 4), date(2024, 5, 10)]
    result = plan_day_mapping_for_user(
        mix_id=MIX_SHENZHEN_ZURICH_TO_MILAN,
        source_key="shenzhen20km",
        src_days=days,
    )
    assert result.day_map == {
        date(2024, 5, 1): date(2007, 4, 1),
        date(2024, 5, 4): date(2007, 4, 4),
    }
    assert date(2024, 5, 10) not in result.day_map


def test_validator_rejects_compressed_mapping():
    from src.synthetic.exp3_calendar import DayMappingResult

    bogus = DayMappingResult(
        day_map={
            date(2007, 4, 2): date(2019, 11, 1),  # should be Nov 2
            date(2007, 4, 4): date(2019, 11, 2),  # compressed
        },
        rule_name="bogus",
        week_slot_start=date(2019, 11, 1),
        source_interval=(date(2007, 4, 1), date(2007, 4, 7)),
        target_interval=(date(2019, 11, 1), date(2019, 11, 7)),
    )
    with pytest.raises(ValueError, match="compressed|stretched"):
        assert_valid_exp3_day_mapping(
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH, result=bogus
        )


def test_validator_rejects_dates_outside_exact_slots():
    lo, hi = mix_allowed_target_range(MIX_MILAN_ZURICH_TO_SHENZHEN)
    assert (lo, hi) == (date(2024, 5, 1), date(2024, 5, 28))
    with pytest.raises(ValueError, match="exact target slots"):
        assert_dates_within_target_slots(
            [date(2024, 5, 1), date(2024, 5, 29)],
            mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN,
        )
    with pytest.raises(ValueError, match="exact target slots"):
        assert_dates_within_target_slots(
            [date(2019, 11, 1)],
            mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN,
        )


def test_boundary_crossing_trip_excluded_with_reason():
    rome = pytz.timezone("Europe/Rome")
    zurich = pytz.timezone("Europe/Zurich")
    # Trip starts Apr 7 (in week), ends Apr 8 (outside)
    t0 = int(rome.localize(datetime(2007, 4, 7, 22, 0, 0)).timestamp())
    t1 = int(rome.localize(datetime(2007, 4, 8, 1, 0, 0)).timestamp())
    # In-range control trip
    t2 = int(rome.localize(datetime(2007, 4, 2, 9, 0, 0)).timestamp())
    t3 = int(rome.localize(datetime(2007, 4, 2, 9, 30, 0)).timestamp())
    row = {
        "uid": 1,
        "tid_se_times": {"cross": [t0, t1], "ok": [t2, t3]},
        "traj_location_from_to": {"cross": ["0", "1"], "ok": ["1", "0"]},
    }
    mapping = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        src_days=observation_days_from_tid_se_times(row["tid_se_times"], rome),
        week_slot_index=0,
    )
    out, stats = remap_raw_imn_tid_times(
        row,
        day_map=mapping.day_map,
        source_tz=rome,
        target_tz=zurich,
        source_interval=mapping.source_interval,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
    )
    assert "ok" in out["tid_se_times"]
    assert "cross" not in out["tid_se_times"]
    assert stats["n_trips_kept"] == 1
    assert stats["n_trips_dropped"] == 1
    assert stats["excluded_trips"][0]["reason"] == "trip_crosses_allowed_source_boundary"
    assert stats["excluded_trips"][0]["end_day"] == "2007-04-08"
    days = observation_days_from_tid_se_times(out["tid_se_times"], zurich)
    assert days == [date(2019, 11, 2)]
    assert_dates_within_target_slots(days, mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH)


def test_remap_preserves_wallclock_and_order():
    rome = pytz.timezone("Europe/Rome")
    zurich = pytz.timezone("Europe/Zurich")
    src_dt = rome.localize(datetime(2007, 4, 1, 9, 15, 0))
    ts = int(src_dt.timestamp())
    day_map = {date(2007, 4, 1): date(2019, 11, 8)}
    new_ts = remap_unix_wallclock(
        ts, day_map=day_map, source_tz=rome, target_tz=zurich
    )
    assert new_ts is not None
    new_dt = datetime.fromtimestamp(new_ts, zurich)
    assert new_dt.date() == date(2019, 11, 8)
    assert (new_dt.hour, new_dt.minute, new_dt.second) == (9, 15, 0)

    t0 = int(rome.localize(datetime(2007, 4, 1, 8, 0, 0)).timestamp())
    t1 = int(rome.localize(datetime(2007, 4, 1, 8, 30, 0)).timestamp())
    t2 = int(rome.localize(datetime(2007, 4, 2, 9, 0, 0)).timestamp())
    t3 = int(rome.localize(datetime(2007, 4, 2, 9, 20, 0)).timestamp())
    row = {
        "uid": 1,
        "tid_se_times": {"0": [t0, t1], "1": [t2, t3]},
        "traj_location_from_to": {"0": ["0", "1"], "1": ["1", "0"]},
    }
    day_map2 = {
        date(2007, 4, 1): date(2019, 11, 1),
        date(2007, 4, 2): date(2019, 11, 2),
    }
    out, stats = remap_raw_imn_tid_times(
        row,
        day_map=day_map2,
        source_tz=rome,
        target_tz=zurich,
        source_interval=(date(2007, 4, 1), date(2007, 4, 7)),
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
    )
    assert stats["n_trips_kept"] == 2
    st0, et0 = out["tid_se_times"]["0"]
    st1, et1 = out["tid_se_times"]["1"]
    assert st0 < et0 < st1 < et1
    assert et0 - st0 == t1 - t0
    assert et1 - st1 == t3 - t2
    days = observation_days_from_tid_se_times(out["tid_se_times"], zurich)
    assert days == [date(2019, 11, 1), date(2019, 11, 2)]


def test_full_dense_weeks_still_map_correctly():
    milan_days = [date(2007, 4, 1) + timedelta(days=i) for i in range(7)]
    result = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        src_days=milan_days,
        week_slot_index=2,
    )
    assert result.day_map[milan_days[0]] == date(2019, 11, 15)
    assert result.day_map[milan_days[6]] == date(2019, 11, 21)

    sz_days = [date(2024, 5, 1) + timedelta(days=i) for i in range(27)]
    s_result = plan_day_mapping_for_user(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen20km",
        src_days=sz_days,
    )
    assert s_result.day_map[sz_days[0]] == date(2019, 11, 1)
    assert s_result.day_map[sz_days[26]] == date(2019, 11, 27)
    fourth = [d for d in s_result.day_map.values() if d >= date(2019, 11, 22)]
    assert len(fourth) == 6


def _write_traj_csv(path: Path, days: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["trajectory_id,lat,lon,time,day_date"]
    for i, day in enumerate(days):
        lines.append(f"{i},47.3,8.5,{3600 * (i + 1)},{day}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_post_generation_day_date_check_passes_in_range(tmp_path: Path):
    traj_dir = tmp_path / "synthetic_trajectories"
    uid = "milan_shenzhen_to_zurich__milan__113915"
    _write_traj_csv(
        traj_dir / per_user_trajectory_filename(uid, "zurich"),
        ["2019-11-01", "2019-11-15", "2019-11-28"],
    )
    summary = assert_generated_trajectories_within_target_slots(
        traj_dir, mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH
    )
    assert summary["n_offending_users"] == 0
    assert summary["n_users_scanned"] == 1
    assert summary["allowed_range"] == ["2019-11-01", "2019-11-28"]


def test_post_generation_day_date_check_fails_out_of_range(tmp_path: Path):
    traj_dir = tmp_path / "synthetic_trajectories"
    good_uid = "milan_zurich_to_shenzhen20km__milan__1"
    bad_uid = "milan_zurich_to_shenzhen20km__zurich__QORZB"
    _write_traj_csv(
        traj_dir / per_user_trajectory_filename(good_uid, "shenzhen20km"),
        ["2024-05-01", "2024-05-28"],
    )
    _write_traj_csv(
        traj_dir / per_user_trajectory_filename(bad_uid, "shenzhen20km"),
        ["2024-05-01", "2024-05-29", "2024-05-30"],
    )
    violations = collect_generated_trajectory_date_violations(
        traj_dir, mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN
    )
    assert violations["n_offending_users"] == 1
    assert violations["offenders"][0]["user_id"] == bad_uid
    assert violations["offenders"][0]["bad_dates"] == ["2024-05-29", "2024-05-30"]

    with pytest.raises(ValueError, match="QORZB|2024-05-29|exact target slots") as exc:
        assert_generated_trajectories_within_target_slots(
            traj_dir, mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN
        )
    msg = str(exc.value)
    assert "2024-05-29" in msg
    assert bad_uid in msg
