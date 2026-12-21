"""Focused tests for the standalone relative-calendar Exp3 experiment."""

from __future__ import annotations

import gzip
import inspect
import json
from datetime import date, datetime, timedelta

import numpy as np
import pytz
import pytest

from src.synthetic.exp3_calendar import (
    MIX_MILAN_SHENZHEN_TO_ZURICH as OFFICIAL_MIX,
    observation_days_from_tid_se_times,
    remap_unix_wallclock,
)
from src.synthetic.exp3_relative_calendar import (
    MIX_MILAN_SHENZHEN_TO_ZURICH,
    MIX_MILAN_ZURICH_TO_SHENZHEN,
    MIX_POLICIES,
    MIX_ZURICH_SHENZHEN_TO_MILAN,
    RANDOMNESS_R,
    SOURCE_PERIODS,
    USERS_PER_SOURCE,
    DestinationOccupiedError,
    GeneratedCalendarError,
    assert_balanced_mix,
    audit_payload,
    build_relative_day_map,
    cartesian_pair_inventory,
    experiment_outputs_in_mix_dir,
    inspect_online_horizon_contract,
    intended_generated_windows,
    new_relative_uid,
    occupied_week_indices,
    plan_calendar_windows_dates,
    plan_user_relative_calendar,
    r0_online_generation_kwargs,
    remap_user_imn_to_synthetic,
    sample_n_users,
    select_exact_n_per_source,
    select_week_slot,
    shenzhen_week_slots,
    target_evaluation_start,
    validate_generated_trajectory_calendars,
    week_slots_for_period,
    write_audit_bundle,
)
from src.synthetic.online_generation import generate_from_offline_model
from src.synthetic.stays import Stay
from src.synthetic.timelines import _choose_activity, generate_synthetic_day
import src.synthetic.timelines as timelines


def test_shenzhen_27_day_week_slots_are_7_7_7_6_not_padded():
    slots = shenzhen_week_slots()
    lo, hi = SOURCE_PERIODS["shenzhen"]
    assert (lo, hi) == (date(2024, 5, 1), date(2024, 5, 27))
    assert [s.n_calendar_days for s in slots] == [7, 7, 7, 6]
    assert slots[-1].is_partial is True
    assert slots[-1].start == date(2024, 5, 22)
    assert slots[-1].end == date(2024, 5, 27)
    covered = []
    for s in slots:
        d = s.start
        while d <= s.end:
            covered.append(d)
            d += timedelta(days=1)
    assert covered == [lo + timedelta(days=i) for i in range(27)]
    assert date(2024, 5, 28) not in covered


def test_existing_builder_drops_partial_final_without_flag():
    """27 observed days, 7-day windows: default planner skips the leftover 6-day slot."""
    start = date(2007, 4, 1)
    end_27 = start + timedelta(days=26)
    dropped, n_skip = plan_calendar_windows_dates(start, end_27, allow_short_final=False)
    kept, n_skip_kept = plan_calendar_windows_dates(start, end_27, allow_short_final=True)
    assert n_skip == 1
    assert len(dropped) == 3
    assert n_skip_kept == 0
    assert len(kept) == 4
    assert kept[-1][2] == 6
    assert kept[-1][3] is True


def test_mix3_output_horizon_keeps_four_weeks_on_milan_start():
    windows = intended_generated_windows(MIX_ZURICH_SHENZHEN_TO_MILAN)
    assert len(windows) == 4
    assert all(span == 7 and not short for _, _, span, short in windows)
    from src.synthetic.exp3_relative_calendar import output_horizon_for_mix

    lo, hi = output_horizon_for_mix(MIX_ZURICH_SHENZHEN_TO_MILAN)
    assert lo == date(2007, 4, 1)
    assert hi == date(2007, 4, 28)
    assert windows[0][0] == lo
    assert windows[-1][1] == hi
    # Shenzhen occupies offsets 0..26; offset 27 exists on the horizon but is not padded.
    sz_last = lo + timedelta(days=26)
    assert windows[-1][0] <= sz_last < windows[-1][1]
    # Remap origin == online materialization origin (Milan evaluation start).
    assert target_evaluation_start("milan") == lo


def test_rebasing_preserves_within_week_gaps():
    """Apr 2,3,6,7 keep gaps — not compressed onto four consecutive target days."""
    sparse = [
        date(2007, 4, 2),
        date(2007, 4, 3),
        date(2007, 4, 6),
        date(2007, 4, 7),
    ]
    a = date(2019, 11, 1)  # Zurich-target remap origin
    rel = build_relative_day_map(
        sparse + [date(2007, 4, 8)],  # 4-8 is outside Milan week
        retain_start=date(2007, 4, 1),
        retain_end=date(2007, 4, 7),
        horizon_days=7,
        rebase_anchor=a,
    )
    assert rel.day_map == {
        date(2007, 4, 2): a + timedelta(days=1),
        date(2007, 4, 3): a + timedelta(days=2),
        date(2007, 4, 6): a + timedelta(days=5),
        date(2007, 4, 7): a + timedelta(days=6),
    }
    assert list(rel.day_map.values()) != [a + timedelta(days=i) for i in range(4)]
    assert date(2007, 4, 8) not in rel.day_map
    assert rel.excluded_source_days[0]["reason"] == "outside_selected_source_period"


def test_shenzhen_partial_week_not_padded_when_rebased():
    days = [date(2024, 5, 22), date(2024, 5, 24), date(2024, 5, 27)]
    slot = shenzhen_week_slots()[-1]
    a = date(2019, 11, 1)  # Zurich-target remap origin
    rel = build_relative_day_map(
        days,
        retain_start=slot.start,
        retain_end=slot.end,
        horizon_days=7,
        rebase_anchor=a,
        week_slot=slot,
    )
    assert rel.day_map[date(2024, 5, 22)] == a
    assert rel.day_map[date(2024, 5, 24)] == a + timedelta(days=2)
    assert rel.day_map[date(2024, 5, 27)] == a + timedelta(days=5)
    assert a + timedelta(days=6) not in rel.day_map.values()
    assert len(rel.day_map) == 3


def test_mix3_shenzhen_full_period_relative_days_0_to_26():
    days = [date(2024, 5, 1), date(2024, 5, 3), date(2024, 5, 27)]
    plan, rel = plan_user_relative_calendar(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        source_key="shenzhen",
        original_uid="sz1",
        src_days=days,
        seed=42,
    )
    a = date(2007, 4, 1)  # Milan-target remap origin
    assert rel.day_map[date(2024, 5, 1)] == a
    assert rel.day_map[date(2024, 5, 3)] == a + timedelta(days=2)
    assert rel.day_map[date(2024, 5, 27)] == a + timedelta(days=26)
    assert plan.week_slot_index is None
    assert a + timedelta(days=27) not in rel.day_map.values()
    assert max(rel.day_map.values()) <= a + timedelta(days=27)
    assert max(rel.day_map.values()) < a + timedelta(days=27)  # day 27 unoccupied
    assert plan.rebased_days[0] == "2007-04-01"


def test_within_day_order_preserved_after_rebase():
    rome = pytz.timezone("Europe/Rome")
    zurich = pytz.timezone("Europe/Zurich")
    t0 = int(rome.localize(datetime(2007, 4, 2, 8, 0, 0)).timestamp())
    t1 = int(rome.localize(datetime(2007, 4, 2, 8, 30, 0)).timestamp())
    t2 = int(rome.localize(datetime(2007, 4, 6, 9, 0, 0)).timestamp())
    t3 = int(rome.localize(datetime(2007, 4, 6, 9, 20, 0)).timestamp())
    row = {
        "uid": "m1",
        "tid_se_times": {"0": [t0, t1], "1": [t2, t3]},
        "traj_location_from_to": {"0": ["0", "1"], "1": ["1", "0"]},
    }
    remapped, plan, stats = remap_user_imn_to_synthetic(
        row,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        seed=42,
    )
    st0, et0 = remapped["tid_se_times"]["0"]
    st1, et1 = remapped["tid_se_times"]["1"]
    assert st0 < et0 < st1 < et1
    assert et0 - st0 == t1 - t0
    assert et1 - st1 == t3 - t2
    days = observation_days_from_tid_se_times(remapped["tid_se_times"], zurich)
    a = date(2019, 11, 1)  # Zurich-target remap origin
    assert days == [a + timedelta(days=1), a + timedelta(days=5)]
    assert plan.new_uid.startswith(MIX_MILAN_SHENZHEN_TO_ZURICH + "__milan__")
    assert plan.rebased_days == ["2019-11-02", "2019-11-06"]
    # Wall-clock on the first remapped trip.
    wall = datetime.fromtimestamp(st0, zurich)
    assert (wall.hour, wall.minute) == (8, 0)


def test_week_selection_is_deterministic_and_occupied_only():
    lo, hi = SOURCE_PERIODS["shenzhen"]
    slots = week_slots_for_period(lo, hi)
    # Only week 2 (May 15-21) has data.
    days = [date(2024, 5, 16), date(2024, 5, 18)]
    assert occupied_week_indices(days, slots) == [2]
    a = select_week_slot(
        seed=42,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        original_uid="uA",
        slots=slots,
        src_days=days,
    )
    b = select_week_slot(
        seed=42,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        original_uid="uA",
        slots=slots,
        src_days=days,
    )
    assert a.index == b.index == 2
    # Different uid with all weeks occupied can select a different slot.
    dense = [lo + timedelta(days=i) for i in range(27)]
    first = select_week_slot(
        seed=7,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        original_uid="u0",
        slots=slots,
        src_days=dense,
    )
    other = select_week_slot(
        seed=7,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        original_uid="u99",
        slots=slots,
        src_days=dense,
    )
    # Not required that they differ, but selection must stay in 0..3 and be stable.
    assert first.index in range(4)
    replay = select_week_slot(
        seed=7,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        original_uid="u0",
        slots=slots,
        src_days=dense,
    )
    assert replay.index == first.index
    assert other.index in range(4)


def test_exact_500_500_composition_and_prefixed_uids():
    milan = [f"m{i:04d}" for i in range(800)]
    sz = [f"s{i:04d}" for i in range(900)]
    selected = select_exact_n_per_source(
        {"milan": milan, "shenzhen": sz},
        USERS_PER_SOURCE,
        seed=42,
    )
    assert_balanced_mix(selected, n=500)
    again = select_exact_n_per_source(
        {"milan": list(reversed(milan)), "shenzhen": list(reversed(sz))},
        USERS_PER_SOURCE,
        seed=42,
    )
    assert again["milan"] == selected["milan"]
    assert again["shenzhen"] == selected["shenzhen"]
    uids = [
        new_relative_uid(MIX_MILAN_SHENZHEN_TO_ZURICH, sk, uid)
        for sk, group in selected.items()
        for uid in group
    ]
    assert len(uids) == 1000
    assert len(set(uids)) == 1000
    assert sum(u.split("__")[1] == "milan" for u in uids) == 500
    assert sum(u.split("__")[1] == "shenzhen" for u in uids) == 500
    with pytest.raises(ValueError, match="only"):
        sample_n_users(["a", "b"], 3, seed=1)


def test_r0_configuration_and_clone_semantics():
    kwargs = r0_online_generation_kwargs()
    assert kwargs["spatial_randomness"] == 0.0 == RANDOMNESS_R
    contract = inspect_online_horizon_contract()
    assert contract["has_start_date_argument"] is True
    assert "start_date" in inspect.signature(generate_from_offline_model).parameters
    assert contract["required_start_date_by_target"] == {
        "zurich": "2019-11-01",
        "shenzhen": "2024-05-01",
        "milan": "2007-04-01",
    }
    assert contract["timeline_day_zero_by_target"] == contract["required_start_date_by_target"]
    assert "synthetic_calendar_anchor" not in contract
    assert contract["spatial_randomness_default"] == 0.0
    # r=0 activity choice never leaves the original label.
    rng_state = np.random.get_state()
    try:
        np.random.seed(0)
        for _ in range(20):
            assert (
                _choose_activity(
                    original_activity="shop",
                    prev_activity="work",
                    randomness=0.0,
                    transition_probs={"work": {"leisure": 1.0}},
                    population_transition_probs={"work": {"eat": 1.0}},
                )
                == "shop"
            )
    finally:
        np.random.set_state(rng_state)
    syn_params = inspect.signature(generate_synthetic_day).parameters
    assert "population_duration_probs" in syn_params
    assert kwargs["behavior_notes"]["temporal"].startswith("r=0")


def test_cartesian_pair_inventories_1x4_and_4x1():
    m1 = cartesian_pair_inventory(MIX_MILAN_SHENZHEN_TO_ZURICH)
    m2 = cartesian_pair_inventory(MIX_MILAN_ZURICH_TO_SHENZHEN)
    m3 = cartesian_pair_inventory(MIX_ZURICH_SHENZHEN_TO_MILAN)
    assert m1["pair_shape"] == "1x4"
    assert m1["n_cartesian_pairs"] == 4
    assert m2["pair_shape"] == "1x4"
    assert m2["n_cartesian_pairs"] == 4
    assert m3["pair_shape"] == "4x1"
    assert m3["n_cartesian_pairs"] == 4
    assert m1["measures_computed"] is False
    assert m1["does_not_prove_weekly_imns_exist"] is True
    assert m1["weekly_imns_exist"] is False
    assert {p["real_city"] for p in m1["pairs"]} == {"zurich"}
    assert {p["real_city"] for p in m3["pairs"]} == {"milan"}
    assert [p["generated_week_index"] for p in m3["pairs"]] == [0, 1, 2, 3]
    assert [p["real_week_index"] for p in m1["pairs"]] == [0, 1, 2, 3]
    assert m2["real_windows"][-1]["start"] == "2024-05-22"
    assert m2["real_windows"][-1]["end"] == "2024-05-27"
    assert m2["pairs"][-1]["real_window"] == ["2024-05-22", "2024-05-27"]


def test_standalone_mix_ids_are_not_official_exp3_ids():
    assert OFFICIAL_MIX not in MIX_POLICIES
    assert all(mid.startswith("relcal_") for mid in MIX_POLICIES)
    payload = audit_payload(seed=42)
    assert payload["official_exp3_untouched"] is True
    assert payload["main_py_not_used"] is True
    assert payload["randomness_r"] == 0.0
    assert payload["measures_computed"] is False
    assert payload["users_per_source"] == USERS_PER_SOURCE == 500
    small = audit_payload(seed=42, users_per_source=2)
    assert small["users_per_source"] == 2
    assert small["full_mix_size"] == 4


def _toy_imn_row(uid: str, tz, day_hours: list[tuple[date, int]]) -> dict:
    tid_se = {}
    traj = {}
    for i, (d, hour) in enumerate(day_hours):
        t0 = int(tz.localize(datetime(d.year, d.month, d.day, hour, 0, 0)).timestamp())
        t1 = t0 + 1800
        tid_se[str(i)] = [t0, t1]
        traj[str(i)] = ["0", "1"]
    return {"uid": uid, "tid_se_times": tid_se, "traj_location_from_to": traj}


def test_prepare_relative_mix_writes_manifest_and_rebased_days(tmp_path):
    from pathlib import Path

    from src.synthetic.exp3_relative_calendar import prepare_relative_mix
    from src.synthetic.offline_model import TIMELINES_FILENAME
    import gzip

    dirs = _toy_offline_milan_shenzhen(tmp_path)
    result = prepare_relative_mix(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        seed=42,
        source_offline_model_dirs=dirs,
        output_mix_dir=tmp_path / MIX_MILAN_SHENZHEN_TO_ZURICH,
        users_per_source=2,
    )
    man = result["manifest"]
    assert man["n_merged_users"] == 4
    assert man["users_per_source"] == 2
    assert man["composition"] == {"milan": 2, "shenzhen": 2}
    assert man["source_dataset_keys"] == ["milan", "shenzhen"]
    assert man["randomness_r"] == 0.0
    assert man["population_models_used_as_intervention"] is False
    assert man["timeline_day_zero"] == "2019-11-01"
    assert man["online_start_date"] == "2019-11-01"
    assert man["output_horizon"] == ["2019-11-01", "2019-11-07"]
    assert man["source_calendar_dates_not_used_for_selection"] is True
    assert man["generation_path"] == "exp3_relative_calendar_offline_to_online"
    mix_dir = tmp_path / MIX_MILAN_SHENZHEN_TO_ZURICH
    assert (mix_dir / "intended_generated_windows.json").is_file()
    assert (mix_dir / "relative_calendar_policy.json").is_file()
    assert result["merged_imn"].is_file()
    offline_dir = Path(result["offline_model_dir"])
    with gzip.open(offline_dir / TIMELINES_FILENAME, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            assert row["uid"].startswith(MIX_MILAN_SHENZHEN_TO_ZURICH)
            offs = [int(d["day_offset"]) for d in row["days"]]
            assert offs == sorted(offs)
            assert offs[-1] <= 6
            # Offline timelines stay date-free.
            assert "2019-11-01" not in line


def test_write_audit_bundle_isolated(tmp_path):
    paths = write_audit_bundle(tmp_path / "exp3_relative_calendar_standalone", seed=42)
    assert paths["audit_md"].is_file()
    text = paths["audit_md"].read_text(encoding="utf-8")
    assert "1x4" in text and "4x1" in text
    assert "2000-01-03" not in text  # no organizational 2000 calendar on active path
    assert "2019-11-01" in text and "2007-04-01" in text and "2024-05-01" in text
    assert "main.py" not in text
    assert "`500` users/source" in text
    payload = json.loads(paths["audit_json"].read_text(encoding="utf-8"))
    assert payload["users_per_source"] == 500
    assert payload["full_mix_size"] == 1000
    assert (tmp_path / "exp3_relative_calendar_standalone" / MIX_ZURICH_SHENZHEN_TO_MILAN / "cartesian_pair_inventory.json").is_file()
    cart = json.loads(
        (
            tmp_path
            / "exp3_relative_calendar_standalone"
            / MIX_ZURICH_SHENZHEN_TO_MILAN
            / "cartesian_pair_inventory.json"
        ).read_text(encoding="utf-8")
    )
    assert cart["does_not_prove_weekly_imns_exist"] is True

    small_root = tmp_path / "small_run"
    small = write_audit_bundle(small_root, seed=42, users_per_source=2)
    small_payload = json.loads(small["audit_json"].read_text(encoding="utf-8"))
    small_text = small["audit_md"].read_text(encoding="utf-8")
    assert small_payload["users_per_source"] == 2
    assert small_payload["full_mix_size"] == 4
    assert "`2` users/source" in small_text
    assert "`4` total" in small_text


def test_wallclock_helper_still_preserves_time_of_day():
    rome = pytz.timezone("Europe/Rome")
    zurich = pytz.timezone("Europe/Zurich")
    target = date(2019, 11, 1)
    ts = int(rome.localize(datetime(2007, 4, 1, 9, 15, 0)).timestamp())
    new_ts = remap_unix_wallclock(
        ts,
        day_map={date(2007, 4, 1): target},
        source_tz=rome,
        target_tz=zurich,
    )
    new_dt = datetime.fromtimestamp(new_ts, zurich)
    assert new_dt.date() == target
    assert (new_dt.hour, new_dt.minute) == (9, 15)


def _r0_stays(tz):
    # Neutral civil-time fixture on Zurich evaluation start (not a remap anchor).
    day = date(2019, 11, 1)

    def ts(hour, minute=0):
        return int(tz.localize(datetime(day.year, day.month, day.day, hour, minute, 0)).timestamp())

    return [
        Stay(0, "home", ts(8), ts(9)),
        Stay(1, "work", ts(9), ts(17)),
        Stay(2, "shop", ts(17), ts(18)),
    ]


def _hostile_population_models():
    huge = (np.array([1.0]), np.array([90_000.0, 100_000.0]))
    return (
        {"work": {"eat": 1.0}, "home": {"eat": 1.0}, "shop": {"eat": 1.0}},
        {"home": huge, "work": huge, "shop": huge, "eat": huge},
        {"work": {"leisure": 1.0}, "home": {"leisure": 1.0}},
        {"home": (np.array([1.0]), np.array([1.0, 2.0]))},
    )


def test_r0_population_models_do_not_change_labels_or_supplied_durations(monkeypatch):
    """At r=0, original labels and original durations enter the generator.

    Population histograms may still be sampled internally, but the blend
    ``(1-r)*orig + r*sampled`` keeps ``orig``. Stretch is patched out here so
    this assertion is about values *supplied to* the generator, not later
    interval reshape.
    """
    tz = pytz.timezone("Europe/Zurich")
    stays = _r0_stays(tz)
    pop_trans, pop_dur, user_trans, user_dur = _hostile_population_models()
    monkeypatch.setattr(timelines, "_stretch_anchor_aware", lambda stays_rel, *a, **k: list(stays_rel))

    out = generate_synthetic_day(
        stays,
        user_dur,
        user_trans,
        randomness=0.0,
        tz=tz,
        is_first_day=True,
        population_transition_probs=pop_trans,
        population_duration_probs=pop_dur,
    )
    assert [row[0] for row in out] == ["home", "work", "shop"]
    assert [row[2] - row[1] for row in out] == [3600, 8 * 3600, 3600]
    midnight = tz.localize(datetime(2019, 11, 1, 0, 0, 0))
    assert out[0][1] == int(
        tz.localize(datetime(2019, 11, 1, 8, 0, 0)).timestamp() - midnight.timestamp()
    )
    notes = r0_online_generation_kwargs()["behavior_notes"]["temporal"]
    assert "byte-for-byte" in notes
    assert "_stretch_anchor_aware" in notes


def test_r0_stretch_may_reshape_stay_intervals_after_original_durations():
    """Normal generator reshape is allowed; r=0 is not timestamp replay."""
    tz = pytz.timezone("Europe/Zurich")
    stays = _r0_stays(tz)
    pop_trans, pop_dur, user_trans, user_dur = _hostile_population_models()
    out = generate_synthetic_day(
        stays,
        user_dur,
        user_trans,
        randomness=0.0,
        tz=tz,
        is_first_day=True,
        population_transition_probs=pop_trans,
        population_duration_probs=pop_dur,
    )
    assert [row[0] for row in out] == ["home", "work", "shop"]
    orig_shop_end = 18 * 3600
    assert out[-1][0] == "shop"
    assert out[-1][2] == 24 * 3600
    assert out[-1][2] != orig_shop_end


def _toy_offline_milan_shenzhen(tmp_path):
    """Minimal offline models for prepare_relative_mix (date-free timelines)."""
    from tests.test_exp3_offline_timeline_mix import _day, _write_offline_city

    root = tmp_path / "offline_models"
    milan = {
        "mA": [_day(0, "home", "work"), _day(6, "work", "home")],
        "mB": [_day(1, "home", "work"), _day(3, "work", "home")],
    }
    sz = {
        "sA": [_day(0, "home", "work"), _day(5, "work", "home")],
        "sB": [_day(8, "home", "work"), _day(12, "work", "home")],
    }
    _write_offline_city(root / "milan", milan)
    _write_offline_city(root / "shenzhen", sz)
    return {"milan": root / "milan", "shenzhen": root / "shenzhen"}


def test_prepare_refuses_existing_experiment_outputs(tmp_path):
    from src.synthetic.exp3_relative_calendar import prepare_relative_mix

    dirs = _toy_offline_milan_shenzhen(tmp_path)
    mix_dir = tmp_path / MIX_MILAN_SHENZHEN_TO_ZURICH
    mix_dir.mkdir()
    (mix_dir / "mix_manifest.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(DestinationOccupiedError, match="already exist"):
        prepare_relative_mix(
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
            seed=42,
            source_offline_model_dirs=dirs,
            output_mix_dir=mix_dir,
            users_per_source=2,
        )


def test_audit_does_not_replace_prepared_experiment_outputs(tmp_path):
    from src.synthetic.exp3_relative_calendar import prepare_relative_mix

    dirs = _toy_offline_milan_shenzhen(tmp_path)
    out_root = tmp_path / "relcal"
    mix_dir = out_root / MIX_MILAN_SHENZHEN_TO_ZURICH
    result = prepare_relative_mix(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        seed=42,
        source_offline_model_dirs=dirs,
        output_mix_dir=mix_dir,
        users_per_source=2,
    )
    marker = "do-not-clobber"
    result["merged_imn"].write_bytes(marker.encode("utf-8"))
    manifest_before = (mix_dir / "mix_manifest.json").read_text(encoding="utf-8")
    paths = write_audit_bundle(out_root, seed=42, users_per_source=2)
    assert MIX_MILAN_SHENZHEN_TO_ZURICH in paths["skipped_mix_docs_because_experiment_outputs"]
    assert result["merged_imn"].read_bytes() == marker.encode("utf-8")
    assert (mix_dir / "mix_manifest.json").read_text(encoding="utf-8") == manifest_before
    audit = json.loads(paths["audit_json"].read_text(encoding="utf-8"))
    assert audit["users_per_source"] == 2
    assert experiment_outputs_in_mix_dir(mix_dir)


def test_audit_cartesian_files_do_not_block_prepare(tmp_path):
    from src.synthetic.exp3_relative_calendar import prepare_relative_mix

    dirs = _toy_offline_milan_shenzhen(tmp_path)
    out_root = tmp_path / "relcal"
    write_audit_bundle(out_root, seed=42, users_per_source=2)
    mix_dir = out_root / MIX_MILAN_SHENZHEN_TO_ZURICH
    assert (mix_dir / "cartesian_pair_inventory.json").is_file()
    assert experiment_outputs_in_mix_dir(mix_dir) == []
    result = prepare_relative_mix(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        seed=42,
        source_offline_model_dirs=dirs,
        output_mix_dir=mix_dir,
        users_per_source=2,
    )
    assert result["manifest"]["users_per_source"] == 2


def _write_toy_trajectory(traj_dir, uid, city, days):
    traj_dir.mkdir(parents=True, exist_ok=True)
    path = traj_dir / f"user_{uid}_{city}_trajectory.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("trajectory_id,lat,lon,time,day_date\n")
        for i, day in enumerate(days):
            fh.write(f"{i},45.0,9.0,3600,{day.isoformat()}\n")
    return path


def _write_retained_timelines(mix_dir, mix_id, uid_offsets, *, day_zero, horizon_hi):
    """Write retained rebased offsets and the generation horizon used by validation."""
    mix_dir.mkdir(parents=True, exist_ok=True)
    model_dir = mix_dir / "offline_models" / mix_id
    model_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(model_dir / "timelines.json.gz", "wt", encoding="utf-8") as fh:
        for uid, offsets in uid_offsets.items():
            days = [
                {
                    "day_offset": int(offset),
                    "stays": [
                        {
                            "location_id": "0",
                            "activity_label": "home",
                            "start_s": 0,
                            "end_s": 60,
                            "duration_s": 60,
                        }
                    ],
                }
                for offset in offsets
            ]
            fh.write(json.dumps({"uid": uid, "days": days}) + "\n")
    (mix_dir / "mix_manifest.json").write_text(
        json.dumps(
            {
                "mix_id": mix_id,
                "online_start_date": day_zero.isoformat(),
                "timeline_day_zero": day_zero.isoformat(),
                "output_horizon": [day_zero.isoformat(), horizon_hi.isoformat()],
                "offline_model_dir": str(model_dir),
            }
        ),
        encoding="utf-8",
    )


def test_generated_calendar_validation_uses_planned_horizon_not_occupancy(tmp_path):
    from src.synthetic.exp3_relative_calendar import output_horizon_for_mix

    mix_id = MIX_ZURICH_SHENZHEN_TO_MILAN
    mix_dir = tmp_path / mix_id
    traj_dir = mix_dir / "generation" / "synthetic_trajectories"
    lo, hi = output_horizon_for_mix(mix_id)
    assert lo == date(2007, 4, 1)
    # Occupancy misses the first and last planned days (routing / inactive boundary).
    occupied = [lo + timedelta(days=1), lo + timedelta(days=10), hi - timedelta(days=1)]
    zuid = f"{mix_id}__zurich__u1"
    suid = f"{mix_id}__shenzhen__s1"
    _write_toy_trajectory(traj_dir, zuid, "milan", occupied)
    _write_toy_trajectory(traj_dir, suid, "milan", occupied[:2])
    _write_retained_timelines(
        mix_dir,
        mix_id,
        {
            zuid: [(day - lo).days for day in occupied],
            suid: [(day - lo).days for day in occupied[:2]],
        },
        day_zero=lo,
        horizon_hi=hi,
    )

    report = validate_generated_trajectory_calendars(
        mix_id, traj_dir, mix_dir=mix_dir, out_root=tmp_path
    )
    assert report["ok"] is True
    assert report["n_planned_generated_weeks"] == 4
    assert report["does_not_infer_horizon_from_occupancy"] is True
    assert report["online_start_date"] == "2007-04-01"
    assert report["planned_horizon"] == [lo.isoformat(), hi.isoformat()]
    assert report["occupancy"]["min"] == occupied[0].isoformat()
    assert report["occupancy"]["max"] == occupied[-1].isoformat()
    assert report["occupancy"]["would_shift_windows_vs_planned"] is True
    assert report["weekly_imns_exist"] is False
    assert report["cartesian_inventory_is_not_weekly_imns"] is True
    assert len(report["slot_occupancy"]) == 4
    assert report["weekly_imn_followon"]["stock_windowed_imn_command_not_applicable"] is True
    occupancy_windows, skipped = plan_calendar_windows_dates(
        occupied[0], occupied[-1], allow_short_final=False
    )
    assert skipped == 1 or len(occupancy_windows) != 4
    assert report["occupancy"]["occupancy_only_skipped_short_final"] == skipped


def test_generated_calendar_validation_rejects_dates_outside_horizon(tmp_path):
    from src.synthetic.exp3_relative_calendar import output_horizon_for_mix

    mix_id = MIX_ZURICH_SHENZHEN_TO_MILAN
    mix_dir = tmp_path / mix_id
    traj_dir = mix_dir / "generation" / "synthetic_trajectories"
    lo, hi = output_horizon_for_mix(mix_id)
    uid = f"{mix_id}__zurich__u1"
    _write_toy_trajectory(traj_dir, uid, "milan", [lo, date(1999, 12, 31)])
    _write_retained_timelines(mix_dir, mix_id, {uid: [0]}, day_zero=lo, horizon_hi=hi)
    with pytest.raises(GeneratedCalendarError, match="outside planned output horizon"):
        validate_generated_trajectory_calendars(
            mix_id, traj_dir, mix_dir=mix_dir, out_root=tmp_path
        )


def test_generated_calendar_validation_rejects_days_outside_retained_offsets(tmp_path):
    from src.synthetic.exp3_relative_calendar import output_horizon_for_mix

    mix_id = MIX_ZURICH_SHENZHEN_TO_MILAN
    mix_dir = tmp_path / mix_id
    traj_dir = mix_dir / "generation" / "synthetic_trajectories"
    lo, hi = output_horizon_for_mix(mix_id)
    uid = f"{mix_id}__shenzhen__s1"
    _write_toy_trajectory(traj_dir, uid, "milan", [lo, hi])
    # Retained offsets stop at 26; the trajectory invents the generation-horizon end day.
    _write_retained_timelines(
        mix_dir, mix_id, {uid: list(range(27))}, day_zero=lo, horizon_hi=hi
    )
    with pytest.raises(GeneratedCalendarError, match="retained offline timeline"):
        validate_generated_trajectory_calendars(
            mix_id, traj_dir, mix_dir=mix_dir, out_root=tmp_path
        )


def test_mix3_occupancy_only_27_days_must_not_drop_fourth_planned_slot(tmp_path):
    from src.synthetic.exp3_relative_calendar import output_horizon_for_mix

    mix_id = MIX_ZURICH_SHENZHEN_TO_MILAN
    mix_dir = tmp_path / mix_id
    traj_dir = mix_dir / "generation" / "synthetic_trajectories"
    lo, hi = output_horizon_for_mix(mix_id)
    sz_last = lo + timedelta(days=26)
    days_27 = [lo + timedelta(days=i) for i in range(27)]
    assert days_27[-1] == sz_last
    assert hi not in days_27
    uid = f"{mix_id}__shenzhen__s1"
    _write_toy_trajectory(traj_dir, uid, "milan", days_27)
    _write_retained_timelines(
        mix_dir, mix_id, {uid: list(range(27))}, day_zero=lo, horizon_hi=hi
    )
    report = validate_generated_trajectory_calendars(
        mix_id, traj_dir, mix_dir=mix_dir, out_root=tmp_path
    )
    assert report["n_planned_generated_weeks"] == 4
    assert [s["calendar_span_days"] for s in report["planned_windows"]] == [7, 7, 7, 7]
    occupancy_only, skipped = plan_calendar_windows_dates(lo, sz_last, allow_short_final=False)
    assert skipped == 1
    assert len(occupancy_only) == 3
    assert report["occupancy"]["occupancy_only_skipped_short_final"] == 1
    assert report["slot_occupancy"][-1]["index"] == 3
    assert report["slot_occupancy"][-1]["n_occupied_days"] == 6
    assert hi.isoformat() not in report["occupancy"]["all_days"]
    follow = report["weekly_imn_followon"]
    assert "four planned 7-day slots" in follow["mix_zurich_shenzhen_to_milan"]
    assert follow["cartesian_inventory_is_not_weekly_imns"] is True


def _shanghai_ts(day: date, hour: int, minute: int = 0) -> int:
    shanghai = pytz.timezone("Asia/Shanghai")
    return int(
        shanghai.localize(
            datetime(day.year, day.month, day.day, hour, minute, 0)
        ).timestamp()
    )


def _boundary_endpoint_row(uid: Any = "boundary_user", *, earlier_trips: bool = True) -> dict:
    """Shenzhen overnight May 21→22; optional earlier fully contained trips."""
    tid_se: dict[str, list[int]] = {}
    if earlier_trips:
        tid_se["0"] = [_shanghai_ts(date(2024, 5, 3), 8), _shanghai_ts(date(2024, 5, 3), 8, 30)]
        tid_se["1"] = [_shanghai_ts(date(2024, 5, 8), 8), _shanghai_ts(date(2024, 5, 8), 8, 30)]
        tid_se["2"] = [_shanghai_ts(date(2024, 5, 15), 8), _shanghai_ts(date(2024, 5, 15), 8, 30)]
    tid_se["34"] = [
        _shanghai_ts(date(2024, 5, 21), 23, 55),
        _shanghai_ts(date(2024, 5, 22), 0, 40),
    ]
    return {
        "uid": uid,
        "tid_se_times": tid_se,
        "traj_location_from_to": {k: ["0", "1"] for k in tid_se},
    }


def test_boundary_only_week_falls_back_and_user_stays_in_500_500_mix(tmp_path):
    """Legacy date-slot helper: overnight endpoint week falls back when trip_intervals given."""
    shanghai = pytz.timezone("Asia/Shanghai")
    victim = _boundary_endpoint_row("boundary_user")
    lo, hi = SOURCE_PERIODS["shenzhen"]
    slots = week_slots_for_period(lo, hi)
    src_days = observation_days_from_tid_se_times(
        victim["tid_se_times"], shanghai
    )
    original = select_week_slot(
        seed=42,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        original_uid=204329133,
        slots=slots,
        src_days=src_days,
    )
    assert original.start == date(2024, 5, 22)
    assert original.end == date(2024, 5, 27)
    remapped, plan, stats = remap_user_imn_to_synthetic(
        victim,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="shenzhen",
        seed=42,
    )
    assert remapped["tid_se_times"]
    assert plan.week_slot_index in (0, 1, 2)
    assert plan.selected_period_start != "2024-05-22"
    assert stats["n_trips_kept"] >= 1


def test_original_week_kept_when_it_already_retains_trips():
    shanghai = pytz.timezone("Asia/Shanghai")
    lo, hi = SOURCE_PERIODS["shenzhen"]
    slots = week_slots_for_period(lo, hi)
    dense_days = [
        date(2024, 5, 1),
        date(2024, 5, 8),
        date(2024, 5, 15),
        date(2024, 5, 22),
    ]
    row = _toy_imn_row("control_u", shanghai, [(d, 8) for d in dense_days])
    src_days = observation_days_from_tid_se_times(row["tid_se_times"], shanghai)
    for seed, uid in ((7, "control_u"), (42, "u0"), (41, "u99")):
        row["uid"] = uid
        original = select_week_slot(
            seed=seed,
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
            source_key="shenzhen",
            original_uid=uid,
            slots=slots,
            src_days=src_days,
        )
        with_trips = select_week_slot(
            seed=seed,
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
            source_key="shenzhen",
            original_uid=uid,
            slots=slots,
            src_days=src_days,
            trip_intervals=[(d, d) for d in dense_days],
        )
        assert with_trips.index == original.index
        remapped, plan, stats = remap_user_imn_to_synthetic(
            row,
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
            source_key="shenzhen",
            seed=seed,
        )
        assert plan.week_slot_index == original.index
        assert remapped["tid_se_times"]
        assert stats["n_trips_kept"] >= 1


def test_no_fully_contained_week_fails_before_writing_mix(tmp_path):
    """Legacy remap helper fails when no week retains a fully contained trip."""
    overnight_only = _boundary_endpoint_row("sz_overnight_only", earlier_trips=False)
    with pytest.raises(RuntimeError, match="no alternative week retains"):
        remap_user_imn_to_synthetic(
            overnight_only,
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
            source_key="shenzhen",
            seed=42,
        )
