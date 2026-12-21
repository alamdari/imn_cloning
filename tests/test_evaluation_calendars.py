"""Intended weekly evaluation calendars: Milan 1, Zurich 4, Shenzhen 4 (7/7/7/6)."""

from __future__ import annotations

from datetime import date, timedelta

from src.config.evaluation_calendars import (
    calendar_city_for_windowed_job,
    generated_calendar_city,
    is_relcal_mix_id,
    plan_calendar_windows_dates,
    plan_intended_evaluation_windows,
    planned_equal_week_window_bounds,
    planned_relcal_graph_window_bounds,
    relcal_mix_id_from_windowed_job,
    resolve_window_plan,
    uses_intended_graph_calendars,
    uses_relcal_graph_calendars,
)
from src.metrics.equal_window import fixed_equal_week_date_windows
from src.synthetic.exp3_relative_calendar import (
    MIX_MILAN_SHENZHEN_TO_ZURICH,
    MIX_MILAN_ZURICH_TO_SHENZHEN,
    MIX_POLICIES,
    MIX_ZURICH_SHENZHEN_TO_MILAN,
    SOURCE_PERIODS,
    cartesian_pair_inventory,
    intended_real_windows,
)


def _spans(windows):
    return [w[2] for w in windows]


def test_intended_window_plans_are_exactly_1_4_and_4():
    milan = plan_intended_evaluation_windows("milan")
    zurich = plan_intended_evaluation_windows("zurich")
    shenzhen = plan_intended_evaluation_windows("shenzhen")
    assert len(milan) == 1
    assert len(zurich) == 4
    assert len(shenzhen) == 4
    assert _spans(milan) == [7]
    assert _spans(zurich) == [7, 7, 7, 7]
    assert _spans(shenzhen) == [7, 7, 7, 6]
    assert shenzhen[-1][0] == date(2024, 5, 22)
    assert shenzhen[-1][1] == date(2024, 5, 27)
    assert shenzhen[-1][3] is True
    assert milan[0][0] == date(2007, 4, 1)
    assert milan[0][1] == date(2007, 4, 7)
    assert zurich[0][0] == date(2019, 11, 1)
    assert zurich[-1][1] == date(2019, 11, 28)


def test_extra_observed_dates_do_not_create_milan_or_zurich_windows():
    milan_extra_occupancy, _ = plan_calendar_windows_dates(
        date(2007, 4, 1),
        date(2007, 4, 8),
        allow_short_final=True,
    )
    zurich_extra_occupancy, _ = plan_calendar_windows_dates(
        date(2019, 11, 1),
        date(2019, 11, 30),
        allow_short_final=True,
    )
    # Occupancy + global short-final *would* add extra windows — that is why
    # equal-week-fixed must not use that switch.
    assert len(milan_extra_occupancy) == 2
    assert milan_extra_occupancy[-1][0] == date(2007, 4, 8)
    assert len(zurich_extra_occupancy) == 5
    assert zurich_extra_occupancy[-1][0] == date(2019, 11, 29)

    milan_plan = resolve_window_plan(
        job="real/milan",
        occupancy_start="2007-04-01",
        occupancy_end="2007-04-08",
        allow_short_final_occupancy=True,
    )
    zurich_plan = resolve_window_plan(
        job="real/zurich",
        occupancy_start="2019-11-01",
        occupancy_end="2019-11-30",
        allow_short_final_occupancy=True,
    )
    assert milan_plan.plan_kind == "intended_evaluation_period"
    assert len(milan_plan.windows) == 1
    assert milan_plan.windows[0][:2] == ("2007-04-01", "2007-04-07")
    assert zurich_plan.plan_kind == "intended_evaluation_period"
    assert len(zurich_plan.windows) == 4
    assert zurich_plan.windows[-1][:2] == ("2019-11-22", "2019-11-28")


def test_shenzhen_jobs_keep_may_22_27_without_global_short_final_flag():
    for job, city in (
        ("exp1/shenzhen20km", None),
        ("real/shenzhen20km", "shenzhen"),
        ("urban_epr/shenzhen20km", None),
        ("smolak/shenzhen20km", None),
        ("exp3/milan_zurich_to_shenzhen20km", None),
    ):
        plan = resolve_window_plan(
            job=job,
            calendar_city=city,
            occupancy_start="2024-05-01",
            occupancy_end="2024-05-27",
            allow_short_final_occupancy=False,
        )
        assert plan.plan_kind == "intended_evaluation_period"
        assert len(plan.windows) == 4
        assert plan.windows[-1] == ("2024-05-22", "2024-05-27", 6, True)
        assert plan.allow_short_final is True
        assert plan.n_skipped_short == 0

    # Exp2 MI→SZ: Milan week-count (1) on Shenzhen dates — not Shenzhen's 4 weeks.
    mi_sz = resolve_window_plan(
        job="exp2/milan__shenzhen20km",
        occupancy_start="2024-05-01",
        occupancy_end="2024-05-27",
        allow_short_final_occupancy=False,
    )
    assert mi_sz.plan_kind == "generated_on_target_calendar"
    assert mi_sz.city == "shenzhen"
    assert len(mi_sz.windows) == 1
    assert mi_sz.windows[0][:2] == ("2024-05-01", "2024-05-07")

    # Exp2 SZ→MI: Shenzhen week-count (4) on Milan dates.
    sz_mi = resolve_window_plan(job="exp2/shenzhen__milan")
    assert sz_mi.plan_kind == "generated_on_target_calendar"
    assert sz_mi.city == "milan"
    assert len(sz_mi.windows) == 4
    assert sz_mi.windows[0][:2] == ("2007-04-01", "2007-04-07")
    assert sz_mi.windows[-1][:2] == ("2007-04-22", "2007-04-28")


def test_source_vs_target_calendars_for_generated_and_real():
    # SZ→MI: 4 weeks starting at Milan eval start (target day_date calendar).
    gen, real = fixed_equal_week_date_windows("shenzhen", "milan")
    assert len(gen) == 4
    assert gen[0][0] == "2007-04-01"
    assert gen[-1][0] == "2007-04-22"
    assert gen[-1][-1] == "2007-04-28"
    assert len(real) == 1
    assert real[0][0] == "2007-04-01"
    assert real[0][-1] == "2007-04-07"

    gen, real = fixed_equal_week_date_windows("milan", "zurich")
    assert len(gen) == 1
    assert gen[0][0] == "2019-11-01"
    assert gen[0][-1] == "2019-11-07"
    assert len(real) == 4
    assert real[-1][-1] == "2019-11-28"

    gen, real = fixed_equal_week_date_windows("milan", "shenzhen")
    assert len(gen) == 1
    assert gen[0][0] == "2024-05-01"
    assert gen[0][-1] == "2024-05-07"
    assert len(real) == 4
    assert real[-1] == [
        (date(2024, 5, 22) + timedelta(days=i)).isoformat() for i in range(6)
    ]


def test_windowed_job_city_mapping_and_relcal_target_output_horizon():
    assert calendar_city_for_windowed_job("exp1/milan") == "milan"
    assert calendar_city_for_windowed_job("exp2/shenzhen20km__zurich") == "zurich"
    assert calendar_city_for_windowed_job("exp2/milan__zurich") == "zurich"
    assert calendar_city_for_windowed_job("exp2/zurich__milan") == "milan"
    assert calendar_city_for_windowed_job("exp3/milan_shenzhen_to_zurich") == "zurich"
    assert calendar_city_for_windowed_job("real/shenzhen20km") == "shenzhen"
    assert calendar_city_for_windowed_job("urban_epr/zurich") == "zurich"
    assert calendar_city_for_windowed_job("smolak/milan") == "milan"
    assert calendar_city_for_windowed_job("exp3/relcal_milan_zurich_to_shenzhen") is None
    assert relcal_mix_id_from_windowed_job(
        "exp3/relcal_zurich_shenzhen_to_milan"
    ) == "relcal_zurich_shenzhen_to_milan"

    # Occupancy shorter than the 28-day output horizon would drop week 4 under
    # the occupancy planner. Policy output horizon keeps four planned weeks.
    relcal = resolve_window_plan(
        job="exp3/relcal_zurich_shenzhen_to_milan",
        occupancy_start="2007-04-01",
        occupancy_end="2007-04-27",
        allow_short_final_occupancy=False,
    )
    assert relcal.plan_kind == "relcal_target_output_horizon"
    assert relcal.city is None
    assert len(relcal.windows) == 4
    assert relcal.n_skipped_short == 0
    assert relcal.windows[0][:2] == ("2007-04-01", "2007-04-07")
    assert relcal.windows[-1][:2] == ("2007-04-22", "2007-04-28")

    without_occupancy = resolve_window_plan(
        job="exp3/relcal_zurich_shenzhen_to_milan"
    )
    assert without_occupancy.windows == relcal.windows

    one_week = resolve_window_plan(job="exp3/relcal_milan_shenzhen_to_zurich")
    assert one_week.plan_kind == "relcal_target_output_horizon"
    assert len(one_week.windows) == 1
    assert one_week.windows[0][:2] == ("2019-11-01", "2019-11-07")


def test_planned_graph_bounds_use_target_dates_with_source_week_count():
    # SZ→MI: 4 Shenzhen weeks placed on Milan evaluation start (day_date target).
    gen, real, duration_city, real_city = planned_equal_week_window_bounds(
        "shenzhen", "milan"
    )
    assert duration_city == "shenzhen"
    assert real_city == "milan"
    assert len(gen) == 4
    assert len(real) == 1
    assert gen[0]["start"] == "2007-04-01"
    assert gen[0]["end"] == "2007-04-07"
    assert gen[-1]["start"] == "2007-04-22"
    assert gen[-1]["end"] == "2007-04-28"
    assert real[0]["start"] == "2007-04-01"

    # MI→ZH: 1 Milan week on Zurich dates (matches online day_date / IMN UIDs).
    gen_mz, real_mz, dur_mz, real_mz_city = planned_equal_week_window_bounds(
        "milan", "zurich"
    )
    assert dur_mz == "milan"
    assert real_mz_city == "zurich"
    assert len(gen_mz) == 1
    assert gen_mz[0]["start"] == "2019-11-01"
    assert gen_mz[0]["end"] == "2019-11-07"
    assert len(real_mz) == 4

    assert uses_intended_graph_calendars("milan", "zurich") is True
    assert uses_intended_graph_calendars(
        "relcal_milan_zurich_to_shenzhen", "shenzhen"
    ) is False
    assert uses_relcal_graph_calendars(
        "relcal_milan_zurich_to_shenzhen", "shenzhen"
    ) is True
    assert is_relcal_mix_id("relcal_milan_zurich_to_shenzhen") is True
    assert is_relcal_mix_id("milan_zurich_to_shenzhen20km") is False


def test_planned_relcal_graph_bounds_are_target_output_horizon_by_intended_target():
    """Generated weeks on target eval start + length; real weeks from target city."""
    gen_misz, real_misz, gen_city, real_city = planned_relcal_graph_window_bounds(
        MIX_MILAN_SHENZHEN_TO_ZURICH, "zurich"
    )
    assert gen_city is None
    assert real_city == "zurich"
    assert len(gen_misz) == 1
    assert gen_misz[0]["start"] == "2019-11-01"
    assert gen_misz[0]["end"] == "2019-11-07"
    assert len(real_misz) == 4
    assert real_misz[-1]["start"] == "2019-11-22"
    assert real_misz[-1]["end"] == "2019-11-28"

    gen_mizh, real_mizh, _, real_city_sz = planned_relcal_graph_window_bounds(
        MIX_MILAN_ZURICH_TO_SHENZHEN, "shenzhen"
    )
    assert real_city_sz == "shenzhen"
    assert len(gen_mizh) == 1
    assert gen_mizh[0]["start"] == "2024-05-01"
    assert gen_mizh[0]["end"] == "2024-05-07"
    assert len(real_mizh) == 4
    assert real_mizh[-1]["start"] == "2024-05-22"
    assert real_mizh[-1]["end"] == "2024-05-27"
    assert real_mizh[-1]["n_dates"] == 6
    assert real_mizh[-1]["is_short_final"] is True

    gen_zhmi, real_zhmi, _, real_city_mi = planned_relcal_graph_window_bounds(
        MIX_ZURICH_SHENZHEN_TO_MILAN, "milan"
    )
    assert real_city_mi == "milan"
    assert len(gen_zhmi) == 4
    assert [b["start"] for b in gen_zhmi] == [
        "2007-04-01",
        "2007-04-08",
        "2007-04-15",
        "2007-04-22",
    ]
    assert gen_zhmi[-1]["end"] == "2007-04-28"
    assert len(real_zhmi) == 1
    assert real_zhmi[0]["start"] == "2007-04-01"
    assert real_zhmi[0]["end"] == "2007-04-07"

    try:
        planned_relcal_graph_window_bounds(
            MIX_MILAN_ZURICH_TO_SHENZHEN, "zurich"
        )
    except KeyError as exc:
        assert "targets" in str(exc)
    else:
        raise AssertionError("mismatched relcal target must not plan bounds")


def test_official_exp3_generated_falls_back_to_target_calendar():
    assert generated_calendar_city("milan_zurich_to_shenzhen20km", "shenzhen") == (
        "shenzhen"
    )
    gen, real = fixed_equal_week_date_windows(
        "milan_zurich_to_shenzhen20km", "shenzhen"
    )
    assert gen == real
    assert len(gen) == 4
    assert gen[-1][-1] == "2024-05-27"


def test_exp3_relative_pair_shapes_unchanged_but_consume_intended_real_bounds():
    assert SOURCE_PERIODS["shenzhen"] == (date(2024, 5, 1), date(2024, 5, 27))
    assert [p.pair_shape for p in MIX_POLICIES.values()] == [(1, 4), (1, 4), (4, 1)]

    sz_real = intended_real_windows("shenzhen")
    assert len(sz_real) == 4
    assert sz_real[-1][0] == date(2024, 5, 22)
    assert sz_real[-1][1] == date(2024, 5, 27)

    m1 = cartesian_pair_inventory(MIX_MILAN_SHENZHEN_TO_ZURICH)
    m2 = cartesian_pair_inventory(MIX_MILAN_ZURICH_TO_SHENZHEN)
    m3 = cartesian_pair_inventory(MIX_ZURICH_SHENZHEN_TO_MILAN)
    assert m1["pair_shape"] == "1x4"
    assert m2["pair_shape"] == "1x4"
    assert m3["pair_shape"] == "4x1"
    assert m1["n_cartesian_pairs"] == m2["n_cartesian_pairs"] == m3["n_cartesian_pairs"] == 4
    assert m2["real_windows"][-1]["start"] == "2024-05-22"
    assert m2["real_windows"][-1]["end"] == "2024-05-27"
    assert m2["real_windows"][-1]["calendar_span_days"] == 6
    assert m2["pairs"][-1]["real_window"] == ["2024-05-22", "2024-05-27"]
    assert m1["pairs"][-1]["real_window"] == ["2019-11-22", "2019-11-28"]
    assert m3["pairs"][-1]["real_window"] == ["2007-04-01", "2007-04-07"]
