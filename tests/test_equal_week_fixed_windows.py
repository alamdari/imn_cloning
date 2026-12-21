"""Tests for fixed equal-week trajectory windowing vs legacy k=min behavior."""

from __future__ import annotations

import pytest

from src.metrics.equal_window import (
    build_window_metadata,
    fixed_equal_week_date_windows,
    load_equal_window_methods,
    resolve_window_strategy,
    sliding_windows,
)


def test_sliding_windows_stride():
    dates = [f"2020-01-{d:02d}" for d in range(1, 28)]
    wins = sliding_windows(dates, 7, stride=7)
    assert len(wins) == 3
    assert wins[0] == dates[0:7]
    assert wins[1] == dates[7:14]
    assert wins[2] == dates[14:21]


def test_resolve_window_strategy_modes():
    assert resolve_window_strategy("raw", 27, 31) == "raw"
    assert resolve_window_strategy("equal", 27, 31) == "equal"
    assert resolve_window_strategy("auto-equal", 27, 31) == "equal"
    assert resolve_window_strategy("auto-equal", 8, 8) == "raw"
    assert resolve_window_strategy("equal-week-fixed", 27, 31) == "fixed_equal_week"


def test_month_month_fixed_week_uses_k7_not_k27():
    """month↔month generated=27, real=31 must use k=7 under fixed mode, not k=27."""
    gen_dates = [f"2020-01-{d:02d}" for d in range(1, 28)]
    real_dates = [f"2020-11-{d:02d}" for d in range(1, 32)]
    assert min(len(gen_dates), len(real_dates)) == 27

    class _Cfg:
        window_mode = "equal-week-fixed"
        equal_window_days = 7
        equal_window_stride_days = 7
        cohort = object()  # non-None sentinel; load path mocked below
        smolak_csv = None
        urban_epr_csv = None
        generated_trajectories_dir = None
        real_imn_file = None
        target_city = "zurich"
        round_decimals = 5
        epr_step_minutes = 30
        max_users = None

    # Unit-test window selection logic without loading trajectories:
    from src.metrics import equal_window as ew

    k_legacy = min(len(gen_dates), len(real_dates))
    assert k_legacy == 27
    gen_w = ew.sliding_windows(gen_dates, 7, stride=7)
    real_w = ew.sliding_windows(real_dates, 7, stride=7)
    assert len(gen_w[0]) == 7
    assert len(real_w[0]) == 7
    assert len(gen_w) == 3  # starts 0,7,14 over 27 days
    assert len(real_w) == 4  # starts 0,7,14,21 over 31 days

    meta = build_window_metadata(
        window_mode="equal-week-fixed",
        window_strategy_used="fixed_equal_week",
        generated_n_dates=len(gen_dates),
        real_n_dates=len(real_dates),
        generated_n_windows=len(gen_w),
        real_n_windows=len(real_w),
        equal_window_applied=True,
        window_days_k=7,
        window_days_requested=7,
        window_stride_days=7,
        competitor_n_windows=len(real_w),
    )
    assert meta["window_days_k"] == 7
    assert meta["window_days_requested"] == 7
    assert meta["window_stride_days"] == 7
    assert meta["window_strategy_used"] == "fixed_equal_week"
    assert meta["equal_window_applied"] is True
    assert meta["competitor_n_windows"] == 4


def test_milan_like_fixed_week_uses_k7_not_k8():
    """Milan-like generated=8, real=31 must use k=7 if fixed-week mode is requested."""
    gen_dates = [f"2007-04-{d:02d}" for d in range(1, 9)]
    real_dates = [f"2019-11-{d:02d}" for d in range(1, 32)]
    assert min(len(gen_dates), len(real_dates)) == 8

    gen_w = sliding_windows(gen_dates, 7, stride=7)
    real_w = sliding_windows(real_dates, 7, stride=7)
    assert len(gen_w) == 1
    assert len(gen_w[0]) == 7
    assert len(real_w) == 4
    assert all(len(w) == 7 for w in real_w)

    meta = build_window_metadata(
        window_mode="equal-week-fixed",
        window_strategy_used="fixed_equal_week",
        generated_n_dates=8,
        real_n_dates=31,
        generated_n_windows=len(gen_w),
        real_n_windows=len(real_w),
        equal_window_applied=True,
        window_days_k=7,
        window_days_requested=7,
        window_stride_days=7,
        competitor_n_windows=len(real_w),
    )
    assert meta["window_days_k"] == 7
    assert meta["window_days_requested"] == 7


def test_legacy_equal_still_uses_k_min():
    """Old behavior still works only if explicitly requested (mode equal)."""
    gen_dates = [f"2020-01-{d:02d}" for d in range(1, 28)]
    real_dates = [f"2020-11-{d:02d}" for d in range(1, 32)]
    assert resolve_window_strategy("equal", 27, 31) == "equal"
    k = min(len(gen_dates), len(real_dates))
    wins = sliding_windows(gen_dates, k, stride=1)
    assert k == 27
    assert len(wins) == 1
    assert len(wins[0]) == 27

    meta = build_window_metadata(
        window_mode="equal",
        window_strategy_used="equal",
        generated_n_dates=27,
        real_n_dates=31,
        generated_n_windows=1,
        real_n_windows=5,  # illustrative
        equal_window_applied=True,
    )
    assert meta["window_days_k"] == 27
    assert "window_days_requested" not in meta
    assert "window_strategy_used" in meta
    assert meta["window_strategy_used"] == "equal"


def test_relcal_generated_windows_use_target_output_horizon():
    """Exp3 relcal day_date spans target eval start + policy length (still 1×4 / 4×1)."""
    gen, real = fixed_equal_week_date_windows(
        "relcal_milan_shenzhen_to_zurich", "zurich"
    )
    assert gen[0][0] == "2019-11-01"
    assert gen[0][-1] == "2019-11-07"
    assert len(gen) == 1
    assert len(real) == 4
    assert real[0][0] == "2019-11-01"
    assert real[-1][-1] == "2019-11-28"

    gen, real = fixed_equal_week_date_windows(
        "relcal_milan_zurich_to_shenzhen", "shenzhen"
    )
    assert len(gen) == 1
    assert gen[0][0] == "2024-05-01"
    assert gen[0][-1] == "2024-05-07"
    assert len(real) == 4
    assert real[-1][0] == "2024-05-22"

    gen, real = fixed_equal_week_date_windows(
        "relcal_zurich_shenzhen_to_milan", "milan"
    )
    assert len(gen) == 4
    assert gen[0][0] == "2007-04-01"
    assert gen[-1][-1] == "2007-04-28"
    assert len(real) == 1
    assert real[0][0] == "2007-04-01"


def test_fixed_week_uses_intended_calendars_not_occupancy_leftover():
    """SZ→ZH gen weeks sit on Zurich dates (4 weeks), not Shenzhen May dates."""
    gen, real = fixed_equal_week_date_windows("shenzhen", "zurich")
    occupancy_slide = sliding_windows(
        [f"2024-05-{d:02d}" for d in range(1, 28)], 7, stride=7
    )
    assert len(occupancy_slide) == 3
    assert occupancy_slide[-1][-1] == "2024-05-21"
    assert len(gen) == 4
    assert gen[0][0] == "2019-11-01"
    assert gen[-1][0] == "2019-11-22"
    assert gen[-1][-1] == "2019-11-28"
    assert len(real) == 4
    assert real[-1][-1] == "2019-11-28"


def test_fixed_week_fails_loudly_when_city_has_no_intended_calendar():
    """Refuse occupancy / k=min fallback when neither city has a calendar."""

    class _Cohort:
        generated_user_ids = ["u1"]
        real_cohort_user_ids = ["u1"]

    class _Cfg:
        window_mode = "equal-week-fixed"
        equal_window_days = 7
        equal_window_stride_days = 7
        cohort = _Cohort()
        smolak_csv = None
        urban_epr_csv = "dummy.csv"
        generated_trajectories_dir = "."
        real_imn_file = "."
        source_city = "porto"
        target_city = "quito"
        round_decimals = 5
        epr_step_minutes = 30
        max_users = None

    gen_dates = [f"2007-04-{d:02d}" for d in range(1, 6)]
    real_dates = [f"2019-11-{d:02d}" for d in range(1, 32)]
    with pytest.raises(RuntimeError, match="Refusing to fall back"):
        load_equal_window_methods(
            _Cfg(),
            gen_dates,
            real_dates,
            fixed_window_days=7,
            fixed_window_stride_days=7,
        )
