"""Paired-window scoring for equal-week-fixed trajectory evaluation (Cartesian)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.compute_mobility_quality_measures import (
    MethodData,
    RunConfig,
    UserProfile,
    aggregate_paired_window_measure_results,
    filter_method_data_to_window,
    measure_jl,
    run_trajectory_measures_paired_windows,
    slice_methods_for_window_pair,
)
from src.metrics.equal_window import resolve_window_strategy, sliding_windows


def _profile(uid: str, segments: list[float]) -> UserProfile:
    return UserProfile(user_id=uid, movement_segments_m=list(segments), stay_events=[])


def _toy_config() -> RunConfig:
    return RunConfig(
        generated_trajectories_dir=None,
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=Path("."),
        real_graph_imn_file=None,
        output_dir=Path("/tmp/eqweek_paired_test"),
        target_city="zurich",
        source_city="shenzhen20km",
        round_decimals=5,
        epr_step_minutes=30,
        jsd_bins=10,
        max_users=None,
        measures=("JL",),
        generated_imn_file=None,
        urban_epr_imn_file=None,
        smolak_imn_file=None,
        graph_top_m=3,
        k_tm=10,
        k_dm=10,
        kmeans_seed=42,
        window_mode="equal-week-fixed",
        st_delta=15,
        st_include_empty=False,
        etr_delta_edge=2,
        grid_cell_km=1.0,
        equal_window_days=7,
        equal_window_stride_days=7,
    )


def test_filter_and_slice_by_window_suffix():
    imn = MethodData(
        "imn",
        {
            "u1__2020-01-01__2020-01-07": _profile("u1__2020-01-01__2020-01-07", [1.0]),
            "u1__2020-01-08__2020-01-14": _profile("u1__2020-01-08__2020-01-14", [100.0]),
        },
    )
    real = MethodData(
        "real",
        {
            "r1__2019-11-01__2019-11-07": _profile("r1__2019-11-01__2019-11-07", [1.1]),
            "r1__2019-11-08__2019-11-14": _profile("r1__2019-11-08__2019-11-14", [100.1]),
            "r1__2019-11-15__2019-11-21": _profile("r1__2019-11-15__2019-11-21", [999.0]),
        },
    )
    methods = {"imn": imn, "real": real}
    sliced = slice_methods_for_window_pair(
        methods,
        generated_start="2020-01-01",
        generated_end="2020-01-07",
        real_start="2019-11-01",
        real_end="2019-11-07",
    )
    assert set(sliced["imn"].users) == {"u1__2020-01-01__2020-01-07"}
    assert set(sliced["real"].users) == {"r1__2019-11-01__2019-11-07"}
    only_w2 = filter_method_data_to_window(imn, "2020-01-08", "2020-01-14")
    assert set(only_w2.users) == {"u1__2020-01-08__2020-01-14"}


def test_paired_mean_not_pooled_jsd():
    """Final score = mean of Cartesian pair scores, not score(pool(G), pool(R))."""
    methods = {
        "imn": MethodData(
            "imn",
            {
                "g__2020-01-01__2020-01-07": _profile(
                    "g__2020-01-01__2020-01-07", [10.0, 11.0, 12.0, 10.5]
                ),
                "g__2020-01-08__2020-01-14": _profile(
                    "g__2020-01-08__2020-01-14", [10.0, 11.0, 9.5, 10.2]
                ),
            },
        ),
        "real": MethodData(
            "real",
            {
                "r__2019-11-01__2019-11-07": _profile(
                    "r__2019-11-01__2019-11-07", [10.1, 10.8, 11.5, 10.3]
                ),
                "r__2019-11-08__2019-11-14": _profile(
                    "r__2019-11-08__2019-11-14", [500.0, 520.0, 480.0, 510.0]
                ),
            },
        ),
    }
    config = _toy_config()
    gen_bounds = [
        {"start": "2020-01-01", "end": "2020-01-07", "n_dates": 7},
        {"start": "2020-01-08", "end": "2020-01-14", "n_dates": 7},
    ]
    real_bounds = [
        {"start": "2019-11-01", "end": "2019-11-07", "n_dates": 7},
        {"start": "2019-11-08", "end": "2019-11-14", "n_dates": 7},
    ]
    window_metadata = {
        "generated_window_bounds": gen_bounds,
        "real_window_bounds": real_bounds,
        "competitor_n_windows": 2,
        "window_days_requested": 7,
        "window_stride_days": 7,
        "window_strategy_used": "fixed_equal_week",
    }

    pair_scores = []
    for g in gen_bounds:
        for r in real_bounds:
            sliced = slice_methods_for_window_pair(
                methods,
                generated_start=g["start"],
                generated_end=g["end"],
                real_start=r["start"],
                real_end=r["end"],
            )
            pair_scores.append(
                measure_jl(sliced, config).summary_section["jsd_vs_real"]["imn"]
            )
    expected_mean = float(np.mean(pair_scores))
    assert len(pair_scores) == 4  # 2×2 Cartesian

    pooled = measure_jl(methods, config).summary_section["jsd_vs_real"]["imn"]
    assert abs(pooled - expected_mean) > 1e-6

    results, meta = run_trajectory_measures_paired_windows(
        methods, ("JL",), config, window_metadata
    )
    got = results["JL"].summary_section["jsd_vs_real"]["imn"]
    assert abs(got - expected_mean) < 1e-9
    assert meta["window_score_policy"] == "paired_window_mean"
    assert meta["window_pairing"] == "cartesian_product"
    assert meta["n_window_pairs"] == 4
    assert results["JL"].summary_section["window_pairing"] == "cartesian_product"
    assert results["JL"].summary_section["jsd_vs_real_n_valid_windows"]["imn"] == 4


def test_cartesian_1x4_mean_of_four_pair_scores():
    """One generated week × four real weeks → four scores; report is their mean."""
    gen_bounds = [{"start": "2007-04-01", "end": "2007-04-07", "n_dates": 7}]
    real_bounds = [
        {"start": "2019-11-01", "end": "2019-11-07", "n_dates": 7},
        {"start": "2019-11-08", "end": "2019-11-14", "n_dates": 7},
        {"start": "2019-11-15", "end": "2019-11-21", "n_dates": 7},
        {"start": "2019-11-22", "end": "2019-11-28", "n_dates": 7},
    ]
    methods = {
        "imn": MethodData(
            "imn",
            {
                "g__2007-04-01__2007-04-07": _profile(
                    "g__2007-04-01__2007-04-07", [10.0, 11.0, 12.0, 10.5]
                )
            },
        ),
        "real": MethodData(
            "real",
            {
                f"r__{b['start']}__{b['end']}": _profile(
                    f"r__{b['start']}__{b['end']}",
                    [10.0 + i, 11.0 + i, 12.0 + i, 10.5 + i],
                )
                for i, b in enumerate(real_bounds)
            },
        ),
        "urban_epr": MethodData(
            "urban_epr",
            {
                f"e__{b['start']}__{b['end']}": _profile(
                    f"e__{b['start']}__{b['end']}",
                    [20.0 + i, 21.0 + i, 22.0 + i],
                )
                for i, b in enumerate(real_bounds)
            },
        ),
    }
    config = _toy_config()
    meta_in = {
        "generated_window_bounds": gen_bounds,
        "real_window_bounds": real_bounds,
        "competitor_n_windows": 4,
        "window_days_requested": 7,
        "window_stride_days": 7,
    }
    pair_scores = []
    for r in real_bounds:
        sliced = slice_methods_for_window_pair(
            methods,
            generated_start=gen_bounds[0]["start"],
            generated_end=gen_bounds[0]["end"],
            real_start=r["start"],
            real_end=r["end"],
        )
        pair_scores.append(measure_jl(sliced, config).summary_section["jsd_vs_real"]["imn"])
    assert len(pair_scores) == 4
    expected = float(np.mean(pair_scores))

    results, meta = run_trajectory_measures_paired_windows(
        methods, ("JL",), config, meta_in
    )
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 1
    assert meta["real_n_windows"] == 4
    assert meta["window_pairing"] == "cartesian_product"
    got = results["JL"].summary_section["jsd_vs_real"]["imn"]
    assert abs(got - expected) < 1e-9

    jl_rows = meta["window_level_scores"]["JL"]
    imn_rows = [row for row in jl_rows if row["method"] == "imn"]
    assert len(imn_rows) == 4
    assert {row["real_window_index"] for row in imn_rows} == {0, 1, 2, 3}
    assert {row["generated_window_index"] for row in imn_rows} == {0}
    assert all(row["status"] == "valid" for row in imn_rows)
    assert abs(float(np.mean([row["value"] for row in imn_rows])) - expected) < 1e-9

    # Competitors also scored on each real week
    epr_rows = [row for row in jl_rows if row["method"] == "urban_epr"]
    assert len(epr_rows) == 4
    assert {row["real_window_index"] for row in epr_rows} == {0, 1, 2, 3}


def test_cartesian_4x1():
    """Four generated weeks × one real week → four pairs."""
    gen_bounds = [
        {"start": f"2020-01-{1+7*i:02d}", "end": f"2020-01-{7+7*i:02d}", "n_dates": 7}
        for i in range(4)
    ]
    # Fix January overflow for i=3: Jan 22-28
    gen_bounds = [
        {"start": "2020-01-01", "end": "2020-01-07", "n_dates": 7},
        {"start": "2020-01-08", "end": "2020-01-14", "n_dates": 7},
        {"start": "2020-01-15", "end": "2020-01-21", "n_dates": 7},
        {"start": "2020-01-22", "end": "2020-01-28", "n_dates": 7},
    ]
    real_bounds = [{"start": "2019-11-01", "end": "2019-11-07", "n_dates": 7}]
    methods = {
        "imn": MethodData(
            "imn",
            {
                f"g__{b['start']}__{b['end']}": _profile(
                    f"g__{b['start']}__{b['end']}", [10.0 + i, 11.0, 12.0]
                )
                for i, b in enumerate(gen_bounds)
            },
        ),
        "real": MethodData(
            "real",
            {
                "r__2019-11-01__2019-11-07": _profile(
                    "r__2019-11-01__2019-11-07", [10.0, 11.0, 12.0]
                )
            },
        ),
    }
    config = _toy_config()
    meta_in = {
        "generated_window_bounds": gen_bounds,
        "real_window_bounds": real_bounds,
        "competitor_n_windows": 1,
        "window_days_requested": 7,
        "window_stride_days": 7,
    }
    pair_scores = []
    for g in gen_bounds:
        sliced = slice_methods_for_window_pair(
            methods,
            generated_start=g["start"],
            generated_end=g["end"],
            real_start=real_bounds[0]["start"],
            real_end=real_bounds[0]["end"],
        )
        pair_scores.append(measure_jl(sliced, config).summary_section["jsd_vs_real"]["imn"])
    expected = float(np.mean(pair_scores))
    results, meta = run_trajectory_measures_paired_windows(
        methods, ("JL",), config, meta_in
    )
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 4
    assert meta["real_n_windows"] == 1
    assert abs(results["JL"].summary_section["jsd_vs_real"]["imn"] - expected) < 1e-9
    imn_rows = [r for r in meta["window_level_scores"]["JL"] if r["method"] == "imn"]
    assert {r["generated_window_index"] for r in imn_rows} == {0, 1, 2, 3}
    assert {r["real_window_index"] for r in imn_rows} == {0}


def test_cartesian_4x4():
    """Four × four → 16 pairs; reported score is mean of all 16."""
    gen_bounds = [
        {"start": "2020-01-01", "end": "2020-01-07", "n_dates": 7},
        {"start": "2020-01-08", "end": "2020-01-14", "n_dates": 7},
        {"start": "2020-01-15", "end": "2020-01-21", "n_dates": 7},
        {"start": "2020-01-22", "end": "2020-01-28", "n_dates": 7},
    ]
    real_bounds = [
        {"start": "2019-11-01", "end": "2019-11-07", "n_dates": 7},
        {"start": "2019-11-08", "end": "2019-11-14", "n_dates": 7},
        {"start": "2019-11-15", "end": "2019-11-21", "n_dates": 7},
        {"start": "2019-11-22", "end": "2019-11-28", "n_dates": 7},
    ]
    methods = {
        "imn": MethodData(
            "imn",
            {
                f"g__{b['start']}__{b['end']}": _profile(
                    f"g__{b['start']}__{b['end']}", [10.0 + gi, 11.0, 12.0]
                )
                for gi, b in enumerate(gen_bounds)
            },
        ),
        "real": MethodData(
            "real",
            {
                f"r__{b['start']}__{b['end']}": _profile(
                    f"r__{b['start']}__{b['end']}", [10.0 + rj, 11.0, 12.0]
                )
                for rj, b in enumerate(real_bounds)
            },
        ),
    }
    config = _toy_config()
    meta_in = {
        "generated_window_bounds": gen_bounds,
        "real_window_bounds": real_bounds,
        "competitor_n_windows": 4,
        "window_days_requested": 7,
        "window_stride_days": 7,
    }
    pair_scores = []
    for g in gen_bounds:
        for r in real_bounds:
            sliced = slice_methods_for_window_pair(
                methods,
                generated_start=g["start"],
                generated_end=g["end"],
                real_start=r["start"],
                real_end=r["end"],
            )
            pair_scores.append(
                measure_jl(sliced, config).summary_section["jsd_vs_real"]["imn"]
            )
    assert len(pair_scores) == 16
    expected = float(np.mean(pair_scores))
    results, meta = run_trajectory_measures_paired_windows(
        methods, ("JL",), config, meta_in
    )
    assert meta["n_window_pairs"] == 16
    assert abs(results["JL"].summary_section["jsd_vs_real"]["imn"] - expected) < 1e-9
    std = results["JL"].summary_section["jsd_vs_real_std"]["imn"]
    assert abs(std - float(np.std(pair_scores, ddof=0))) < 1e-9


def test_aggregate_records_std_and_policy():
    from scripts.compute_mobility_quality_measures import MeasureResult

    r1 = MeasureResult(
        "JL",
        {},
        {},
        {"jsd_vs_real": {"imn": 0.1, "urban_epr": 0.2}, "n_users": {"imn": 2, "real": 2}},
    )
    r2 = MeasureResult(
        "JL",
        {},
        {},
        {"jsd_vs_real": {"imn": 0.3, "urban_epr": 0.4}, "n_users": {"imn": 2, "real": 2}},
    )
    pairs = [
        {
            "generated_window_index": 0,
            "real_window_index": 0,
            "generated_start": "a",
            "generated_end": "b",
            "real_start": "c",
            "real_end": "d",
            "status": "valid",
        },
        {
            "generated_window_index": 0,
            "real_window_index": 1,
            "generated_start": "a",
            "generated_end": "b",
            "real_start": "e",
            "real_end": "f",
            "status": "valid",
        },
    ]
    agg = aggregate_paired_window_measure_results(
        [r1, r2],
        n_window_pairs=2,
        generated_n_windows=1,
        real_n_windows=2,
        competitor_n_windows=2,
        window_days_requested=7,
        window_stride_days=7,
        pair_records=pairs,
        window_pairing="cartesian_product",
    )
    assert agg.summary_section["jsd_vs_real"]["imn"] == pytest.approx(0.2)
    assert agg.summary_section["jsd_vs_real_std"]["imn"] == pytest.approx(0.1)
    assert agg.summary_section["window_pairing"] == "cartesian_product"
    assert agg.summary_section["jsd_vs_real_n_failed_windows"]["imn"] == 0
    df = agg.detail_tables["distributions/per_window_scores_JL.csv"]
    assert "generated_window_index" in df.columns
    assert "status" in df.columns


def test_legacy_equal_mode_unchanged_resolve():
    assert resolve_window_strategy("equal", 27, 31) == "equal"
    assert resolve_window_strategy("equal-week-fixed", 27, 31) == "fixed_equal_week"
    assert len(sliding_windows([f"d{i}" for i in range(27)], 7, stride=7)) == 3
    # 6 trailing observation dates do not form a 7-day window (no padding)
    dates = [f"2024-05-{d:02d}" for d in range(1, 28)]  # 27 days
    wins = sliding_windows(dates, 7, stride=7)
    assert len(wins) == 3
    assert wins[-1][-1] == "2024-05-21"
    leftover = [d for d in dates if d > wins[-1][-1]]
    assert len(leftover) == 6


def test_all_nan_windows_fail_loudly():
    from scripts.compute_mobility_quality_measures import MeasureResult

    r1 = MeasureResult("JL", {}, {}, {"jsd_vs_real": {"imn": float("nan")}})
    r2 = MeasureResult("JL", {}, {}, {"jsd_vs_real": {"imn": float("nan")}})
    with pytest.raises(RuntimeError, match="all .* window-pair scores are NaN"):
        aggregate_paired_window_measure_results(
            [r1, r2],
            n_window_pairs=2,
            generated_n_windows=1,
            real_n_windows=2,
            competitor_n_windows=2,
            window_days_requested=7,
            window_stride_days=7,
        )
