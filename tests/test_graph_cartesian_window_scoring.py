"""Graph/IMN Cartesian equal-week pairing tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.compute_mobility_quality_measures import (
    RunConfig,
    discover_windowed_imn_bounds,
    filter_imn_method_data_to_window,
    methods_look_windowed,
    run_graph_measures,
    run_graph_measures_paired_windows,
    run_graph_quality_cell,
    should_run_graph_paired_windows,
    slice_imn_methods_for_window_pair,
)
from src.config.evaluation_calendars import (
    planned_equal_week_window_bounds,
    planned_relcal_graph_window_bounds,
)
from src.synthetic.exp3_relative_calendar import (
    MIX_MILAN_SHENZHEN_TO_ZURICH,
    MIX_MILAN_ZURICH_TO_SHENZHEN,
    MIX_ZURICH_SHENZHEN_TO_MILAN,
)
from src.metrics.imn_cloning_cohort import CohortResolution
from src.metrics.imn_graph import ImnMethodData, ImnUserGraph, assign_prototypes, fit_prototypes


def _iso(date_str: str) -> str:
    return date_str.replace("-", "")


def _ni(n_nodes: float) -> dict:
    return {
        "n_nodes": float(n_nodes),
        "n_edges": float(max(n_nodes - 1, 0)),
        "total_transitions": float(max(n_nodes, 1)),
        "density": 0.1,
        "reciprocity": 0.2,
        "avg_total_degree": 1.0,
        "diameter_lcc": 2.0,
    }


def _user(uid: str, n_nodes: float, *, tm_shift: float = 0.0) -> ImnUserGraph:
    tm = np.full(16, 1.0 / 16.0, dtype=float)
    tm[0] += tm_shift
    tm = tm / tm.sum()
    dm = np.linspace(100.0 + tm_shift * 10, 400.0, 16, dtype=float)
    return ImnUserGraph(
        user_id=uid,
        ni=_ni(n_nodes),
        tm_vector=tm,
        dm_vector=dm,
    )


def _toy_graph_config() -> RunConfig:
    return RunConfig(
        generated_trajectories_dir=None,
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=Path("."),
        real_graph_imn_file=None,
        output_dir=Path("/tmp/eqweek_graph_paired_test"),
        target_city="zurich",
        source_city="milan",
        round_decimals=5,
        epr_step_minutes=30,
        jsd_bins=10,
        max_users=None,
        measures=("NI_n_nodes", "TM"),
        generated_imn_file=None,
        urban_epr_imn_file=None,
        smolak_imn_file=None,
        graph_top_m=3,
        k_tm=2,
        k_dm=2,
        kmeans_seed=42,
        window_mode="raw",
        st_delta=15,
        st_include_empty=False,
        etr_delta_edge=2,
        grid_cell_km=1.0,
    )


def test_discover_and_slice_graph_windows():
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                "g1__w20070401_20070407": _user("g1__w20070401_20070407", 5),
                "g1__w20070408_20070414": _user("g1__w20070408_20070414", 8),
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                "r1__w20191101_20191107": _user("r1__w20191101_20191107", 5),
                "r1__w20191108_20191114": _user("r1__w20191108_20191114", 9),
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                "e1__w20191101_20191107": _user("e1__w20191101_20191107", 6),
                "e1__w20191108_20191114": _user("e1__w20191108_20191114", 7),
            },
        ),
        "smolak": ImnMethodData(
            "smolak",
            {
                "s1__w20191101_20191107": _user("s1__w20191101_20191107", 6),
                "s1__w20191108_20191114": _user("s1__w20191108_20191114", 7),
            },
        ),
    }
    assert len(discover_windowed_imn_bounds(methods["imn"].users)) == 2
    sliced = slice_imn_methods_for_window_pair(
        methods,
        generated_start="2007-04-01",
        generated_end="2007-04-07",
        real_start="2019-11-08",
        real_end="2019-11-14",
    )
    assert set(sliced["imn"].users) == {"g1__w20070401_20070407"}
    assert set(sliced["real"].users) == {"r1__w20191108_20191114"}
    assert set(sliced["urban_epr"].users) == {"e1__w20191108_20191114"}
    assert set(sliced["smolak"].users) == {"s1__w20191108_20191114"}
    assert (
        filter_imn_method_data_to_window(
            methods["imn"], "2019-11-01", "2019-11-07"
        ).users
        == {}
    )


def test_graph_cartesian_1x4_mean_matches_pair_scores():
    # MI→ZH: generated week sits on Zurich (target) calendar.
    gen_bounds = [("2019-11-01", "2019-11-07")]
    real_bounds = [
        ("2019-11-01", "2019-11-07"),
        ("2019-11-08", "2019-11-14"),
        ("2019-11-15", "2019-11-21"),
        ("2019-11-22", "2019-11-28"),
    ]
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 4 + u, tm_shift=0.01 * u
                )
                for u in range(8)
                for gs, ge in gen_bounds
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 5 + u + rj, tm_shift=0.02 * rj
                )
                for u in range(10)
                for rj, (rs, re) in enumerate(real_bounds)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 6 + u, tm_shift=0.03 * rj
                )
                for u in range(8)
                for rj, (rs, re) in enumerate(real_bounds)
            },
        ),
    }
    config = _toy_graph_config()
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes", "TM"), config
    )
    assert meta["window_pairing"] == "cartesian_product"
    assert meta["calendar_plan"] == "intended_evaluation_period"
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 1
    assert meta["real_n_windows"] == 4
    assert meta["n_failed_pairs"] == 0
    assert meta["unexpected_generated_window_bounds"] == []
    assert meta["missing_generated_window_bounds"] == []

    for code in ("NI_n_nodes", "TM"):
        pair_vals_imn = []
        pair_vals_epr = []
        for rs, re in real_bounds:
            sliced = slice_imn_methods_for_window_pair(
                methods,
                generated_start=gen_bounds[0][0],
                generated_end=gen_bounds[0][1],
                real_start=rs,
                real_end=re,
            )
            fits = None
            if code == "TM":
                fits = fit_prototypes(
                    sliced["real"].users, k_tm=2, k_dm=2, seed=42
                )
                assign_prototypes(sliced, fits)
            one = run_graph_measures(sliced, (code,), config, fits)[code]
            pair_vals_imn.append(one.summary_section["jsd_vs_real"]["imn"])
            pair_vals_epr.append(one.summary_section["jsd_vs_real"]["urban_epr"])
        assert abs(
            results[code].summary_section["jsd_vs_real"]["imn"]
            - float(np.mean(pair_vals_imn))
        ) < 1e-9
        assert abs(
            results[code].summary_section["jsd_vs_real"]["urban_epr"]
            - float(np.mean(pair_vals_epr))
        ) < 1e-9
        assert results[code].summary_section["jsd_vs_real_n_valid_windows"]["imn"] == 4
        rows = [r for r in meta["window_level_scores"][code] if r["method"] == "imn"]
        assert len(rows) == 4
        assert {r["real_window_index"] for r in rows} == {0, 1, 2, 3}
        assert all(r["status"] == "valid" for r in rows)


def test_discover_and_score_sz_to_mi_fourth_week():
    """SZ→MI planned gen weeks use Milan dates; fourth week scores when present."""
    gen_bounds = _milan_aligned_sz_duration_weeks(include_fourth=True)
    real_bounds = [("2007-04-01", "2007-04-07")]
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 4 + u + gi, tm_shift=0.01 * gi
                )
                for u in range(6)
                for gi, (gs, ge) in enumerate(gen_bounds)
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 5 + u, tm_shift=0.02 * u
                )
                for u in range(8)
                for rs, re in real_bounds
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 6 + u, tm_shift=0.015 * u
                )
                for u in range(6)
                for rs, re in real_bounds
            },
        ),
    }
    discovered = discover_windowed_imn_bounds(methods["imn"].users)
    assert [b["start"] for b in discovered] == [g[0] for g in gen_bounds]
    assert discovered[-1]["start"] == "2007-04-22"
    assert discovered[-1]["end"] == "2007-04-28"
    config = _toy_graph_config()
    config.source_city = "shenzhen"
    config.target_city = "milan"
    _results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["generated_n_windows"] == 4
    assert meta["real_n_windows"] == 1
    assert meta["n_window_pairs"] == 4
    last = meta["window_pair_records"][-1]
    assert last["generated_start"] == "2007-04-22"
    assert last["generated_end"] == "2007-04-28"
    assert last["real_start"] == "2007-04-01"
    assert last["status"] == "valid"


def test_graph_cartesian_4x4():
    # SZ→ZH: generated weeks sit on Zurich (target) calendar.
    gen_bounds = [
        ("2019-11-01", "2019-11-07"),
        ("2019-11-08", "2019-11-14"),
        ("2019-11-15", "2019-11-21"),
        ("2019-11-22", "2019-11-28"),
    ]
    real_bounds = [
        ("2019-11-01", "2019-11-07"),
        ("2019-11-08", "2019-11-14"),
        ("2019-11-15", "2019-11-21"),
        ("2019-11-22", "2019-11-28"),
    ]
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 3 + u + gi, tm_shift=0.01 * gi
                )
                for u in range(6)
                for gi, (gs, ge) in enumerate(gen_bounds)
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 4 + u + rj, tm_shift=0.02 * rj
                )
                for u in range(8)
                for rj, (rs, re) in enumerate(real_bounds)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 5 + u, tm_shift=0.015 * rj
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(real_bounds)
            },
        ),
    }
    config = _toy_graph_config()
    config.source_city = "shenzhen"
    config.target_city = "zurich"
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["calendar_plan"] == "intended_evaluation_period"
    assert meta["n_window_pairs"] == 16
    assert meta["generated_window_bounds"][-1]["start"] == "2019-11-22"
    assert meta["generated_window_bounds"][-1]["end"] == "2019-11-28"
    pair_vals = []
    for gs, ge in gen_bounds:
        for rs, re in real_bounds:
            sliced = slice_imn_methods_for_window_pair(
                methods,
                generated_start=gs,
                generated_end=ge,
                real_start=rs,
                real_end=re,
            )
            one = run_graph_measures(sliced, ("NI_n_nodes",), config, None)["NI_n_nodes"]
            pair_vals.append(one.summary_section["jsd_vs_real"]["imn"])
    expected = float(np.mean(pair_vals))
    got = results["NI_n_nodes"].summary_section["jsd_vs_real"]["imn"]
    assert abs(got - expected) < 1e-9
    std = results["NI_n_nodes"].summary_section["jsd_vs_real_std"]["imn"]
    assert abs(std - float(np.std(pair_vals, ddof=0))) < 1e-9


def _shenzhen_weeks(*, include_fourth: bool):
    """Target=Shenzhen real/competitor weeks (intended Shenzhen calendar)."""
    weeks = [
        ("2024-05-01", "2024-05-07"),
        ("2024-05-08", "2024-05-14"),
        ("2024-05-15", "2024-05-21"),
    ]
    if include_fourth:
        weeks.append(("2024-05-22", "2024-05-27"))
    return weeks


def _milan_aligned_sz_duration_weeks(*, include_fourth: bool):
    """SZ→MI generated weeks: Shenzhen week-count on Milan evaluation start."""
    weeks = [
        ("2007-04-01", "2007-04-07"),
        ("2007-04-08", "2007-04-14"),
        ("2007-04-15", "2007-04-21"),
    ]
    if include_fourth:
        weeks.append(("2007-04-22", "2007-04-28"))
    return weeks


def test_missing_generated_fourth_week_stays_in_inventory():
    """Fourth SZ-duration week on Milan dates stays planned when gen IMNs omit it."""
    gen_weeks = _milan_aligned_sz_duration_weeks(include_fourth=False)
    real_weeks = [("2007-04-01", "2007-04-07")]
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 4 + u + gi
                )
                for u in range(6)
                for gi, (gs, ge) in enumerate(gen_weeks)
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 5 + u
                )
                for u in range(8)
                for rs, re in real_weeks
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rs, re in real_weeks
            },
        ),
    }
    config = _toy_graph_config()
    config.source_city = "shenzhen"
    config.target_city = "milan"
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    planned_gen, planned_real, _, _ = planned_equal_week_window_bounds(
        "shenzhen", "milan"
    )
    assert len(planned_gen) == 4
    assert planned_gen[-1]["start"] == "2007-04-22"
    assert planned_gen[-1]["end"] == "2007-04-28"
    assert meta["calendar_plan"] == "intended_evaluation_period"
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 4
    assert meta["real_n_windows"] == 1
    assert meta["n_failed_pairs"] == 1
    records = meta["window_pair_records"]
    assert [(r["generated_start"], r["generated_end"]) for r in records] == [
        (b["start"], b["end"]) for b in planned_gen
    ]
    assert records[-1]["status"] == "failed"
    assert records[-1]["generated_start"] == "2007-04-22"
    assert records[-1]["generated_end"] == "2007-04-28"
    assert "imn has no windowed IMNs" in str(records[-1]["error"])
    assert all(r["status"] == "valid" for r in records[:-1])
    assert meta["missing_generated_window_bounds"][-1]["start"] == "2007-04-22"
    assert meta["missing_real_window_bounds"] == []
    sliced_last = slice_imn_methods_for_window_pair(
        methods,
        generated_start="2007-04-22",
        generated_end="2007-04-28",
        real_start="2007-04-01",
        real_end="2007-04-07",
    )
    assert sliced_last["imn"].users == {}
    assert sliced_last["real"].users
    assert sliced_last["urban_epr"].users
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_failed_windows"]["imn"] == 1
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_valid_windows"]["imn"] == 3


def test_missing_real_fourth_week_stays_in_inventory():
    """Shenzhen May 22–27 is planned even when real/competitor IMNs omit it."""
    # MI→SZ: generated week sits on Shenzhen (target) calendar.
    gen_weeks = [("2024-05-01", "2024-05-07")]
    real_weeks = _shenzhen_weeks(include_fourth=False)
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 4 + u
                )
                for u in range(6)
                for gs, ge in gen_weeks
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 5 + u + rj
                )
                for u in range(8)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        ),
        "smolak": ImnMethodData(
            "smolak",
            {
                f"s{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"s{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        ),
    }
    config = _toy_graph_config()
    config.source_city = "milan"
    config.target_city = "shenzhen"
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    _planned_gen, planned_real, _, _ = planned_equal_week_window_bounds(
        "milan", "shenzhen"
    )
    assert len(planned_real) == 4
    assert planned_real[-1]["end"] == "2024-05-27"
    assert meta["n_window_pairs"] == 4
    assert meta["real_n_windows"] == 4
    assert meta["n_failed_pairs"] == 1
    records = meta["window_pair_records"]
    assert [(r["real_start"], r["real_end"]) for r in records] == [
        (b["start"], b["end"]) for b in planned_real
    ]
    assert records[-1]["status"] == "failed"
    assert records[-1]["real_start"] == "2024-05-22"
    assert records[-1]["real_end"] == "2024-05-27"
    assert "real has no windowed IMNs" in str(records[-1]["error"])
    assert meta["missing_real_window_bounds"][-1]["end"] == "2024-05-27"
    assert meta["missing_urban_epr_window_bounds"][-1]["end"] == "2024-05-27"
    assert meta["missing_smolak_window_bounds"][-1]["end"] == "2024-05-27"
    sliced_valid = slice_imn_methods_for_window_pair(
        methods,
        generated_start="2024-05-01",
        generated_end="2024-05-07",
        real_start="2024-05-15",
        real_end="2024-05-21",
    )
    assert sliced_valid["urban_epr"].users
    assert sliced_valid["smolak"].users
    sliced_missing = slice_imn_methods_for_window_pair(
        methods,
        generated_start="2024-05-01",
        generated_end="2024-05-07",
        real_start="2024-05-22",
        real_end="2024-05-27",
    )
    assert sliced_missing["imn"].users
    assert sliced_missing["real"].users == {}
    assert sliced_missing["urban_epr"].users == {}
    assert sliced_missing["smolak"].users == {}
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_failed_windows"]["imn"] == 1
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_valid_windows"]["imn"] == 3


def _milan_to_shenzhen_methods(*, epr_fourth: bool, smolak_fourth: bool):
    gen_weeks = [("2024-05-01", "2024-05-07")]
    real_weeks = _shenzhen_weeks(include_fourth=True)
    epr_weeks = _shenzhen_weeks(include_fourth=epr_fourth)
    smolak_weeks = _shenzhen_weeks(include_fourth=smolak_fourth)
    return {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 4 + u
                )
                for u in range(6)
                for gs, ge in gen_weeks
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 5 + u + rj
                )
                for u in range(8)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(epr_weeks)
            },
        ),
        "smolak": ImnMethodData(
            "smolak",
            {
                f"s{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"s{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(smolak_weeks)
            },
        ),
    }


def test_urban_epr_missing_shenzhen_fourth_week_fails_only_that_method():
    """Real May 22–27 exists; UrbanEPR missing it fails that method only."""
    methods = _milan_to_shenzhen_methods(epr_fourth=False, smolak_fourth=True)
    config = _toy_graph_config()
    config.source_city = "milan"
    config.target_city = "shenzhen"
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["n_window_pairs"] == 4
    assert meta["real_n_windows"] == 4
    assert meta["n_failed_pairs"] == 0
    assert meta["n_partial_pairs"] == 1
    records = meta["window_pair_records"]
    assert records[-1]["real_start"] == "2024-05-22"
    assert records[-1]["real_end"] == "2024-05-27"
    assert records[-1]["status"] == "partial"
    assert records[-1]["missing_methods"] == ["urban_epr"]
    assert "urban_epr has no windowed IMNs" in str(records[-1]["error"])
    assert meta["missing_real_window_bounds"] == []
    assert meta["missing_urban_epr_window_bounds"][-1]["end"] == "2024-05-27"
    assert meta["missing_smolak_window_bounds"] == []
    rows = meta["window_level_scores"]["NI_n_nodes"]
    imn_rows = [r for r in rows if r["method"] == "imn"]
    epr_rows = [r for r in rows if r["method"] == "urban_epr"]
    smolak_rows = [r for r in rows if r["method"] == "smolak"]
    assert [r["status"] for r in imn_rows] == ["valid"] * 4
    assert [r["status"] for r in epr_rows] == ["valid", "valid", "valid", "failed"]
    assert [r["status"] for r in smolak_rows] == ["valid"] * 4
    ni = results["NI_n_nodes"].summary_section
    assert ni["jsd_vs_real_n_valid_windows"]["imn"] == 4
    assert ni["jsd_vs_real_n_failed_windows"]["urban_epr"] == 1
    assert ni["jsd_vs_real_n_valid_windows"]["urban_epr"] == 3
    assert ni["jsd_vs_real_n_valid_windows"]["smolak"] == 4
    sliced = slice_imn_methods_for_window_pair(
        methods,
        generated_start="2024-05-01",
        generated_end="2024-05-07",
        real_start="2024-05-22",
        real_end="2024-05-27",
    )
    assert sliced["real"].users
    assert sliced["urban_epr"].users == {}
    assert sliced["smolak"].users


def test_smolak_missing_shenzhen_fourth_week_fails_only_that_method():
    """Real May 22–27 exists; Smolak missing it fails that method only."""
    methods = _milan_to_shenzhen_methods(epr_fourth=True, smolak_fourth=False)
    config = _toy_graph_config()
    config.source_city = "milan"
    config.target_city = "shenzhen"
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["n_window_pairs"] == 4
    assert meta["n_failed_pairs"] == 0
    assert meta["n_partial_pairs"] == 1
    last = meta["window_pair_records"][-1]
    assert last["status"] == "partial"
    assert last["missing_methods"] == ["smolak"]
    assert last["real_end"] == "2024-05-27"
    assert meta["missing_smolak_window_bounds"][-1]["start"] == "2024-05-22"
    assert meta["missing_urban_epr_window_bounds"] == []
    assert meta["missing_real_window_bounds"] == []
    rows = meta["window_level_scores"]["NI_n_nodes"]
    smolak_rows = [r for r in rows if r["method"] == "smolak"]
    epr_rows = [r for r in rows if r["method"] == "urban_epr"]
    imn_rows = [r for r in rows if r["method"] == "imn"]
    assert [r["status"] for r in smolak_rows] == ["valid", "valid", "valid", "failed"]
    assert all(r["status"] == "valid" for r in epr_rows)
    assert all(r["status"] == "valid" for r in imn_rows)
    ni = results["NI_n_nodes"].summary_section
    assert ni["jsd_vs_real_n_failed_windows"]["smolak"] == 1
    assert ni["jsd_vs_real_n_valid_windows"]["smolak"] == 3
    assert ni["jsd_vs_real_n_valid_windows"]["urban_epr"] == 4
    assert ni["jsd_vs_real_n_valid_windows"]["imn"] == 4


def test_unexpected_uid_window_is_reported_not_added_to_pairs():
    """Occupancy leftovers in UIDs are reported; Cartesian stays on the plan."""
    # MI→ZH: planned gen is one Zurich week; extra Zurich week is unexpected.
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                "g0__w20191101_20191107": _user("g0__w20191101_20191107", 5),
                "g1__w20191101_20191107": _user("g1__w20191101_20191107", 6),
                "g0__w20191108_20191114": _user("g0__w20191108_20191114", 8),
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r0__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r0__w{_iso(rs)}_{_iso(re)}", 6
                )
                for rs, re in (
                    ("2019-11-01", "2019-11-07"),
                    ("2019-11-08", "2019-11-14"),
                    ("2019-11-15", "2019-11-21"),
                    ("2019-11-22", "2019-11-28"),
                )
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                "e0__w20191101_20191107": _user("e0__w20191101_20191107", 6),
                "e0__w20191108_20191114": _user("e0__w20191108_20191114", 6),
                "e0__w20191115_20191121": _user("e0__w20191115_20191121", 6),
                "e0__w20191122_20191128": _user("e0__w20191122_20191128", 6),
            },
        ),
    }
    config = _toy_graph_config()
    _results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 1
    assert meta["generated_window_bounds"][0]["end"] == "2019-11-07"
    assert meta["unexpected_generated_window_bounds"] == [
        {"start": "2019-11-08", "end": "2019-11-14", "n_dates": None}
    ]
    assert all(r["generated_end"] == "2019-11-07" for r in meta["window_pair_records"])


def test_equal_week_selection_is_explicit_not_uid_heuristic():
    raw = _toy_graph_config()
    assert should_run_graph_paired_windows(raw) is False
    raw.graph_imn_mode = "equal-week"
    assert should_run_graph_paired_windows(raw) is True
    traj = _toy_graph_config()
    traj.window_mode = "equal-week-fixed"
    assert should_run_graph_paired_windows(traj) is True


def test_no_window_suffixes_on_generated_keeps_planned_pairs_not_pooled():
    """Equal-week graph scoring must not pool when generated UIDs have no __w suffix."""
    methods = {
        "imn": ImnMethodData(
            "imn",
            {f"g{u}": _user(f"g{u}", 4 + u) for u in range(6)},
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w20070401_20070407": _user(f"r{u}__w20070401_20070407", 5 + u)
                for u in range(8)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w20070401_20070407": _user(f"e{u}__w20070401_20070407", 6 + u)
                for u in range(6)
            },
        ),
    }
    assert methods_look_windowed(methods) is False
    config = _toy_graph_config()
    config.graph_imn_mode = "equal-week"
    config.source_city = "shenzhen"
    config.target_city = "milan"
    assert should_run_graph_paired_windows(config) is True
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["calendar_plan"] == "intended_evaluation_period"
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 4
    assert meta["n_failed_pairs"] == 4
    assert [r["generated_start"] for r in meta["window_pair_records"]] == [
        "2007-04-01",
        "2007-04-08",
        "2007-04-15",
        "2007-04-22",
    ]
    assert meta["window_pair_records"][-1]["generated_end"] == "2007-04-28"
    assert all(r["status"] == "failed" for r in meta["window_pair_records"])
    assert all(
        "imn has no windowed IMNs" in str(r["error"])
        for r in meta["window_pair_records"]
    )
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_failed_windows"]["imn"] == 4
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_valid_windows"]["imn"] == 0


def test_run_graph_quality_cell_equal_week_does_not_pool_without_suffixes(
    monkeypatch, tmp_path
):
    methods = {
        "imn": ImnMethodData(
            "imn",
            {f"g{u}": _user(f"g{u}", 4 + u) for u in range(6)},
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w20070401_20070407": _user(f"r{u}__w20070401_20070407", 5 + u)
                for u in range(8)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w20070401_20070407": _user(f"e{u}__w20070401_20070407", 6 + u)
                for u in range(6)
            },
        ),
    }
    assert methods_look_windowed(methods) is False
    config = _toy_graph_config()
    config.graph_imn_mode = "equal-week"
    config.source_city = "shenzhen"
    config.target_city = "milan"
    config.output_dir = tmp_path / "cell"
    config.generated_imn_file = tmp_path / "gen.json.gz"
    config.urban_epr_imn_file = tmp_path / "epr.json.gz"
    config.cohort = CohortResolution(
        source_city="shenzhen",
        target_city="milan",
        evaluation_mode="cross_city",
        generated_user_ids=("g0", "g1"),
        real_reference_city="milan",
        real_cohort_user_ids=("r0", "r1"),
        generated_user_count_before_max_users=2,
        generated_user_count_after_max_users=2,
        selected_real_user_count=2,
        missing_same_city_user_ids=(),
        cross_city_sample_seed=42,
        source="test",
    )
    import scripts.compute_mobility_quality_measures as mod

    monkeypatch.setattr(mod, "load_all_imn_methods", lambda _c: methods)

    def _pooled(*_a, **_k):
        raise AssertionError("pooled graph scoring must not run in equal-week mode")

    monkeypatch.setattr(mod, "run_graph_measures", _pooled)
    _results, audit = run_graph_quality_cell(config, graph_codes=("NI_n_nodes",))
    assert audit["graph_window_pairing"] == "cartesian_product"
    assert audit["graph_window_selection"] == "explicit_equal_week"
    assert audit["observed_windowed_imn_and_real"] is False
    summary = (config.output_dir / "summary.json").read_text(encoding="utf-8")
    assert "cartesian_product" in summary
    assert '"n_window_pairs": 4' in summary


def _weeks_from_bounds(bounds):
    return [(b["start"], b["end"]) for b in bounds]


def _relcal_methods(gen_weeks, real_weeks, *, include_smolak=True):
    methods = {
        "imn": ImnMethodData(
            "imn",
            {
                f"g{u}__w{_iso(gs)}_{_iso(ge)}": _user(
                    f"g{u}__w{_iso(gs)}_{_iso(ge)}", 4 + u + gi
                )
                for u in range(6)
                for gi, (gs, ge) in enumerate(gen_weeks)
            },
        ),
        "real": ImnMethodData(
            "real",
            {
                f"r{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"r{u}__w{_iso(rs)}_{_iso(re)}", 5 + u + rj
                )
                for u in range(8)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        ),
        "urban_epr": ImnMethodData(
            "urban_epr",
            {
                f"e{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"e{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        ),
    }
    if include_smolak:
        methods["smolak"] = ImnMethodData(
            "smolak",
            {
                f"s{u}__w{_iso(rs)}_{_iso(re)}": _user(
                    f"s{u}__w{_iso(rs)}_{_iso(re)}", 6 + u
                )
                for u in range(6)
                for rj, (rs, re) in enumerate(real_weeks)
            },
        )
    return methods


def test_relcal_graph_pair_plans_are_1x4_1x4_4x1():
    """Approved Exp3 graph pair inventories come from policy, not UID suffixes."""
    cases = (
        (MIX_MILAN_SHENZHEN_TO_ZURICH, "zurich", 1, 4),
        (MIX_MILAN_ZURICH_TO_SHENZHEN, "shenzhen", 1, 4),
        (MIX_ZURICH_SHENZHEN_TO_MILAN, "milan", 4, 1),
    )
    for mix, target, n_gen, n_real in cases:
        planned_gen, planned_real, gen_city, real_city = planned_relcal_graph_window_bounds(
            mix, target
        )
        assert gen_city is None
        assert real_city == target
        assert len(planned_gen) == n_gen
        assert len(planned_real) == n_real
        config = _toy_graph_config()
        config.source_city = mix
        config.target_city = target
        methods = _relcal_methods(
            _weeks_from_bounds(planned_gen),
            _weeks_from_bounds(planned_real),
        )
        _results, meta = run_graph_measures_paired_windows(
            methods, ("NI_n_nodes",), config
        )
        assert meta["calendar_plan"] == "relcal_target_output_horizon"
        assert meta["window_pairing"] == "cartesian_product"
        assert meta["n_window_pairs"] == n_gen * n_real
        assert meta["generated_n_windows"] == n_gen
        assert meta["real_n_windows"] == n_real
        assert meta["n_failed_pairs"] == 0
        assert meta["generated_calendar_city"] is None
        assert meta["real_calendar_city"] == target
        records = meta["window_pair_records"]
        assert len(records) == n_gen * n_real
        assert all(r["status"] == "valid" for r in records)
        assert [(r["generated_start"], r["generated_end"]) for r in records] == [
            (g["start"], g["end"])
            for g in planned_gen
            for _r in planned_real
        ]
        assert [(r["real_start"], r["real_end"]) for r in records] == [
            (r["start"], r["end"])
            for _g in planned_gen
            for r in planned_real
        ]


def test_relcal_missing_fourth_shenzhen_real_week_is_failed_pair_not_dropped():
    """May 22–27 stays in the 1×4 inventory when no Shenzhen UID suffix exists."""
    mix = MIX_MILAN_ZURICH_TO_SHENZHEN
    planned_gen, planned_real, _, _ = planned_relcal_graph_window_bounds(
        mix, "shenzhen"
    )
    assert len(planned_gen) == 1
    assert len(planned_real) == 4
    assert planned_real[-1]["start"] == "2024-05-22"
    assert planned_real[-1]["end"] == "2024-05-27"
    observed_real = planned_real[:-1]
    methods = _relcal_methods(
        _weeks_from_bounds(planned_gen),
        _weeks_from_bounds(observed_real),
    )
    config = _toy_graph_config()
    config.source_city = mix
    config.target_city = "shenzhen"
    results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["calendar_plan"] == "relcal_target_output_horizon"
    assert meta["n_window_pairs"] == 4
    assert meta["generated_n_windows"] == 1
    assert meta["real_n_windows"] == 4
    assert meta["n_failed_pairs"] == 1
    records = meta["window_pair_records"]
    assert len(records) == 4
    assert [(r["real_start"], r["real_end"]) for r in records] == [
        (b["start"], b["end"]) for b in planned_real
    ]
    assert records[-1]["status"] == "failed"
    assert records[-1]["real_start"] == "2024-05-22"
    assert records[-1]["real_end"] == "2024-05-27"
    assert "real" in records[-1]["missing_methods"]
    assert "real has no windowed IMNs" in str(records[-1]["error"])
    assert all(r["status"] == "valid" for r in records[:-1])
    assert meta["missing_real_window_bounds"][-1]["end"] == "2024-05-27"
    assert meta["missing_urban_epr_window_bounds"][-1]["end"] == "2024-05-27"
    assert meta["missing_smolak_window_bounds"][-1]["end"] == "2024-05-27"
    observed = discover_windowed_imn_bounds(methods["real"].users)
    assert [b["end"] for b in observed] == [b["end"] for b in observed_real]
    assert "2024-05-27" not in [b["end"] for b in observed]
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_failed_windows"]["imn"] == 1
    assert results["NI_n_nodes"].summary_section["jsd_vs_real_n_valid_windows"]["imn"] == 3


def test_relcal_zurich_missing_week_and_milan_4x1_keep_planned_inventory():
    """The other two mixes also plan from policy, not from observed suffixes."""
    mix_zh = MIX_MILAN_SHENZHEN_TO_ZURICH
    planned_gen, planned_real, _, _ = planned_relcal_graph_window_bounds(
        mix_zh, "zurich"
    )
    methods = _relcal_methods(
        _weeks_from_bounds(planned_gen),
        _weeks_from_bounds(planned_real[:-1]),
    )
    config = _toy_graph_config()
    config.source_city = mix_zh
    config.target_city = "zurich"
    _results, meta = run_graph_measures_paired_windows(
        methods, ("NI_n_nodes",), config
    )
    assert meta["calendar_plan"] == "relcal_target_output_horizon"
    assert meta["n_window_pairs"] == 4
    assert meta["n_failed_pairs"] == 1
    assert meta["window_pair_records"][-1]["real_start"] == "2019-11-22"
    assert meta["window_pair_records"][-1]["status"] == "failed"

    mix_mi = MIX_ZURICH_SHENZHEN_TO_MILAN
    planned_gen_mi, planned_real_mi, _, _ = planned_relcal_graph_window_bounds(
        mix_mi, "milan"
    )
    methods_mi = _relcal_methods(
        _weeks_from_bounds(planned_gen_mi[:-1]),
        _weeks_from_bounds(planned_real_mi),
    )
    config.source_city = mix_mi
    config.target_city = "milan"
    _results_mi, meta_mi = run_graph_measures_paired_windows(
        methods_mi, ("NI_n_nodes",), config
    )
    assert meta_mi["calendar_plan"] == "relcal_target_output_horizon"
    assert meta_mi["n_window_pairs"] == 4
    assert meta_mi["generated_n_windows"] == 4
    assert meta_mi["real_n_windows"] == 1
    assert meta_mi["n_failed_pairs"] == 1
    last = meta_mi["window_pair_records"][-1]
    assert last["generated_start"] == "2007-04-22"
    assert last["generated_end"] == "2007-04-28"
    assert last["real_start"] == "2007-04-01"
    assert last["status"] == "failed"
    assert "imn" in last["missing_methods"]
