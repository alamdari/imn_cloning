"""RE: native competitor cells for top-k ranking; unrounded RG / RG_k2 geometry."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.compute_mobility_quality_measures import (  # noqa: E402
    MethodData,
    RunConfig,
    StayEvent,
    UserProfile,
    _loc_round_key,
    _user_re_location_keys,
    measure_re,
    rg_from_stay_events,
    rg_topk_from_stay_events,
)


def _config() -> RunConfig:
    return RunConfig(
        generated_trajectories_dir=None,
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=None,
        real_graph_imn_file=None,
        output_dir=Path("/tmp/re_location_ranking_test"),
        target_city="milan",
        source_city="milan",
        round_decimals=5,
        epr_step_minutes=60,
        jsd_bins=20,
        max_users=None,
        measures=("RE",),
        generated_imn_file=None,
        urban_epr_imn_file=None,
        smolak_imn_file=None,
        graph_top_m=10,
        k_tm=5,
        k_dm=5,
        kmeans_seed=0,
        window_mode="raw",
        st_delta=2,
        st_include_empty=False,
        etr_delta_edge=1,
        grid_cell_km=1.0,
        loc_round_decimals=2,
    )


def _stay(key, lat, lon) -> StayEvent:
    return StayEvent(key, lat, lon, 1.0)


def _competitor_collision_user() -> UserProfile:
    """
    Two native cells share 2-decimal rounding; a third far cell has fewer visits.

    Native visits: A=3, B=2, C=2. Rounded visits: (A∪B)=5, C=2.
    """
    lat_a, lon_a = 45.124, 9.154
    lat_b, lon_b = 45.116, 9.146
    lat_c, lon_c = 45.500, 9.300
    assert _loc_round_key(lat_a, lon_a, 2) == _loc_round_key(lat_b, lon_b, 2)
    events = (
        [_stay(101, lat_a, lon_a)] * 3
        + [_stay(202, lat_b, lon_b)] * 2
        + [_stay(303, lat_c, lon_c)] * 2
    )
    return UserProfile(user_id=1, movement_segments_m=[], stay_events=events)


def test_real_imn_re_ranks_by_two_decimal_rounding():
    user = _competitor_collision_user()
    # Real/IMN ignore native keys and merge A/B at 2 decimals.
    keys = _user_re_location_keys(user, "real", 2)
    assert keys == [_loc_round_key(e.lat, e.lon, 2) for e in user.stay_events]
    assert _user_re_location_keys(user, "imn", 2) == keys
    rounded_top2 = rg_topk_from_stay_events(user.stay_events, 2, round_decimals=2, keys=keys)
    # Top-2 rounded locations are the merged A/B cell and far C, so RG_k2 equals full RG.
    assert rounded_top2 == pytest.approx(rg_from_stay_events(user.stay_events))


def test_competitor_re_ranks_native_cells_not_rounded_coords():
    user = _competitor_collision_user()
    for method in ("urban_epr", "smolak"):
        keys = _user_re_location_keys(user, method, 2)
        assert keys == [101, 101, 101, 202, 202, 303, 303]
        native_k2 = rg_topk_from_stay_events(user.stay_events, 2, keys=keys)
        rounded_k2 = rg_topk_from_stay_events(
            user.stay_events,
            2,
            keys=[_loc_round_key(e.lat, e.lon, 2) for e in user.stay_events],
        )
        # Native top-2 is A and B (3 and 2 visits); C is excluded.
        subset_ab = [e for e in user.stay_events if e.location_key in (101, 202)]
        assert native_k2 == pytest.approx(rg_from_stay_events(subset_ab))
        assert native_k2 != pytest.approx(rounded_k2)


def test_re_rg_and_rgk2_use_unrounded_coordinates():
    lat_a, lon_a = 45.124, 9.154
    lat_b, lon_b = 45.116, 9.146
    assert _loc_round_key(lat_a, lon_a, 2) == _loc_round_key(lat_b, lon_b, 2)
    events = [_stay((lat_a, lon_a), lat_a, lon_a), _stay((lat_b, lon_b), lat_b, lon_b)]
    user = UserProfile(user_id=7, movement_segments_m=[], stay_events=events)
    full = rg_from_stay_events(events)
    assert full > 1.0
    methods = {
        "real": MethodData("real", {7: user}),
        "imn": MethodData("imn", {7: user}),
        "urban_epr": MethodData("urban_epr", {7: user}),
        "smolak": MethodData("smolak", {7: user}),
    }
    result = measure_re(methods, _config())
    for key in methods:
        row = result.per_user_by_method[key].iloc[0]
        assert float(row["RG_m"]) == pytest.approx(full)
        assert float(row["RG_k2_m"]) == pytest.approx(full)
        assert float(row["RG_k2_m"]) > 1.0


def test_measure_re_competitor_uses_native_ranking_in_exported_rgk2():
    user = _competitor_collision_user()
    real_user = UserProfile(
        user_id=1,
        movement_segments_m=[],
        stay_events=[
            _stay(_loc_round_key(e.lat, e.lon, 2), e.lat, e.lon) for e in user.stay_events
        ],
    )
    methods = {
        "real": MethodData("real", {1: real_user}),
        "urban_epr": MethodData("urban_epr", {1: user}),
        "smolak": MethodData("smolak", {1: user}),
        "imn": MethodData("imn", {1: real_user}),
    }
    result = measure_re(methods, _config())
    native_k2 = float(result.per_user_by_method["urban_epr"].iloc[0]["RG_k2_m"])
    rounded_k2 = float(result.per_user_by_method["real"].iloc[0]["RG_k2_m"])
    assert native_k2 != pytest.approx(rounded_k2)
    assert float(result.per_user_by_method["smolak"].iloc[0]["RG_k2_m"]) == pytest.approx(
        native_k2
    )
    # Full RG is identical: same original coordinates.
    assert float(result.per_user_by_method["urban_epr"].iloc[0]["RG_m"]) == pytest.approx(
        float(result.per_user_by_method["real"].iloc[0]["RG_m"])
    )
    assert np.isfinite(result.summary_section["jsd_vs_real"]["urban_epr"])
