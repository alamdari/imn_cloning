"""RG must use original stay coordinates, not loc_round pre-rounding."""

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
    measure_rg,
    radius_of_gyration_m,
    rg_from_stay_events,
)


def _config() -> RunConfig:
    return RunConfig(
        generated_trajectories_dir=None,
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=None,
        real_graph_imn_file=None,
        output_dir=Path("/tmp/rg_unrounded_test"),
        target_city="milan",
        source_city="milan",
        round_decimals=5,
        epr_step_minutes=60,
        jsd_bins=20,
        max_users=None,
        measures=("RG",),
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


def test_rg_uses_original_coords_not_rounded_collapse():
    """Two nearby stays that share 2-decimal rounding must keep non-zero RG."""
    lat_a, lon_a = 45.124, 9.154
    lat_b, lon_b = 45.116, 9.146
    assert _loc_round_key(lat_a, lon_a, 2) == _loc_round_key(lat_b, lon_b, 2)

    events = [
        StayEvent((lat_a, lon_a), lat_a, lon_a, 1.0),
        StayEvent((lat_b, lon_b), lat_b, lon_b, 1.0),
    ]
    rg = rg_from_stay_events(events)
    assert np.isfinite(rg) and rg > 0.0

    # Explicit check vs rounded-coordinate RG (would be ~0 / nan collapse).
    rlat, rlon = _loc_round_key(lat_a, lon_a, 2)
    rg_rounded = radius_of_gyration_m(
        np.asarray([rlat, rlat], dtype=float),
        np.asarray([rlon, rlon], dtype=float),
        np.ones(2, dtype=float),
    )
    assert rg_rounded == pytest.approx(0.0) or not np.isfinite(rg_rounded) or rg_rounded < 1e-6
    assert rg > 1.0  # meters; stays are hundreds of meters apart


def test_measure_rg_exports_unrounded_values_for_all_methods():
    events = [
        StayEvent(101, 45.124, 9.154, 1.0),
        StayEvent(202, 45.116, 9.146, 1.0),
    ]
    user = UserProfile(user_id=1, movement_segments_m=[], stay_events=events)
    expected = rg_from_stay_events(events)
    assert user.rg_m() == pytest.approx(expected)
    assert user.rg_m(2) == pytest.approx(expected)  # round_decimals ignored

    methods = {
        "real": MethodData("real", {1: user}),
        "imn": MethodData("imn", {1: user}),
        "urban_epr": MethodData("urban_epr", {1: user}),
        "smolak": MethodData("smolak", {1: user}),
    }
    result = measure_rg(methods, _config())
    for key in methods:
        assert result.distributions_by_method[key][0] == pytest.approx(expected)
        assert float(result.per_user_by_method[key].iloc[0]["RG_m"]) == pytest.approx(
            expected
        )
