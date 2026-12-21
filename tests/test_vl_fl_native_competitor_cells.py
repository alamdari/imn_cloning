"""VL/FL must keep competitor native cells distinct under identical rounded lat/lon."""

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
    _user_fl_value,
    _user_vl_value,
    measure_fl,
    measure_vl,
    visit_count_entropy,
)


def _config() -> RunConfig:
    return RunConfig(
        generated_trajectories_dir=None,
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=None,
        real_graph_imn_file=None,
        output_dir=Path("/tmp/vl_fl_native_test"),
        target_city="milan",
        source_city="milan",
        round_decimals=5,
        epr_step_minutes=60,
        jsd_bins=20,
        max_users=None,
        measures=("VL", "FL"),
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


def _competitor_user_two_cells_same_round(
    *,
    key_a,
    key_b,
) -> UserProfile:
    """Two stays: distinct native keys, but lat/lon both round to (45.12, 9.15)."""
    # Centroids that collide at 2-decimal rounding but differ at higher precision.
    lat_a, lon_a = 45.124, 9.154
    lat_b, lon_b = 45.116, 9.146
    assert round(lat_a, 2) == round(lat_b, 2) == 45.12
    assert round(lon_a, 2) == round(lon_b, 2) == 9.15
    assert key_a != key_b
    events = [
        StayEvent(key_a, lat_a, lon_a, 1.0),
        StayEvent(key_b, lat_b, lon_b, 1.0),
    ]
    return UserProfile(user_id=1, movement_segments_m=[], stay_events=events)


def test_urban_epr_vl_fl_keeps_distinct_cell_ids_with_same_rounded_coords():
    user = _competitor_user_two_cells_same_round(key_a=101, key_b=202)
    # Re-rounding lat/lon would incorrectly collapse to one location.
    assert user.vl_at(2) == 1
    assert user.vl == 2
    assert user.fl_entropy == visit_count_entropy(np.asarray([1.0, 1.0]))
    assert _user_vl_value(user, "urban_epr", 2) == 2.0
    assert _user_fl_value(user, "urban_epr", 2) == pytest.approx(user.fl_entropy)

    methods = {
        "real": MethodData(
            "real",
            {
                0: UserProfile(
                    0,
                    [],
                    [
                        StayEvent((45.10, 9.10), 45.101, 9.102, 1.0),
                        StayEvent((45.20, 9.20), 45.203, 9.204, 1.0),
                    ],
                )
            },
        ),
        "urban_epr": MethodData("urban_epr", {1: user}),
    }
    cfg = _config()
    vl = measure_vl(methods, cfg)
    fl = measure_fl(methods, cfg)
    assert vl.distributions_by_method["urban_epr"] == [2.0]
    assert fl.distributions_by_method["urban_epr"][0] == pytest.approx(user.fl_entropy)
    assert int(vl.per_user_by_method["urban_epr"].iloc[0]["VL"]) == 2
    assert float(fl.per_user_by_method["urban_epr"].iloc[0]["FL"]) == pytest.approx(
        user.fl_entropy
    )


def test_smolak_vl_fl_keeps_distinct_cell_xy_with_same_rounded_coords():
    user = _competitor_user_two_cells_same_round(key_a=(10, 20), key_b=(10, 21))
    assert user.vl_at(2) == 1
    assert user.vl == 2
    assert _user_vl_value(user, "smolak", 2) == 2.0
    assert _user_fl_value(user, "smolak", 2) == pytest.approx(user.fl_entropy)

    methods = {
        "real": MethodData(
            "real",
            {
                0: UserProfile(
                    0,
                    [],
                    [
                        StayEvent((45.10, 9.10), 45.101, 9.102, 1.0),
                        StayEvent((45.20, 9.20), 45.203, 9.204, 1.0),
                    ],
                )
            },
        ),
        "smolak": MethodData("smolak", {1: user}),
    }
    cfg = _config()
    vl = measure_vl(methods, cfg)
    fl = measure_fl(methods, cfg)
    assert vl.distributions_by_method["smolak"] == [2.0]
    assert fl.distributions_by_method["smolak"][0] == pytest.approx(user.fl_entropy)


def test_real_and_imn_still_use_latlon_rounding_for_vl_fl():
    """Real/IMN: two nearby coords that share 2-decimal rounding → VL=1."""
    events = [
        StayEvent((45.124, 9.154), 45.124, 9.154, 1.0),
        StayEvent((45.116, 9.146), 45.116, 9.146, 1.0),
    ]
    # Stay-construction keys differ at higher precision, but VL/FL must use loc_round.
    user = UserProfile(user_id="u0", movement_segments_m=[], stay_events=events)
    assert user.vl == 2
    assert user.vl_at(2) == 1
    assert _user_vl_value(user, "real", 2) == 1.0
    assert _user_vl_value(user, "imn", 2) == 1.0
    assert _user_fl_value(user, "real", 2) == pytest.approx(user.fl_entropy_at(2))
    assert _user_fl_value(user, "imn", 2) == pytest.approx(user.fl_entropy_at(2))
