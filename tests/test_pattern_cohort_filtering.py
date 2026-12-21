"""Smoke tests for role-specific pattern-measure cohort filtering."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.compute_mobility_quality_measures import (  # noqa: E402
    RunConfig,
    _pattern_cohort_user_ids,
)
from src.metrics.imn_cloning_cohort import CohortResolution  # noqa: E402


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("imn", frozenset({"gen_a", "gen_b"})),
        ("real", frozenset({"real_x", "real_y"})),
        ("urban_epr", None),
        ("smolak", None),
    ],
)
def test_pattern_cohort_user_ids_role_specific(role: str, expected):
    cohort = CohortResolution(
        source_city="milan",
        target_city="zurich",
        evaluation_mode="cross_city_target_matched_size_cohort",
        generated_user_ids=("gen_a", "gen_b"),
        real_reference_city="zurich",
        real_cohort_user_ids=("real_x", "real_y"),
        generated_user_count_before_max_users=2,
        generated_user_count_after_max_users=2,
        selected_real_user_count=2,
        missing_same_city_user_ids=(),
        cross_city_sample_seed=42,
        source="test",
    )
    config = RunConfig(
        generated_trajectories_dir=Path("."),
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=Path("."),
        real_graph_imn_file=None,
        output_dir=Path("."),
        target_city="zurich",
        source_city="milan",
        round_decimals=5,
        epr_step_minutes=30,
        jsd_bins=50,
        max_users=2,
        measures=("ST2",),
        generated_imn_file=Path("."),
        urban_epr_imn_file=Path("."),
        smolak_imn_file=Path("."),
        graph_top_m=3,
        k_tm=10,
        k_dm=10,
        kmeans_seed=42,
        window_mode="raw",
        st_delta=15,
        st_include_empty=False,
        etr_delta_edge=2,
        grid_cell_km=1.0,
        run_seed=42,
        cohort=cohort,
    )
    assert _pattern_cohort_user_ids(config, role) == expected

