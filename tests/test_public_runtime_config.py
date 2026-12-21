"""Public config registration, fixed-reference selection, and paper protocol lists."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from src.config.cities import CITY_CONFIGS
from src.config.evaluation_calendars import INTENDED_EVALUATION_PERIODS
from src.config.runtime_config import apply_runtime_config, load_yaml
from src.metrics.fixed_reference import clear_fixed_real_reference, set_fixed_real_reference
from src.metrics.imn_cloning_cohort import (
    CROSS_CITY_FIXED_REAL_COHORT,
    CROSS_CITY_TARGET_MATCHED_SIZE_COHORT,
    resolve_cross_city_real_ids,
    sample_target_real_cohort_user_ids,
)
from src.synthetic.exp3_relative_calendar import MIX_POLICIES

_REPO = Path(__file__).resolve().parents[1]


def test_example_paper_protocol_lists():
    config = load_yaml(_REPO / "config" / "example_paper.yaml")
    evaluation = config["evaluation"]
    assert evaluation["full_period_cells"] == [
        "exp1/milan",
        "exp1/zurich",
        "exp1/shenzhen",
        "exp2/zurich__shenzhen",
        "exp2/shenzhen__zurich",
    ]
    assert evaluation["windowed_cells"] == [
        "exp2/milan__zurich",
        "exp2/milan__shenzhen",
        "exp2/zurich__milan",
        "exp2/shenzhen__milan",
        "exp2/zurich__shenzhen",
        "exp2/shenzhen__zurich",
        "exp3/relcal_milan_shenzhen_to_zurich",
        "exp3/relcal_milan_zurich_to_shenzhen",
        "exp3/relcal_zurich_shenzhen_to_milan",
    ]
    assert len(evaluation["full_period_cells"]) == 5
    assert len(evaluation["windowed_cells"]) == 9
    assert config["defaults"]["spatial_randomness"] == 0.0
    assert config["defaults"]["num_users"] == 1000
    assert config["defaults"]["mapping_strategy"] == "samp_all_k90"


def test_runtime_config_adds_city_without_replacing_paper_mixes():
    before_cities = dict(CITY_CONFIGS)
    before_periods = dict(INTENDED_EVALUATION_PERIODS)
    before_mixes = dict(MIX_POLICIES)
    try:
        apply_runtime_config(
            {
                "cities": {
                    "porto": {
                        "bbox": [41.05, -8.73, 41.24, -8.49],
                        "timezone": "Europe/Lisbon",
                    }
                },
                "evaluation_calendars": {
                    "porto": {"start": "2020-01-01", "end": "2020-01-07"}
                },
            }
        )
        assert INTENDED_EVALUATION_PERIODS["porto"] == (date(2020, 1, 1), date(2020, 1, 7))
        assert MIX_POLICIES["relcal_zurich_shenzhen_to_milan"].horizon_days == 28
        assert set(MIX_POLICIES) == set(before_mixes)
    finally:
        CITY_CONFIGS.clear()
        CITY_CONFIGS.update(before_cities)
        INTENDED_EVALUATION_PERIODS.clear()
        INTENDED_EVALUATION_PERIODS.update(before_periods)
        MIX_POLICIES.clear()
        MIX_POLICIES.update(before_mixes)


def test_fixed_reference_replaces_cross_city_sampling(tmp_path: Path):
    imns = {str(i): {"uid": str(i)} for i in range(6)}
    sampled = sample_target_real_cohort_user_ids(
        imns, n_users=3, seed=7, real_imn_file=tmp_path / "real.json.gz"
    )
    default_ids, default_mode, default_seed = resolve_cross_city_real_ids(
        imns,
        target_city="milan",
        n_users=3,
        seed=7,
        real_imn_file=tmp_path / "real.json.gz",
    )
    assert default_ids == sampled
    assert default_mode == CROSS_CITY_TARGET_MATCHED_SIZE_COHORT
    assert default_seed == 7

    set_fixed_real_reference({"milan": ["1", "4"]})
    try:
        fixed_ids, mode, seed = resolve_cross_city_real_ids(
            imns,
            target_city="milan",
            n_users=3,
            seed=7,
            real_imn_file=tmp_path / "real.json.gz",
        )
    finally:
        clear_fixed_real_reference()
    assert fixed_ids == ("1", "4")
    assert mode == CROSS_CITY_FIXED_REAL_COHORT
    assert seed is None


def test_fixed_reference_file_roundtrip(tmp_path: Path):
    path = tmp_path / "fixed.json"
    path.write_text(json.dumps({"zurich": ["a", "b"]}), encoding="utf-8")
    from src.metrics.fixed_reference import fixed_real_uids, load_fixed_real_reference

    load_fixed_real_reference(path)
    try:
        assert fixed_real_uids("zurich") == ("a", "b")
    finally:
        clear_fixed_real_reference()
