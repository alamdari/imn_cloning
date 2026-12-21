"""Focused tests for behavioral/temporal randomness (r) semantics."""

from __future__ import annotations

import gzip
import json
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from src.synthetic.offline_model import (
    TIMELINES_FILENAME,
    LABELED_IMNS_FILENAME,
    METADATA_FILENAME,
    POPULATION_DURATION_FILENAME,
    POPULATION_TRANSITION_FILENAME,
    USER_DURATION_FILENAME,
    USER_TRANSITION_FILENAME,
    _duration_probs_to_json,
    _write_json,
)
from src.synthetic.online_generation import (
    load_offline_model_bundle,
    load_population_duration_distribution,
)
from src.synthetic.stays import Stay
from src.synthetic.timelines import (
    _choose_activity,
    _sample_duration_for_activity,
    build_population_duration_probs,
    generate_synthetic_day,
    prepare_day_data,
)

_REPO = Path(__file__).resolve().parents[1]
_BEFORE_R0 = _REPO / "reports/randomness_semantics_fix/before_r0_toy_day.json"
TZ = timezone.utc
DAY_START = int(datetime(2020, 1, 15, 0, 0, 0, tzinfo=TZ).timestamp())


def _toy_stays() -> list[Stay]:
    """Same controlled day as BEFORE.md / before_r0_toy_day.json."""
    specs = [
        (1, "home", 0, 8 * 3600),
        (2, "work", 8 * 3600, 17 * 3600),
        (3, "shop", 17 * 3600, 19 * 3600),
        (1, "home", 19 * 3600, 24 * 3600),
    ]
    return [Stay(loc, act, DAY_START + s, DAY_START + e) for loc, act, s, e in specs]


def _richer_stays() -> list[Stay]:
    """Day with a pre-anchor non-midnight stay so activity resampling is exercised."""
    specs = [
        (1, "home", 0, 2 * 3600),
        (4, "leisure", 2 * 3600, 4 * 3600),
        (2, "work", 4 * 3600, 12 * 3600),  # anchor (longest non-home)
        (3, "shop", 12 * 3600, 14 * 3600),
        (1, "home", 14 * 3600, 24 * 3600),
    ]
    return [Stay(loc, act, DAY_START + s, DAY_START + e) for loc, act, s, e in specs]


def test_r0_regression_matches_before_clone_behavior():
    if not _BEFORE_R0.is_file():
        pytest.skip(f"optional BEFORE capture not shipped: {_BEFORE_R0}")
    before = json.loads(_BEFORE_R0.read_text(encoding="utf-8"))
    expected = [
        (row["activity"], row["start"], row["end"]) for row in before["r0_synthetic"]
    ]

    stays = _toy_stays()
    # Deliberately conflicting models must not affect r=0
    user_dur = {
        "home": (np.ones(20), np.linspace(100, 200, 21)),
        "work": (np.ones(20), np.linspace(1000, 2000, 21)),
        "shop": (np.ones(20), np.linspace(50, 150, 21)),
    }
    user_trans = {"home": {"work": 1.0}, "work": {"shop": 1.0}, "shop": {"home": 1.0}}
    pop_trans = {
        "home": {"leisure": 1.0},
        "work": {"leisure": 1.0},
        "shop": {"leisure": 1.0},
    }
    pop_dur = {
        "home": (np.ones(20), np.linspace(10, 20, 21)),
        "work": (np.ones(20), np.linspace(10, 20, 21)),
        "shop": (np.ones(20), np.linspace(10, 20, 21)),
    }

    np.random.seed(0)
    out = generate_synthetic_day(
        stays,
        user_dur,
        user_trans,
        randomness=0.0,
        tz=TZ,
        is_first_day=True,
        population_transition_probs=pop_trans,
        population_duration_probs=pop_dur,
    )
    assert out == expected

    labels = [a for a, _s, _e in out]
    durs = [e - s for _a, s, e in out]
    assert labels == [row["activity"] for row in before["original_rel"]]
    assert durs == [row["duration"] for row in before["original_rel"]]


def test_r1_activity_uses_population_transitions_not_user():
    stays = _richer_stays()
    user_trans = {
        "home": {"user_only": 1.0},
        "work": {"user_only": 1.0},
        "leisure": {"user_only": 1.0},
        "shop": {"user_only": 1.0},
    }
    pop_trans = {
        "home": {"pop_marker_a": 1.0},
        "work": {"pop_marker_b": 1.0},
        "pop_marker_a": {"work": 1.0},
        "pop_marker_b": {"home": 1.0},
    }
    np.random.seed(7)
    out = generate_synthetic_day(
        stays,
        {},
        user_trans,
        randomness=1.0,
        tz=TZ,
        is_first_day=True,
        population_transition_probs=pop_trans,
        population_duration_probs=None,
    )
    labels = [a for a, _s, _e in out]
    assert "user_only" not in labels
    assert "pop_marker_a" in labels or "pop_marker_b" in labels


def test_mid_r_population_transition_branch_is_reachable():
    """For 0<r<1, population transitions (not only user) can be selected."""
    seen_pop = 0
    for seed in range(200):
        np.random.seed(seed)
        act = _choose_activity(
            original_activity="leisure",
            prev_activity="home",
            randomness=0.5,
            transition_probs={"home": {"user_only": 1.0}},
            population_transition_probs={"home": {"pop_only": 1.0}},
        )
        if act == "pop_only":
            seen_pop += 1
    assert seen_pop > 0, "expected population branch to fire for some mid-r draws"


def test_r1_duration_uses_population_histogram():
    # Degenerate population hist: all mass in [8500, 8600)
    hist = np.zeros(20, dtype=float)
    hist[5] = 100.0
    bins = np.arange(21, dtype=float) * 100.0 + 8000.0
    pop_dur = {"shop": (hist, bins)}
    user_dur = {"shop": (np.ones(20), np.linspace(100, 200, 21))}

    samples = []
    for seed in range(30):
        np.random.seed(seed)
        d = _sample_duration_for_activity("shop", 7200, user_dur, pop_dur)
        samples.append(d)
    assert all(8500.0 <= d < 8600.0 for d in samples)

    stays = _toy_stays()
    pop_trans = {"home": {"work": 1.0}, "work": {"shop": 1.0}, "shop": {"home": 1.0}}
    np.random.seed(3)
    out = generate_synthetic_day(
        stays,
        user_dur,
        {"work": {"shop": 1.0}},
        randomness=1.0,
        tz=TZ,
        is_first_day=True,
        population_transition_probs=pop_trans,
        population_duration_probs=pop_dur,
    )
    shop = [e - s for a, s, e in out if a == "shop"]
    assert shop, out
    # r=1 => fully population-sampled before clipping; shop fits before day end
    assert all(8500 <= d <= 8600 for d in shop)


def test_duration_falls_back_to_user_when_population_missing():
    hist = np.zeros(20, dtype=float)
    hist[0] = 50.0
    bins = np.linspace(1000, 1100, 21)
    user_dur = {"shop": (hist, bins)}
    np.random.seed(1)
    d = _sample_duration_for_activity("shop", 7200, user_dur, population_duration_probs={})
    assert 1000.0 <= d <= 1100.0

    np.random.seed(1)
    d2 = _sample_duration_for_activity("shop", 7200, {}, population_duration_probs=None)
    assert d2 == 7200.0


def test_build_population_duration_probs_pools_20bin_hists():
    u1 = {
        date(2020, 1, 15): _toy_stays(),
    }
    u2_specs = [
        (1, "home", 0, 6 * 3600),
        (2, "work", 6 * 3600, 14 * 3600),
        (1, "home", 14 * 3600, 24 * 3600),
    ]
    u2 = {
        date(2020, 1, 15): [
            Stay(loc, act, DAY_START + s, DAY_START + e) for loc, act, s, e in u2_specs
        ]
    }
    pop = build_population_duration_probs([u1, u2])
    assert "home" in pop and "work" in pop
    hist, bins = pop["home"]
    assert len(hist) == 20
    assert len(bins) == 21
    assert hist.sum() > 0


def test_prepare_day_data_accepts_population_duration_probs():
    stays_by_day = {date(2020, 1, 15): _toy_stays()}
    day_data = prepare_day_data(
        stays_by_day,
        {},
        {},
        0.0,
        TZ,
        population_transition_probs={},
        population_duration_probs={"home": (np.ones(20), np.linspace(1, 2, 21))},
        include_timeline_fields=False,
    )
    assert date(2020, 1, 15) in day_data
    syn = day_data[date(2020, 1, 15)]["synthetic"]
    assert syn
    assert [a for a, _s, _e in syn] == ["home", "work", "shop", "home"]


def test_offline_population_duration_write_reload_roundtrip():
    hist = np.array([1, 2, 3] + [0] * 17, dtype=float)
    bins = np.linspace(0, 100, 21)
    pop = {"home": (hist, bins), "work": (np.ones(20), np.linspace(200, 400, 21))}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / POPULATION_DURATION_FILENAME
        _write_json(_duration_probs_to_json(pop), path)
        loaded = load_population_duration_distribution(path)
        assert set(loaded) == {"home", "work"}
        np.testing.assert_allclose(loaded["home"][0], hist)
        np.testing.assert_allclose(loaded["home"][1], bins)


def test_load_offline_model_bundle_requires_population_duration():
    """Final offline format must include population_duration_distribution.json."""
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp)
        labeled = {
            "uid": 1,
            "locations": {
                "0": {
                    "coordinates": [9.1, 45.4],
                    "frequency": 1.0,
                    "activity_label": "home",
                },
                "1": {
                    "coordinates": [9.2, 45.5],
                    "frequency": 1.0,
                    "activity_label": "work",
                },
            },
            "trips": [["0", "1", 1000, 1100]],
            "home": "0",
            "work": "1",
        }
        stays = {
            "uid": 1,
            "days": [
                {
                    "day_offset": 0,
                    "stays": [
                        {
                            "location_id": "0",
                            "activity_label": "home",
                            "start_s": 0,
                            "end_s": 3600,
                            "duration_s": 3600,
                        }
                    ],
                }
            ],
        }
        with gzip.open(model_dir / LABELED_IMNS_FILENAME, "wt", encoding="utf-8") as f:
            f.write(json.dumps(labeled) + "\n")
        with gzip.open(model_dir / TIMELINES_FILENAME, "wt", encoding="utf-8") as f:
            f.write(json.dumps(stays) + "\n")
        (model_dir / USER_DURATION_FILENAME).write_text(
            json.dumps(
                {
                    "1": {
                        "home": {
                            "hist": [1.0] * 20,
                            "bins": list(range(21)),
                        }
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (model_dir / USER_TRANSITION_FILENAME).write_text(
            json.dumps({"1": {"home": {"work": 1.0}}}) + "\n", encoding="utf-8"
        )
        (model_dir / POPULATION_TRANSITION_FILENAME).write_text(
            json.dumps({"home": {"work": 1.0}}) + "\n", encoding="utf-8"
        )
        (model_dir / METADATA_FILENAME).write_text(
            json.dumps({"area_name": "milan", "timezone": "Europe/Rome", "timelines_schema_version": 2}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(FileNotFoundError, match="population_duration_distribution"):
            load_offline_model_bundle(model_dir)


def test_pipeline_process_single_user_accepts_population_duration_kwarg():
    import inspect

    from src.synthetic.pipeline import process_single_user

    params = inspect.signature(process_single_user).parameters
    assert "population_duration_probs" in params
