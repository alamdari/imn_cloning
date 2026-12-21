"""Subsequent-day midnight fill, anchor placement, and leading Home duration."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from src.synthetic.stays import Stay
from src.synthetic.timelines import find_anchor_stay_for_day, generate_synthetic_day

TZ = timezone.utc
DAY_START = int(datetime(2020, 1, 15, 0, 0, 0, tzinfo=TZ).timestamp())
DAY_LEN = 24 * 3600


def _stays(specs):
    return [Stay(loc, act, DAY_START + start, DAY_START + end) for loc, act, start, end in specs]


def _anchor_after_midnight():
    return _stays(
        [
            (2, "work", 1637, 20 * 3600),
            (1, "home", 20 * 3600, DAY_LEN),
        ]
    )


def _anchor_at_midnight():
    return _stays(
        [
            (2, "work", 0, 16 * 3600),
            (1, "home", 16 * 3600, DAY_LEN),
        ]
    )


def _home_then_anchor_after_midnight():
    return _stays(
        [
            (1, "home", 3600, 8 * 3600),
            (2, "work", 8 * 3600, 17 * 3600),
            (1, "home", 17 * 3600, DAY_LEN),
        ]
    )


def _expected_anchor(stays, randomness, seed):
    anchor = find_anchor_stay_for_day(stays)
    anchor_start = int(anchor.start_time - DAY_START)
    anchor_end = int(anchor.end_time - DAY_START)
    anchor_dur = max(1, anchor_end - anchor_start)
    max_shift = int(0.25 * randomness * anchor_dur)
    np.random.seed(seed)
    if max_shift > 0:
        delta_start = int(np.random.uniform(-max_shift, max_shift))
        delta_dur = int(np.random.uniform(-max_shift, max_shift))
    else:
        delta_start = 0
        delta_dur = 0
    pert_start = max(0, min(anchor_start + delta_start, DAY_LEN))
    pert_dur = max(3600, anchor_dur + delta_dur)
    pert_end = min(pert_start + pert_dur, DAY_LEN)
    return anchor.activity_label, pert_start, pert_end


def _assert_continuous_day(out, *, is_first_day: bool):
    assert out
    prev_end = None
    for act, start, end in out:
        assert end > start
        assert 0 <= start <= end <= DAY_LEN
        if str(act).lower() == "home" and start == 0 and prev_end is None:
            assert end > start
        if prev_end is not None:
            assert start == prev_end
        prev_end = end
    if is_first_day:
        assert out[0][1] >= 0
    else:
        assert out[0][1] == 0
    if out[0][0] == "home" and out[0][1] == 0:
        assert out[0][2] > out[0][1]


@pytest.mark.parametrize("randomness", [0.0, 0.5, 1.0])
def test_subsequent_anchor_after_midnight_keeps_perturbed_start(randomness):
    stays = _anchor_after_midnight()
    for seed in range(16):
        label, pert_start, pert_end = _expected_anchor(stays, randomness, seed)
        np.random.seed(seed)
        out = generate_synthetic_day(
            stays, {}, {}, randomness=randomness, tz=TZ, is_first_day=False
        )
        _assert_continuous_day(out, is_first_day=False)
        assert (label, pert_start, pert_end) in out
        if pert_start > 0:
            assert out[0] == ("home", 0, pert_start)
        else:
            assert out[0][1] == 0
            assert not (out[0][0] == "home" and out[0][2] == out[0][1])


@pytest.mark.parametrize("randomness", [0.5, 1.0])
def test_midnight_anchor_keeps_perturbed_start_and_fills_home(randomness):
    stays = _anchor_at_midnight()
    moved = 0
    for seed in range(24):
        label, pert_start, pert_end = _expected_anchor(stays, randomness, seed)
        np.random.seed(seed)
        out = generate_synthetic_day(
            stays, {}, {}, randomness=randomness, tz=TZ, is_first_day=False
        )
        _assert_continuous_day(out, is_first_day=False)
        assert (label, pert_start, pert_end) in out
        if pert_start > 0:
            moved += 1
            assert out[0] == ("home", 0, pert_start)
    assert moved > 0


@pytest.mark.parametrize("randomness", [0.0, 0.5, 1.0])
def test_rule2_fills_to_generated_first_activity(randomness):
    stays = _home_then_anchor_after_midnight()
    for seed in range(12):
        np.random.seed(seed)
        out = generate_synthetic_day(
            stays, {}, {}, randomness=randomness, tz=TZ, is_first_day=False
        )
        _assert_continuous_day(out, is_first_day=False)
        assert out[0][0] == "home"
        assert out[0][1] == 0
        assert out[0][2] == out[1][1]
        assert out[0][2] > 0


@pytest.mark.parametrize("randomness", [0.0, 0.5, 1.0])
def test_first_day_does_not_force_midnight_or_leading_home(randomness):
    stays = _anchor_after_midnight()
    label, pert_start, pert_end = _expected_anchor(stays, randomness, seed=3)
    np.random.seed(3)
    out = generate_synthetic_day(
        stays, {}, {}, randomness=randomness, tz=TZ, is_first_day=True
    )
    _assert_continuous_day(out, is_first_day=True)
    assert (label, pert_start, pert_end) in out
    assert out[0][1] == pert_start
    if pert_start > 0:
        assert out[0][0] == label
