"""Anchor duration floor from Online II: Reshape timelines."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from src.synthetic.stays import Stay
from src.synthetic.timelines import generate_synthetic_day

TZ = timezone.utc
DAY_START = int(datetime(2020, 1, 15, 0, 0, 0, tzinfo=TZ).timestamp())
DAY_LEN = 24 * 3600
MIN_ANCHOR_S = 3600


def _stays(specs):
    return [Stay(loc, act, DAY_START + s, DAY_START + e) for loc, act, s, e in specs]


def _short_anchor_day():
    """Longest non-home stay is 20 minutes, below the one-hour floor."""
    return _stays(
        [
            (1, "home", 0, 8 * 3600),
            (2, "work", 8 * 3600, 8 * 3600 + 20 * 60),
            (3, "shop", 8 * 3600 + 20 * 60, 8 * 3600 + 30 * 60),
            (1, "home", 8 * 3600 + 30 * 60, 24 * 3600),
        ]
    )


def _long_anchor_day():
    return _stays(
        [
            (1, "home", 0, 8 * 3600),
            (2, "work", 8 * 3600, 17 * 3600),
            (3, "shop", 17 * 3600, 19 * 3600),
            (1, "home", 19 * 3600, 24 * 3600),
        ]
    )


def _late_short_anchor_day():
    """Short anchor starts with less than one hour left in the day."""
    return _stays(
        [
            (1, "home", 0, 23 * 3600 + 20 * 60),
            (2, "work", 23 * 3600 + 20 * 60, 23 * 3600 + 40 * 60),
            (1, "home", 23 * 3600 + 40 * 60, 24 * 3600),
        ]
    )


def _anchor_interval(out, label="work"):
    matches = [(s, e) for a, s, e in out if a == label]
    assert matches, out
    return matches[0]


def _assert_valid_day(out, *, is_first_day: bool):
    assert out
    prev_end = None
    for _act, start, end in out:
        assert 0 <= start <= end <= DAY_LEN
        assert end > start
        if prev_end is not None:
            assert start == prev_end
        prev_end = end
    if not is_first_day:
        assert out[0][1] == 0
    # If the last stay is not the preserved anchor, it is stretched to day end.
    work = [row for row in out if row[0] == "work"]
    if not work or out[-1] != ("work", work[0][1], work[0][2]):
        assert out[-1][2] == DAY_LEN


@pytest.mark.parametrize("randomness", [0.0, 0.25, 0.5, 1.0])
def test_short_original_anchor_is_raised_to_one_hour(randomness):
    stays = _short_anchor_day()
    for seed in range(12):
        np.random.seed(seed)
        out = generate_synthetic_day(
            stays,
            {},
            {},
            randomness=randomness,
            tz=TZ,
            is_first_day=False,
        )
        _assert_valid_day(out, is_first_day=False)
        start, end = _anchor_interval(out)
        assert end - start >= MIN_ANCHOR_S
        assert end <= DAY_LEN


def test_r0_short_anchor_becomes_exactly_one_hour():
    np.random.seed(0)
    out = generate_synthetic_day(
        _short_anchor_day(),
        {},
        {},
        randomness=0.0,
        tz=TZ,
        is_first_day=False,
    )
    _assert_valid_day(out, is_first_day=False)
    start, end = _anchor_interval(out)
    assert (start, end) == (8 * 3600, 9 * 3600)
    assert end - start == MIN_ANCHOR_S


def test_r0_long_anchor_keeps_original_duration():
    np.random.seed(0)
    out = generate_synthetic_day(
        _long_anchor_day(),
        {},
        {},
        randomness=0.0,
        tz=TZ,
        is_first_day=True,
    )
    _assert_valid_day(out, is_first_day=True)
    start, end = _anchor_interval(out)
    assert (start, end) == (8 * 3600, 17 * 3600)


@pytest.mark.parametrize("randomness", [0.0, 0.5, 1.0])
def test_day_end_clip_can_shorten_anchor_only_at_midnight(randomness):
    stays = _late_short_anchor_day()
    np.random.seed(1)
    out = generate_synthetic_day(
        stays,
        {},
        {},
        randomness=randomness,
        tz=TZ,
        is_first_day=True,
    )
    _assert_valid_day(out, is_first_day=True)
    start, end = _anchor_interval(out)
    assert end == DAY_LEN
    assert end - start <= MIN_ANCHOR_S
    assert end - start > 0
