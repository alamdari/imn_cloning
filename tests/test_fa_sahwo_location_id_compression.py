"""FA / SA_HWO: compress consecutive location IDs before H/W/O mapping."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.metrics.pattern_measures import (  # noqa: E402
    daily_compressed_hwo_labels_from_trips,
    daily_fa_patterns_from_compressed,
    daily_fa_patterns_from_imn_object,
    daily_sa_hwo_sequences_from_imn_object,
)


def _trips(*ods: tuple[str, str], day: str = "2020-01-01"):
    """Build chronological trips as (day, None, origin, dest)."""
    return [(day, None, origin, dest) for origin, dest in ods]


def _imn(trips, *, uid=1):
    """Minimal IMN: trips are (tid, t_start, t_end, origin, dest)."""
    obj = {"uid": uid, "traj_location_from_to": {}, "tid_se_times": {}}
    for tid, t0, t1, origin, dest in trips:
        obj["traj_location_from_to"][tid] = [origin, dest]
        obj["tid_se_times"][tid] = [t0, t1]
    return obj


def test_home_home_work_compresses_same_location_then_maps():
    # Home→Home, Home→Work: loc ids 0,0,0,1 → 0,1 → home, work
    labels = daily_compressed_hwo_labels_from_trips(
        _trips(("0", "0"), ("0", "1"))
    )
    assert labels == [("2020-01-01", ["home", "work"])]
    fa = daily_fa_patterns_from_compressed(labels)
    assert fa == [("2020-01-01", (1, 1, 0))]


def test_home_shop_restaurant_home_keeps_distinct_others():
    # Distinct Other loc ids must not collapse after mapping.
    labels = daily_compressed_hwo_labels_from_trips(
        _trips(("0", "2"), ("2", "3"), ("3", "0"))
    )
    assert labels == [("2020-01-01", ["home", "other", "other", "home"])]
    fa = daily_fa_patterns_from_compressed(labels)
    assert fa == [("2020-01-01", (2, 0, 2))]


def test_home_shop_shop_home_merges_repeated_shop():
    labels = daily_compressed_hwo_labels_from_trips(
        _trips(("0", "2"), ("2", "2"), ("2", "0"))
    )
    assert labels == [("2020-01-01", ["home", "other", "home"])]
    fa = daily_fa_patterns_from_compressed(labels)
    assert fa == [("2020-01-01", (2, 0, 1))]


def test_imn_object_path_matches_trip_helper_for_all_three_cases():
    # Unix times on 2020-01-01 UTC; day assignment uses the provided timezone.
    tz = "UTC"
    cases = [
        (
            [
                ("t1", 1577836800, 1577836860, "0", "0"),
                ("t2", 1577836920, 1577836980, "0", "1"),
            ],
            ("home", "work"),
            (1, 1, 0),
        ),
        (
            [
                ("t1", 1577836800, 1577836860, "0", "2"),
                ("t2", 1577836920, 1577836980, "2", "3"),
                ("t3", 1577837040, 1577837100, "3", "0"),
            ],
            ("home", "other", "other", "home"),
            (2, 0, 2),
        ),
        (
            [
                ("t1", 1577836800, 1577836860, "0", "2"),
                ("t2", 1577836920, 1577836980, "2", "2"),
                ("t3", 1577837040, 1577837100, "2", "0"),
            ],
            ("home", "other", "home"),
            (2, 0, 1),
        ),
    ]
    for trips, seq, pattern in cases:
        obj = _imn(trips)
        sa = daily_sa_hwo_sequences_from_imn_object(obj, local_tz=tz)
        fa = daily_fa_patterns_from_imn_object(obj, local_tz=tz)
        assert sa == [("2020-01-01", seq)]
        assert fa == [("2020-01-01", pattern)]
