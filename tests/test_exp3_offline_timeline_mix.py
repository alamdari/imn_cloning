"""Focused tests: date-free Exp3 week selection from offline timelines."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from src.synthetic.exp3_offline_timeline_mix import (
    FULL_PERIOD_HORIZON_CLIP_RULE,
    OFFSET_NORMALIZATION_RULE,
    WEEK_CALENDAR_DAYS,
    candidate_week_starts,
    filter_timeline_days,
    occupied_day_offsets,
    plan_user_offset_timeline,
    prepare_relative_mix_from_offline_models,
    rebase_timeline_days,
    select_week_start_offset,
    write_mixed_offline_model,
)
from src.synthetic.exp3_relative_calendar import (
    MIX_MILAN_SHENZHEN_TO_ZURICH,
    MIX_ZURICH_SHENZHEN_TO_MILAN,
    online_start_date_for_mix,
    prepare_relative_mix,
)
from src.synthetic.offline_model import (
    LABELED_IMNS_FILENAME,
    METADATA_FILENAME,
    TIMELINES_FILENAME,
    materialize_stays_by_day,
)
import pytz


def _day(offset: int, *acts: str) -> dict:
    stays = []
    t = 3600
    for i, act in enumerate(acts or ("home",)):
        stays.append(
            {
                "location_id": str(i),
                "activity_label": act,
                "start_s": t,
                "end_s": t + 1800,
                "duration_s": 1800,
            }
        )
        t += 3600
    return {"day_offset": offset, "stays": stays}


def _labeled(uid, locs=("0", "1")) -> dict:
    locations = {
        lid: {
            "coordinates": [9.0 + 0.01 * i, 45.0],
            "frequency": 1.0,
            "activity_label": "home" if lid == "0" else "work",
        }
        for i, lid in enumerate(locs)
    }
    return {
        "uid": uid,
        "locations": locations,
        "trips": [["0", "1", 1_000_000_000, 1_000_003_600]],
        "home": "0",
        "work": "1",
    }


def _write_offline_city(path: Path, users: dict) -> Path:
    """users: uid -> list of day dicts."""
    path.mkdir(parents=True, exist_ok=True)
    with gzip.open(path / TIMELINES_FILENAME, "wt", encoding="utf-8") as fh:
        for uid, days in users.items():
            fh.write(json.dumps({"uid": uid, "days": days}) + "\n")
    with gzip.open(path / LABELED_IMNS_FILENAME, "wt", encoding="utf-8") as fh:
        for uid in users:
            fh.write(json.dumps(_labeled(uid)) + "\n")
    (path / METADATA_FILENAME).write_text(
        json.dumps(
            {
                "n_labeled_imns": len(users),
                "n_users_with_timelines": len(users),
                "timelines_schema_version": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_seven_calendar_day_window_keeps_internal_gaps():
    days = [_day(0, "home"), _day(2, "work"), _day(5, "home"), _day(10, "work")]
    occupied = occupied_day_offsets(days)
    assert occupied == [0, 2, 5, 10]
    starts = candidate_week_starts(occupied)
    assert 0 in starts
    # Window [0,6] retains 0,2,5 — gap at 1,3,4 preserved after rebase.
    retained = filter_timeline_days(days, retain_start=0, retain_end=6)
    assert [d["day_offset"] for d in retained] == [0, 2, 5]
    rebased = rebase_timeline_days(retained, subtract=0)
    assert [d["day_offset"] for d in rebased] == [0, 2, 5]
    # Occupied after rebase: 0,2,5 — missing calendar offsets inside [0,6] stay gaps.
    assert set(range(0, 7)) - {d["day_offset"] for d in rebased} == {1, 3, 4, 6}


def test_rebase_preserves_gap_widths():
    days = [_day(10), _day(12), _day(16)]
    retained = filter_timeline_days(days, retain_start=10, retain_end=16)
    rebased = rebase_timeline_days(retained, subtract=10)
    offs = [d["day_offset"] for d in rebased]
    assert offs == [0, 2, 6]
    assert offs[2] - offs[0] == 6


def test_short_span_user_still_gets_seven_day_window_without_padding():
    days = [_day(3, "home"), _day(4, "work")]
    occupied = occupied_day_offsets(days)
    assert max(occupied) - min(occupied) + 1 < WEEK_CALENDAR_DAYS
    window = select_week_start_offset(
        seed=1,
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        original_uid="u",
        occupied=occupied,
    )
    assert window.end - window.start + 1 == 7
    plan, rebased = plan_user_offset_timeline(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        original_uid="u",
        days=days,
        seed=1,
    )
    assert plan.selection_mode == "seven_calendar_day_window"
    assert plan.n_retained_days >= 1
    assert plan.n_retained_days <= 2  # no padded phantom days
    assert all(0 <= o <= 6 for o in plan.rebased_offsets)
    assert "user_calendar_span_lt_7" in "".join(plan.notes)


def test_full_period_zurich_shenzhen_keeps_all_offsets_and_gaps():
    # City-shared day-zero can leave a leading empty prefix; personal rebase
    # subtracts min occupied while preserving within-user gaps.
    days = [_day(2), _day(3), _day(7), _day(28)]
    plan, rebased = plan_user_offset_timeline(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        source_key="zurich",
        original_uid="z1",
        days=days,
        seed=7,
    )
    assert plan.selection_mode == "full_relative_sequence"
    assert [d["day_offset"] for d in rebased] == [0, 1, 5, 26]
    assert plan.rebased_offsets == [0, 1, 5, 26]
    assert plan.source_occupied_offsets == [2, 3, 7, 28]
    assert plan.n_occupied_days_clipped == 0


def test_zurich_user_with_offset_28_remains_eligible_and_clips_tail():
    """Offsets [0,1,8,20,28] → retain [0,1,8,20]; gap structure preserved."""
    days = [_day(0), _day(1), _day(8), _day(20), _day(28)]
    plan, rebased = plan_user_offset_timeline(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        source_key="zurich",
        original_uid="z_tail1",
        days=days,
        seed=0,
    )
    assert plan.selection_mode == "full_relative_sequence"
    assert plan.rebased_offsets == [0, 1, 8, 20]
    assert [d["day_offset"] for d in rebased] == [0, 1, 8, 20]
    # Gaps inside the retained window remain (2..7, 9..19 missing).
    assert set(range(0, 21)) - set(plan.rebased_offsets) == set(range(2, 8)) | set(
        range(9, 20)
    )
    assert plan.n_occupied_days_clipped == 1
    assert plan.clipped_rebased_offsets == [28]
    assert 28 not in plan.rebased_offsets


def test_zurich_multiple_tail_days_clipped():
    days = [_day(0), _day(5), _day(27), _day(28), _day(29), _day(30)]
    plan, rebased = plan_user_offset_timeline(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        source_key="zurich",
        original_uid="z_tail3",
        days=days,
        seed=1,
    )
    assert plan.rebased_offsets == [0, 5, 27]
    assert plan.clipped_rebased_offsets == [28, 29, 30]
    assert plan.n_occupied_days_clipped == 3
    assert all(0 <= o <= 27 for o in plan.rebased_offsets)
    assert [d["day_offset"] for d in rebased] == [0, 5, 27]


def test_shenzhen_full_period_under_28_days_unchanged():
    days = [_day(0), _day(3), _day(10), _day(26)]
    plan, rebased = plan_user_offset_timeline(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        source_key="shenzhen",
        original_uid="s_fit",
        days=days,
        seed=2,
    )
    assert plan.rebased_offsets == [0, 3, 10, 26]
    assert plan.n_occupied_days_clipped == 0
    assert plan.clipped_rebased_offsets == []
    assert [d["day_offset"] for d in rebased] == [0, 3, 10, 26]


def test_milan_seven_day_selection_unchanged_by_full_period_clip():
    days = [_day(0), _day(2), _day(5), _day(10)]
    plan, rebased = plan_user_offset_timeline(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        source_key="milan",
        original_uid="m_week",
        days=days,
        seed=3,
    )
    assert plan.selection_mode == "seven_calendar_day_window"
    assert plan.n_occupied_days_clipped == 0
    assert all(0 <= o <= 6 for o in plan.rebased_offsets)
    # Week path still keeps internal gaps (no compression to observed-only).
    assert plan.rebased_offsets == sorted(plan.rebased_offsets)


def test_prepare_mix_500_500_uid_alignment(tmp_path):
    # Small stand-in for 500/500 with n=2.
    milan = {
        f"m{i}": [
            _day(0, "home", "work"),
            _day(2, "home", "shop"),
            _day(6, "work", "home"),
        ]
        for i in range(3)
    }
    sz = {
        f"s{i}": [
            _day(0, "home", "work"),
            _day(3, "work", "home"),
            _day(8, "home", "shop"),
            _day(12, "work", "home"),
        ]
        for i in range(3)
    }
    root = tmp_path / "offline_models"
    _write_offline_city(root / "milan", milan)
    _write_offline_city(root / "shenzhen", sz)

    result = prepare_relative_mix(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        seed=42,
        source_offline_model_dirs={
            "milan": root / "milan",
            "shenzhen": root / "shenzhen",
        },
        output_mix_dir=tmp_path / "mix",
        users_per_source=2,
    )
    man = result["manifest"]
    assert man["users_per_source"] == 2
    assert man["composition"] == {"milan": 2, "shenzhen": 2}
    assert man["n_merged_users"] == 4
    assert man["source_calendar_dates_not_used_for_selection"] is True
    assert man["online_start_date"] == online_start_date_for_mix(
        MIX_MILAN_SHENZHEN_TO_ZURICH
    )
    assert OFFSET_NORMALIZATION_RULE in man["offset_normalization_rule"]

    offline_dir = Path(result["offline_model_dir"])
    with gzip.open(offline_dir / TIMELINES_FILENAME, "rt", encoding="utf-8") as fh:
        timelines = [json.loads(l) for l in fh]
    with gzip.open(offline_dir / LABELED_IMNS_FILENAME, "rt", encoding="utf-8") as fh:
        labeled = [json.loads(l) for l in fh]
    tl_uids = {r["uid"] for r in timelines}
    imn_uids = {r["uid"] for r in labeled}
    assert tl_uids == imn_uids
    assert len(tl_uids) == 4
    for uid in tl_uids:
        src = "milan" if "__milan__" in uid else "shenzhen"
        orig = uid.split("__")[-1]
        assert orig in (milan if src == "milan" else sz)
        assert uid.startswith(MIX_MILAN_SHENZHEN_TO_ZURICH)

    # Rebased week offsets stay within [0,6]; gaps may remain.
    for row in timelines:
        offs = [int(d["day_offset"]) for d in row["days"]]
        assert offs == sorted(offs)
        assert offs[0] >= 0
        assert offs[-1] <= 6


def test_target_dates_applied_only_in_online_materialization(tmp_path):
    milan = {"m0": [_day(0, "home", "work"), _day(6, "work", "home")]}
    sz = {"s0": [_day(1, "home", "work"), _day(4, "work", "home")]}
    root = tmp_path / "offline_models"
    _write_offline_city(root / "milan", milan)
    _write_offline_city(root / "shenzhen", sz)
    result = prepare_relative_mix_from_offline_models(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        seed=0,
        source_offline_model_dirs={"milan": root / "milan", "shenzhen": root / "shenzhen"},
        output_mix_dir=tmp_path / "mix2",
        users_per_source=1,
    )
    offline_dir = Path(result["offline_model_dir"])
    with gzip.open(offline_dir / TIMELINES_FILENAME, "rt", encoding="utf-8") as fh:
        row = json.loads(fh.readline())
    # Offline artifact has no calendar dates.
    blob = json.dumps(row)
    assert "2019-11-01" not in blob
    assert "day_offset" in blob

    tz = pytz.timezone("Europe/Zurich")
    start = online_start_date_for_mix(MIX_MILAN_SHENZHEN_TO_ZURICH)
    stays = materialize_stays_by_day(row["days"], start, tz)
    from datetime import date

    assert min(stays) >= date.fromisoformat(start)
    assert all(hasattr(d, "year") for d in stays)


def test_legacy_imn_kwargs_rejected(tmp_path):
    with pytest.raises(TypeError, match="source_offline_model_dirs"):
        prepare_relative_mix(
            mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
            seed=1,
            source_offline_model_dirs={},
            output_mix_dir=tmp_path / "x",
            source_imn_rows={"milan": []},
        )


def test_zh_sz_mix_records_clip_stats_and_keeps_long_zurich_eligible(tmp_path):
    root = tmp_path / "offline_models"
    zurich = {
        "z_short": [
            _day(0, "home", "work"),
            _day(10, "work", "home"),
            _day(20, "home", "shop"),
        ],
        "z_long": [
            _day(0, "home", "work"),
            _day(1, "work", "home"),
            _day(8, "home", "shop"),
            _day(20, "work", "home"),
            _day(28, "home", "work"),
            _day(29, "work", "home"),
        ],
    }
    shenzhen = {
        "s0": [
            _day(0, "home", "work"),
            _day(5, "work", "home"),
            _day(26, "home", "shop"),
        ],
        "s1": [
            _day(1, "home", "work"),
            _day(4, "work", "home"),
            _day(20, "home", "shop"),
        ],
    }
    _write_offline_city(root / "zurich", zurich)
    _write_offline_city(root / "shenzhen", shenzhen)
    result = prepare_relative_mix(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        seed=0,
        source_offline_model_dirs={
            "zurich": root / "zurich",
            "shenzhen": root / "shenzhen",
        },
        output_mix_dir=tmp_path / "mix_zh_sz",
        users_per_source=2,
    )
    man = result["manifest"]
    assert man["eligible_counts"]["zurich"] == 2  # long user not excluded
    assert man["composition"] == {"zurich": 2, "shenzhen": 2}
    clip = man["horizon_clip_summary"]
    assert FULL_PERIOD_HORIZON_CLIP_RULE in clip["rule"]
    assert clip["retained_rebased_offset_range"] == [0, 27]
    assert clip["per_source"]["zurich"]["n_selected_users_clipped"] == 1
    assert clip["per_source"]["zurich"]["n_occupied_days_dropped"] == 2
    assert clip["per_source"]["shenzhen"]["n_selected_users_clipped"] == 0
    assert clip["per_source"]["shenzhen"]["n_occupied_days_dropped"] == 0
    assert clip["overall"]["n_selected_users_clipped"] == 1
    assert clip["overall"]["n_occupied_days_dropped"] == 2

    offline_dir = Path(result["offline_model_dir"])
    timelines = {}
    with gzip.open(offline_dir / TIMELINES_FILENAME, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            timelines[row["uid"]] = [int(d["day_offset"]) for d in row["days"]]
    long_uid = f"{MIX_ZURICH_SHENZHEN_TO_MILAN}__zurich__z_long"
    assert timelines[long_uid] == [0, 1, 8, 20]
    assert all(max(offs) <= 27 for offs in timelines.values())
    meta = json.loads((offline_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert "horizon_clip_summary" in meta["selection"]
    assert meta["selection"]["full_period_horizon_clip_rule"] == FULL_PERIOD_HORIZON_CLIP_RULE
