"""
Exp3 multi-source calendar alignment for offline→online generation.

Policy (shared target calendar; within-day wall-clock times preserved;
calendar-day offsets and gaps preserved — never compress active dates):

1. milan_shenzhen_to_zurich — Zurich calendar Nov 1–28 2019 (four 7-day slots).
   Milan users assigned once each, evenly across slots. Map each Milan day by
   its offset within Milan's source week (2007-04-01..04-07) onto the assigned
   slot. Shenzhen dates map by offset from 2024-05-01 into Nov 1..27 (source
   interval May 1–27 only; fourth slot has six Shenzhen days).

2. milan_zurich_to_shenzhen20km — Shenzhen calendar May 1–28 2024 (four slots).
   Milan users assigned once each across four slots (offset-preserving).
   Zurich's four-week structure maps by offset from 2019-11-01 → 2024-05-01
   for source days in Nov 1–28 only. Dates outside those four target slots
   are excluded (not emitted).

3. shenzhen_zurich_to_milan — Milan calendar Apr 1–7 2007.
   Use only each source's first calendar week (Zurich Nov 1–7; Shenzhen
   May 1–7), map by within-week offset onto Apr 1–7. Do not take the first
   seven observed dates if they span beyond that week.

Trips that touch a day outside the allowed source interval are dropped and
recorded in the audit. Generated/mapped dates must lie in the exact target
slot range for the mix.

Timezone interpretation (documented, consistent):
  - Source observation days and wall-clock times are read in the **source**
    city timezone (CITY_CONFIGS).
  - Remapped Unix timestamps are written so the same wall-clock time falls on
    the target calendar date in the **target** city timezone.
  - Mixed offline models are built with timezone = target city timezone.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, time as dt_time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.config.cities import CITY_CONFIGS
from src.spatial.resources import resolve_city_timezone

# Canonical week slots (inclusive start, length 7 calendar days).
ZURICH_WEEK_SLOTS_2019: Tuple[date, ...] = (
    date(2019, 11, 1),
    date(2019, 11, 8),
    date(2019, 11, 15),
    date(2019, 11, 22),
)
SHENZHEN_WEEK_SLOTS_2024: Tuple[date, ...] = (
    date(2024, 5, 1),
    date(2024, 5, 8),
    date(2024, 5, 15),
    date(2024, 5, 22),
)
MILAN_SINGLE_WEEK_2007 = date(2007, 4, 1)

# Fixed source-period anchors (not derived from first observed date).
MILAN_SOURCE_WEEK_START = date(2007, 4, 1)
MILAN_SOURCE_WEEK_END = date(2007, 4, 7)
SHENZHEN_SOURCE_PERIOD_START = date(2024, 5, 1)
SHENZHEN_SOURCE_PERIOD_END_27 = date(2024, 5, 27)  # first 27 calendar days
SHENZHEN_SOURCE_FIRST_WEEK_END = date(2024, 5, 7)
ZURICH_SOURCE_PERIOD_START = date(2019, 11, 1)
ZURICH_SOURCE_PERIOD_END_28 = date(2019, 11, 28)  # four full weeks
ZURICH_SOURCE_FIRST_WEEK_END = date(2019, 11, 7)

MIX_MILAN_SHENZHEN_TO_ZURICH = "milan_shenzhen_to_zurich"
MIX_MILAN_ZURICH_TO_SHENZHEN = "milan_zurich_to_shenzhen20km"
MIX_SHENZHEN_ZURICH_TO_MILAN = "shenzhen_zurich_to_milan"

SUPPORTED_MIX_IDS = (
    MIX_MILAN_SHENZHEN_TO_ZURICH,
    MIX_MILAN_ZURICH_TO_SHENZHEN,
    MIX_SHENZHEN_ZURICH_TO_MILAN,
)


@dataclass(frozen=True)
class Exp3MixPolicy:
    mix_id: str
    target_city: str
    source_keys: Tuple[str, ...]
    week_slots: Tuple[date, ...]
    n_slots: int
    notes: str


MIX_POLICIES: Dict[str, Exp3MixPolicy] = {
    MIX_MILAN_SHENZHEN_TO_ZURICH: Exp3MixPolicy(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        target_city="zurich",
        source_keys=("milan", "shenzhen20km"),
        week_slots=ZURICH_WEEK_SLOTS_2019,
        n_slots=4,
        notes=(
            "Milan once/slot with within-week offsets; "
            "Shenzhen May1–27 → Nov1–27 by calendar offset"
        ),
    ),
    MIX_MILAN_ZURICH_TO_SHENZHEN: Exp3MixPolicy(
        mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN,
        target_city="shenzhen20km",
        source_keys=("milan", "zurich"),
        week_slots=SHENZHEN_WEEK_SLOTS_2024,
        n_slots=4,
        notes=(
            "Milan once/slot with within-week offsets; "
            "Zurich Nov1–28 → May1–28 by calendar offset (exclude outside)"
        ),
    ),
    MIX_SHENZHEN_ZURICH_TO_MILAN: Exp3MixPolicy(
        mix_id=MIX_SHENZHEN_ZURICH_TO_MILAN,
        target_city="milan",
        source_keys=("shenzhen20km", "zurich"),
        week_slots=(MILAN_SINGLE_WEEK_2007,),
        n_slots=1,
        notes=(
            "First source calendar week only → Apr1–7 2007 by within-week offset"
        ),
    ),
}


@dataclass(frozen=True)
class DayMappingResult:
    day_map: Dict[date, date]
    rule_name: str
    week_slot_start: Optional[date]
    source_interval: Tuple[date, date]
    target_interval: Tuple[date, date]
    excluded_source_days: Tuple[Dict[str, str], ...] = ()


@dataclass
class UserCalendarPlan:
    original_uid: Any
    source_key: str
    new_uid: str
    week_slot_index: Optional[int]
    week_slot_start: Optional[str]
    source_days: List[str]
    target_days: List[str]
    day_map: Dict[str, str] = field(default_factory=dict)
    policy_rule: str = ""
    source_interval: Optional[str] = None
    target_interval: Optional[str] = None
    excluded_source_days: List[Dict[str, str]] = field(default_factory=list)


def get_mix_policy(mix_id: str) -> Exp3MixPolicy:
    if mix_id not in MIX_POLICIES:
        raise KeyError(
            f"Unknown Exp3 mix_id={mix_id!r}. Supported: {list(MIX_POLICIES)}"
        )
    return MIX_POLICIES[mix_id]


def mix_allowed_target_range(mix_id: str) -> Tuple[date, date]:
    """Inclusive target calendar range for all dates emitted by a mix."""
    if mix_id == MIX_MILAN_SHENZHEN_TO_ZURICH:
        return date(2019, 11, 1), date(2019, 11, 28)
    if mix_id == MIX_MILAN_ZURICH_TO_SHENZHEN:
        return date(2024, 5, 1), date(2024, 5, 28)
    if mix_id == MIX_SHENZHEN_ZURICH_TO_MILAN:
        return date(2007, 4, 1), date(2007, 4, 7)
    raise KeyError(mix_id)


def assign_evenly_to_slots(
    uids: Sequence[Any],
    n_slots: int,
) -> List[List[Any]]:
    """Deterministic even assignment: sort by str(uid), then contiguous blocks."""
    if n_slots <= 0:
        raise ValueError(f"n_slots must be positive, got {n_slots}")
    ordered = sorted(uids, key=lambda x: str(x))
    n = len(ordered)
    base, rem = divmod(n, n_slots)
    slots: List[List[Any]] = []
    idx = 0
    for s in range(n_slots):
        size = base + (1 if s < rem else 0)
        slots.append(list(ordered[idx : idx + size]))
        idx += size
    return slots


def observation_days_from_tid_se_times(
    tid_se_times: Mapping[Any, Sequence[Any]],
    source_tz: Any,
) -> List[date]:
    """Sorted unique local calendar days touched by trip start/end timestamps."""
    days: set[date] = set()
    for pair in tid_se_times.values():
        if pair is None or len(pair) < 2:
            continue
        st, et = int(pair[0]), int(pair[1])
        days.add(datetime.fromtimestamp(st, source_tz).date())
        days.add(datetime.fromtimestamp(et, source_tz).date())
    return sorted(days)


def _interval_str(lo: date, hi: date) -> str:
    return f"{lo.isoformat()}..{hi.isoformat()}"


def _offset_map_preserving_gaps(
    src_days: Sequence[date],
    *,
    source_start: date,
    source_end: date,
    target_start: date,
) -> Tuple[Dict[date, date], List[Dict[str, str]], Tuple[date, date]]:
    """Map in-interval source days by calendar offset; record exclusions.

    ``target_end = target_start + (source_end - source_start)``.
    """
    if source_end < source_start:
        raise ValueError(f"empty source interval {source_start}..{source_end}")
    span_days = (source_end - source_start).days
    target_end = target_start + timedelta(days=span_days)
    day_map: Dict[date, date] = {}
    excluded: List[Dict[str, str]] = []
    allowed = _interval_str(source_start, source_end)
    for d in src_days:
        if d < source_start or d > source_end:
            excluded.append(
                {
                    "day": d.isoformat(),
                    "reason": "outside_allowed_source_interval",
                    "allowed_source_interval": allowed,
                }
            )
            continue
        offset = (d - source_start).days
        day_map[d] = target_start + timedelta(days=offset)
    return day_map, excluded, (target_start, target_end)


def plan_day_mapping_for_user(
    *,
    mix_id: str,
    source_key: str,
    src_days: Sequence[date],
    week_slot_index: Optional[int] = None,
) -> DayMappingResult:
    """Return offset-preserving day map plus exclusion audit metadata."""
    policy = get_mix_policy(mix_id)

    if mix_id == MIX_MILAN_SHENZHEN_TO_ZURICH:
        if source_key == "milan":
            if week_slot_index is None or not (
                0 <= int(week_slot_index) < len(policy.week_slots)
            ):
                raise ValueError(
                    f"Milan user requires week_slot_index in [0,{len(policy.week_slots)})"
                )
            slot_start = policy.week_slots[int(week_slot_index)]
            day_map, excluded, tgt_iv = _offset_map_preserving_gaps(
                src_days,
                source_start=MILAN_SOURCE_WEEK_START,
                source_end=MILAN_SOURCE_WEEK_END,
                target_start=slot_start,
            )
            result = DayMappingResult(
                day_map=day_map,
                rule_name="milan_once_into_zurich_slot_offset",
                week_slot_start=slot_start,
                source_interval=(MILAN_SOURCE_WEEK_START, MILAN_SOURCE_WEEK_END),
                target_interval=tgt_iv,
                excluded_source_days=tuple(excluded),
            )
            assert_valid_exp3_day_mapping(mix_id=mix_id, result=result)
            return result
        if source_key == "shenzhen20km":
            day_map, excluded, tgt_iv = _offset_map_preserving_gaps(
                src_days,
                source_start=SHENZHEN_SOURCE_PERIOD_START,
                source_end=SHENZHEN_SOURCE_PERIOD_END_27,
                target_start=policy.week_slots[0],
            )
            result = DayMappingResult(
                day_map=day_map,
                rule_name="shenzhen_may1_27_offset_onto_zurich_nov",
                week_slot_start=None,
                source_interval=(
                    SHENZHEN_SOURCE_PERIOD_START,
                    SHENZHEN_SOURCE_PERIOD_END_27,
                ),
                target_interval=tgt_iv,
                excluded_source_days=tuple(excluded),
            )
            assert_valid_exp3_day_mapping(mix_id=mix_id, result=result)
            return result
        raise ValueError(f"Unexpected source_key={source_key!r} for {mix_id}")

    if mix_id == MIX_MILAN_ZURICH_TO_SHENZHEN:
        if source_key == "milan":
            if week_slot_index is None or not (
                0 <= int(week_slot_index) < len(policy.week_slots)
            ):
                raise ValueError(
                    f"Milan user requires week_slot_index in [0,{len(policy.week_slots)})"
                )
            slot_start = policy.week_slots[int(week_slot_index)]
            day_map, excluded, tgt_iv = _offset_map_preserving_gaps(
                src_days,
                source_start=MILAN_SOURCE_WEEK_START,
                source_end=MILAN_SOURCE_WEEK_END,
                target_start=slot_start,
            )
            result = DayMappingResult(
                day_map=day_map,
                rule_name="milan_once_into_shenzhen_slot_offset",
                week_slot_start=slot_start,
                source_interval=(MILAN_SOURCE_WEEK_START, MILAN_SOURCE_WEEK_END),
                target_interval=tgt_iv,
                excluded_source_days=tuple(excluded),
            )
            assert_valid_exp3_day_mapping(mix_id=mix_id, result=result)
            return result
        if source_key == "zurich":
            day_map, excluded, tgt_iv = _offset_map_preserving_gaps(
                src_days,
                source_start=ZURICH_SOURCE_PERIOD_START,
                source_end=ZURICH_SOURCE_PERIOD_END_28,
                target_start=SHENZHEN_SOURCE_PERIOD_START,
            )
            result = DayMappingResult(
                day_map=day_map,
                rule_name="zurich_nov1_28_offset_onto_shenzhen_may",
                week_slot_start=None,
                source_interval=(
                    ZURICH_SOURCE_PERIOD_START,
                    ZURICH_SOURCE_PERIOD_END_28,
                ),
                target_interval=tgt_iv,
                excluded_source_days=tuple(excluded),
            )
            assert_valid_exp3_day_mapping(mix_id=mix_id, result=result)
            return result
        raise ValueError(f"Unexpected source_key={source_key!r} for {mix_id}")

    if mix_id == MIX_SHENZHEN_ZURICH_TO_MILAN:
        if source_key == "zurich":
            src_lo, src_hi = ZURICH_SOURCE_PERIOD_START, ZURICH_SOURCE_FIRST_WEEK_END
            rule = "zurich_first_calendar_week_offset_onto_milan_apr2007"
        elif source_key == "shenzhen20km":
            src_lo, src_hi = SHENZHEN_SOURCE_PERIOD_START, SHENZHEN_SOURCE_FIRST_WEEK_END
            rule = "shenzhen_first_calendar_week_offset_onto_milan_apr2007"
        else:
            raise ValueError(f"Unexpected source_key={source_key!r} for {mix_id}")
        day_map, excluded, tgt_iv = _offset_map_preserving_gaps(
            src_days,
            source_start=src_lo,
            source_end=src_hi,
            target_start=MILAN_SINGLE_WEEK_2007,
        )
        result = DayMappingResult(
            day_map=day_map,
            rule_name=rule,
            week_slot_start=MILAN_SINGLE_WEEK_2007,
            source_interval=(src_lo, src_hi),
            target_interval=tgt_iv,
            excluded_source_days=tuple(excluded),
        )
        assert_valid_exp3_day_mapping(mix_id=mix_id, result=result)
        return result

    raise KeyError(mix_id)


def assert_valid_exp3_day_mapping(
    *,
    mix_id: str,
    result: DayMappingResult,
) -> None:
    """Fail on compression, out-of-interval source days, or out-of-slot targets."""
    src_lo, src_hi = result.source_interval
    tgt_lo, tgt_hi = result.target_interval
    mix_lo, mix_hi = mix_allowed_target_range(mix_id)

    if tgt_lo < mix_lo or tgt_hi > mix_hi:
        raise ValueError(
            f"{mix_id}: user target interval {tgt_lo}..{tgt_hi} escapes "
            f"mix slots {mix_lo}..{mix_hi}"
        )

    for src, tgt in result.day_map.items():
        if src < src_lo or src > src_hi:
            raise ValueError(
                f"{mix_id}: mapped source day {src} outside allowed "
                f"source interval {src_lo}..{src_hi}"
            )
        expected = tgt_lo + (src - src_lo)
        if tgt != expected:
            raise ValueError(
                f"{mix_id}: calendar gap compressed/stretched: "
                f"{src} -> {tgt}, expected {expected} "
                f"(anchors source={src_lo}, target={tgt_lo})"
            )
        if tgt < tgt_lo or tgt > tgt_hi:
            raise ValueError(
                f"{mix_id}: target day {tgt} outside user target interval "
                f"{tgt_lo}..{tgt_hi}"
            )
        if tgt < mix_lo or tgt > mix_hi:
            raise ValueError(
                f"{mix_id}: target day {tgt} outside mix slots {mix_lo}..{mix_hi}"
            )

    keys = sorted(result.day_map)
    for a, b in zip(keys, keys[1:]):
        if (result.day_map[b] - result.day_map[a]) != (b - a):
            raise ValueError(
                f"{mix_id}: calendar gaps compressed/stretched between "
                f"{a} and {b}: source_delta={b - a}, "
                f"target_delta={result.day_map[b] - result.day_map[a]}"
            )


def assert_dates_within_target_slots(
    dates: Iterable[date],
    *,
    mix_id: str,
) -> None:
    """Fail if any date falls outside the mix's exact target slot range."""
    lo, hi = mix_allowed_target_range(mix_id)
    dates_list = list(dates)
    bad = [d for d in dates_list if d < lo or d > hi]
    if bad:
        raise ValueError(
            f"{mix_id}: dates outside exact target slots [{lo}..{hi}]: "
            f"{bad[:20]}"
        )


def _parse_day_date_cell(raw: Any) -> Optional[date]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    # Accept YYYY-MM-DD or longer ISO timestamps (take date part).
    return date.fromisoformat(text[:10])


def collect_generated_trajectory_date_violations(
    traj_dir: Path,
    *,
    mix_id: str,
) -> Dict[str, Any]:
    """Inspect per-user trajectory CSVs; report day_date values outside mix slots.

    Returns a dict with ``allowed_range``, ``n_files``, ``n_users_scanned``,
    and ``offenders``: ``[{user_id, path, bad_dates, all_dates}, ...]``.
    Does not raise.
    """
    from src.metrics.stay_comparison import discover_imn_trajectory_files

    lo, hi = mix_allowed_target_range(mix_id)
    root = Path(traj_dir)
    files = discover_imn_trajectory_files(root) if root.is_dir() else []
    offenders: List[Dict[str, Any]] = []
    for uid, path in files:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "day_date" not in reader.fieldnames:
                offenders.append(
                    {
                        "user_id": str(uid),
                        "path": str(path),
                        "bad_dates": [],
                        "all_dates": [],
                        "error": "missing_day_date_column",
                    }
                )
                continue
            days: set[date] = set()
            for row in reader:
                d = _parse_day_date_cell(row.get("day_date"))
                if d is not None:
                    days.add(d)
        bad = sorted(d for d in days if d < lo or d > hi)
        if bad:
            offenders.append(
                {
                    "user_id": str(uid),
                    "path": str(path),
                    "bad_dates": [d.isoformat() for d in bad],
                    "all_dates": [d.isoformat() for d in sorted(days)],
                }
            )
    return {
        "mix_id": mix_id,
        "allowed_range": [lo.isoformat(), hi.isoformat()],
        "traj_dir": str(root),
        "n_files": len(files),
        "n_users_scanned": len(files),
        "n_offending_users": len(offenders),
        "offenders": offenders,
    }


def assert_generated_trajectories_within_target_slots(
    traj_dir: Path,
    *,
    mix_id: str,
) -> Dict[str, Any]:
    """Fail if any generated per-user trajectory has day_date outside mix slots.

    Reports offending user ids and out-of-range dates in the exception message
    and returns the scan summary when all dates are in range.
    """
    summary = collect_generated_trajectory_date_violations(traj_dir, mix_id=mix_id)
    if summary["n_files"] == 0:
        raise ValueError(
            f"{mix_id}: no per-user trajectory CSVs found under {traj_dir}"
        )
    offenders = summary["offenders"]
    if offenders:
        lo, hi = summary["allowed_range"]
        parts = []
        for off in offenders[:20]:
            if off.get("error"):
                parts.append(f"{off['user_id']}: {off['error']}")
            else:
                parts.append(
                    f"{off['user_id']}: bad_dates={off['bad_dates']}"
                )
        more = ""
        if len(offenders) > 20:
            more = f" (+{len(offenders) - 20} more users)"
        raise ValueError(
            f"{mix_id}: generated day_date outside exact target slots "
            f"[{lo}..{hi}]; {len(offenders)} offending user(s){more}: "
            + "; ".join(parts)
        )
    return summary


# Backward-compatible name used by the Exp3 offline builder.
assert_dates_within_target_era = assert_dates_within_target_slots


def remap_unix_wallclock(
    ts: int,
    *,
    day_map: Mapping[date, date],
    source_tz: Any,
    target_tz: Any,
) -> Optional[int]:
    """Map Unix time to target date keeping source-local wall-clock time."""
    src_dt = datetime.fromtimestamp(int(ts), source_tz)
    src_day = src_dt.date()
    if src_day not in day_map:
        return None
    tgt_day = day_map[src_day]
    wall = dt_time(
        hour=src_dt.hour,
        minute=src_dt.minute,
        second=src_dt.second,
        microsecond=0,
    )
    naive = datetime.combine(tgt_day, wall)
    # pytz and zoneinfo both supported.
    if hasattr(target_tz, "localize"):
        try:
            aware = target_tz.localize(naive, is_dst=None)
        except Exception:
            # Ambiguous/nonexistent local time at DST folds: prefer standard time.
            aware = target_tz.localize(naive, is_dst=False)
    else:
        aware = naive.replace(tzinfo=target_tz)
    return int(aware.timestamp())


def _trip_exclusion_reason(
    start_day: date,
    end_day: date,
    *,
    day_map: Mapping[date, date],
    source_interval: Optional[Tuple[date, date]] = None,
) -> str:
    start_ok = start_day in day_map
    end_ok = end_day in day_map
    if start_ok and end_ok:
        return "unknown_drop"
    if source_interval is not None:
        lo, hi = source_interval
        start_in = lo <= start_day <= hi
        end_in = lo <= end_day <= hi
        if start_in and not end_in:
            return "trip_crosses_allowed_source_boundary"
        if end_in and not start_in:
            return "trip_crosses_allowed_source_boundary"
        if not start_in and not end_in:
            return "outside_allowed_source_interval"
    if start_ok and not end_ok:
        return "end_day_not_in_day_map"
    if end_ok and not start_ok:
        return "start_day_not_in_day_map"
    return "outside_allowed_source_interval"


def remap_raw_imn_tid_times(
    row: Dict[str, Any],
    *,
    day_map: Mapping[date, date],
    source_tz: Any,
    target_tz: Any,
    source_interval: Optional[Tuple[date, date]] = None,
    mix_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Rewrite ``tid_se_times`` (and matching traj keys) onto the target calendar.

    Trips whose start or end day is outside ``day_map`` are dropped and listed
    in ``stats['excluded_trips']`` with reasons. If ``mix_id`` is set, kept
    target dates are checked against the mix's exact slot range.
    """
    tid_se = row.get("tid_se_times") or {}
    traj = row.get("traj_location_from_to") or {}
    new_tid: Dict[Any, List[int]] = {}
    new_traj: Dict[Any, Any] = {}
    excluded_trips: List[Dict[str, Any]] = []
    n_in = 0
    for tid, pair in tid_se.items():
        n_in += 1
        if pair is None or len(pair) < 2:
            excluded_trips.append(
                {
                    "tid": str(tid),
                    "reason": "malformed_tid_se_times",
                }
            )
            continue
        st_i, et_i = int(pair[0]), int(pair[1])
        start_day = datetime.fromtimestamp(st_i, source_tz).date()
        end_day = datetime.fromtimestamp(et_i, source_tz).date()
        new_st = remap_unix_wallclock(
            st_i, day_map=day_map, source_tz=source_tz, target_tz=target_tz
        )
        new_et = remap_unix_wallclock(
            et_i, day_map=day_map, source_tz=source_tz, target_tz=target_tz
        )
        if new_st is None or new_et is None:
            excluded_trips.append(
                {
                    "tid": str(tid),
                    "reason": _trip_exclusion_reason(
                        start_day,
                        end_day,
                        day_map=day_map,
                        source_interval=source_interval,
                    ),
                    "start_day": start_day.isoformat(),
                    "end_day": end_day.isoformat(),
                }
            )
            continue
        if new_et < new_st:
            excluded_trips.append(
                {
                    "tid": str(tid),
                    "reason": "inverted_timestamps_after_remap",
                    "start_day": start_day.isoformat(),
                    "end_day": end_day.isoformat(),
                }
            )
            continue
        new_tid[tid] = [new_st, new_et]
        if tid in traj:
            new_traj[tid] = traj[tid]

    if mix_id is not None and new_tid:
        kept_days = observation_days_from_tid_se_times(new_tid, target_tz)
        assert_dates_within_target_slots(kept_days, mix_id=mix_id)

    out = dict(row)
    out["tid_se_times"] = new_tid
    out["traj_location_from_to"] = new_traj
    stats = {
        "n_trips_in": n_in,
        "n_trips_kept": len(new_tid),
        "n_trips_dropped": len(excluded_trips),
        "excluded_trips": excluded_trips,
    }
    return out, stats


def new_exp3_uid(mix_id: str, source_key: str, original_uid: Any) -> str:
    safe_prefix = str(source_key).replace("__", "_")
    return f"{mix_id}__{safe_prefix}__{original_uid}"


def source_timezone_name(source_key: str) -> str:
    if source_key not in CITY_CONFIGS:
        raise KeyError(f"Unknown source city {source_key!r}")
    return str(CITY_CONFIGS[source_key]["timezone"])


def target_timezone_name(target_city: str) -> str:
    if target_city not in CITY_CONFIGS:
        raise KeyError(f"Unknown target city {target_city!r}")
    return str(CITY_CONFIGS[target_city]["timezone"])


def build_user_calendar_plan(
    *,
    mix_id: str,
    source_key: str,
    original_uid: Any,
    raw_imn_row: Mapping[str, Any],
    week_slot_index: Optional[int] = None,
) -> UserCalendarPlan:
    src_tz = resolve_city_timezone(source_key)
    src_days = observation_days_from_tid_se_times(
        raw_imn_row.get("tid_se_times") or {}, src_tz
    )
    result = plan_day_mapping_for_user(
        mix_id=mix_id,
        source_key=source_key,
        src_days=src_days,
        week_slot_index=week_slot_index,
    )
    mapped_src = sorted(result.day_map)
    return UserCalendarPlan(
        original_uid=original_uid,
        source_key=source_key,
        new_uid=new_exp3_uid(mix_id, source_key, original_uid),
        week_slot_index=week_slot_index,
        week_slot_start=(
            str(result.week_slot_start) if result.week_slot_start is not None else None
        ),
        source_days=[str(d) for d in src_days],
        target_days=[str(result.day_map[d]) for d in mapped_src],
        day_map={str(k): str(v) for k, v in result.day_map.items()},
        policy_rule=result.rule_name,
        source_interval=_interval_str(*result.source_interval),
        target_interval=_interval_str(*result.target_interval),
        excluded_source_days=list(result.excluded_source_days),
    )
