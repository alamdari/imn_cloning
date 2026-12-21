"""Exp3 mix construction from date-free offline timelines.

Selection and timeline construction use only ``day_offset`` + civil-time fields
from source ``timelines.json.gz``. Source calendar dates / Unix timestamps are
not used to choose weeks or to build mixed timelines.

Offset normalization
--------------------
City offline timelines measure ``day_offset`` from a shared in-memory day-zero
(earliest observation among users in that offline build), not from a known
survey start date. That absolute day-zero is not stored.

Rule: preserve every within-user gap (missing offsets stay missing). Because
the city day-zero is not a survey start, normalize each user's retained
sequence onto a personal relative axis before writing the mix:

* Seven-day sources: choose an occupied calendar window
  ``[start, start+6]`` on the stored offset axis (missing days inside the
  window remain gaps; we never compress to seven observed days). Rebase by
  ``new_offset = old_offset - start`` so the window starts at 0.
* Users with fewer than seven calendar days of span: still eligible if they
  have ≥1 occupied day; the chosen window may extend beyond their last
  observation. We do not pad or drop their observed days.
* Zurich+Shenzhen→Milan (full sequence): every user with ≥1 occupied day is
  eligible. Rebase by subtracting that user's minimum occupied offset
  (``new = old - min_occupied``), preserving within-user gaps. Then retain
  only rebased offsets in ``[0, horizon_days - 1]`` (28 days → ``[0, 27]``),
  dropping later occupied tail days. Do not invent empty days. Leading empty
  days vs the city-shared day-zero are not retained. Shenzhen sequences that
  already fit the window are unchanged by the clip.

Labeled IMN trip Unix times are copied through for structure / UID alignment
only; online temporal scheduling uses the mixed timelines + target
``start_date``.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.synthetic.exp3_relative_calendar import (
    GENERATION_PATH,
    MIX_POLICIES,
    RANDOMNESS_R,
    USERS_PER_SOURCE,
    RelMixPolicy,
    assert_balanced_mix,
    cartesian_pair_inventory,
    get_mix_policy,
    intended_generated_windows,
    new_relative_uid,
    online_start_date_for_mix,
    output_horizon,
    select_exact_n_per_source,
    user_rng,
    write_json,
    assert_mix_dir_clear_for_write,
)
from src.synthetic.offline_model import (
    LABELED_IMNS_FILENAME,
    METADATA_FILENAME,
    POPULATION_DURATION_FILENAME,
    POPULATION_TRANSITION_FILENAME,
    TIMELINES_FILENAME,
    TIMELINES_SCHEMA_VERSION,
    USER_DURATION_FILENAME,
    USER_TRANSITION_FILENAME,
    _duration_probs_to_json,
    _publish_offline_dir,
    _transition_probs_to_json,
    _write_json,
    _write_jsonl_gz,
)
from src.synthetic.stays import Stay
from src.synthetic.timelines import (
    build_population_duration_probs,
    build_population_transition_probs,
    build_stay_distributions,
)

PathLike = Union[str, Path]

WEEK_CALENDAR_DAYS = 7

OFFSET_NORMALIZATION_RULE = (
    "Source offline timelines use day_offset from a shared earliest-observation "
    "day-zero within that city build (not a known survey start; absolute day-zero "
    "is not persisted). Preserve all within-user gaps inside the retained window. "
    "Seven-day windows are [start, start+6] on the stored axis; rebase by "
    "subtracting start. Full-period mixes rebase each user by subtracting their "
    "min occupied offset, then retain rebased offsets in [0, horizon_days-1] "
    "(drop later occupied tail days; no empty-day padding). Users with span < 7 "
    "calendar days are kept without padding or dropping observations."
)

FULL_PERIOD_HORIZON_CLIP_RULE = (
    "After personal min-offset rebase, keep occupied days whose rebased "
    "day_offset is in [0, horizon_days - 1]; drop later occupied tail days; "
    "preserve gaps inside the retained window; do not create empty days."
)


@dataclass(frozen=True)
class OffsetWeekWindow:
    """Calendar-day window on the source timeline offset axis."""

    start: int
    end: int  # inclusive; start+6 for a full week window
    index: int  # index among candidate occupied starts for this user

    @property
    def n_calendar_days(self) -> int:
        return int(self.end - self.start) + 1


@dataclass
class OffsetTimelinePlan:
    original_uid: Any
    source_key: str
    new_uid: str
    selection_mode: str
    retain_start_offset: int
    retain_end_offset: int
    week_window_index: Optional[int]
    source_occupied_offsets: List[int]
    retained_source_offsets: List[int]
    rebased_offsets: List[int]
    n_source_days: int
    n_retained_days: int
    n_occupied_days_clipped: int = 0
    clipped_rebased_offsets: List[int] = field(default_factory=list)
    offset_normalization_rule: str = OFFSET_NORMALIZATION_RULE
    notes: List[str] = field(default_factory=list)


def _as_path(path: PathLike) -> Path:
    return path if isinstance(path, Path) else Path(path)


def read_jsonl_gz(path: PathLike) -> List[Dict[str, Any]]:
    path = _as_path(path)
    rows: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_offline_timelines(model_dir: PathLike) -> Dict[Any, List[Dict[str, Any]]]:
    """uid -> list of {day_offset, stays} sorted by offset."""
    path = _as_path(model_dir) / TIMELINES_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"missing timelines: {path}")
    out: Dict[Any, List[Dict[str, Any]]] = {}
    for row in read_jsonl_gz(path):
        uid = row["uid"]
        if uid in out:
            raise ValueError(f"duplicate uid={uid!r} in {path}")
        days = list(row.get("days") or [])
        for day in days:
            if "day_offset" not in day or "stays" not in day:
                raise ValueError(f"uid={uid!r}: timeline day missing day_offset/stays")
        days.sort(key=lambda d: int(d["day_offset"]))
        out[uid] = days
    if not out:
        raise ValueError(f"no timelines in {path}")
    return out


def load_offline_labeled_imns(model_dir: PathLike) -> Dict[Any, Dict[str, Any]]:
    path = _as_path(model_dir) / LABELED_IMNS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"missing labeled IMNs: {path}")
    out: Dict[Any, Dict[str, Any]] = {}
    for row in read_jsonl_gz(path):
        uid = row["uid"]
        if uid in out:
            raise ValueError(f"duplicate uid={uid!r} in {path}")
        out[uid] = row
    if not out:
        raise ValueError(f"no labeled IMNs in {path}")
    return out


def occupied_day_offsets(days: Sequence[Mapping[str, Any]]) -> List[int]:
    return sorted({int(d["day_offset"]) for d in days})


def candidate_week_starts(occupied: Sequence[int]) -> List[int]:
    """Return starts ``s`` where ``[s, s+6]`` intersects ``occupied``.

    Does not require seven occupied days. Starts may lie below ``min(occupied)``
    so a short span still sits inside a seven-calendar-day window.
    """
    if not occupied:
        return []
    starts: set[int] = set()
    span = WEEK_CALENDAR_DAYS - 1
    for occ in occupied:
        for s in range(int(occ) - span, int(occ) + 1):
            starts.add(s)
    return sorted(starts)


def select_week_start_offset(
    *,
    seed: int,
    mix_id: str,
    source_key: str,
    original_uid: Any,
    occupied: Sequence[int],
) -> OffsetWeekWindow:
    candidates = candidate_week_starts(occupied)
    if not candidates:
        raise ValueError(
            f"{source_key} uid={original_uid!r}: no occupied day_offsets for week selection"
        )
    rng = user_rng(seed, mix_id, source_key, original_uid, "offset_week_start")
    start = int(rng.choice(candidates))
    idx = candidates.index(start)
    return OffsetWeekWindow(start=start, end=start + WEEK_CALENDAR_DAYS - 1, index=idx)


def filter_timeline_days(
    days: Sequence[Mapping[str, Any]],
    *,
    retain_start: Optional[int] = None,
    retain_end: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Keep days whose offsets fall in ``[retain_start, retain_end]`` (inclusive).

    ``None`` bound means unbounded on that side. Gaps inside the interval remain
    gaps (absent offsets are not invented).
    """
    out: List[Dict[str, Any]] = []
    for day in days:
        off = int(day["day_offset"])
        if retain_start is not None and off < retain_start:
            continue
        if retain_end is not None and off > retain_end:
            continue
        stays = []
        for s in day.get("stays") or []:
            stays.append(
                {
                    "location_id": s["location_id"],
                    "activity_label": str(s["activity_label"]),
                    "start_s": int(s["start_s"]),
                    "end_s": int(s["end_s"]),
                    "duration_s": int(s["duration_s"]),
                }
            )
        if not stays:
            continue
        out.append({"day_offset": off, "stays": stays})
    out.sort(key=lambda d: int(d["day_offset"]))
    return out


def rebase_timeline_days(
    days: Sequence[Mapping[str, Any]],
    *,
    subtract: int,
) -> List[Dict[str, Any]]:
    """Shift offsets by ``new = old - subtract``; preserve gaps and civil times."""
    out: List[Dict[str, Any]] = []
    for day in days:
        off = int(day["day_offset"]) - int(subtract)
        if off < 0:
            raise ValueError(
                f"rebased day_offset {off} is negative (old={day['day_offset']}, "
                f"subtract={subtract})"
            )
        out.append(
            {
                "day_offset": off,
                "stays": [dict(s) for s in day["stays"]],
            }
        )
    return out


def plan_user_offset_timeline(
    *,
    mix_id: str,
    source_key: str,
    original_uid: Any,
    days: Sequence[Mapping[str, Any]],
    seed: int,
) -> Tuple[OffsetTimelinePlan, List[Dict[str, Any]]]:
    """Select / retain days from a date-free timeline; return plan + rebased days."""
    policy = get_mix_policy(mix_id)
    if source_key not in policy.source_keys:
        raise ValueError(f"{source_key!r} is not a source of {mix_id}")
    occupied = occupied_day_offsets(days)
    if not occupied:
        raise ValueError(f"{source_key} uid={original_uid!r}: empty timeline")

    notes: List[str] = []
    week_idx: Optional[int] = None
    clipped_rebased: List[int] = []
    if source_key in policy.one_week_sources:
        window = select_week_start_offset(
            seed=seed,
            mix_id=mix_id,
            source_key=source_key,
            original_uid=original_uid,
            occupied=occupied,
        )
        retain_start, retain_end = window.start, window.end
        week_idx = window.index
        mode = "seven_calendar_day_window"
        if max(occupied) - min(occupied) + 1 < WEEK_CALENDAR_DAYS:
            notes.append(
                "user_calendar_span_lt_7: window may extend beyond last observation; "
                "no padding"
            )
        retained = filter_timeline_days(
            days, retain_start=retain_start, retain_end=retain_end
        )
        rebased = rebase_timeline_days(retained, subtract=retain_start)
    else:
        mode = "full_relative_sequence"
        retain_start = min(occupied)
        horizon_hi = int(policy.horizon_days) - 1
        # Personal relative axis, then clip to [0, horizon_days-1].
        retained_all = filter_timeline_days(days)
        rebased_all = rebase_timeline_days(retained_all, subtract=retain_start)
        clipped_rebased = [
            int(d["day_offset"])
            for d in rebased_all
            if int(d["day_offset"]) > horizon_hi
        ]
        rebased = [
            d for d in rebased_all if int(d["day_offset"]) <= horizon_hi
        ]
        # Source offsets that survive the personal rebase + horizon clip.
        retained = filter_timeline_days(
            days,
            retain_start=retain_start,
            retain_end=retain_start + horizon_hi,
        )
        retain_end = retain_start + horizon_hi
        notes.append(
            "full_sequence_rebased_by_user_min_occupied_offset; "
            f"clipped_to_rebased_[0,{horizon_hi}]; within_user_gaps_preserved"
        )
        if clipped_rebased:
            notes.append(
                f"clipped_occupied_tail_rebased_offsets={clipped_rebased}"
            )

    if not rebased:
        raise RuntimeError(
            f"{source_key} uid={original_uid!r}: no days retained after offset selection"
        )

    # Horizon check on rebased offsets (date-free).
    max_off = max(int(d["day_offset"]) for d in rebased)
    if max_off > policy.horizon_days - 1:
        raise RuntimeError(
            f"{source_key} uid={original_uid!r}: rebased max day_offset={max_off} "
            f"exceeds mix horizon_days-1={policy.horizon_days - 1}"
        )

    plan = OffsetTimelinePlan(
        original_uid=original_uid,
        source_key=source_key,
        new_uid=new_relative_uid(mix_id, source_key, original_uid),
        selection_mode=mode,
        retain_start_offset=int(retain_start),
        retain_end_offset=int(retain_end),
        week_window_index=week_idx,
        source_occupied_offsets=list(occupied),
        retained_source_offsets=[int(d["day_offset"]) for d in retained],
        rebased_offsets=[int(d["day_offset"]) for d in rebased],
        n_source_days=len(occupied),
        n_retained_days=len(rebased),
        n_occupied_days_clipped=len(clipped_rebased),
        clipped_rebased_offsets=list(clipped_rebased),
        notes=notes,
    )
    return plan, rebased


def _stays_by_offset_for_distributions(
    days: Sequence[Mapping[str, Any]],
) -> Dict[int, List[Stay]]:
    """Build Stay objects from civil duration_s for histogram APIs only."""
    out: Dict[int, List[Stay]] = {}
    for day in days:
        off = int(day["day_offset"])
        stays: List[Stay] = []
        cursor = 0
        for s in day["stays"]:
            dur = int(s["duration_s"])
            if dur < 0:
                raise ValueError(f"negative duration_s on day_offset={off}")
            stays.append(
                Stay(
                    s["location_id"],
                    str(s["activity_label"]),
                    cursor,
                    cursor + dur,
                )
            )
            cursor += dur
        out[off] = stays
    return out


def _distributions_from_timeline_days(
    days: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Duration/transition histograms from civil timeline stays.

    Matches ``build_stay_distributions`` when a day has ≥2 stays (final stay of
    the day excluded from duration). If that yields empty models (e.g. only
    single-stay days in the retained window), fall back to using every stay's
    ``duration_s`` so the mixed offline model remains valid.
    """
    stays_map = _stays_by_offset_for_distributions(days)
    duration_probs, transition_probs, _ = build_stay_distributions(
        stays_map, include_trip_durations=False
    )
    if duration_probs or transition_probs:
        return duration_probs, transition_probs

    from collections import defaultdict

    duration_dist: Dict[str, List[float]] = defaultdict(list)
    activity_transitions: Dict[str, List[str]] = defaultdict(list)
    for day in days:
        stays = list(day.get("stays") or [])
        for i, s in enumerate(stays):
            duration_dist[str(s["activity_label"])].append(float(s["duration_s"]))
            if i < len(stays) - 1:
                activity_transitions[str(s["activity_label"])].append(
                    str(stays[i + 1]["activity_label"])
                )
    duration_probs = {}
    for activity, durations in duration_dist.items():
        if durations:
            hist, bins = np.histogram(durations, bins=20, density=False)
            duration_probs[activity] = (hist, bins)
    transition_probs = {}
    for from_activity, to_activities in activity_transitions.items():
        if to_activities:
            unique_activities, counts = np.unique(to_activities, return_counts=True)
            probs = counts / counts.sum()
            transition_probs[from_activity] = dict(zip(unique_activities, probs))
    return duration_probs, transition_probs


def relabel_imn_uid(row: Mapping[str, Any], new_uid: Any) -> Dict[str, Any]:
    """Copy labeled IMN with a new uid; preserve trip timestamps unused for timelines."""
    out = dict(row)
    out["uid"] = new_uid
    # Ensure JSON-serializable location keys stay strings.
    locs = out.get("locations") or {}
    out["locations"] = {str(k): dict(v) for k, v in locs.items()}
    return out


def write_mixed_offline_model(
    *,
    area_name: str,
    output_dir: PathLike,
    labeled_rows: Sequence[Mapping[str, Any]],
    timeline_rows: Sequence[Mapping[str, Any]],
    seed: int,
    mix_id: str,
    selection_notes: Mapping[str, Any],
) -> Dict[str, Any]:
    """Write a complete offline-model directory from pre-built date-free timelines."""
    if len(labeled_rows) != len(timeline_rows):
        raise ValueError(
            f"labeled/timeline count mismatch: {len(labeled_rows)} vs {len(timeline_rows)}"
        )
    labeled_by = {r["uid"]: r for r in labeled_rows}
    timeline_by = {r["uid"]: r for r in timeline_rows}
    if set(labeled_by) != set(timeline_by):
        raise ValueError("labeled IMN and timeline uid sets differ")

    user_duration: Dict[str, Any] = {}
    user_transition: Dict[str, Any] = {}
    stays_for_population: List[Dict[int, List[Stay]]] = []
    activity_labels: set[str] = set()

    for uid in sorted(labeled_by, key=lambda x: str(x)):
        days = timeline_by[uid]["days"]
        for day in days:
            for s in day["stays"]:
                activity_labels.add(str(s["activity_label"]))
        duration_probs, transition_probs = _distributions_from_timeline_days(days)
        if not duration_probs and not transition_probs:
            raise RuntimeError(f"uid={uid!r}: empty duration/transition from timeline")
        uid_key = str(uid)
        user_duration[uid_key] = _duration_probs_to_json(duration_probs)
        user_transition[uid_key] = _transition_probs_to_json(transition_probs)
        stays_for_population.append(_stays_by_offset_for_distributions(days))

    population_transitions = build_population_transition_probs(stays_for_population)
    population_durations = build_population_duration_probs(stays_for_population)
    if not population_transitions or not population_durations:
        raise RuntimeError("empty population duration/transition models for mix")

    area = str(area_name).strip()
    out_root = _as_path(output_dir)
    staging = out_root / f".tmp_{area}_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)

    labeled_path = staging / LABELED_IMNS_FILENAME
    timelines_path = staging / TIMELINES_FILENAME
    try:
        _write_jsonl_gz(list(labeled_rows), labeled_path)
        _write_jsonl_gz(list(timeline_rows), timelines_path)
        _write_json(user_duration, staging / USER_DURATION_FILENAME)
        _write_json(user_transition, staging / USER_TRANSITION_FILENAME)
        _write_json(
            _transition_probs_to_json(population_transitions),
            staging / POPULATION_TRANSITION_FILENAME,
        )
        _write_json(
            _duration_probs_to_json(population_durations),
            staging / POPULATION_DURATION_FILENAME,
        )
        metadata = {
            "area_name": area,
            "mix_id": mix_id,
            "n_labeled_imns": len(labeled_rows),
            "n_users_with_timelines": len(timeline_rows),
            "n_selected_users": len(labeled_rows),
            "n_skipped_users": 0,
            "activity_labels": sorted(activity_labels),
            "seed": int(seed),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "timelines_schema_version": TIMELINES_SCHEMA_VERSION,
            "artifacts": {
                "labeled_imns": LABELED_IMNS_FILENAME,
                "timelines": TIMELINES_FILENAME,
                "user_duration_distributions": USER_DURATION_FILENAME,
                "user_transition_distributions": USER_TRANSITION_FILENAME,
                "population_transition_distribution": POPULATION_TRANSITION_FILENAME,
                "population_duration_distribution": POPULATION_DURATION_FILENAME,
            },
            "selection": dict(selection_notes),
            "behavior_notes": {
                "timelines": (
                    "Mixed offline timelines built by slicing/rebasing source "
                    "date-free day_offset sequences. No source calendar dates or "
                    "Unix timestamps were used for selection or timeline construction."
                ),
                "labeled_imns": (
                    "Source labeled IMNs copied with new mix UIDs; original trip "
                    "timestamps preserved for structure only and unused for "
                    "temporal scheduling."
                ),
                "offset_normalization": OFFSET_NORMALIZATION_RULE,
                "online_start_date": (
                    "Target evaluation start_date is applied only when materializing "
                    "online trajectories from day_offset 0."
                ),
                "randomness_r": (
                    "online temporal synthesis: with prob 1-r keep original activity/"
                    "blend toward population duration; with prob r sample population "
                    "transitions/durations"
                ),
            },
        }
        _write_json(metadata, staging / METADATA_FILENAME)
        final_dir = out_root / area
        _publish_offline_dir(staging, final_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "output_dir": str(final_dir),
        "n_labeled_imns": len(labeled_rows),
        "n_users_with_timelines": len(timeline_rows),
        "metadata_path": str(final_dir / METADATA_FILENAME),
    }


def prepare_relative_mix_from_offline_models(
    *,
    mix_id: str,
    seed: int,
    source_offline_model_dirs: Mapping[str, PathLike],
    output_mix_dir: PathLike,
    users_per_source: int = USERS_PER_SOURCE,
) -> Dict[str, Any]:
    """Sample users from offline models, select offset weeks, write mixed offline model."""
    policy = get_mix_policy(mix_id)
    out = _as_path(output_mix_dir)
    assert_mix_dir_clear_for_write(out)

    for sk in policy.source_keys:
        if sk not in source_offline_model_dirs:
            raise KeyError(
                f"mix {mix_id}: missing offline model dir for source {sk!r}; "
                f"got {list(source_offline_model_dirs)}"
            )

    timelines_by_source: Dict[str, Dict[Any, List[Dict[str, Any]]]] = {}
    labeled_by_source: Dict[str, Dict[Any, Dict[str, Any]]] = {}
    eligible: Dict[str, List[Any]] = {}
    for sk in policy.source_keys:
        model_dir = _as_path(source_offline_model_dirs[sk])
        timelines = load_offline_timelines(model_dir)
        labeled = load_offline_labeled_imns(model_dir)
        shared = sorted(set(timelines) & set(labeled), key=lambda x: str(x))
        if not shared:
            raise ValueError(f"{sk}: no shared uids between timelines and labeled IMNs")
        only_tl = set(timelines) - set(labeled)
        only_imn = set(labeled) - set(timelines)
        if only_tl or only_imn:
            raise ValueError(
                f"{sk}: timeline/labeled uid mismatch "
                f"(only_timelines={sorted(only_tl, key=str)[:5]}, "
                f"only_labeled={sorted(only_imn, key=str)[:5]})"
            )
        keep: List[Any] = []
        for uid in shared:
            occupied = occupied_day_offsets(timelines[uid])
            if not occupied:
                continue
            if sk in policy.one_week_sources:
                if candidate_week_starts(occupied):
                    keep.append(uid)
            else:
                # Full-period: entire occupied pool is eligible; horizon clip is
                # applied after selection (see FULL_PERIOD_HORIZON_CLIP_RULE).
                keep.append(uid)
        if len(keep) < users_per_source:
            raise ValueError(
                f"{sk}: only {len(keep)} eligible users for offset selection, "
                f"need {users_per_source}"
            )
        timelines_by_source[sk] = timelines
        labeled_by_source[sk] = labeled
        eligible[sk] = keep

    selected = select_exact_n_per_source(eligible, users_per_source, seed)

    merged_labeled: List[Dict[str, Any]] = []
    merged_timelines: List[Dict[str, Any]] = []
    plans: List[Dict[str, Any]] = []
    seen_new: set[str] = set()
    clip_users_by_source: Dict[str, int] = {sk: 0 for sk in policy.source_keys}
    clip_days_by_source: Dict[str, int] = {sk: 0 for sk in policy.source_keys}

    for sk in policy.source_keys:
        for uid in selected[sk]:
            plan, rebased_days = plan_user_offset_timeline(
                mix_id=mix_id,
                source_key=sk,
                original_uid=uid,
                days=timelines_by_source[sk][uid],
                seed=seed,
            )
            if plan.new_uid in seen_new:
                raise RuntimeError(f"Duplicate new uid {plan.new_uid}")
            seen_new.add(plan.new_uid)
            if plan.n_occupied_days_clipped:
                clip_users_by_source[sk] += 1
                clip_days_by_source[sk] += int(plan.n_occupied_days_clipped)
            merged_labeled.append(
                relabel_imn_uid(labeled_by_source[sk][uid], plan.new_uid)
            )
            merged_timelines.append({"uid": plan.new_uid, "days": rebased_days})
            plans.append(asdict(plan))

    assert_balanced_mix(selected, n=users_per_source)
    if len(merged_labeled) != 2 * users_per_source:
        raise RuntimeError(
            f"{mix_id}: expected {2 * users_per_source} users, got {len(merged_labeled)}"
        )

    horizon_clip_summary = {
        "rule": FULL_PERIOD_HORIZON_CLIP_RULE,
        "horizon_days": int(policy.horizon_days),
        "retained_rebased_offset_range": [0, int(policy.horizon_days) - 1],
        "per_source": {
            sk: {
                "n_selected_users_clipped": clip_users_by_source[sk],
                "n_occupied_days_dropped": clip_days_by_source[sk],
            }
            for sk in policy.source_keys
        },
        "overall": {
            "n_selected_users_clipped": sum(clip_users_by_source.values()),
            "n_occupied_days_dropped": sum(clip_days_by_source.values()),
        },
        "applies_to_selection_mode": "full_relative_sequence",
    }

    merge_dir = out / "merge"
    merge_dir.mkdir(parents=True, exist_ok=True)
    imn_path = merge_dir / "merged_imn_relative_calendar.json.gz"
    # POI companion is not required for offline→online; keep a UID-aligned
    # labeled dump under the historical merge name for audits.
    with gzip.open(imn_path, "wt", encoding="utf-8") as fh:
        for row in merged_labeled:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    timelines_merge_path = merge_dir / "merged_timelines_relative_calendar.json.gz"
    with gzip.open(timelines_merge_path, "wt", encoding="utf-8") as fh:
        for row in merged_timelines:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    out_horizon = output_horizon(policy.horizon_days, policy.target_city)
    day_zero = out_horizon[0]
    online_start = online_start_date_for_mix(mix_id)
    source_dirs = {sk: str(_as_path(source_offline_model_dirs[sk])) for sk in policy.source_keys}

    selection_notes = {
        "method": "date_free_offline_timeline_offsets",
        "offset_normalization_rule": OFFSET_NORMALIZATION_RULE,
        "full_period_horizon_clip_rule": FULL_PERIOD_HORIZON_CLIP_RULE,
        "horizon_clip_summary": horizon_clip_summary,
        "week_calendar_days": WEEK_CALENDAR_DAYS,
        "source_offline_model_dirs": source_dirs,
        "uses_source_calendar_dates_for_selection": False,
        "uses_source_unix_timestamps_for_timeline_construction": False,
    }

    offline = write_mixed_offline_model(
        area_name=mix_id,
        output_dir=out / "offline_models",
        labeled_rows=merged_labeled,
        timeline_rows=merged_timelines,
        seed=seed,
        mix_id=mix_id,
        selection_notes=selection_notes,
    )

    manifest = {
        "experiment": "exp3_relative_calendar",
        "mix_id": mix_id,
        "target_city": policy.target_city,
        "source_dataset_keys": list(policy.source_keys),
        "seed": int(seed),
        "users_per_source": int(users_per_source),
        "composition": {sk: users_per_source for sk in policy.source_keys},
        "n_merged_users": len(merged_labeled),
        "uid_format": "{mix_id}__{source_key}__{original_uid}",
        "randomness_r": RANDOMNESS_R,
        "population_models_used_as_intervention": False,
        "generation_path": GENERATION_PATH,
        "timeline_selection": "date_free_day_offset",
        "timeline_day_zero": day_zero.isoformat(),
        "online_start_date": online_start,
        "output_horizon": [d.isoformat() for d in out_horizon],
        "remap_horizon": [d.isoformat() for d in out_horizon],
        "n_generated_weeks": policy.n_generated_weeks,
        "n_real_weeks": policy.n_real_weeks,
        "pair_shape": f"{policy.n_generated_weeks}x{policy.n_real_weeks}",
        "cartesian": cartesian_pair_inventory(mix_id),
        "selection": {sk: [str(u) for u in uids] for sk, uids in selected.items()},
        "eligible_counts": {sk: len(v) for sk, v in eligible.items()},
        "merged_imn": str(imn_path),
        "merged_timelines": str(timelines_merge_path),
        "offline_model_dir": offline["output_dir"],
        "source_offline_model_dirs": source_dirs,
        "offset_normalization_rule": OFFSET_NORMALIZATION_RULE,
        "full_period_horizon_clip_rule": FULL_PERIOD_HORIZON_CLIP_RULE,
        "horizon_clip_summary": horizon_clip_summary,
        "official_exp3_not_used": True,
        "legacy_exp3_calendar_not_used": True,
        "source_calendar_dates_not_used_for_selection": True,
    }
    write_json(out / "mix_manifest.json", manifest)
    write_json(
        merge_dir / "user_relative_calendar_plans.json",
        {
            "mix_id": mix_id,
            "n_users": len(plans),
            "horizon_clip_summary": horizon_clip_summary,
            "plans": plans,
        },
    )
    write_json(out / "cartesian_pair_inventory.json", cartesian_pair_inventory(mix_id))
    write_json(
        out / "intended_generated_windows.json",
        [
            {
                "start": a.isoformat(),
                "end": b.isoformat(),
                "calendar_span_days": span,
                "is_short_final": short,
            }
            for a, b, span, short in intended_generated_windows(mix_id)
        ],
    )
    write_json(
        out / "relative_calendar_policy.json",
        {
            "mix_id": mix_id,
            "target_city": policy.target_city,
            "source_keys": list(policy.source_keys),
            "horizon_days": policy.horizon_days,
            "timeline_selection": "date_free_day_offset",
            "timeline_day_zero": day_zero.isoformat(),
            "online_start_date": online_start,
            "output_horizon": [d.isoformat() for d in out_horizon],
            "n_generated_weeks": policy.n_generated_weeks,
            "n_real_weeks": policy.n_real_weeks,
            "retain_partial_final_generated_week": (
                policy.retain_partial_final_generated_week
            ),
            "seed": int(seed),
            "users_per_source": int(users_per_source),
            "randomness_r": RANDOMNESS_R,
            "generation_path": GENERATION_PATH,
            "offset_normalization_rule": OFFSET_NORMALIZATION_RULE,
            "full_period_horizon_clip_rule": FULL_PERIOD_HORIZON_CLIP_RULE,
            "horizon_clip_summary": horizon_clip_summary,
            "legacy_calendar_remap_not_used": True,
            "source_offline_model_dirs": source_dirs,
        },
    )

    return {
        "mix_dir": out,
        "merged_imn": imn_path,
        "merged_timelines": timelines_merge_path,
        "manifest": manifest,
        "n_merged_users": len(merged_labeled),
        "selection": selected,
        "offline_model_dir": Path(offline["output_dir"]),
        "plans": plans,
    }
