"""Exp3 relative-calendar policy (regular runner + isolated standalone CLI).

Scientific intent
-----------------
Equal 50/50 mixes of two source regions generate mobility for a third region.
Absolute source years must not set the generated duration or create multi-year
gaps. Selected source days are represented as relative offsets, then rebased
onto the **target city's real evaluation calendar**.

The regular offline→online runner uses this module for YAML
``experiment_3_multi_source`` mixes whose ids are ``relcal_*``. It does **not**
use the legacy historical-calendar remapper
(``src.synthetic.exp3_calendar`` / ``scripts.build_exp3_mixed_offline_model``).
That old path maps sources onto the *target city's historical calendar* and,
for Zurich+Shenzhen→Milan, keeps only each source's first week. Those choices
are the opposite of this experiment.

How generation actually gets its horizon
----------------------------------------
Active mix construction selects source weeks from **date-free offline
timelines** (``day_offset`` + civil times in each source city's
``timelines.json.gz``). Source calendar dates / Unix timestamps are not used
for week selection or for building mixed timelines. See
``exp3_offline_timeline_mix`` for the offset-window rules.

Mixed offline models keep date-free offsets. Online generation materializes
them with ``start_date`` equal to the target city's evaluation start:

* Zurich target → ``2019-11-01``
* Shenzhen target → ``2024-05-01``
* Milan target → ``2007-04-01``

r=0
---
``spatial_randomness=0.0`` keeps each person's own activity labels and the
original stay durations *supplied to* ``generate_synthetic_day``. Population
duration/transition files are still written because the offline builder
requires them; they are unused at r=0 (the duration blend is
``(1-r)*orig + r*sampled``). The generator still runs
``_stretch_anchor_aware`` afterward, which may pad the first stay to midnight
on non-first days, close gaps, and stretch the last stay to day end. r=0 is
therefore not a byte-for-byte timestamp replay of the source IMN.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.config.cities import CITY_CONFIGS
from src.config.evaluation_calendars import (
    INTENDED_EVALUATION_PERIODS,
    WINDOW_DAYS,
    WINDOW_STRIDE_DAYS,
    intended_evaluation_period,
    plan_calendar_windows_dates,
    plan_intended_evaluation_windows,
)
from src.spatial.resources import resolve_city_timezone
from src.synthetic.exp3_calendar import (
    observation_days_from_tid_se_times,
    remap_raw_imn_tid_times,
)
from src.synthetic.online_generation import (
    TRAJECTORY_OUTPUT_PER_USER,
    generate_from_offline_model,
)
from src.synthetic.timelines import generate_synthetic_day

USERS_PER_SOURCE = 500
RANDOMNESS_R = 0.0
UID_PREFIX = "relcal"
GENERATION_PATH = "exp3_relative_calendar_offline_to_online"

# Actual source observation windows (data collection), not output calendars.
# Same bounds as the shared intended evaluation calendars.
SOURCE_PERIODS: Dict[str, Tuple[date, date]] = INTENDED_EVALUATION_PERIODS

REAL_WEEKLY_IMN_COUNTS: Dict[str, int] = {
    city: len(plan_intended_evaluation_windows(city))
    for city in INTENDED_EVALUATION_PERIODS
}

MIX_MILAN_SHENZHEN_TO_ZURICH = "relcal_milan_shenzhen_to_zurich"
MIX_MILAN_ZURICH_TO_SHENZHEN = "relcal_milan_zurich_to_shenzhen"
MIX_ZURICH_SHENZHEN_TO_MILAN = "relcal_zurich_shenzhen_to_milan"

DEFAULT_VALIDATION_ROOT = Path("analysis_servers") / "exp3_relative_calendar_standalone"


@dataclass(frozen=True)
class RelMixPolicy:
    mix_id: str
    target_city: str
    source_keys: Tuple[str, str]
    horizon_days: int
    n_generated_weeks: int
    n_real_weeks: int
    # Sources from which each user contributes one week slot (not the full period).
    one_week_sources: Tuple[str, ...]
    retain_partial_final_generated_week: bool
    notes: str

    @property
    def pair_shape(self) -> Tuple[int, int]:
        return (self.n_generated_weeks, self.n_real_weeks)

    @property
    def n_cartesian_pairs(self) -> int:
        return self.n_generated_weeks * self.n_real_weeks


MIX_POLICIES: Dict[str, RelMixPolicy] = {
    MIX_MILAN_SHENZHEN_TO_ZURICH: RelMixPolicy(
        mix_id=MIX_MILAN_SHENZHEN_TO_ZURICH,
        target_city="zurich",
        source_keys=("milan", "shenzhen"),
        horizon_days=7,
        n_generated_weeks=1,
        n_real_weeks=4,
        one_week_sources=("milan", "shenzhen"),
        retain_partial_final_generated_week=False,
        notes=(
            "One source week per user (Milan's only week; one deterministic "
            "week slot from each Shenzhen 27-day period). Rebase onto the Zurich "
            "evaluation start (2019-11-01) for a 7-day output horizon. Compare "
            "1 generated week × 4 real Zurich weeks."
        ),
    ),
    MIX_MILAN_ZURICH_TO_SHENZHEN: RelMixPolicy(
        mix_id=MIX_MILAN_ZURICH_TO_SHENZHEN,
        target_city="shenzhen",
        source_keys=("milan", "zurich"),
        horizon_days=7,
        n_generated_weeks=1,
        n_real_weeks=4,
        one_week_sources=("milan", "zurich"),
        retain_partial_final_generated_week=False,
        notes=(
            "One source week per user (Milan's only week; one deterministic "
            "week slot from each Zurich 28-day period). Rebase onto the Shenzhen "
            "evaluation start (2024-05-01) for a 7-day output horizon. Compare "
            "1 generated week × 4 real Shenzhen weeks."
        ),
    ),
    MIX_ZURICH_SHENZHEN_TO_MILAN: RelMixPolicy(
        mix_id=MIX_ZURICH_SHENZHEN_TO_MILAN,
        target_city="milan",
        source_keys=("zurich", "shenzhen"),
        horizon_days=28,
        n_generated_weeks=4,
        n_real_weeks=1,
        one_week_sources=(),
        retain_partial_final_generated_week=True,
        notes=(
            "Retain each Zurich/Shenzhen user's personal relative sequence "
            "clipped to the 28-day mix horizon (rebased offsets [0, 27]; drop "
            "later occupied tail days; preserve gaps). Shenzhen's reported "
            "timelines already fit. Online start remains Milan evaluation "
            "start (2007-04-01). Do not pad empty days. Keep the final partial "
            "generated week. Compare 4 generated weeks × 1 real Milan week."
        ),
    ),
}


@dataclass(frozen=True)
class WeekSlot:
    index: int
    start: date
    end: date

    @property
    def n_calendar_days(self) -> int:
        return (self.end - self.start).days + 1

    @property
    def is_partial(self) -> bool:
        return self.n_calendar_days < WINDOW_DAYS


@dataclass(frozen=True)
class RelativeDayMap:
    day_map: Dict[date, date]
    selected_period_start: date
    selected_period_end: date
    week_slot_index: Optional[int]
    week_slot: Optional[WeekSlot]
    excluded_source_days: Tuple[Dict[str, str], ...]
    relative_offsets: Dict[str, int]


@dataclass
class UserRelativePlan:
    original_uid: Any
    source_key: str
    new_uid: str
    selected_period_start: str
    selected_period_end: str
    week_slot_index: Optional[int]
    week_slot_n_calendar_days: Optional[int]
    week_slot_is_partial: Optional[bool]
    source_days: List[str]
    relative_offsets: Dict[str, int]
    rebased_days: List[str]
    day_map: Dict[str, str]
    excluded_source_days: List[Dict[str, str]] = field(default_factory=list)


def get_mix_policy(mix_id: str) -> RelMixPolicy:
    if mix_id not in MIX_POLICIES:
        raise KeyError(
            f"Unknown relative-calendar mix_id={mix_id!r}. "
            f"Supported: {list(MIX_POLICIES)}"
        )
    return MIX_POLICIES[mix_id]


def source_period(source_key: str) -> Tuple[date, date]:
    """Intended source evaluation period (accepts legacy ``shenzhen20km`` alias)."""
    return intended_evaluation_period(source_key)


def target_evaluation_start(target_city: str) -> date:
    """Real evaluation-period start for the Exp3 target city (remap / day-zero)."""
    return intended_evaluation_period(target_city)[0]


def output_horizon(horizon_days: int, target_city: str) -> Tuple[date, date]:
    """Remap + online calendar: target evaluation start + policy length.

    Used for IMN remapping, offline ``timeline_day_zero``, online ``start_date``,
    and planned generated windows (7 or 28 days). Offline artifacts store only
    date-free day offsets from this start.
    """
    if horizon_days <= 0:
        raise ValueError(f"horizon_days must be positive, got {horizon_days}")
    lo = target_evaluation_start(target_city)
    hi = lo + timedelta(days=horizon_days - 1)
    return lo, hi


def remap_horizon(horizon_days: int, target_city: str) -> Tuple[date, date]:
    """Alias of ``output_horizon`` (remap origin == online materialization origin)."""
    return output_horizon(horizon_days, target_city)


def output_horizon_for_mix(mix_id: str) -> Tuple[date, date]:
    policy = get_mix_policy(mix_id)
    return output_horizon(policy.horizon_days, policy.target_city)


def online_start_date_for_mix(mix_id: str) -> str:
    """YYYY-MM-DD passed to ``generate_from_offline_model`` for this mix."""
    return output_horizon_for_mix(mix_id)[0].isoformat()


def infer_mix_dir_from_trajectories(traj_dir: Path) -> Optional[Path]:
    """Return the mix directory that owns a generated trajectory folder."""
    path = Path(traj_dir)
    if path.name == "synthetic_trajectories" and path.parent.name == "generation":
        return path.parent.parent
    if path.name == "generation":
        return path.parent
    return None


def generation_horizon_for_mix(
    mix_id: str,
    mix_dir: Optional[Path] = None,
) -> Tuple[date, date]:
    """Generation horizon actually used to materialize mixed timelines.

    Prefer the mix manifest ``output_horizon`` / ``online_start_date``. Those
    values are the online ``start_date`` plus policy length. Fall back to the
    planned policy horizon only when the manifest is absent.
    """
    policy = get_mix_policy(mix_id)
    if mix_dir is not None:
        manifest_path = Path(mix_dir) / "mix_manifest.json"
        if manifest_path.is_file():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            horizon = payload.get("output_horizon") if isinstance(payload, dict) else None
            if isinstance(horizon, list) and len(horizon) == 2:
                lo = date.fromisoformat(str(horizon[0])[:10])
                hi = date.fromisoformat(str(horizon[1])[:10])
                if hi < lo:
                    raise ValueError(f"{mix_id}: manifest output_horizon end precedes start")
                return lo, hi
            start = None
            if isinstance(payload, dict):
                start = payload.get("online_start_date") or payload.get("timeline_day_zero")
            if start:
                lo = date.fromisoformat(str(start)[:10])
                return lo, lo + timedelta(days=int(policy.horizon_days) - 1)
    return output_horizon(policy.horizon_days, policy.target_city)


def _timeline_offsets_from_jsonl(path: Path) -> Dict[str, Tuple[int, ...]]:
    offsets: Dict[str, Tuple[int, ...]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uid = str(row["uid"])
            days = row.get("days") or []
            offsets[uid] = tuple(sorted({int(day["day_offset"]) for day in days}))
    return offsets


def load_retained_timeline_offsets(
    mix_dir: Path,
    mix_id: str,
) -> Dict[str, Tuple[int, ...]]:
    """Load the rebased ``day_offset`` values retained for online generation."""
    root = Path(mix_dir)
    candidates = [
        root / "offline_models" / str(mix_id) / "timelines.json.gz",
        root / "merge" / "merged_timelines_relative_calendar.json.gz",
    ]
    manifest_path = root / "mix_manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("offline_model_dir"):
            candidates.insert(0, Path(str(payload["offline_model_dir"])) / "timelines.json.gz")
    for path in candidates:
        if path.is_file():
            loaded = _timeline_offsets_from_jsonl(path)
            if loaded:
                return loaded
    plans_path = root / "merge" / "user_relative_calendar_plans.json"
    if plans_path.is_file():
        payload = json.loads(plans_path.read_text(encoding="utf-8"))
        plans = payload.get("plans") if isinstance(payload, dict) else None
        if isinstance(plans, list):
            loaded = {}
            for plan in plans:
                if not isinstance(plan, dict) or not plan.get("new_uid"):
                    continue
                raw = plan.get("rebased_offsets") or []
                loaded[str(plan["new_uid"])] = tuple(sorted({int(x) for x in raw}))
            if loaded:
                return loaded
    raise FileNotFoundError(
        f"{mix_id}: retained offline timeline offsets not found under {root}"
    )


def retained_output_days(
    offsets: Sequence[int],
    *,
    day_zero: date,
    horizon_hi: date,
) -> Tuple[date, ...]:
    """Map retained rebased offsets onto the generation horizon."""
    days = []
    for offset in offsets:
        day = day_zero + timedelta(days=int(offset))
        if day < day_zero or day > horizon_hi:
            raise ValueError(
                f"retained day_offset {offset} falls outside generation horizon "
                f"{day_zero}..{horizon_hi}"
            )
        days.append(day)
    return tuple(days)


def week_slots_for_period(period_start: date, period_end: date) -> List[WeekSlot]:
    """Non-overlapping 7-day slots covering [period_start, period_end].

    The last slot is shortened when the period is not a multiple of 7
    (Shenzhen 27 days → slots of 7,7,7,6). Never pads or duplicates days.
    """
    if period_end < period_start:
        raise ValueError(f"empty period {period_start}..{period_end}")
    slots: List[WeekSlot] = []
    cur = period_start
    idx = 0
    while cur <= period_end:
        end = min(cur + timedelta(days=WINDOW_DAYS - 1), period_end)
        slots.append(WeekSlot(index=idx, start=cur, end=end))
        cur = end + timedelta(days=1)
        idx += 1
    return slots


def shenzhen_week_slots() -> List[WeekSlot]:
    lo, hi = source_period("shenzhen")
    return week_slots_for_period(lo, hi)


def intended_real_windows(city: str) -> List[Tuple[date, date, int, bool]]:
    """Target-city evaluation windows consumed by Cartesian real-week indices.

    Does not change mix pair shapes (still 1×4, 1×4, 4×1). Shenzhen's last
    real week is May 22–27.
    """
    return plan_intended_evaluation_windows(city)


def intended_generated_windows(mix_id: str) -> List[Tuple[date, date, int, bool]]:
    """Windows on the target evaluation calendar (online day_date span).

    Length comes from mix ``horizon_days`` (7 or 28); start is the target city's
    intended evaluation start. Not occupancy min/max. Offline remapping and
    ``timeline_day_zero`` use the same origin.
    """
    policy = get_mix_policy(mix_id)
    lo, hi = output_horizon(policy.horizon_days, policy.target_city)
    windows, skipped = plan_calendar_windows_dates(
        lo,
        hi,
        allow_short_final=policy.retain_partial_final_generated_week,
    )
    if skipped:
        raise RuntimeError(
            f"{mix_id}: output horizon {lo}..{hi} would drop a final window; "
            "the relative-calendar experiment requires that window retained"
        )
    if len(windows) != policy.n_generated_weeks:
        raise RuntimeError(
            f"{mix_id}: planned {len(windows)} generated weeks, "
            f"policy expects {policy.n_generated_weeks}"
        )
    return windows


def cartesian_pair_inventory(mix_id: str) -> Dict[str, Any]:
    """Planned generated-week × real-week indices (scores would later be averaged).

    This is **not** proof that weekly IMNs exist. Generated windows come from
    the target evaluation start + policy horizon length; real windows from the
    target intended calendar. Not occupancy min/max.
    """
    policy = get_mix_policy(mix_id)
    gen_windows = intended_generated_windows(mix_id)
    real_windows = intended_real_windows(policy.target_city)
    if len(real_windows) != policy.n_real_weeks:
        raise RuntimeError(
            f"{mix_id}: intended real weeks for {policy.target_city} are "
            f"{len(real_windows)}, policy n_real_weeks={policy.n_real_weeks}"
        )
    pairs = [
        {
            "generated_week_index": g,
            "generated_window": [gen_windows[g][0].isoformat(), gen_windows[g][1].isoformat()],
            "real_week_index": r,
            "real_city": policy.target_city,
            "real_window": [
                real_windows[r][0].isoformat(),
                real_windows[r][1].isoformat(),
            ],
            "real_window_calendar_span_days": real_windows[r][2],
            "real_window_is_short_final": real_windows[r][3],
        }
        for g in range(policy.n_generated_weeks)
        for r in range(policy.n_real_weeks)
    ]
    return {
        "mix_id": mix_id,
        "target_city": policy.target_city,
        "pair_shape": f"{policy.n_generated_weeks}x{policy.n_real_weeks}",
        "n_generated_weeks": policy.n_generated_weeks,
        "n_real_weeks": policy.n_real_weeks,
        "n_cartesian_pairs": policy.n_cartesian_pairs,
        "aggregation": "average over the Cartesian pair scores",
        "measures_computed": False,
        "weekly_imns_exist": False,
        "inventory_kind": "planned_cartesian_week_indices",
        "does_not_prove_weekly_imns_exist": True,
        "real_windows": [
            {
                "index": i,
                "start": a.isoformat(),
                "end": b.isoformat(),
                "calendar_span_days": span,
                "is_short_final": short,
            }
            for i, (a, b, span, short) in enumerate(real_windows)
        ],
        "pairs": pairs,
        "timeline_day_zero": online_start_date_for_mix(mix_id),
        "remap_origin": "target_evaluation_start",
    }


def user_rng(seed: int, *parts: Any) -> random.Random:
    payload = "|".join([str(seed), *[str(p) for p in parts]]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sample_n_users(available: Sequence[Any], n: int, seed: int) -> List[Any]:
    uids = sorted(available, key=lambda x: str(x))
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n > len(uids):
        raise ValueError(
            f"Need {n} users but only {len(uids)} eligible after source-period filtering"
        )
    if n == len(uids):
        return list(uids)
    return random.Random(int(seed)).sample(uids, n)


def select_exact_n_per_source(
    available_by_source: Mapping[str, Sequence[Any]],
    n: int,
    seed: int,
) -> Dict[str, List[Any]]:
    selected = {
        str(sk): sample_n_users(uids, n, seed) for sk, uids in available_by_source.items()
    }
    assert_balanced_mix(selected, n=n)
    return selected


def assert_balanced_mix(
    selected: Mapping[str, Sequence[Any]],
    *,
    n: int = USERS_PER_SOURCE,
) -> None:
    if len(selected) != 2:
        raise ValueError(f"mix must have exactly two sources, got {list(selected)}")
    counts = {sk: len(uids) for sk, uids in selected.items()}
    bad = {sk: c for sk, c in counts.items() if c != n}
    if bad:
        raise ValueError(f"expected {n} users per source, got {counts}")
    tagged = []
    for sk, uids in selected.items():
        tagged.extend((sk, str(u)) for u in uids)
    if len(set(tagged)) != 2 * n:
        raise ValueError("duplicate (source, uid) pairs in mix selection")


def new_relative_uid(mix_id: str, source_key: str, original_uid: Any) -> str:
    safe_source = str(source_key).replace("__", "_")
    return f"{mix_id}__{safe_source}__{original_uid}"


def occupied_week_indices(
    src_days: Sequence[date],
    slots: Sequence[WeekSlot],
) -> List[int]:
    occupied: List[int] = []
    for slot in slots:
        if any(slot.start <= d <= slot.end for d in src_days):
            occupied.append(slot.index)
    return occupied


def trip_start_end_days(
    tid_se_times: Mapping[Any, Sequence[Any]],
    source_tz: Any,
) -> List[Tuple[date, date]]:
    """Local (start_day, end_day) for each well-formed trip."""
    out: List[Tuple[date, date]] = []
    for pair in tid_se_times.values():
        if pair is None or len(pair) < 2:
            continue
        st = datetime.fromtimestamp(int(pair[0]), source_tz).date()
        et = datetime.fromtimestamp(int(pair[1]), source_tz).date()
        out.append((st, et))
    return out


def week_indices_with_contained_trips(
    trip_intervals: Sequence[Tuple[date, date]],
    slots: Sequence[WeekSlot],
) -> List[int]:
    """Slot indices that contain at least one trip start and end."""
    contained: List[int] = []
    for slot in slots:
        if any(
            slot.start <= start_day <= slot.end and slot.start <= end_day <= slot.end
            for start_day, end_day in trip_intervals
        ):
            contained.append(slot.index)
    return contained


def select_week_slot(
    *,
    seed: int,
    mix_id: str,
    source_key: str,
    original_uid: Any,
    slots: Sequence[WeekSlot],
    src_days: Sequence[date],
    trip_intervals: Optional[Sequence[Tuple[date, date]]] = None,
) -> WeekSlot:
    """Pick one occupied week slot deterministically from (seed, mix, source, uid).

    Empty slots are not selected: a week with no observations would drop the user.

    Occupancy still uses observation days (trip start *or* end). Remapping keeps a
    trip only when both ends fall in the chosen week. If ``trip_intervals`` is
    given and the original draw would keep zero such trips, a second deterministic
    draw picks among weeks that contain at least one fully contained trip. Users
    whose original week already retains a trip keep that week.
    """
    if not slots:
        raise ValueError(f"{source_key} uid={original_uid!r}: no week slots")
    occupied = occupied_week_indices(src_days, slots)
    if not occupied:
        raise ValueError(
            f"{source_key} uid={original_uid!r}: no trips inside any week slot "
            f"of {slots[0].start}..{slots[-1].end}"
        )
    rng = user_rng(seed, mix_id, source_key, original_uid, "week_slot")
    chosen_idx = rng.choice(occupied)
    chosen = slots[chosen_idx]
    if trip_intervals is None:
        return chosen
    contained = week_indices_with_contained_trips(trip_intervals, slots)
    if chosen_idx in contained:
        return chosen
    if not contained:
        raise RuntimeError(
            f"{source_key} uid={original_uid!r}: chosen week "
            f"{chosen.start.isoformat()}..{chosen.end.isoformat()} (slot {chosen_idx}) "
            f"is occupied only by trip endpoints; no trip has both start and end "
            f"in that week, and no alternative week retains a fully contained trip"
        )
    fallback_rng = user_rng(
        seed, mix_id, source_key, original_uid, "week_slot_fallback"
    )
    return slots[fallback_rng.choice(contained)]


def relative_offset(day: date, period_start: date) -> int:
    return (day - period_start).days


def rebase_day(source_day: date, period_start: date, anchor: date) -> date:
    return anchor + timedelta(days=relative_offset(source_day, period_start))


def build_relative_day_map(
    src_days: Sequence[date],
    *,
    retain_start: date,
    retain_end: date,
    horizon_days: int,
    rebase_anchor: date,
    week_slot: Optional[WeekSlot] = None,
) -> RelativeDayMap:
    """Keep days in [retain_start, retain_end]; rebase by offset onto ``rebase_anchor``.

    ``rebase_anchor`` is the target city's evaluation start. Does not compress
    gaps, duplicate days, or invent missing days.
    """
    if retain_end < retain_start:
        raise ValueError(f"empty retain interval {retain_start}..{retain_end}")
    horizon_lo = rebase_anchor
    horizon_hi = rebase_anchor + timedelta(days=horizon_days - 1)
    span = (retain_end - retain_start).days
    if span + 1 > horizon_days:
        raise ValueError(
            f"retain interval {retain_start}..{retain_end} ({span + 1} days) "
            f"exceeds remap horizon of {horizon_days} days"
        )
    day_map: Dict[date, date] = {}
    offsets: Dict[str, int] = {}
    excluded: List[Dict[str, str]] = []
    allowed = f"{retain_start.isoformat()}..{retain_end.isoformat()}"
    for d in src_days:
        if d < retain_start or d > retain_end:
            excluded.append(
                {
                    "day": d.isoformat(),
                    "reason": "outside_selected_source_period",
                    "selected_source_period": allowed,
                }
            )
            continue
        off = relative_offset(d, retain_start)
        tgt = rebase_day(d, retain_start, rebase_anchor)
        if tgt < horizon_lo or tgt > horizon_hi:
            raise ValueError(
                f"rebased {d} -> {tgt} escapes remap horizon "
                f"{horizon_lo}..{horizon_hi}"
            )
        day_map[d] = tgt
        offsets[d.isoformat()] = off
    keys = sorted(day_map)
    for a, b in zip(keys, keys[1:]):
        if (day_map[b] - day_map[a]) != (b - a):
            raise ValueError(
                f"calendar gap compressed/stretched between {a} and {b}: "
                f"source_delta={b - a}, target_delta={day_map[b] - day_map[a]}"
            )
    return RelativeDayMap(
        day_map=day_map,
        selected_period_start=retain_start,
        selected_period_end=retain_end,
        week_slot_index=None if week_slot is None else week_slot.index,
        week_slot=week_slot,
        excluded_source_days=tuple(excluded),
        relative_offsets=offsets,
    )


def plan_user_relative_calendar(
    *,
    mix_id: str,
    source_key: str,
    original_uid: Any,
    src_days: Sequence[date],
    seed: int,
    trip_intervals: Optional[Sequence[Tuple[date, date]]] = None,
) -> Tuple[UserRelativePlan, RelativeDayMap]:
    policy = get_mix_policy(mix_id)
    if source_key not in policy.source_keys:
        raise ValueError(f"{source_key!r} is not a source of {mix_id}")
    period_lo, period_hi = source_period(source_key)
    week_slot: Optional[WeekSlot] = None
    if source_key in policy.one_week_sources:
        slots = week_slots_for_period(period_lo, period_hi)
        week_slot = select_week_slot(
            seed=seed,
            mix_id=mix_id,
            source_key=source_key,
            original_uid=original_uid,
            slots=slots,
            src_days=src_days,
            trip_intervals=trip_intervals,
        )
        retain_lo, retain_hi = week_slot.start, week_slot.end
    else:
        retain_lo, retain_hi = period_lo, period_hi
    rebase_anchor = target_evaluation_start(policy.target_city)
    rel = build_relative_day_map(
        src_days,
        retain_start=retain_lo,
        retain_end=retain_hi,
        horizon_days=policy.horizon_days,
        rebase_anchor=rebase_anchor,
        week_slot=week_slot,
    )
    mapped_src = sorted(rel.day_map)
    plan = UserRelativePlan(
        original_uid=original_uid,
        source_key=source_key,
        new_uid=new_relative_uid(mix_id, source_key, original_uid),
        selected_period_start=rel.selected_period_start.isoformat(),
        selected_period_end=rel.selected_period_end.isoformat(),
        week_slot_index=rel.week_slot_index,
        week_slot_n_calendar_days=(
            None if week_slot is None else week_slot.n_calendar_days
        ),
        week_slot_is_partial=None if week_slot is None else week_slot.is_partial,
        source_days=[d.isoformat() for d in src_days],
        relative_offsets=dict(rel.relative_offsets),
        rebased_days=[rel.day_map[d].isoformat() for d in mapped_src],
        day_map={k.isoformat(): v.isoformat() for k, v in rel.day_map.items()},
        excluded_source_days=list(rel.excluded_source_days),
    )
    return plan, rel


def remap_user_imn_to_synthetic(
    row: Mapping[str, Any],
    *,
    mix_id: str,
    source_key: str,
    seed: int,
) -> Tuple[Dict[str, Any], UserRelativePlan, Dict[str, Any]]:
    """Filter to the selected relative period and rebase ``tid_se_times``."""
    policy = get_mix_policy(mix_id)
    src_tz = resolve_city_timezone(source_key)
    tgt_tz = resolve_city_timezone(policy.target_city)
    tid_se = row.get("tid_se_times") or {}
    src_days = observation_days_from_tid_se_times(tid_se, src_tz)
    plan, rel = plan_user_relative_calendar(
        mix_id=mix_id,
        source_key=source_key,
        original_uid=row["uid"],
        src_days=src_days,
        seed=seed,
        trip_intervals=trip_start_end_days(tid_se, src_tz),
    )
    remapped, stats = remap_raw_imn_tid_times(
        dict(row),
        day_map=rel.day_map,
        source_tz=src_tz,
        target_tz=tgt_tz,
        source_interval=(rel.selected_period_start, rel.selected_period_end),
        mix_id=None,  # do not apply official Exp3 historical-slot checks
    )
    remapped["uid"] = plan.new_uid
    if not remapped.get("tid_se_times"):
        raise RuntimeError(
            f"{source_key} uid={row['uid']!r}: all trips dropped after relative remap"
        )
    kept_days = observation_days_from_tid_se_times(
        remapped["tid_se_times"], tgt_tz
    )
    lo, hi = output_horizon(policy.horizon_days, policy.target_city)
    bad = [d for d in kept_days if d < lo or d > hi]
    if bad:
        raise RuntimeError(
            f"{plan.new_uid}: remapped days {bad} outside target remap horizon "
            f"{lo}..{hi}"
        )
    stats = dict(stats)
    stats["remap_horizon"] = [lo.isoformat(), hi.isoformat()]
    stats["timeline_day_zero"] = lo.isoformat()
    stats["kept_rebased_days"] = [d.isoformat() for d in kept_days]
    return remapped, plan, stats


def r0_online_generation_kwargs() -> Dict[str, Any]:
    """Kwargs that make online generation clone selected relative-day timelines."""
    return {
        "spatial_randomness": RANDOMNESS_R,
        "trajectory_output_mode": TRAJECTORY_OUTPUT_PER_USER,
        "population_mix": 0.5,  # spatial mapping mix, not temporal blending
        "behavior_notes": {
            "temporal": (
                "r=0 keeps each selected person's original activity labels and "
                "the original stay durations supplied to generate_synthetic_day. "
                "Population duration/transition artifacts are loaded because the "
                "offline builder requires them; they are unused at r=0 (labels "
                "are not resampled; duration blend is (1-r)*orig + r*sampled). "
                "The generator still runs _stretch_anchor_aware afterward, which "
                "may pad the first stay to midnight on non-first days, close "
                "gaps, and stretch the last stay to day end. r=0 is not a "
                "byte-for-byte timestamp replay of the source IMN."
            ),
            "horizon": (
                "Remap, offline timeline_day_zero, and online start_date all use "
                "the target city's intended evaluation start (Zurich 2019-11-01, "
                "Shenzhen 2024-05-01, Milan 2007-04-01). Offline timelines are "
                "date-free day_offsets from that start; materialization maps "
                "offset 0 onto the same date. Post-generation validation uses "
                "the output horizon (target start + policy length), never "
                "occupancy min/max."
            ),
            "spatial": "Mapping/routing unchanged; r is not a spatial mix.",
        },
    }


def inspect_online_horizon_contract() -> Dict[str, Any]:
    """Document Exp3 horizon control via remapped IMNs + online start_date."""
    import inspect as pyinspect

    sig = pyinspect.signature(generate_from_offline_model)
    params = list(sig.parameters)
    syn_sig = pyinspect.signature(generate_synthetic_day)
    by_target = {
        policy.target_city: online_start_date_for_mix(mix_id)
        for mix_id, policy in MIX_POLICIES.items()
    }
    return {
        "generate_from_offline_model_parameters": params,
        "has_start_date_argument": "start_date" in params,
        "spatial_randomness_default": sig.parameters["spatial_randomness"].default,
        "generate_synthetic_day_randomness_default": syn_sig.parameters["randomness"].default,
        "required_r_for_this_experiment": RANDOMNESS_R,
        "timeline_day_zero_by_target": by_target,
        "required_start_date_by_target": by_target,
        "note": (
            "IMNs are remapped onto the target evaluation start before offline "
            "build. Offline timelines are date-free with day_offset measured "
            "from that same start (in-memory only; absolute date not saved). "
            "Online start_date equals that target evaluation start so day_date "
            f"values sit on the agreed evaluation calendar (by target: {by_target})."
        ),
    }


def default_imn_poi_paths(repo_root: Path, source_key: str) -> Tuple[Path, Path]:
    """Public IMN/POI stems under ``data/`` (``shenzhen_imn``, not ``shenzhen20km_imn``)."""
    stem = f"{source_key}_imn"
    data = Path(repo_root) / "data"
    return data / f"{stem}.json.gz", data / f"{stem}_poi.json.gz"


def mix_output_dir(root: Path, mix_id: str) -> Path:
    return Path(root) / mix_id


class DestinationOccupiedError(RuntimeError):
    """Prepare/offline/generate refuse to write over existing experiment outputs."""


class GeneratedCalendarError(RuntimeError):
    """Generated trajectory dates disagree with the planned output horizon."""


_EXPERIMENT_OUTPUT_FILES = (
    "mix_manifest.json",
    "merge/merged_imn_relative_calendar.json.gz",
    "merge/merged_poi_relative_calendar.json.gz",
    "merge/user_relative_calendar_plans.json",
)
_EXPERIMENT_OUTPUT_DIRS = ("offline_models", "generation")


def experiment_outputs_in_mix_dir(mix_dir: Path) -> List[Path]:
    """Return existing experiment artifacts (not planned cartesian/audit files)."""
    root = Path(mix_dir)
    found: List[Path] = []
    for rel in _EXPERIMENT_OUTPUT_FILES:
        path = root / rel
        if path.is_file():
            found.append(path)
    for rel in _EXPERIMENT_OUTPUT_DIRS:
        path = root / rel
        if path.is_dir() and any(p.is_file() for p in path.rglob("*")):
            found.append(path)
    return found


def experiment_outputs_in_root(
    out_root: Path, mix_ids: Optional[Sequence[str]] = None
) -> Dict[str, List[Path]]:
    ids = list(mix_ids) if mix_ids is not None else list(MIX_POLICIES)
    occupied: Dict[str, List[Path]] = {}
    for mix_id in ids:
        found = experiment_outputs_in_mix_dir(mix_output_dir(out_root, mix_id))
        if found:
            occupied[mix_id] = found
    return occupied


def assert_destination_clear_for_write(
    out_root: Path, mix_ids: Sequence[str], *, stage: str
) -> None:
    occupied = experiment_outputs_in_root(out_root, mix_ids)
    if not occupied:
        return
    parts = [
        f"{mix_id}: " + ", ".join(str(p) for p in paths)
        for mix_id, paths in occupied.items()
    ]
    raise DestinationOccupiedError(
        f"Refusing --stage {stage}: destination already contains experiment "
        f"outputs (merged IMNs/POI, manifests, offline models, or generation). "
        f"Choose a new --out-root. Occupied:\n  " + "\n  ".join(parts)
    )


def assert_mix_dir_clear_for_write(mix_dir: Path) -> None:
    found = experiment_outputs_in_mix_dir(mix_dir)
    if found:
        raise DestinationOccupiedError(
            f"Refusing to write {mix_dir}: experiment outputs already exist "
            f"({', '.join(str(p) for p in found)}). Choose a new output directory."
        )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def audit_payload(*, seed: int, users_per_source: int = USERS_PER_SOURCE) -> Dict[str, Any]:
    contract = inspect_online_horizon_contract()
    mixes = {}
    for mix_id, policy in MIX_POLICIES.items():
        sz_slots = shenzhen_week_slots() if "shenzhen" in policy.source_keys else []
        mixes[mix_id] = {
            "policy": asdict(policy),
            "remap_horizon": [
                d.isoformat()
                for d in output_horizon(policy.horizon_days, policy.target_city)
            ],
            "output_horizon": [
                d.isoformat() for d in output_horizon(policy.horizon_days, policy.target_city)
            ],
            "timeline_day_zero": online_start_date_for_mix(mix_id),
            "online_start_date": online_start_date_for_mix(mix_id),
            "intended_generated_windows": [
                {
                    "start": a.isoformat(),
                    "end": b.isoformat(),
                    "calendar_span_days": span,
                    "is_short_final": short,
                }
                for a, b, span, short in intended_generated_windows(mix_id)
            ],
            "cartesian": cartesian_pair_inventory(mix_id),
            "source_periods": {
                sk: [d.isoformat() for d in source_period(sk)]
                for sk in policy.source_keys
            },
            "shenzhen_week_slots": [
                {
                    "index": s.index,
                    "start": s.start.isoformat(),
                    "end": s.end.isoformat(),
                    "n_calendar_days": s.n_calendar_days,
                    "is_partial": s.is_partial,
                }
                for s in sz_slots
            ]
            if sz_slots
            else [],
        }
    return {
        "experiment": "standalone_exp3_relative_calendar",
        "official_exp3_untouched": True,
        "yaml_experiment_3_not_used": True,
        "main_py_not_used": True,
        "seed": int(seed),
        "users_per_source": int(users_per_source),
        "full_mix_size": int(users_per_source) * 2,
        "randomness_r": RANDOMNESS_R,
        "r0_online_kwargs": r0_online_generation_kwargs(),
        "online_horizon_contract": contract,
        "population_models": {
            "offline_builder_writes_them": True,
            "used_as_scientific_intervention": False,
            "reason": "r=0 keeps original labels and durations; population hists unused",
        },
        "windowed_imn_builder": {
            "built_by_this_runner": False,
            "reuse": "scripts/build_windowed_imns_from_generation_run.py",
            "window_days": WINDOW_DAYS,
            "window_stride_days": WINDOW_STRIDE_DAYS,
            "stock_builder_layout": (
                "The stock script discovers "
                "<run-root>/exp3_multi_source/<mix_id>/generation/"
                "synthetic_trajectories/. The regular runner writes relcal "
                "mixes there. This standalone out-root is a different layout "
                "and is not consumed. Cartesian pair inventory is planned "
                "indices only."
            ),
            "stock_builder_anchors_on_occupancy": (
                "For exp3/relcal_* jobs the stock planner uses the mix "
                "output horizon: target evaluation start + policy length "
                "(not occupancy min/max). Remap / timeline_day_zero use the "
                "same target start. Inactive boundary days do not drop planned "
                "windows. Occupancy fallback remains only for unrecognized cities."
            ),
            "mix_zurich_shenzhen_to_milan": (
                "Remap + online output horizon is Milan 2007-04-01..2007-04-28 "
                "→ four full 7-day generated slots. Retain Shenzhen's 27 days "
                "with no padding or duplication; Shenzhen users have no "
                "observations on offset 27 (2007-04-28). If an occupancy-only "
                "planner is given only those 27 online days "
                "(2007-04-01..2007-04-27) and allow_short_final is off, it "
                "skips the leftover 6-day span and silently drops the fourth "
                "slot. Follow-on weekly IMNs must keep the four planned "
                "output-horizon windows."
            ),
        },
        "mixes": mixes,
        "measures_computed": False,
    }


def audit_report_markdown(payload: Optional[Mapping[str, Any]] = None) -> str:
    data = dict(payload or audit_payload(seed=42))
    lines = [
        "# Standalone Exp3 relative-calendar experiment — audit",
        "",
        "This standalone CLI does **not** read YAML `experiment_3_multi_source`",
        "and is separate from the regular YAML runner. The regular runner uses this same",
        "relative-calendar policy for `relcal_*` mixes. Legacy historical",
        "calendar mapping in `src/synthetic/exp3_calendar.py` is not used here.",
        "",
        "## Policy",
        "",
        "- Remap / timeline_day_zero / online start_date: target evaluation start "
        "(Zurich 2019-11-01, Shenzhen 2024-05-01, Milan 2007-04-01)",
        f"- Requested composition: `{data['users_per_source']}` users/source → `{data['full_mix_size']}` total "
        f"(full experiment default is `{USERS_PER_SOURCE}` per source)",
        f"- Randomness: **r = {data['randomness_r']}** (original labels and original durations supplied to the generator)",
        "- Population duration/transition files: required by the offline builder, **unused at r=0**",
        "- r=0 is not byte-for-byte timestamp replay: `_stretch_anchor_aware` may still reshape stay intervals",
        "- Selection: deterministic `Random(seed).sample` after sorting eligible UIDs",
        "- UIDs: `{mix_id}__{source_key}__{original_uid}`",
        "",
        "## How dates are treated",
        "",
        "1. Restrict to the source observation period (Milan 7d, Zurich 28d, Shenzhen 27d).",
        "2. For one-week mixes, pick one occupied week slot per user from the experiment seed.",
        "3. Convert kept days to relative offsets from that selected period start; keep gaps.",
        "4. Rebase offsets onto the target evaluation start. Do not compress, duplicate, or pad.",
        "5. Remap IMN `tid_se_times` (that is what `read_imn` uses for trip times).",
        "6. Offline writes date-free timelines (offsets from target start); "
        "online start_date equals that same target start and materializes day_date.",
        "",
        "## Mixes, horizons, intended Cartesian pairs",
        "",
    ]
    for mix_id, mix in data["mixes"].items():
        cart = mix["cartesian"]
        pol = mix["policy"]
        lines.extend(
            [
                f"### `{mix_id}` → `{pol['target_city']}`",
                "",
                f"- Sources: `{pol['source_keys']}`",
                f"- Remap / timeline_day_zero / output horizon: "
                f"`{mix['output_horizon'][0]}` .. `{mix['output_horizon'][1]}` "
                f"({pol['horizon_days']} days; start `{mix['online_start_date']}`)",
                f"- Generated weeks × real weeks: **{cart['pair_shape']}** "
                f"= **{cart['n_cartesian_pairs']} pairs**, then average",
                f"- {pol['notes']}",
                f"- Intended generated windows: {mix['intended_generated_windows']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Generated calendars vs planned weeks",
            "",
            "Cartesian pair inventory is **planned** week indices from the online "
            "output horizon (target evaluation start + policy length). It does not "
            "prove weekly IMNs exist. After generation, run:",
            "",
            "```",
            "python3 scripts/run_exp3_relative_calendar_experiment.py "
            "--stage validate-generation --out-root <this-out-root>",
            "```",
            "",
            "That check uses actual trajectory `day_date` values against the output "
            "horizon and fixed week boundaries. It must not re-derive windows from "
            "occupancy min/max.",
            "",
            str(data["windowed_imn_builder"]["mix_zurich_shenzhen_to_milan"]),
            "",
            f"- Stock builder layout: {data['windowed_imn_builder']['stock_builder_layout']}",
            f"- Stock builder occupancy risk: {data['windowed_imn_builder']['stock_builder_anchors_on_occupancy']}",
            "",
            "## Online contract",
            "",
            f"- `generate_from_offline_model` parameters: `{data['online_horizon_contract']['generate_from_offline_model_parameters']}`",
            f"- Has start-date argument: `{data['online_horizon_contract']['has_start_date_argument']}`",
            f"- `{data['online_horizon_contract']['note']}`",
            "",
            "## What this task does not do",
            "",
            "- No full 1000-user generation",
            "- No measures",
            "- No server jobs or sync",
            "- No edits to official YAML Exp3 or core offline/online behavior",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def write_audit_bundle(
    out_root: Path,
    *,
    seed: int = 42,
    users_per_source: int = USERS_PER_SOURCE,
) -> Dict[str, Path]:
    """Write lightweight policy docs. Does not replace existing mix experiment outputs."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    payload = audit_payload(seed=seed, users_per_source=users_per_source)
    json_path = out_root / "AUDIT.json"
    md_path = out_root / "AUDIT.md"
    write_json(json_path, payload)
    md_path.write_text(audit_report_markdown(payload), encoding="utf-8")
    skipped_mixes: List[str] = []
    for mix_id in MIX_POLICIES:
        mix_dir = mix_output_dir(out_root, mix_id)
        if experiment_outputs_in_mix_dir(mix_dir):
            skipped_mixes.append(mix_id)
            continue
        mix_dir.mkdir(parents=True, exist_ok=True)
        write_json(mix_dir / "cartesian_pair_inventory.json", cartesian_pair_inventory(mix_id))
        write_json(
            mix_dir / "intended_generated_windows.json",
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
    write_json(out_root / "r0_online_kwargs.json", r0_online_generation_kwargs())
    write_json(out_root / "online_horizon_contract.json", inspect_online_horizon_contract())
    return {
        "audit_json": json_path,
        "audit_md": md_path,
        "root": out_root,
        "skipped_mix_docs_because_experiment_outputs": skipped_mixes,
    }


def prepare_relative_mix(
    *,
    mix_id: str,
    seed: int,
    source_offline_model_dirs: Mapping[str, Any],
    output_mix_dir: Path,
    users_per_source: int = USERS_PER_SOURCE,
    build_offline: bool = True,
    # Legacy kwargs kept only to fail loudly if callers still pass IMN/POI rows.
    source_imn_rows: Any = None,
    source_poi_rows: Any = None,
) -> Dict[str, Any]:
    """Build a relative-calendar mix from source **offline timeline** artifacts.

    Week / full-period selection uses date-free ``day_offset`` sequences from
    each source city's offline ``timelines.json.gz``. Source calendar dates and
    Unix timestamps are not used for selection or timeline construction.

    Always writes a mixed offline model under ``output_mix_dir/offline_models/``.
    ``build_offline`` is accepted for call-site compatibility and must be true.
    Target ``online_start_date`` / output horizon remain the target evaluation
    calendar (materialization only).
    """
    if source_imn_rows is not None or source_poi_rows is not None:
        raise TypeError(
            "prepare_relative_mix no longer accepts source_imn_rows/source_poi_rows. "
            "Pass source_offline_model_dirs mapping each source city to an offline "
            "model directory that contains timelines.json.gz + labeled_imns.json.gz."
        )
    if not build_offline:
        raise ValueError(
            "prepare_relative_mix always builds the mixed offline model from "
            "date-free timelines; build_offline=False is not supported"
        )
    from src.synthetic.exp3_offline_timeline_mix import (
        prepare_relative_mix_from_offline_models,
    )

    return prepare_relative_mix_from_offline_models(
        mix_id=mix_id,
        seed=seed,
        source_offline_model_dirs=source_offline_model_dirs,
        output_mix_dir=output_mix_dir,
        users_per_source=users_per_source,
    )


def generated_trajectories_dir(mix_dir: Path) -> Path:
    mix_dir = Path(mix_dir)
    nested = mix_dir / "generation" / "synthetic_trajectories"
    if nested.is_dir():
        return nested
    return mix_dir / "generation"


def source_key_from_relative_uid(uid: str, mix_id: str) -> Optional[str]:
    prefix = f"{mix_id}__"
    text = str(uid)
    if not text.startswith(prefix):
        return None
    rest = text[len(prefix) :]
    source, sep, _orig = rest.partition("__")
    return source if sep else None


def _parse_day_date_cell(raw: Any) -> Optional[date]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return date.fromisoformat(text[:10])


def iter_generated_trajectory_files(traj_dir: Path) -> List[Tuple[str, Path]]:
    root = Path(traj_dir)
    if root.name != "synthetic_trajectories":
        nested = root / "synthetic_trajectories"
        if nested.is_dir():
            root = nested
    if not root.is_dir():
        return []
    found: List[Tuple[str, Path]] = []
    for path in sorted(root.glob("user_*_*_trajectory.csv")):
        stem = path.stem
        if not stem.startswith("user_") or not stem.endswith("_trajectory"):
            continue
        body = stem[len("user_") : -len("_trajectory")]
        split_at = body.rfind("_")
        if split_at <= 0:
            continue
        found.append((body[:split_at], path))
    return found


def collect_generated_day_dates(traj_dir: Path) -> Dict[str, Any]:
    files = iter_generated_trajectory_files(traj_dir)
    by_user: Dict[str, List[str]] = {}
    all_days: set[date] = set()
    missing_column: List[str] = []
    for uid, path in files:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "day_date" not in reader.fieldnames:
                missing_column.append(str(uid))
                by_user[str(uid)] = []
                continue
            days: set[date] = set()
            for row in reader:
                d = _parse_day_date_cell(row.get("day_date"))
                if d is not None:
                    days.add(d)
        by_user[str(uid)] = [d.isoformat() for d in sorted(days)]
        all_days.update(days)
    return {
        "traj_dir": str(Path(traj_dir)),
        "n_files": len(files),
        "n_users": len(by_user),
        "users_missing_day_date_column": missing_column,
        "by_user": by_user,
        "all_days": [d.isoformat() for d in sorted(all_days)],
        "occupancy_min": min(all_days).isoformat() if all_days else None,
        "occupancy_max": max(all_days).isoformat() if all_days else None,
    }


def _window_records(
    windows: Sequence[Tuple[date, date, int, bool]]
) -> List[Dict[str, Any]]:
    return [
        {
            "index": i,
            "start": a.isoformat(),
            "end": b.isoformat(),
            "calendar_span_days": span,
            "is_short_final": short,
        }
        for i, (a, b, span, short) in enumerate(windows)
    ]


def weekly_imn_followon_spec(mix_id: str, *, out_root: Path) -> Dict[str, Any]:
    """Exact isolated follow-on: validate calendars; do not treat pairs as IMNs."""
    policy = get_mix_policy(mix_id)
    lo, hi = output_horizon(policy.horizon_days, policy.target_city)
    windows = intended_generated_windows(mix_id)
    mix_dir = mix_output_dir(out_root, mix_id)
    traj_dir = generated_trajectories_dir(mix_dir)
    validate_cmd = (
        "python3 scripts/run_exp3_relative_calendar_experiment.py "
        f"--stage validate-generation --out-root {Path(out_root)} --mix-id {mix_id}"
    )
    return {
        "mix_id": mix_id,
        "built_by_this_runner": False,
        "cartesian_inventory_is_not_weekly_imns": True,
        "planned_horizon": [lo.isoformat(), hi.isoformat()],
        "planned_windows": _window_records(windows),
        "n_planned_generated_weeks": len(windows),
        "trajectory_dir": str(traj_dir),
        "validation_command": validate_cmd,
        "stock_windowed_imn_script": "scripts/build_windowed_imns_from_generation_run.py",
        "stock_windowed_imn_command_not_applicable": True,
        "stock_reason": (
            "This standalone out-root is a different layout than "
            "<run-root>/exp3_multi_source/<mix_id>/generation/"
            "synthetic_trajectories/. The regular runner writes relcal mixes "
            "in that layout; the stock script then plans "
            "exp3/relcal_* windows from mix policy output horizon "
            "(target evaluation start + length), not occupancy min/max."
        ),
        "required_follow_on": (
            f"After `{validate_cmd}`, build weekly IMNs from `{traj_dir}` "
            "using planned_windows as fixed calendar anchors. Do not infer "
            "the horizon from occupancy min/max. Do not run the stock "
            "windowed-IMN script against this standalone out-root."
        ),
        "mix_zurich_shenzhen_to_milan": (
            "Keep four planned 7-day slots on Milan 2007-04-01..2007-04-28. "
            "Shenzhen contributes offsets 0..26 only (27 days, no pad/dup). "
            "The fourth slot is 2007-04-22..2007-04-28; Shenzhen simply has "
            "no observations on 2007-04-28. Anchoring an occupancy-only planner "
            "on 2007-04-01..2007-04-27 without a short-final flag would skip "
            "the leftover 6-day span and silently discard that slot."
        )
        if mix_id == MIX_ZURICH_SHENZHEN_TO_MILAN
        else None,
    }


def validate_generated_trajectory_calendars(
    mix_id: str,
    traj_dir: Path,
    *,
    mix_dir: Optional[Path] = None,
    out_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Check trajectory ``day_date`` values against retained offsets and the generation horizon.

    Allowed days come from each user's retained rebased ``day_offset`` values,
    materialized on the mix generation start. Planned windows stay on that
    generation horizon. Occupancy min/max is diagnostic only.
    """
    policy = get_mix_policy(mix_id)
    resolved_mix_dir = Path(mix_dir) if mix_dir is not None else infer_mix_dir_from_trajectories(Path(traj_dir))
    horizon_lo, horizon_hi = generation_horizon_for_mix(mix_id, resolved_mix_dir)
    planned = intended_generated_windows(mix_id)
    occupancy = collect_generated_day_dates(traj_dir)
    observed = [_parse_day_date_cell(d) for d in occupancy["all_days"]]
    observed_dates = [d for d in observed if d is not None]
    outside = [d for d in observed_dates if d < horizon_lo or d > horizon_hi]
    occupancy_lo = min(observed_dates) if observed_dates else None
    occupancy_hi = max(observed_dates) if observed_dates else None

    occupancy_windows: List[Tuple[date, date, int, bool]] = []
    occupancy_skipped = 0
    if occupancy_lo is not None and occupancy_hi is not None:
        occupancy_windows, occupancy_skipped = plan_calendar_windows_dates(
            occupancy_lo,
            occupancy_hi,
            allow_short_final=False,
        )

    slot_occupancy = []
    for i, (a, b, span, short) in enumerate(planned):
        days_in = [d for d in observed_dates if a <= d <= b]
        slot_occupancy.append(
            {
                "index": i,
                "start": a.isoformat(),
                "end": b.isoformat(),
                "calendar_span_days": span,
                "is_short_final": short,
                "n_occupied_days": len(days_in),
                "occupied_days": [d.isoformat() for d in days_in],
                "empty": len(days_in) == 0,
            }
        )

    retained_offsets: Dict[str, Tuple[int, ...]] = {}
    retained_load_error: Optional[str] = None
    if resolved_mix_dir is None:
        retained_load_error = f"{mix_id}: mix directory is required to read retained timeline offsets"
    else:
        try:
            retained_offsets = load_retained_timeline_offsets(resolved_mix_dir, mix_id)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            retained_load_error = f"{mix_id}: {exc}"

    offset_violations: List[Dict[str, Any]] = []
    shenzhen_users = 0
    for uid, days_iso in occupancy["by_user"].items():
        source = source_key_from_relative_uid(uid, mix_id)
        if source == "shenzhen":
            shenzhen_users += 1
        observed_days = [
            d for d in (_parse_day_date_cell(x) for x in days_iso) if d is not None
        ]
        offsets = retained_offsets.get(str(uid))
        if offsets is None:
            if retained_offsets:
                offset_violations.append(
                    {
                        "user_id": uid,
                        "source": source,
                        "reason": "missing_retained_timeline",
                        "observed_days": [d.isoformat() for d in observed_days],
                    }
                )
            continue
        try:
            allowed = set(
                retained_output_days(
                    offsets, day_zero=horizon_lo, horizon_hi=horizon_hi
                )
            )
        except ValueError as exc:
            offset_violations.append(
                {
                    "user_id": uid,
                    "source": source,
                    "reason": str(exc),
                    "retained_offsets": list(offsets),
                }
            )
            continue
        extra = [d for d in observed_days if d not in allowed]
        if extra:
            offset_violations.append(
                {
                    "user_id": uid,
                    "source": source,
                    "retained_offsets": list(offsets),
                    "allowed_days": [d.isoformat() for d in sorted(allowed)],
                    "dates_outside_retained_offsets": [d.isoformat() for d in extra],
                }
            )

    errors: List[str] = []
    warnings: List[str] = []
    if occupancy["n_files"] == 0:
        errors.append(f"{mix_id}: no per-user trajectory CSVs under {traj_dir}")
    if occupancy["users_missing_day_date_column"]:
        errors.append(
            f"{mix_id}: missing day_date column for "
            f"{occupancy['users_missing_day_date_column'][:10]}"
        )
    if outside:
        errors.append(
            f"{mix_id}: day_date outside planned output horizon "
            f"{horizon_lo}..{horizon_hi}: "
            + ", ".join(d.isoformat() for d in outside[:20])
        )
    if len(planned) != policy.n_generated_weeks:
        errors.append(
            f"{mix_id}: planned {len(planned)} generated weeks, policy expects "
            f"{policy.n_generated_weeks}"
        )
    if retained_load_error:
        errors.append(retained_load_error)
    if offset_violations:
        errors.append(
            f"{mix_id}: day_date values fall outside retained offline timeline "
            f"offsets on the generation horizon: {offset_violations[:5]}"
        )
    if occupancy_lo is not None and (
        occupancy_lo != horizon_lo or occupancy_hi != horizon_hi
    ):
        warnings.append(
            f"{mix_id}: occupancy min/max {occupancy_lo}..{occupancy_hi} differs "
            f"from planned horizon {horizon_lo}..{horizon_hi}. Windows stay on "
            "the planned horizon; do not shift them."
        )
    if occupancy_skipped:
        warnings.append(
            f"{mix_id}: an occupancy-only planner with allow_short_final=False "
            f"would skip a leftover window ({occupancy_skipped}). The fourth "
            "planned slot must still be retained."
        )
    if mix_id == MIX_ZURICH_SHENZHEN_TO_MILAN and len(planned) != 4:
        errors.append(f"{mix_id}: expected four planned generated weekly slots")
    empty_slots = [s["index"] for s in slot_occupancy if s["empty"]]
    if empty_slots:
        warnings.append(
            f"{mix_id}: planned weekly slots with no observed day_date: {empty_slots}. "
            "Inactive/routing-failed days do not delete those slots."
        )

    report: Dict[str, Any] = {
        "mix_id": mix_id,
        "horizon_source": "generation_horizon_and_retained_timeline_offsets",
        "timeline_day_zero": horizon_lo.isoformat(),
        "online_start_date": horizon_lo.isoformat(),
        "does_not_infer_horizon_from_occupancy": True,
        "planned_horizon": [horizon_lo.isoformat(), horizon_hi.isoformat()],
        "planned_windows": _window_records(planned),
        "n_planned_generated_weeks": len(planned),
        "slot_occupancy": slot_occupancy,
        "occupancy": {
            "min": occupancy["occupancy_min"],
            "max": occupancy["occupancy_max"],
            "n_users": occupancy["n_users"],
            "n_files": occupancy["n_files"],
            "all_days": occupancy["all_days"],
            "occupancy_only_windows_if_no_short_final": _window_records(occupancy_windows),
            "occupancy_only_skipped_short_final": occupancy_skipped,
            "would_shift_windows_vs_planned": bool(
                occupancy_lo is not None
                and (occupancy_lo != horizon_lo or occupancy_hi != horizon_hi)
            ),
        },
        "shenzhen": {
            "n_users_in_trajectories": shenzhen_users,
            "policy": "validate against retained rebased day_offsets; no pad, no duplication, no compression",
        },
        "retained_timeline_offsets": {
            uid: list(offsets) for uid, offsets in sorted(retained_offsets.items())
        },
        "retained_offset_violations": offset_violations,
        "weekly_imns_exist": False,
        "cartesian_inventory_is_not_weekly_imns": True,
        "weekly_imn_followon": weekly_imn_followon_spec(
            mix_id,
            out_root=(
                Path(out_root)
                if out_root is not None
                else Path(mix_dir).parent
                if mix_dir is not None
                else Path(".")
            ),
        ),
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }
    if mix_dir is not None:
        write_json(Path(mix_dir) / "generated_calendar_validation.json", report)
        write_json(Path(mix_dir) / "weekly_imn_followon.json", report["weekly_imn_followon"])
    if errors:
        raise GeneratedCalendarError("; ".join(errors))
    return report
