"""Intended evaluation calendars for weekly trajectory and windowed-IMN measures.

These are the designed survey windows, not occupancy min/max of a given file:

* Milan: 2007-04-01 .. 2007-04-07 → 1 window
* Zurich: 2019-11-01 .. 2019-11-28 → 4 windows
* Shenzhen: 2024-05-01 .. 2024-05-27 → 4 windows (7 / 7 / 7 / 6)

A leftover shorter than ``WINDOW_DAYS`` is kept only when it is leftover of this
intended period (Shenzhen May 22–27). Occupancy min/max must not be used as a
global short-final switch: extra observed dates would also create an extra
Milan or Zurich window.

Generated Exp1/Exp2 trajectories materialize online on the **target** city
evaluation calendar (Exp1: target == source). Real and competitor trajectories
use the **target** city calendar. Official (legacy) Exp3 generated data sits
on the target historical calendar, so the source mix id falls back to the
target city. Relative-calendar Exp3 (``relcal_*``) remaps onto the target
evaluation start, stores date-free day offsets from that start offline, and
materializes online ``day_date`` / planned generated windows from the same
target evaluation start + policy horizon length (not occupancy min/max).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

WINDOW_DAYS = 7
WINDOW_STRIDE_DAYS = 7

INTENDED_EVALUATION_PERIODS: Dict[str, Tuple[date, date]] = {
    "milan": (date(2007, 4, 1), date(2007, 4, 7)),
    "zurich": (date(2019, 11, 1), date(2019, 11, 28)),
    "shenzhen": (date(2024, 5, 1), date(2024, 5, 27)),
}

_CITY_ALIASES = {
    # Legacy internal/cohort key → public evaluation label.
    "shenzhen20km": "shenzhen",
}

WindowTuple = Tuple[date, date, int, bool]
WindowIsoTuple = Tuple[str, str, int, bool]


def canonical_evaluation_city(city: str) -> str:
    key = str(city or "").strip().lower()
    return _CITY_ALIASES.get(key, key)


def has_intended_evaluation_period(city: str) -> bool:
    return canonical_evaluation_city(city) in INTENDED_EVALUATION_PERIODS


def intended_evaluation_period(city: str) -> Tuple[date, date]:
    key = canonical_evaluation_city(city)
    if key not in INTENDED_EVALUATION_PERIODS:
        raise KeyError(
            f"No intended evaluation calendar for city={city!r}. "
            f"Known: {sorted(INTENDED_EVALUATION_PERIODS)}"
        )
    return INTENDED_EVALUATION_PERIODS[key]


def generated_calendar_city(source_city: str, target_city: str) -> str:
    """City that decides the *number* of generated equal-week windows.

    Online ``day_date`` / windowed-IMN UIDs materialize on the **target**
    evaluation calendar. The **source** city only sets how many weeks are
    planned from that target start (Milan→ZH: 1 week on Zurich dates;
    ZH→MI: 4 weeks starting at Milan's evaluation start). Exp1 has
    source == target. Official Exp3 mix ids are not cities; fall back to the
    target key when the source key is unknown.
    """
    if has_intended_evaluation_period(source_city):
        return canonical_evaluation_city(source_city)
    if has_intended_evaluation_period(target_city):
        return canonical_evaluation_city(target_city)
    raise KeyError(
        f"No intended evaluation calendar for source={source_city!r} "
        f"or target={target_city!r}. Known: {sorted(INTENDED_EVALUATION_PERIODS)}"
    )


def plan_generated_windows_on_target_calendar(
    source_city: str,
    target_city: str,
    *,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
) -> List[WindowTuple]:
    """Generated equal-week windows: source week-count, target calendar dates.

    Trajectories and windowed gen IMNs use target ``day_date`` / UID suffixes.
    Planning source absolute dates (e.g. Milan 2007-04 for MI→ZH) makes every
    slice empty. Instead: take ``len(source intended weeks)`` consecutive
    windows starting at the target evaluation start.
    """
    if window_days <= 0 or stride_days <= 0:
        return []
    duration_city = generated_calendar_city(source_city, target_city)
    date_city = canonical_evaluation_city(target_city)
    n_weeks = len(
        plan_intended_evaluation_windows(
            duration_city, window_days=window_days, stride_days=stride_days
        )
    )
    if n_weeks <= 0:
        return []
    start, _end = intended_evaluation_period(date_city)
    # Prefer the target intended plan when source duration fits inside it
    # (keeps Shenzhen's short final week when source==target or source has
    # the same week count). Otherwise extend full-length weeks from start.
    target_plan = plan_intended_evaluation_windows(
        date_city, window_days=window_days, stride_days=stride_days
    )
    if n_weeks <= len(target_plan):
        return list(target_plan[:n_weeks])
    windows: List[WindowTuple] = []
    cur = start
    for _ in range(n_weeks):
        win_end = cur + timedelta(days=window_days - 1)
        windows.append((cur, win_end, window_days, False))
        cur = cur + timedelta(days=stride_days)
    return windows


def dates_in_span(start: date, end: date) -> List[str]:
    if end < start:
        return []
    out: List[str] = []
    cur = start
    while cur <= end:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def plan_calendar_windows_dates(
    start: date,
    end: date,
    *,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
    allow_short_final: bool = False,
) -> Tuple[List[WindowTuple], int]:
    """Fixed calendar windows over an explicit [start, end] span.

    If the leftover span is shorter than ``window_days`` and ``allow_short_final``
    is false, that final window is skipped.
    """
    if end < start or window_days <= 0 or stride_days <= 0:
        return [], 0
    windows: List[WindowTuple] = []
    n_skipped_short = 0
    cur = start
    while cur <= end:
        win_end = cur + timedelta(days=window_days - 1)
        if win_end > end:
            if not allow_short_final:
                n_skipped_short = 1
                break
            win_end = end
            span = (win_end - cur).days + 1
            windows.append((cur, win_end, span, True))
            break
        windows.append((cur, win_end, window_days, False))
        cur = cur + timedelta(days=stride_days)
    return windows, n_skipped_short


def plan_intended_evaluation_windows(
    city: str,
    *,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
) -> List[WindowTuple]:
    """Windows over the intended evaluation period, including a short leftover.

    Short-final is allowed only for leftover of the intended period. Occupancy
    min/max is unused, so extra Milan/Zurich dates cannot create extra windows.
    """
    start, end = intended_evaluation_period(city)
    windows, skipped = plan_calendar_windows_dates(
        start,
        end,
        window_days=window_days,
        stride_days=stride_days,
        allow_short_final=True,
    )
    del skipped
    return windows


def intended_window_date_lists(
    city: str,
    *,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
) -> List[List[str]]:
    return [
        dates_in_span(start, end)
        for start, end, _span, _short in plan_intended_evaluation_windows(
            city, window_days=window_days, stride_days=stride_days
        )
    ]


def window_bounds_dicts(
    windows: Sequence[WindowTuple],
) -> List[Dict[str, Any]]:
    return [
        {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "n_dates": span,
            "is_short_final": bool(short),
        }
        for start, end, span, short in windows
    ]


def window_bound_key(bound: Mapping[str, Any]) -> Tuple[str, str]:
    return (str(bound["start"]), str(bound["end"]))


def is_relcal_mix_id(source_city: str) -> bool:
    return str(source_city or "").strip().startswith("relcal_")


def uses_intended_graph_calendars(source_city: str, target_city: str) -> bool:
    """True for Exp1/Exp2 (and official Exp3 mix ids), false for relcal."""
    src = str(source_city or "").strip()
    if is_relcal_mix_id(src) or src.startswith("relcal"):
        return False
    try:
        generated_calendar_city(source_city, target_city)
    except KeyError:
        return False
    return has_intended_evaluation_period(target_city)


def uses_relcal_graph_calendars(source_city: str, target_city: str) -> bool:
    """True for relative-calendar Exp3 mixes scored against a study-city target."""
    return is_relcal_mix_id(source_city) and has_intended_evaluation_period(target_city)


def planned_equal_week_window_bounds(
    source_city: str,
    target_city: str,
    *,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, str]:
    """Generated weeks on target dates (source count) × real target calendar."""
    if not uses_intended_graph_calendars(source_city, target_city):
        raise KeyError(
            f"No intended graph calendars for source={source_city!r} "
            f"target={target_city!r}"
        )
    duration_city = generated_calendar_city(source_city, target_city)
    real_city = canonical_evaluation_city(target_city)
    gen = window_bounds_dicts(
        plan_generated_windows_on_target_calendar(
            source_city,
            target_city,
            window_days=window_days,
            stride_days=stride_days,
        )
    )
    real = window_bounds_dicts(
        plan_intended_evaluation_windows(
            real_city, window_days=window_days, stride_days=stride_days
        )
    )
    # Label: duration from source policy city; dates are on real/target city.
    return gen, real, duration_city, real_city


def planned_relcal_graph_window_bounds(
    mix_id: str,
    target_city: str,
    *,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str], str]:
    """Target-start output-horizon generated weeks × intended real weeks.

    Generated windows use the target evaluation start + mix horizon length.
    UID suffixes are not the pair inventory. A missing windowed IMN stays in
    the Cartesian plan and is marked failed at score time.
    """
    from src.synthetic.exp3_relative_calendar import (
        get_mix_policy,
        intended_generated_windows,
    )

    mix = str(mix_id or "").strip()
    policy = get_mix_policy(mix)
    real_city = canonical_evaluation_city(target_city)
    policy_target = canonical_evaluation_city(policy.target_city)
    if real_city != policy_target:
        raise KeyError(
            f"relcal mix {mix!r} targets {policy_target!r}, not {target_city!r}"
        )
    gen = window_bounds_dicts(intended_generated_windows(mix))
    real = window_bounds_dicts(
        plan_intended_evaluation_windows(
            real_city, window_days=window_days, stride_days=stride_days
        )
    )
    if len(gen) != policy.n_generated_weeks:
        raise RuntimeError(
            f"{mix}: planned {len(gen)} generated weeks, "
            f"policy expects {policy.n_generated_weeks}"
        )
    if len(real) != policy.n_real_weeks:
        raise RuntimeError(
            f"{mix}: planned {len(real)} real weeks for {real_city}, "
            f"policy expects {policy.n_real_weeks}"
        )
    return gen, real, None, real_city


def diff_observed_window_bounds(
    observed: Sequence[Mapping[str, Any]],
    planned: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Compare UID-discovered bounds against the planned evaluation calendar."""
    plan_keys = {window_bound_key(b) for b in planned}
    obs_keys = {window_bound_key(b) for b in observed}
    unexpected = [dict(b) for b in observed if window_bound_key(b) not in plan_keys]
    missing = [dict(b) for b in planned if window_bound_key(b) not in obs_keys]
    return {"unexpected": unexpected, "missing": missing}


def relcal_mix_id_from_windowed_job(job: str) -> Optional[str]:
    """Return the ``relcal_*`` mix id for an Exp3 windowed-IMN job, else None."""
    label = str(job or "").strip()
    if not label.startswith("exp3/"):
        return None
    mix = label.split("/", 1)[1]
    if mix.startswith("relcal"):
        return mix or None
    return None


def calendar_city_for_windowed_job(job: str) -> Optional[str]:
    """City whose intended calendar should plan this windowed-IMN job.

    Returns None for relative-calendar generated jobs (mix output horizon) and
    for unrecognized labels. Relcal windows come from mix policy, not a city.
    Legacy ``shenzhen20km`` path segments canonicalize to public ``shenzhen``.
    """
    label = str(job or "").strip()
    if not label:
        return None

    def _public(raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        key = str(raw).strip()
        if has_intended_evaluation_period(key):
            return canonical_evaluation_city(key)
        return key

    if label.startswith("exp1/"):
        return _public(label.split("/", 1)[1] or None)
    if label.startswith("exp2/"):
        # Trajectories materialize on the target evaluation calendar.
        cell = label.split("/", 1)[1]
        parts = cell.split("__", 1)
        target = parts[1] if len(parts) == 2 else parts[0]
        return _public(target or None)
    if label.startswith("exp3/"):
        mix = label.split("/", 1)[1]
        if mix.startswith("relcal"):
            return None
        if "_to_" in mix:
            return _public(mix.rsplit("_to_", 1)[-1] or None)
        return None
    for prefix in ("real/", "urban_epr/", "smolak/"):
        if label.startswith(prefix):
            return _public(label.split("/", 1)[1] or None)
    return None


@dataclass(frozen=True)
class WindowPlan:
    city: Optional[str]
    plan_kind: str
    anchor_start: str
    anchor_end: str
    windows: Tuple[WindowIsoTuple, ...]
    n_skipped_short: int
    allow_short_final: bool


def _iso_windows(windows: Sequence[WindowTuple]) -> Tuple[WindowIsoTuple, ...]:
    return tuple(
        (start.isoformat(), end.isoformat(), int(span), bool(short))
        for start, end, span, short in windows
    )


def _exp2_source_target(job: str) -> Optional[Tuple[str, str]]:
    """Parse ``exp2/<source>__<target>`` into public city ids, else None."""
    label = str(job or "").strip()
    if not label.startswith("exp2/"):
        return None
    cell = label.split("/", 1)[1]
    if "__" not in cell:
        return None
    source_raw, target_raw = cell.split("__", 1)
    source = str(source_raw).strip()
    target = str(target_raw).strip()
    if not source or not target:
        return None
    if not has_intended_evaluation_period(source):
        return None
    if not has_intended_evaluation_period(target):
        return None
    return (
        canonical_evaluation_city(source),
        canonical_evaluation_city(target),
    )


def resolve_window_plan(
    *,
    job: str,
    calendar_city: Optional[str] = None,
    occupancy_start: Optional[str] = None,
    occupancy_end: Optional[str] = None,
    window_days: int = WINDOW_DAYS,
    stride_days: int = WINDOW_STRIDE_DAYS,
    allow_short_final_occupancy: bool = False,
) -> WindowPlan:
    """Plan windows from the intended city calendar when one applies.

    Exp2 generated jobs use source week-count on the target evaluation
    calendar (same rule as equal-week scoring). Relative-calendar Exp3 jobs
    use the mix output horizon (target evaluation start + policy length), not
    occupancy min/max. Occupancy is a fallback for unknown cities only. The
    occupancy short-final flag must not be used globally for the three study
    cities.
    """
    exp2 = _exp2_source_target(job)
    if exp2 is not None:
        source, target = exp2
        windows = plan_generated_windows_on_target_calendar(
            source,
            target,
            window_days=window_days,
            stride_days=stride_days,
        )
        iso = _iso_windows(windows)
        if iso:
            anchor_start, anchor_end = iso[0][0], iso[-1][1]
        else:
            start, end = intended_evaluation_period(target)
            anchor_start, anchor_end = start.isoformat(), end.isoformat()
        return WindowPlan(
            city=target,
            plan_kind="generated_on_target_calendar",
            anchor_start=anchor_start,
            anchor_end=anchor_end,
            windows=iso,
            n_skipped_short=0,
            allow_short_final=any(w[3] for w in iso),
        )

    city = calendar_city or calendar_city_for_windowed_job(job)
    if city and has_intended_evaluation_period(city):
        key = canonical_evaluation_city(city)
        start, end = intended_evaluation_period(key)
        windows = plan_intended_evaluation_windows(
            key, window_days=window_days, stride_days=stride_days
        )
        iso = _iso_windows(windows)
        return WindowPlan(
            city=key,
            plan_kind="intended_evaluation_period",
            anchor_start=start.isoformat(),
            anchor_end=end.isoformat(),
            windows=iso,
            n_skipped_short=0,
            allow_short_final=any(w[3] for w in iso),
        )

    mix_id = relcal_mix_id_from_windowed_job(job)
    if mix_id:
        from src.synthetic.exp3_relative_calendar import (
            get_mix_policy,
            intended_generated_windows,
            output_horizon,
        )

        policy = get_mix_policy(mix_id)
        start, end = output_horizon(policy.horizon_days, policy.target_city)
        windows = intended_generated_windows(mix_id)
        iso = _iso_windows(windows)
        return WindowPlan(
            city=None,
            plan_kind="relcal_target_output_horizon",
            anchor_start=start.isoformat(),
            anchor_end=end.isoformat(),
            windows=iso,
            n_skipped_short=0,
            allow_short_final=bool(
                policy.retain_partial_final_generated_week or any(w[3] for w in iso)
            ),
        )

    if not occupancy_start or not occupancy_end:
        raise ValueError(
            f"{job}: no intended evaluation calendar and no occupancy bounds"
        )
    lo = date.fromisoformat(str(occupancy_start)[:10])
    hi = date.fromisoformat(str(occupancy_end)[:10])
    windows, skipped = plan_calendar_windows_dates(
        lo,
        hi,
        window_days=window_days,
        stride_days=stride_days,
        allow_short_final=bool(allow_short_final_occupancy),
    )
    iso = _iso_windows(windows)
    return WindowPlan(
        city=canonical_evaluation_city(city) if city else None,
        plan_kind="occupancy",
        anchor_start=lo.isoformat(),
        anchor_end=hi.isoformat(),
        windows=iso,
        n_skipped_short=int(skipped),
        allow_short_final=bool(allow_short_final_occupancy),
    )
