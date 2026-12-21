from typing import Dict, List, Tuple, Any
from collections import defaultdict
import numpy as np
from datetime import datetime


def sample_from_hist(hist, bins, fallback_duration: float) -> float:
    if hist.sum() == 0:
        return fallback_duration
    probs = hist / hist.sum()
    bin_idx = np.random.choice(len(hist), p=probs)
    return np.random.uniform(bins[bin_idx], bins[bin_idx + 1])


def find_anchor_stay_for_day(stays) -> Any:
    non_home_stays = [s for s in stays if s.activity_label != 'home']
    if not non_home_stays:
        return None
    return max(non_home_stays, key=lambda s: s.duration)


def build_stay_distributions(
    stays_by_day: Dict,
    *,
    include_trip_durations: bool = False,
) -> Tuple[Dict, Dict, Any]:
    duration_dist = defaultdict(list)
    activity_transitions = defaultdict(list)
    trip_durations: List[int] = []
    for day, day_stays in stays_by_day.items():
        for i in range(len(day_stays) - 1):
            current_stay = day_stays[i]
            next_stay = day_stays[i + 1]
            if current_stay.duration is not None:
                duration_dist[current_stay.activity_label].append(current_stay.duration)
            activity_transitions[current_stay.activity_label].append(next_stay.activity_label)
            if include_trip_durations and current_stay.end_time is not None and next_stay.start_time is not None:
                trip_duration = next_stay.start_time - current_stay.end_time
                if trip_duration > 0:
                    trip_durations.append(trip_duration)
    duration_probs = {}
    for activity, durations in duration_dist.items():
        if len(durations) > 0:
            hist, bins = np.histogram(durations, bins=20, density=False)
            duration_probs[activity] = (hist, bins)
    transition_probs = {}
    for from_activity, to_activities in activity_transitions.items():
        if len(to_activities) > 0:
            unique_activities, counts = np.unique(to_activities, return_counts=True)
            probs = counts / counts.sum()
            transition_probs[from_activity] = dict(zip(unique_activities, probs))
    trip_duration_probs = None
    if len(trip_durations) > 0:
        hist, bins = np.histogram(trip_durations, bins=20, density=False)
        trip_duration_probs = (hist, bins)
    return duration_probs, transition_probs, trip_duration_probs


def build_population_transition_probs(all_users_stays_by_day: List[Dict]) -> Dict:
    """
    Build population-level transition probabilities by aggregating across all users.
    This mimics competitor methods that don't consider individual patterns.
    
    Args:
        all_users_stays_by_day: List of stays_by_day dictionaries, one per user
        
    Returns:
        Dictionary mapping from_activity -> {to_activity: probability}
    """
    activity_transitions = defaultdict(list)
    
    for user_stays_by_day in all_users_stays_by_day:
        for day, day_stays in user_stays_by_day.items():
            for i in range(len(day_stays) - 1):
                current_stay = day_stays[i]
                next_stay = day_stays[i + 1]
                activity_transitions[current_stay.activity_label].append(next_stay.activity_label)
    
    population_transition_probs = {}
    for from_activity, to_activities in activity_transitions.items():
        if len(to_activities) > 0:
            unique_activities, counts = np.unique(to_activities, return_counts=True)
            probs = counts / counts.sum()
            population_transition_probs[from_activity] = dict(zip(unique_activities, probs))
    
    return population_transition_probs


def build_population_duration_probs(all_users_stays_by_day: List[Dict]) -> Dict:
    """
    Build population-level duration histograms by pooling stays across all users.

    Uses the same 20-bin raw-count histograms and same per-day exclusion of the
    final stay as ``build_stay_distributions`` (``range(len(day_stays) - 1)``).

    Returns
    -------
    dict
        activity_label -> (hist, bins)
    """
    duration_dist: Dict[str, List[float]] = defaultdict(list)
    for user_stays_by_day in all_users_stays_by_day:
        for _day, day_stays in user_stays_by_day.items():
            for i in range(len(day_stays) - 1):
                current_stay = day_stays[i]
                if current_stay.duration is not None:
                    duration_dist[current_stay.activity_label].append(current_stay.duration)

    population_duration_probs = {}
    for activity, durations in duration_dist.items():
        if len(durations) > 0:
            hist, bins = np.histogram(durations, bins=20, density=False)
            population_duration_probs[activity] = (hist, bins)
    return population_duration_probs


def _sample_activity_from_transitions(prev_activity: str, transition_probs: Dict) -> str:
    to_probs = transition_probs[prev_activity]
    keys = list(to_probs.keys())
    probs = list(to_probs.values())
    return keys[int(np.random.choice(len(keys), p=probs))]


def _choose_activity(
    *,
    original_activity: str,
    prev_activity: str,
    randomness: float,
    transition_probs: Dict,
    population_transition_probs: Dict = None,
) -> str:
    """Keep original with prob 1-r; else sample population → user → original."""
    if np.random.random() < (1.0 - randomness):
        return original_activity
    if (
        population_transition_probs is not None
        and prev_activity in population_transition_probs
    ):
        return _sample_activity_from_transitions(
            prev_activity, population_transition_probs
        )
    if prev_activity in transition_probs:
        return _sample_activity_from_transitions(prev_activity, transition_probs)
    return original_activity


def _sample_duration_for_activity(
    activity: str,
    orig_dur: int,
    duration_probs: Dict,
    population_duration_probs: Dict = None,
) -> float:
    """Prefer population duration hist, then user, else ``orig_dur``."""
    if population_duration_probs is not None and activity in population_duration_probs:
        hist, bins = population_duration_probs[activity]
        return sample_from_hist(hist, bins, orig_dur)
    if activity in duration_probs:
        hist, bins = duration_probs[activity]
        return sample_from_hist(hist, bins, orig_dur)
    return float(orig_dur)


def _stretch_anchor_aware(
    stays_rel: List[Tuple[str, int, int]],
    anchor_tuple: Tuple[str, int, int],
    total_len: int,
    is_first_day: bool = False,
) -> List[Tuple[str, int, int]]:
    """Stretch stays to cover full day while preserving anchor timing."""
    if not stays_rel:
        return []
    # Sort by start time
    ordered = sorted(stays_rel, key=lambda x: x[1])

    # Identify anchor index if present exactly
    anchor_idx = None
    for i, t in enumerate(ordered):
        if t == anchor_tuple:
            anchor_idx = i
            break

    # Ensure the first stay starts at 0 if it's not the anchor
    # BUT: On the first day, don't force first stay to start at 0 - preserve original start time
    out: List[Tuple[str, int, int]] = []
    act0, s0, e0 = ordered[0]
    if anchor_idx == 0:
        # Keep anchor unchanged; do not force start to 0
        out.append((act0, s0, e0))
    elif is_first_day:
        # On first day, preserve original start time - don't force to 0
        out.append((act0, s0, e0))
    else:
        # On subsequent days, force first stay to start at 0 if not anchor
        s0 = 0
        e0 = max(0, min(e0, total_len))
        if e0 < s0:
            e0 = s0
        out.append((act0, s0, e0))

    # Iterate and enforce continuity, preserving anchor start
    for i in range(1, len(ordered)):
        act, st, et = ordered[i]
        st = max(0, min(st, total_len))
        et = max(0, min(et, total_len))
        prev_act, prev_st, prev_et = out[-1]

        if anchor_idx is not None and i == anchor_idx:
            # Do not move anchor start; stretch previous end to anchor start if gap
            st_fixed = st
            prev_et = min(max(st_fixed, 0), total_len)
            out[-1] = (prev_act, prev_st, prev_et)
            if et < st_fixed:
                et = st_fixed
            out.append((act, st_fixed, et))
        else:
            # Force current start to previous end
            st = prev_et
            if et < st:
                et = st
            out.append((act, st, et))

    # Stretch last non-anchor stay to day end
    last_idx = len(out) - 1
    if anchor_idx is not None and last_idx == anchor_idx:
        # Do not stretch if anchor is the last; leave as is
        pass
    else:
        last_act, last_st, _ = out[-1]
        out[-1] = (last_act, last_st, total_len)

    return out


def _fill_leading_home_after_adjustments(
    stays: List[Tuple[str, int, int]],
    *,
    is_first_day: bool,
) -> List[Tuple[str, int, int]]:
    """Pad a subsequent day from midnight to the adjusted first activity start.

    The fill uses the start produced by perturbation and stretch, not the
    original stay start. A zero-length artificial Home is omitted.
    """
    if is_first_day or not stays:
        return stays
    out = list(stays)
    if out[0][0] == "home" and out[0][2] <= out[0][1]:
        out = out[1:]
    if not out:
        return out
    first_start = int(out[0][1])
    if first_start > 0:
        return [("home", 0, first_start)] + out
    if out[0][0] == "home" and len(out) > 1:
        next_start = int(out[1][1])
        if next_start <= 0:
            return out[1:]
        if out[0][2] != next_start:
            out[0] = ("home", 0, next_start)
    return out


def generate_synthetic_day(
    original_stays,
    duration_probs: Dict,
    transition_probs: Dict,
    randomness: float = 0.5,
    day_length: int = 24 * 3600,
    tz=None,
    is_first_day: bool = False,
    population_transition_probs: Dict = None,
    population_duration_probs: Dict = None,
) -> List[Tuple[str, int, int]]:
    """Generate one synthetic day timeline.

    ``randomness`` (r) is behavioral/temporal:
    - r=0: exact individual clone (labels + original durations; zero anchor shift)
    - r=1: population transitions/durations when available
    - 0<r<1: with prob r resample from population (fallback user); durations blend
      ``(1-r)*d_orig + r*d_pop_sampled``
    """
    if not original_stays:
        return []
    first_dt = datetime.fromtimestamp(original_stays[0].start_time, tz)
    day_start_dt = first_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    day_start = int(day_start_dt.timestamp())
    rel_stays = []
    for s in original_stays:
        rel_start = int(s.start_time - day_start)
        rel_end = int(s.end_time - day_start)
        rel_stays.append((s, rel_start, rel_end))
    anchor_stay = find_anchor_stay_for_day(original_stays)
    if anchor_stay is None:
        return []
    anchor_rel_start = int(anchor_stay.start_time - day_start)
    anchor_rel_end = int(anchor_stay.end_time - day_start)
    anchor_orig_dur = max(1, anchor_rel_end - anchor_rel_start)
    max_shift = int(0.25 * randomness * anchor_orig_dur)
    if max_shift > 0:
        delta_start = int(np.random.uniform(-max_shift, max_shift))
        delta_dur = int(np.random.uniform(-max_shift, max_shift))
    else:
        delta_start = 0
        delta_dur = 0
    pert_start = max(0, min(anchor_rel_start + delta_start, day_length))
    pert_dur = max(3600, anchor_orig_dur + delta_dur)
    pert_end = min(pert_start + pert_dur, day_length)
    if pert_end > day_length:
        pert_end = day_length
        pert_dur = max(1, pert_end - pert_start)
    synthetic_stays = []
    # Start at the first original stay's start time; if it's after midnight, add a home stay from 0 to that time.
    # BUT: Only create artificial home stay if this is NOT the first day of the user's mobility timeline.
    # On the first day, the user's mobility simply starts when it starts - no artificial home stay needed.
    first_rel_start = rel_stays[0][1] if rel_stays else 0
    current_time = first_rel_start
    prev_activity = "home"
    # Scaffold a leading Home so stretch pads Home rather than the first real
    # activity. The final interval is set after perturbation and stretch.
    anchor_is_first = bool(rel_stays) and rel_stays[0][0] is anchor_stay
    needs_leading_home = (not is_first_day) and (
        (anchor_is_first and pert_start > 0)
        or ((not anchor_is_first) and first_rel_start > 0)
    )
    if needs_leading_home:
        scaffold_end = pert_start if anchor_is_first else first_rel_start
        if scaffold_end > 0:
            synthetic_stays.append(("home", 0, scaffold_end))
    for (s, rel_start, rel_end) in rel_stays:
        if s is anchor_stay:
            break
        if current_time == 0:
            # Check if this is a split activity continuation (starts at midnight)
            if rel_start == 0:
                # Split activity continuation - preserve the activity label
                act = s.activity_label
            else:
                # No split activity - enforce "home" at time 0
                act = "home"
        else:
            act = _choose_activity(
                original_activity=s.activity_label,
                prev_activity=prev_activity,
                randomness=randomness,
                transition_probs=transition_probs,
                population_transition_probs=population_transition_probs,
            )
        orig_dur = rel_end - rel_start
        sampled_dur = _sample_duration_for_activity(
            act, orig_dur, duration_probs, population_duration_probs
        )
        dur = int((1 - randomness) * orig_dur + randomness * sampled_dur)
        end_time = min(current_time + dur, pert_start)
        if end_time > current_time:
            synthetic_stays.append((act, current_time, end_time))
            prev_activity = act
        current_time = end_time
        if current_time >= pert_start:
            break
    synthetic_stays.append((anchor_stay.activity_label, pert_start, pert_end))
    current_time = pert_end
    prev_activity = anchor_stay.activity_label
    passed_anchor = False
    for (s, rel_start, rel_end) in rel_stays:
        if s is anchor_stay:
            passed_anchor = True
            continue
        if not passed_anchor:
            continue
        act = _choose_activity(
            original_activity=s.activity_label,
            prev_activity=prev_activity,
            randomness=randomness,
            transition_probs=transition_probs,
            population_transition_probs=population_transition_probs,
        )
        orig_dur = rel_end - rel_start
        sampled_dur = _sample_duration_for_activity(
            act, orig_dur, duration_probs, population_duration_probs
        )
        dur = int((1 - randomness) * orig_dur + randomness * sampled_dur)
        end_time = min(current_time + dur, day_length)
        if end_time > current_time:
            synthetic_stays.append((act, current_time, end_time))
            prev_activity = act
        current_time = end_time
        if current_time >= day_length:
            break
    
    anchor_tuple = (anchor_stay.activity_label, pert_start, pert_end)
    synthetic_stays = _stretch_anchor_aware(synthetic_stays, anchor_tuple, day_length, is_first_day)
    synthetic_stays = _fill_leading_home_after_adjustments(
        synthetic_stays, is_first_day=is_first_day
    )
    return synthetic_stays


def prepare_day_data(
    stays_by_day: Dict,
    user_duration_probs: Dict,
    user_transition_probs: Dict,
    randomness: float,
    tz,
    population_transition_probs: Dict = None,
    population_duration_probs: Dict = None,
    *,
    include_timeline_fields: bool = False,
) -> Dict:
    from datetime import datetime
    day_data = {}
    # Determine the first day of the user's mobility timeline
    first_day = min(stays_by_day.keys()) if stays_by_day else None
    
    for day_date in sorted(stays_by_day.keys()):
        day = stays_by_day[day_date]
        first_dt = datetime.fromtimestamp(day[0].start_time, tz)
        midnight_dt = first_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        day_start = int(midnight_dt.timestamp())
        is_first_day = (day_date == first_day) if first_day is not None else False

        synthetic = generate_synthetic_day(
            day,
            user_duration_probs,
            user_transition_probs,
            randomness=randomness,
            tz=tz,
            is_first_day=is_first_day,
            population_transition_probs=population_transition_probs,
            population_duration_probs=population_duration_probs,
        )
        if include_timeline_fields:
            original_stays = [
                (s.activity_label, int(s.start_time - day_start), int(s.end_time - day_start))
                for s in day
                if (s.start_time is not None and s.end_time is not None)
            ]
            anchor = find_anchor_stay_for_day(day)
            anchor_tuple = None
            if anchor:
                anchor_tuple = (
                    anchor.activity_label,
                    anchor.start_time - day_start,
                    anchor.end_time - day_start,
                )
        else:
            original_stays = []
            anchor_tuple = None

        day_data[day_date] = {
            "original": original_stays,
            "synthetic": synthetic,
            "anchor": anchor_tuple,
        }
    return day_data

