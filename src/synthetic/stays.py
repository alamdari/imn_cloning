from __future__ import annotations

from datetime import datetime, time as dt_time
from typing import Any, Dict, List, Optional, Tuple


def local_midnight_unix(ts: int, tz: Any) -> int:
    """Unix timestamp of local midnight on the calendar day of ``ts`` in ``tz``."""
    local = datetime.fromtimestamp(int(ts), tz)
    naive = datetime.combine(local.date(), dt_time.min)
    if hasattr(tz, "localize"):
        aware = tz.localize(naive)
    else:
        aware = naive.replace(tzinfo=tz)
    return int(aware.timestamp())


class Stay:
    def __init__(self, location_id: int, activity_label: str, start_time: int, end_time: int):
        self.location_id = location_id
        self.activity_label = activity_label
        self.start_time = start_time
        self.end_time = end_time
        self.duration = self.end_time - self.start_time if self.end_time is not None and self.start_time is not None else None

    def set_end_time(self, end_time: int):
        self.end_time = end_time
        if self.start_time is not None:
            self.duration = self.end_time - self.start_time


def _invalid_stay_record(
    *,
    reason: str,
    stay: Stay,
    stay_index: int,
    dest_trip_index: Optional[int] = None,
    next_dest_trip_index: Optional[int] = None,
    next_stay_start: Optional[int] = None,
    trips: Optional[List[Tuple]] = None,
) -> Dict[str, Any]:
    """Structured report for a dropped non-positive-duration stay."""
    rec: Dict[str, Any] = {
        "reason": reason,
        "stay_index": int(stay_index),
        "location_id": stay.location_id,
        "activity_label": str(stay.activity_label),
        "start_time": stay.start_time,
        "end_time": stay.end_time,
        "duration": (
            None
            if stay.start_time is None or stay.end_time is None
            else int(stay.end_time) - int(stay.start_time)
        ),
    }
    if dest_trip_index is not None:
        rec["dest_trip_index"] = int(dest_trip_index)
    if next_dest_trip_index is not None:
        rec["next_dest_trip_index"] = int(next_dest_trip_index)
    if next_stay_start is not None:
        rec["next_stay_start"] = int(next_stay_start)
    if trips is not None and dest_trip_index is not None:
        t = trips[dest_trip_index]
        rec["dest_trip"] = {
            "from_id": t[0],
            "to_id": t[1],
            "st": int(t[2]),
            "et": int(t[3]),
        }
        if next_dest_trip_index is not None and 0 <= next_dest_trip_index < len(trips):
            nt = trips[next_dest_trip_index]
            rec["next_dest_trip"] = {
                "from_id": nt[0],
                "to_id": nt[1],
                "st": int(nt[2]),
                "et": int(nt[3]),
            }
            # Overlap signal: previous arrival (et) after next trip departure (st)
            # or after next destination arrival (et) yields a backward stay.
            rec["trips_overlap_s"] = max(0, int(t[3]) - int(nt[2]))
            rec["arrival_order_inversion_s"] = max(0, int(t[3]) - int(nt[3]))
    return rec


def read_stays_from_trips(
    trips: List[Tuple],
    locations: Dict,
    *,
    invalid_stays: Optional[List[Dict[str, Any]]] = None,
    tz: Any = None,
) -> List[Stay]:
    """
    Extract stays from trips.

    Creates stays at the origin of the first trip and at destinations of all trips.
    The first origin stay is a fixed 1-hour window immediately before the first trip
    (not the first trip's travel interval). Middle stays span arrival at trip i through
    departure of trip i+1. The last stay ends one hour after its start.

    When ``tz`` is provided, that artificial first-origin pad is clipped so it cannot
    start before local midnight of the first trip's calendar day. That prevents a
    purely synthetic fragment from landing on the previous day (e.g. first trip at
    00:30 → pad would otherwise begin at 23:30 the day before). Remapped trip
    endpoints and all other stays are unchanged.

    Stays with non-positive duration (end_time <= start_time) are dropped. That arises
    when consecutive trips overlap or are out of arrival order: the intermediate stay
    from previous arrival to next departure then runs backward. Dropped stays are
    appended to ``invalid_stays`` when provided (caller-owned list) with trip context.
    Valid stays are unchanged.
    """
    stays: List[Stay] = []

    if not trips:
        return stays

    first_from_id, _, first_st, _ = trips[0]
    first_from_label = locations[first_from_id].get('activity_label', 'unknown')
    first_st_i = int(first_st)
    pad_start = first_st_i - 3600
    if tz is not None:
        pad_start = max(pad_start, local_midnight_unix(first_st_i, tz))
    first_origin_stay = Stay(
        first_from_id, first_from_label, pad_start, first_st_i
    )
    stays.append(first_origin_stay)

    # Create stays at destinations of all trips
    for from_id, to_id, st, et in trips:
        activity_label = locations[to_id].get('activity_label', 'unknown')
        stays.append(Stay(to_id, activity_label, et, None))

    # Set end times for destination stays (first origin stay is already fixed).
    for i in range(1, len(stays)):
        current_stay = stays[i]
        if i < len(stays) - 1:
            next_stay_start = stays[i + 1].start_time
            if next_stay_start is not None:
                current_stay.set_end_time(next_stay_start)
        else:
            if current_stay.start_time is not None:
                current_stay.set_end_time(current_stay.start_time + 3600)

    valid: List[Stay] = []
    for i, stay in enumerate(stays):
        if stay.start_time is None or stay.end_time is None:
            if invalid_stays is not None:
                invalid_stays.append(
                    _invalid_stay_record(
                        reason="missing_stay_endpoint",
                        stay=stay,
                        stay_index=i,
                        dest_trip_index=(i - 1) if i >= 1 else None,
                        trips=trips,
                    )
                )
            continue
        if int(stay.end_time) <= int(stay.start_time):
            if invalid_stays is not None:
                # stay i (i>=1) is destination of trips[i-1]; next stay starts at trips[i].et
                dest_trip_index = (i - 1) if i >= 1 else None
                next_dest_trip_index = i if i >= 1 and i < len(trips) else None
                invalid_stays.append(
                    _invalid_stay_record(
                        reason="non_positive_stay_duration",
                        stay=stay,
                        stay_index=i,
                        dest_trip_index=dest_trip_index,
                        next_dest_trip_index=next_dest_trip_index,
                        next_stay_start=stay.end_time,
                        trips=trips,
                    )
                )
            continue
        valid.append(stay)

    return valid


def extract_stays_by_day(
    stays: List[Stay],
    tz,
    *,
    invalid_stays: Optional[List[Dict[str, Any]]] = None,
) -> Dict:
    """Split stays onto local calendar days.

    Stays with missing endpoints or non-positive duration are skipped (defensive;
    ``read_stays_from_trips`` should already have dropped them). Reports go to
    ``invalid_stays`` when provided.
    """
    from collections import defaultdict
    from datetime import datetime, timedelta
    stays_by_day = defaultdict(list)
    for stay_index, stay in enumerate(stays):
        if stay.start_time is None or stay.end_time is None:
            if invalid_stays is not None:
                invalid_stays.append(
                    {
                        "reason": "missing_stay_endpoint_before_day_split",
                        "stay_index": int(stay_index),
                        "location_id": stay.location_id,
                        "activity_label": str(stay.activity_label),
                        "start_time": stay.start_time,
                        "end_time": stay.end_time,
                    }
                )
            continue
        if int(stay.end_time) <= int(stay.start_time):
            if invalid_stays is not None:
                invalid_stays.append(
                    {
                        "reason": "non_positive_duration_before_day_split",
                        "stay_index": int(stay_index),
                        "location_id": stay.location_id,
                        "activity_label": str(stay.activity_label),
                        "start_time": int(stay.start_time),
                        "end_time": int(stay.end_time),
                        "duration": int(stay.end_time) - int(stay.start_time),
                    }
                )
            continue
        start_dt = datetime.fromtimestamp(stay.start_time, tz)
        end_dt = datetime.fromtimestamp(stay.end_time, tz)
        current_dt = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = current_dt + timedelta(days=1)
        while current_dt < end_dt:
            day_start = max(start_dt, current_dt)
            day_end = min(end_dt, end_of_day)
            day_start_ts = int(day_start.timestamp())
            day_end_ts = int(day_end.timestamp())
            # Day fragments must also be strictly positive (midnight boundaries).
            if day_end_ts <= day_start_ts:
                if invalid_stays is not None:
                    invalid_stays.append(
                        {
                            "reason": "non_positive_day_fragment",
                            "stay_index": int(stay_index),
                            "location_id": stay.location_id,
                            "activity_label": str(stay.activity_label),
                            "day": current_dt.date().isoformat(),
                            "start_time": day_start_ts,
                            "end_time": day_end_ts,
                            "duration": day_end_ts - day_start_ts,
                        }
                    )
                current_dt = end_of_day
                end_of_day = current_dt + timedelta(days=1)
                continue
            day_stay = Stay(
                stay.location_id,
                stay.activity_label,
                day_start_ts,
                day_end_ts,
            )
            stays_by_day[current_dt.date()].append(day_stay)
            current_dt = end_of_day
            end_of_day = current_dt + timedelta(days=1)
    return stays_by_day
