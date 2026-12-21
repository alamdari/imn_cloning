"""Pattern-based IMN mobility measures: ST, SA-HWO, and ETR."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.metrics.imn_cloning_cohort import load_filtered_imn_objects

# Location states (frequency-rank ids at IMN build: 0=home, 1=work, 2=third, ...).
ST_LOCATION_LABELS: Tuple[str, ...] = ("L1", "L2", "L3", "others")

# Four fixed local-time bins (not 24 hourly bins).
ST_TIME_BINS: Tuple[str, ...] = ("T0", "T1", "T2", "T3")
ST_TIME_BIN_RANGES: Dict[str, str] = {
    "T0": "00:00-05:59",
    "T1": "06:00-11:59",
    "T2": "12:00-17:59",
    "T3": "18:00-23:59",
}

StopEvent = Tuple[str, int]  # (loc_id, local_hour)
PatternPair = Tuple[str, str]  # (location_state, time_bin)
PatternKey = Tuple[PatternPair, ...]  # canonical sorted non-empty M_delta(u)


def hour_to_time_bin(hour: int) -> str:
    h = int(hour) % 24
    if h < 6:
        return "T0"
    if h < 12:
        return "T1"
    if h < 18:
        return "T2"
    return "T3"


def loc_id_to_st_label(loc_id: str) -> str:
    """Map frequency-rank location id to L1/L2/L3/others."""
    try:
        lid = int(loc_id)
    except (TypeError, ValueError):
        return "others"
    if lid == 0:
        return "L1"
    if lid == 1:
        return "L2"
    if lid == 2:
        return "L3"
    return "others"


def extract_stop_events_from_imn_object(
    obj: dict,
    *,
    local_tz: Any,
) -> List[StopEvent]:
    """
    Explicit stop sequence from IMN trips.

    Connected A→B, B→C → stops A, B, C (no double-count of B).
    Disconnected A→B, C→D → stops A, B, C, D.

    Each stop carries the local hour of the endpoint timestamp that introduced it
    (trip start for a new origin; trip end for a destination).
    """
    traj_location_from_to = obj.get("traj_location_from_to", {}) or {}
    tid_se_times = obj.get("tid_se_times", {}) or {}
    if not traj_location_from_to or not tid_se_times:
        return []

    tf_by_str = {str(k): v for k, v in traj_location_from_to.items()}
    se_by_str = {str(k): v for k, v in tid_se_times.items()}
    tids = sorted(
        set(tf_by_str.keys()) & set(se_by_str.keys()),
        key=lambda tid: (
            float(se_by_str[tid][0])
            if isinstance(se_by_str.get(tid), (list, tuple))
            and len(se_by_str[tid]) >= 1
            and np.isfinite(float(se_by_str[tid][0]))
            else float("inf"),
            tid,
        ),
    )

    stops: List[StopEvent] = []
    last_loc: Optional[str] = None

    def _local_hour(epoch_s: float) -> int:
        dt = pd.to_datetime(float(epoch_s), unit="s", utc=True).tz_convert(local_tz)
        return int(dt.hour)

    def _append(loc_id: str, epoch_s: float) -> None:
        nonlocal last_loc
        loc = str(loc_id)
        if last_loc is not None and loc == last_loc:
            return
        stops.append((loc, _local_hour(epoch_s)))
        last_loc = loc

    for tid in tids:
        od = tf_by_str.get(tid)
        se = se_by_str.get(tid)
        if not isinstance(od, (list, tuple)) or len(od) < 2:
            continue
        if not isinstance(se, (list, tuple)) or len(se) < 2:
            continue
        try:
            t_start = float(se[0])
            t_end = float(se[1])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(t_start) or not np.isfinite(t_end) or t_end < t_start:
            continue
        _append(str(od[0]), t_start)
        _append(str(od[1]), t_end)

    return stops


def pair_counts_from_stop_events(stops: Sequence[StopEvent]) -> Counter[PatternPair]:
    counts: Counter[PatternPair] = Counter()
    for loc_id, hour in stops:
        counts[(loc_id_to_st_label(loc_id), hour_to_time_bin(hour))] += 1
    return counts


def m_delta_from_pair_counts(
    counts: Counter[PatternPair],
    *,
    delta: int,
) -> PatternKey:
    """Keep (location_state, time_bin) pairs with absolute count >= delta."""
    kept = sorted(
        (pair for pair, n in counts.items() if int(n) >= int(delta)),
        key=lambda p: (p[0], p[1]),
    )
    return tuple(kept)


def m_delta_from_stop_events(
    stops: Sequence[StopEvent],
    *,
    delta: int,
) -> PatternKey:
    """
    Build M_delta(u): sorted tuple of (location_state, time_bin) pairs whose
    absolute observation count is >= delta.
    """
    return m_delta_from_pair_counts(pair_counts_from_stop_events(stops), delta=delta)


def pattern_to_string(pattern: PatternKey) -> str:
    if not pattern:
        return "EMPTY"
    return repr(pattern)


@dataclass(frozen=True)
class UserStPattern:
    user_id: Any
    pattern: PatternKey
    n_stop_events: int
    n_kept_pairs: int
    pair_counts: Counter[PatternPair]

    @property
    def is_empty(self) -> bool:
        return len(self.pattern) == 0

    @property
    def n_raw_pairs(self) -> int:
        return len(self.pair_counts)

    @property
    def n_selected_pairs(self) -> int:
        return self.n_kept_pairs


def user_st_pattern_from_imn_object(
    obj: dict,
    *,
    local_tz: Any,
    delta: int,
) -> UserStPattern:
    stops = extract_stop_events_from_imn_object(obj, local_tz=local_tz)
    pair_counts = pair_counts_from_stop_events(stops)
    pattern = m_delta_from_pair_counts(pair_counts, delta=delta)
    return UserStPattern(
        user_id=obj.get("uid"),
        pattern=pattern,
        n_stop_events=len(stops),
        n_kept_pairs=len(pattern),
        pair_counts=pair_counts,
    )


def iter_imn_objects(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


@dataclass(frozen=True)
class UserStPairCounts:
    """Stop-derived pair counts shared across ST deltas for one user."""

    user_id: Any
    n_stop_events: int
    pair_counts: Counter[PatternPair]


def user_st_pair_counts_from_imn_object(
    obj: dict,
    *,
    local_tz: Any,
) -> UserStPairCounts:
    stops = extract_stop_events_from_imn_object(obj, local_tz=local_tz)
    return UserStPairCounts(
        user_id=obj.get("uid"),
        n_stop_events=len(stops),
        pair_counts=pair_counts_from_stop_events(stops),
    )


def user_st_pattern_from_pair_counts(
    rec: UserStPairCounts,
    *,
    delta: int,
) -> UserStPattern:
    pattern = m_delta_from_pair_counts(rec.pair_counts, delta=delta)
    return UserStPattern(
        user_id=rec.user_id,
        pattern=pattern,
        n_stop_events=rec.n_stop_events,
        n_kept_pairs=len(pattern),
        pair_counts=rec.pair_counts,
    )


def load_st_pair_counts(
    path: Path,
    *,
    local_tz: Any,
    max_users: Optional[int] = None,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    role: str = "imn",
) -> Dict[Any, UserStPairCounts]:
    """Load stop pair counts once; callers apply any number of ST deltas."""
    users: Dict[Any, UserStPairCounts] = {}
    for obj in load_filtered_imn_objects(
        path,
        role=role,
        cohort_user_ids=cohort_user_ids,
        max_users=max_users,
    ):
        rec = user_st_pair_counts_from_imn_object(obj, local_tz=local_tz)
        users[rec.user_id] = rec
    return users


def load_st_patterns(
    path: Path,
    *,
    local_tz: Any,
    delta: int,
    max_users: Optional[int] = None,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    role: str = "imn",
) -> Dict[Any, UserStPattern]:
    users: Dict[Any, UserStPattern] = {}
    for rec in load_st_pair_counts(
        path,
        local_tz=local_tz,
        max_users=max_users,
        cohort_user_ids=cohort_user_ids,
        role=role,
    ).values():
        u = user_st_pattern_from_pair_counts(rec, delta=delta)
        users[u.user_id] = u
    return users


def pattern_counter(
    users: Iterable[UserStPattern],
    *,
    include_empty: bool,
) -> Counter[PatternKey]:
    c: Counter[PatternKey] = Counter()
    for u in users:
        if u.is_empty and not include_empty:
            continue
        c[u.pattern] += 1
    return c


def empty_pattern_fraction(users: Sequence[UserStPattern]) -> float:
    n = len(users)
    if n == 0:
        return float("nan")
    n_empty = sum(1 for u in users if u.is_empty)
    return float(n_empty) / float(n)


def jsd_pattern_counters(
    method_counter: Counter[PatternKey],
    real_counter: Counter[PatternKey],
) -> float:
    """JSD between two pattern-count distributions over the union of keys."""
    keys = sorted(set(method_counter.keys()) | set(real_counter.keys()), key=lambda p: (len(p), p))
    if not keys:
        return float("nan")
    a = np.asarray([float(method_counter.get(k, 0)) for k in keys], dtype=float)
    b = np.asarray([float(real_counter.get(k, 0)) for k in keys], dtype=float)
    if a.sum() <= 0 or b.sum() <= 0:
        return float("nan")
    p = a / a.sum()
    q = b / b.sum()
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(
        0.5
        * (
            np.sum(p * np.log((p + eps) / (m + eps)))
            + np.sum(q * np.log((q + eps) / (m + eps)))
        )
    )


def counter_to_serializable(counter: Counter[PatternKey]) -> List[Dict[str, Any]]:
    rows = [
        {"pattern": pattern_to_string(p), "user_count": int(n)}
        for p, n in counter.most_common()
    ]
    return rows


def st_users_frame(users: Dict[Any, UserStPattern]) -> pd.DataFrame:
    rows = [
        {
            "user_id": u.user_id,
            "pattern": pattern_to_string(u.pattern),
            "n_selected_pairs": int(u.n_selected_pairs),
            "n_raw_pairs": int(u.n_raw_pairs),
            "n_stop_events": int(u.n_stop_events),
            "is_empty_pattern": bool(u.is_empty),
        }
        for u in users.values()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "pattern",
            "n_selected_pairs",
            "n_raw_pairs",
            "n_stop_events",
            "is_empty_pattern",
        ],
    )


def st_pair_counts_frame(
    users: Dict[Any, UserStPattern],
    *,
    delta: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for u in users.values():
        for (loc_state, time_bin), count in sorted(
            u.pair_counts.items(), key=lambda kv: (kv[0][0], kv[0][1])
        ):
            rows.append(
                {
                    "user_id": u.user_id,
                    "location_state": loc_state,
                    "time_bin": time_bin,
                    "count": int(count),
                    "selected": bool(int(count) >= int(delta)),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["user_id", "location_state", "time_bin", "count", "selected"],
    )


def st_pattern_distribution_frame(counter: Counter[PatternKey]) -> pd.DataFrame:
    total = float(sum(counter.values()))
    rows = [
        {
            "pattern": pattern_to_string(p),
            "user_count": int(n),
            "probability": (float(n) / total) if total > 0 else float("nan"),
        }
        for p, n in counter.most_common()
    ]
    return pd.DataFrame(rows, columns=["pattern", "user_count", "probability"])


def st_pair_totals_frame(users: Dict[Any, UserStPattern]) -> pd.DataFrame:
    totals: Counter[PatternPair] = Counter()
    for u in users.values():
        totals.update(u.pair_counts)
    rows = [
        {
            "location_state": loc_state,
            "time_bin": time_bin,
            "total_count": int(count),
        }
        for (loc_state, time_bin), count in sorted(
            totals.items(), key=lambda kv: (kv[0][0], kv[0][1])
        )
    ]
    return pd.DataFrame(rows, columns=["location_state", "time_bin", "total_count"])


def build_st_detail_tables(
    users_by_method: Dict[str, Dict[Any, UserStPattern]],
    counters: Dict[str, Counter[PatternKey]],
    *,
    delta: int,
    measure_code: str = "ST",
) -> Dict[str, pd.DataFrame]:
    """
    Relative-path -> DataFrame for pattern_details/ exports.

    Keys are paths under the measure output dir, e.g.
    ``pattern_details/ST_users_real.csv``.
    """
    out: Dict[str, pd.DataFrame] = {}
    for method, users in users_by_method.items():
        out[f"pattern_details/{measure_code}_users_{method}.csv"] = st_users_frame(users)
        out[f"pattern_details/{measure_code}_pair_counts_{method}.csv"] = st_pair_counts_frame(
            users, delta=delta
        )
        out[f"pattern_details/{measure_code}_pattern_distribution_{method}.csv"] = (
            st_pattern_distribution_frame(counters[method])
        )
        out[f"pattern_details/{measure_code}_pair_totals_{method}.csv"] = st_pair_totals_frame(users)
    return out


# --------------------------------------------------------------------------- #
# SA-HWO: home/work/other daily activity sequences
# --------------------------------------------------------------------------- #

SA_HWO_ACTIVITY_LABELS: Tuple[str, ...] = ("home", "work", "other")
SA_HWO_ACTIVITY_MAPPING: Dict[str, str] = {
    "0": "home",
    "1": "work",
    "other_ids": "other",
}

SequenceKey = Tuple[str, ...]


def loc_id_to_hwo_label(loc_id: str) -> str:
    """Map frequency-rank location id to home/work/other (SA-HWO only; not SA-POI)."""
    try:
        lid = int(loc_id)
    except (TypeError, ValueError):
        return "other"
    if lid == 0:
        return "home"
    if lid == 1:
        return "work"
    return "other"


def compress_consecutive_labels(labels: Sequence[str]) -> List[str]:
    out: List[str] = []
    for lab in labels:
        if out and out[-1] == lab:
            continue
        out.append(str(lab))
    return out


def sequence_to_string(sequence: SequenceKey) -> str:
    if not sequence:
        return "EMPTY"
    return " -> ".join(sequence)


def _iter_imn_trips_local(
    obj: dict,
    *,
    local_tz: Any,
) -> List[Tuple[str, Any, str, str]]:
    """
    Return trips as (local_day_iso, local_start_ts, origin_loc_id, dest_loc_id),
    sorted by local start time.
    """
    traj_location_from_to = obj.get("traj_location_from_to", {}) or {}
    tid_se_times = obj.get("tid_se_times", {}) or {}
    if not traj_location_from_to or not tid_se_times:
        return []

    tf_by_str = {str(k): v for k, v in traj_location_from_to.items()}
    se_by_str = {str(k): v for k, v in tid_se_times.items()}
    rows: List[Tuple[float, str, Any, str, str]] = []
    for tid in set(tf_by_str.keys()) & set(se_by_str.keys()):
        od = tf_by_str.get(tid)
        se = se_by_str.get(tid)
        if not isinstance(od, (list, tuple)) or len(od) < 2:
            continue
        if not isinstance(se, (list, tuple)) or len(se) < 2:
            continue
        try:
            t_start = float(se[0])
            t_end = float(se[1])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(t_start) or not np.isfinite(t_end) or t_end < t_start:
            continue
        dt_local = pd.to_datetime(t_start, unit="s", utc=True).tz_convert(local_tz)
        rows.append(
            (
                float(t_start),
                tid,
                dt_local,
                str(od[0]),
                str(od[1]),
            )
        )
    rows.sort(key=lambda r: (r[0], r[1]))
    return [
        (dt_local.date().isoformat(), dt_local, origin, dest)
        for _, _, dt_local, origin, dest in rows
    ]


def daily_compressed_hwo_labels_from_trips(
    trips: Sequence[Tuple[str, Any, str, str]],
) -> List[Tuple[str, List[str]]]:
    """
    Shared FA/SA-HWO day compression: (day, compressed H/W/O labels).

    For each trip append origin loc id then destination loc id. Merge consecutive
    identical location IDs within the local day, then map remaining ids to
    home/work/other. Distinct Other locations stay distinct even when consecutive
    (Shop → Restaurant becomes other → other, not a single other).
    """
    by_day: Dict[str, List[str]] = {}
    for day, _dt, origin, dest in trips:
        locs = by_day.setdefault(day, [])
        locs.append(str(origin))
        locs.append(str(dest))

    out: List[Tuple[str, List[str]]] = []
    for day in sorted(by_day.keys()):
        loc_seq = compress_consecutive_labels(by_day[day])
        compressed = [loc_id_to_hwo_label(lid) for lid in loc_seq]
        if not compressed:
            continue
        out.append((day, compressed))
    return out


def daily_sa_hwo_sequences_from_imn_object(
    obj: dict,
    *,
    local_tz: Any,
) -> List[Tuple[str, SequenceKey]]:
    """
    Build one compressed home/work/other sequence per local day.

    For each trip origin→destination append the origin loc id and destination
    loc id, compress consecutive identical location IDs within the day, then
    map remaining ids to home/work/other. Empty sequences are dropped.
    """
    trips = _iter_imn_trips_local(obj, local_tz=local_tz)
    return [
        (day, tuple(compressed))
        for day, compressed in daily_compressed_hwo_labels_from_trips(trips)
    ]


@dataclass(frozen=True)
class UserSaHwo:
    user_id: Any
    day_sequences: Tuple[Tuple[str, SequenceKey], ...]  # (day, sequence)

    @property
    def n_days(self) -> int:
        return len(self.day_sequences)

    @property
    def n_sequences(self) -> int:
        return len(self.sequence_counter())

    def sequence_counter(self) -> Counter[SequenceKey]:
        return Counter(seq for _, seq in self.day_sequences)


def user_sa_hwo_from_imn_object(obj: dict, *, local_tz: Any) -> UserSaHwo:
    day_seqs = daily_sa_hwo_sequences_from_imn_object(obj, local_tz=local_tz)
    return UserSaHwo(user_id=obj.get("uid"), day_sequences=tuple(day_seqs))


def load_sa_hwo(
    path: Path,
    *,
    local_tz: Any,
    max_users: Optional[int] = None,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    role: str = "imn",
) -> Dict[Any, UserSaHwo]:
    users: Dict[Any, UserSaHwo] = {}
    for obj in load_filtered_imn_objects(
        path,
        role=role,
        cohort_user_ids=cohort_user_ids,
        max_users=max_users,
    ):
        u = user_sa_hwo_from_imn_object(obj, local_tz=local_tz)
        users[u.user_id] = u
    return users


def sa_hwo_sequence_counter(users: Iterable[UserSaHwo]) -> Counter[SequenceKey]:
    c: Counter[SequenceKey] = Counter()
    for u in users:
        c.update(u.sequence_counter())
    return c


def jsd_sequence_counters(
    method_counter: Counter[SequenceKey],
    real_counter: Counter[SequenceKey],
) -> float:
    """JSD between two sequence-count distributions (same formula as ST patterns)."""
    keys = sorted(
        set(method_counter.keys()) | set(real_counter.keys()),
        key=lambda s: (len(s), s),
    )
    if not keys:
        return float("nan")
    a = np.asarray([float(method_counter.get(k, 0)) for k in keys], dtype=float)
    b = np.asarray([float(real_counter.get(k, 0)) for k in keys], dtype=float)
    if a.sum() <= 0 or b.sum() <= 0:
        return float("nan")
    p = a / a.sum()
    q = b / b.sum()
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(
        0.5
        * (
            np.sum(p * np.log((p + eps) / (m + eps)))
            + np.sum(q * np.log((q + eps) / (m + eps)))
        )
    )


def sa_hwo_counter_to_serializable(counter: Counter[SequenceKey]) -> List[Dict[str, Any]]:
    return [
        {"sequence": sequence_to_string(seq), "day_count": int(n)}
        for seq, n in counter.most_common()
    ]


def sa_hwo_users_frame(users: Dict[Any, UserSaHwo]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for u in users.values():
        c = u.sequence_counter()
        if c:
            most_common_seq, most_common_count = c.most_common(1)[0]
            most_common_str = sequence_to_string(most_common_seq)
        else:
            most_common_str = ""
            most_common_count = 0
        rows.append(
            {
                "user_id": u.user_id,
                "n_days": int(u.n_days),
                "n_sequences": int(u.n_sequences),
                "most_common_sequence": most_common_str,
                "most_common_count": int(most_common_count),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "n_days",
            "n_sequences",
            "most_common_sequence",
            "most_common_count",
        ],
    )


def sa_hwo_days_frame(users: Dict[Any, UserSaHwo]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for u in users.values():
        for day, seq in u.day_sequences:
            rows.append(
                {
                    "user_id": u.user_id,
                    "day": day,
                    "sequence": sequence_to_string(seq),
                    "sequence_length": len(seq),
                }
            )
    return pd.DataFrame(rows, columns=["user_id", "day", "sequence", "sequence_length"])


def sa_hwo_sequence_distribution_frame(counter: Counter[SequenceKey]) -> pd.DataFrame:
    total = float(sum(counter.values()))
    rows = [
        {
            "sequence": sequence_to_string(seq),
            "day_count": int(n),
            "probability": (float(n) / total) if total > 0 else float("nan"),
        }
        for seq, n in counter.most_common()
    ]
    return pd.DataFrame(rows, columns=["sequence", "day_count", "probability"])


def build_sa_hwo_detail_tables(
    users_by_method: Dict[str, Dict[Any, UserSaHwo]],
    counters: Dict[str, Counter[SequenceKey]],
) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for method, users in users_by_method.items():
        out[f"pattern_details/SA_HWO_days_{method}.csv"] = sa_hwo_days_frame(users)
        out[f"pattern_details/SA_HWO_sequence_distribution_{method}.csv"] = (
            sa_hwo_sequence_distribution_frame(counters[method])
        )
    return out


# --------------------------------------------------------------------------- #
# ETR — Edge-Time Regularity
# --------------------------------------------------------------------------- #

MIN_ETR_TRIPS = 2
ETR_DELTA_EDGE_DEFAULT = 2


@dataclass(frozen=True)
class UserEtr:
    user_id: Any
    value: float
    n_trips: int
    n_days: int
    n_edges: int
    n_frequent_edges: int
    edge_details: Tuple[Dict[str, Any], ...]


@dataclass(frozen=True)
class EtrSkip:
    user_id: Any
    reason: str


def compute_user_etr(
    trips: Sequence[Tuple[str, Any, str, str]],
    *,
    user_id: Any,
    delta_edge: int,
    collect_details: bool = True,
) -> Tuple[Optional[UserEtr], Optional[EtrSkip], List[Dict[str, Any]]]:
    """
    Edge-Time Regularity for one user.

    ``trips`` rows are ``(local_day_iso, local_start_ts, origin, dest)`` from
    ``_iter_imn_trips_local``.
    """
    if len(trips) < MIN_ETR_TRIPS:
        return (
            None,
            EtrSkip(user_id, f"too_few_trips:{len(trips)}<{MIN_ETR_TRIPS}"),
            [],
        )

    edge_bins: Dict[Tuple[str, str], Counter[str]] = {}
    for _day, dt_local, origin, dest in trips:
        hour = int(dt_local.hour)
        edge = (str(origin), str(dest))
        edge_bins.setdefault(edge, Counter())[hour_to_time_bin(hour)] += 1

    details: List[Dict[str, Any]] = []
    weighted_sum = 0.0
    weight_total = 0
    n_frequent = 0
    for (o, d), bins in sorted(edge_bins.items(), key=lambda kv: kv[0]):
        edge_count = int(sum(bins.values()))
        dominant = max(bins.values()) if bins else 0
        share = float(dominant) / float(edge_count) if edge_count else float("nan")
        frequent = edge_count >= int(delta_edge)
        if collect_details:
            details.append(
                {
                    "user_id": user_id,
                    "origin": o,
                    "dest": d,
                    "edge_count": edge_count,
                    "frequent": bool(frequent),
                    "T0": int(bins.get("T0", 0)),
                    "T1": int(bins.get("T1", 0)),
                    "T2": int(bins.get("T2", 0)),
                    "T3": int(bins.get("T3", 0)),
                    "dominant_bin_share": share,
                }
            )
        if frequent:
            n_frequent += 1
            weighted_sum += share * edge_count
            weight_total += edge_count

    if n_frequent == 0 or weight_total <= 0:
        return None, EtrSkip(user_id, "no_frequent_edges"), details

    value = float(weighted_sum) / float(weight_total)
    return (
        UserEtr(
            user_id=user_id,
            value=value,
            n_trips=len(trips),
            n_days=len({day for day, *_ in trips}),
            n_edges=len(edge_bins),
            n_frequent_edges=n_frequent,
            edge_details=tuple(details),
        ),
        None,
        details,
    )


def user_etr_from_imn_object(
    obj: dict,
    *,
    local_tz: Any,
    delta_edge: int,
    collect_details: bool = True,
) -> Tuple[Optional[UserEtr], Optional[EtrSkip], List[Dict[str, Any]]]:
    trips = _iter_imn_trips_local(obj, local_tz=local_tz)
    return compute_user_etr(
        trips,
        user_id=obj.get("uid"),
        delta_edge=delta_edge,
        collect_details=collect_details,
    )


def load_etr(
    path: Path,
    *,
    local_tz: Any,
    delta_edge: int = ETR_DELTA_EDGE_DEFAULT,
    max_users: Optional[int] = None,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    role: str = "imn",
) -> Tuple[Dict[Any, UserEtr], List[EtrSkip], List[Dict[str, Any]]]:
    """Load scored ETR users, skip records, and all edge-detail rows (incl. skipped)."""
    users: Dict[Any, UserEtr] = {}
    skips: List[EtrSkip] = []
    all_details: List[Dict[str, Any]] = []
    for obj in load_filtered_imn_objects(
        path,
        role=role,
        cohort_user_ids=cohort_user_ids,
        max_users=max_users,
    ):
        scored, skip, details = user_etr_from_imn_object(
            obj, local_tz=local_tz, delta_edge=delta_edge
        )
        all_details.extend(details)
        if scored is not None:
            users[scored.user_id] = scored
        if skip is not None:
            skips.append(skip)
    return users, skips, all_details


def etr_users_frame(users: Dict[Any, UserEtr]) -> pd.DataFrame:
    rows = [
        {
            "user_id": u.user_id,
            "value": float(u.value),
            "n_trips": int(u.n_trips),
            "n_days": int(u.n_days),
            "n_edges": int(u.n_edges),
            "n_frequent_edges": int(u.n_frequent_edges),
        }
        for u in users.values()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "value",
            "n_trips",
            "n_days",
            "n_edges",
            "n_frequent_edges",
        ],
    )


def etr_edges_frame(details: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        list(details),
        columns=[
            "user_id",
            "origin",
            "dest",
            "edge_count",
            "frequent",
            "T0",
            "T1",
            "T2",
            "T3",
            "dominant_bin_share",
        ],
    )


def build_etr_detail_tables(
    edge_details_by_method: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, pd.DataFrame]:
    return {
        f"pattern_details/ETR_edges_{method}.csv": etr_edges_frame(details)
        for method, details in edge_details_by_method.items()
    }


def skip_reason_counts(skips: Sequence[EtrSkip]) -> Dict[str, int]:
    c: Counter[str] = Counter()
    for s in skips:
        # Collapse too_few_trips:N<2 into a single bucket.
        reason = s.reason.split(":", 1)[0] if s.reason.startswith("too_few_trips:") else s.reason
        c[reason] += 1
    return dict(sorted(c.items()))


# --------------------------------------------------------------------------- #
# FA — H/W/O daily activity-frequency patterns (not full POI FA)
# --------------------------------------------------------------------------- #

FaPattern = Tuple[int, int, int]  # (home_count, work_count, other_count)


@dataclass(frozen=True)
class UserFa:
    user_id: Any
    day_patterns: Tuple[Tuple[str, FaPattern], ...]  # (day, counts)

    @property
    def n_days(self) -> int:
        return len(self.day_patterns)

    def pattern_counter(self) -> Counter[FaPattern]:
        return Counter(p for _, p in self.day_patterns)


def fa_pattern_to_string(pattern: FaPattern) -> str:
    h, w, o = pattern
    return f"H{h}_W{w}_O{o}"


def daily_fa_patterns_from_compressed(
    day_labels: Sequence[Tuple[str, List[str]]],
) -> List[Tuple[str, FaPattern]]:
    out: List[Tuple[str, FaPattern]] = []
    for day, compressed in day_labels:
        c = Counter(compressed)
        pattern = (int(c.get("home", 0)), int(c.get("work", 0)), int(c.get("other", 0)))
        out.append((day, pattern))
    return out


def daily_fa_patterns_from_imn_object(
    obj: dict,
    *,
    local_tz: Any,
) -> List[Tuple[str, FaPattern]]:
    """
    Daily H/W/O visit-count patterns.

    For each trip, append origin and destination location IDs, compress consecutive
    identical location IDs within the local day, then map to H/W/O (same convention
    as SA-HWO). Counts are over the mapped label sequence.
    """
    trips = _iter_imn_trips_local(obj, local_tz=local_tz)
    return daily_fa_patterns_from_compressed(
        daily_compressed_hwo_labels_from_trips(trips)
    )


def user_fa_from_imn_object(obj: dict, *, local_tz: Any) -> UserFa:
    return UserFa(
        user_id=obj.get("uid"),
        day_patterns=tuple(daily_fa_patterns_from_imn_object(obj, local_tz=local_tz)),
    )


@dataclass
class TripPatternBundle:
    """ETR / FA / SA-HWO structures from one filtered IMN object pass."""

    etr_users: Dict[Any, UserEtr]
    etr_skips: List[EtrSkip]
    etr_details: List[Dict[str, Any]]
    fa_users: Dict[Any, UserFa]
    sa_users: Dict[Any, UserSaHwo]


def load_trip_pattern_bundle(
    path: Path,
    *,
    local_tz: Any,
    delta_edge: int = ETR_DELTA_EDGE_DEFAULT,
    max_users: Optional[int] = None,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    role: str = "imn",
    need_etr: bool = True,
    need_fa: bool = True,
    need_sa: bool = True,
    collect_etr_details: bool = True,
) -> TripPatternBundle:
    """One JSONL pass → ETR and/or FA and/or SA-HWO user structures."""
    etr_users: Dict[Any, UserEtr] = {}
    etr_skips: List[EtrSkip] = []
    etr_details: List[Dict[str, Any]] = []
    fa_users: Dict[Any, UserFa] = {}
    sa_users: Dict[Any, UserSaHwo] = {}
    need_hwo = bool(need_fa or need_sa)
    for obj in load_filtered_imn_objects(
        path,
        role=role,
        cohort_user_ids=cohort_user_ids,
        max_users=max_users,
    ):
        uid = obj.get("uid")
        trips = _iter_imn_trips_local(obj, local_tz=local_tz)
        if need_etr:
            scored, skip, details = compute_user_etr(
                trips,
                user_id=uid,
                delta_edge=delta_edge,
                collect_details=collect_etr_details,
            )
            if collect_etr_details:
                etr_details.extend(details)
            if scored is not None:
                etr_users[scored.user_id] = scored
            if skip is not None:
                etr_skips.append(skip)
        if need_hwo:
            day_labels = daily_compressed_hwo_labels_from_trips(trips)
            if need_sa:
                sa_users[uid] = UserSaHwo(
                    user_id=uid,
                    day_sequences=tuple(
                        (day, tuple(compressed)) for day, compressed in day_labels
                    ),
                )
            if need_fa:
                fa_users[uid] = UserFa(
                    user_id=uid,
                    day_patterns=tuple(daily_fa_patterns_from_compressed(day_labels)),
                )
    return TripPatternBundle(
        etr_users=etr_users,
        etr_skips=etr_skips,
        etr_details=etr_details,
        fa_users=fa_users,
        sa_users=sa_users,
    )


def load_fa(
    path: Path,
    *,
    local_tz: Any,
    max_users: Optional[int] = None,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    role: str = "imn",
) -> Dict[Any, UserFa]:
    users: Dict[Any, UserFa] = {}
    for obj in load_filtered_imn_objects(
        path,
        role=role,
        cohort_user_ids=cohort_user_ids,
        max_users=max_users,
    ):
        u = user_fa_from_imn_object(obj, local_tz=local_tz)
        users[u.user_id] = u
    return users


def fa_pattern_counter(users: Iterable[UserFa]) -> Counter[FaPattern]:
    c: Counter[FaPattern] = Counter()
    for u in users:
        c.update(u.pattern_counter())
    return c


def jsd_fa_counters(
    method_counter: Counter[FaPattern],
    real_counter: Counter[FaPattern],
) -> float:
    keys = sorted(set(method_counter.keys()) | set(real_counter.keys()))
    if not keys:
        return float("nan")
    a = np.asarray([float(method_counter.get(k, 0)) for k in keys], dtype=float)
    b = np.asarray([float(real_counter.get(k, 0)) for k in keys], dtype=float)
    if a.sum() <= 0 or b.sum() <= 0:
        return float("nan")
    p = a / a.sum()
    q = b / b.sum()
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(
        0.5
        * (
            np.sum(p * np.log((p + eps) / (m + eps)))
            + np.sum(q * np.log((q + eps) / (m + eps)))
        )
    )


def fa_counter_to_serializable(counter: Counter[FaPattern]) -> List[Dict[str, Any]]:
    total = float(sum(counter.values()))
    return [
        {
            "pattern": fa_pattern_to_string(pat),
            "day_count": int(n),
            "probability": (float(n) / total) if total > 0 else float("nan"),
        }
        for pat, n in counter.most_common()
    ]


def fa_users_frame(users: Dict[Any, UserFa]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for u in users.values():
        if u.n_days <= 0:
            rows.append(
                {
                    "user_id": u.user_id,
                    "n_days": 0,
                    "mean_home_count": float("nan"),
                    "mean_work_count": float("nan"),
                    "mean_other_count": float("nan"),
                    "mean_total_visits": float("nan"),
                }
            )
            continue
        homes = [p[0] for _, p in u.day_patterns]
        works = [p[1] for _, p in u.day_patterns]
        others = [p[2] for _, p in u.day_patterns]
        totals = [h + w + o for h, w, o in zip(homes, works, others)]
        rows.append(
            {
                "user_id": u.user_id,
                "n_days": int(u.n_days),
                "mean_home_count": float(np.mean(homes)),
                "mean_work_count": float(np.mean(works)),
                "mean_other_count": float(np.mean(others)),
                "mean_total_visits": float(np.mean(totals)),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "n_days",
            "mean_home_count",
            "mean_work_count",
            "mean_other_count",
            "mean_total_visits",
        ],
    )


def fa_days_frame(users: Dict[Any, UserFa]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for u in users.values():
        for day, (h, w, o) in u.day_patterns:
            rows.append(
                {
                    "user_id": u.user_id,
                    "day": day,
                    "home_count": int(h),
                    "work_count": int(w),
                    "other_count": int(o),
                    "pattern": fa_pattern_to_string((h, w, o)),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["user_id", "day", "home_count", "work_count", "other_count", "pattern"],
    )


def build_fa_detail_tables(
    users_by_method: Dict[str, Dict[Any, UserFa]],
    counters: Dict[str, Counter[FaPattern]],
) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for method, users in users_by_method.items():
        out[f"pattern_details/FA_days_{method}.csv"] = fa_days_frame(users)
        out[f"distributions/FA_{method}.csv"] = pd.DataFrame(
            fa_counter_to_serializable(counters[method]),
            columns=["pattern", "day_count", "probability"],
        )
    return out
