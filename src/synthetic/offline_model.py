"""
Source-side offline model builder (paper Offline II + III).

Builds labeled IMNs, date-free timelines, per-user duration and transition
distributions, and a pooled population transition model. Reuses the production
enrich / stay / timeline functions without changing their behavior.

Offline I (IMN + trip extraction) is handled upstream (notebook 00).
"""

from __future__ import annotations

import gzip
import json
import os
import random
import shutil
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.config.cities import CITY_CONFIGS
from src.io.data import read_poi_data
from src.io.imn_loading import read_imn
from src.spatial.resources import resolve_city_timezone
from src.synthetic.enrich import enrich_imn_with_poi
from src.synthetic.stays import Stay, extract_stays_by_day, read_stays_from_trips
from src.synthetic.timelines import (
    build_population_duration_probs,
    build_population_transition_probs,
    build_stay_distributions,
)

PathLike = Union[str, Path]

LABELED_IMNS_FILENAME = "labeled_imns.json.gz"
TIMELINES_FILENAME = "timelines.json.gz"
# Legacy alias: former daily_stays.json.gz renamed to date-free timelines.
DAILY_STAYS_FILENAME = TIMELINES_FILENAME
TIMELINES_SCHEMA_VERSION = 2
USER_DURATION_FILENAME = "user_duration_distributions.json"
USER_TRANSITION_FILENAME = "user_transition_distributions.json"
POPULATION_TRANSITION_FILENAME = "population_transition_distribution.json"
POPULATION_DURATION_FILENAME = "population_duration_distribution.json"
METADATA_FILENAME = "metadata.json"


def _as_path(path: PathLike) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _publish_offline_dir(staging_dir: Path, out_dir: Path) -> None:
    """Atomically replace ``out_dir`` with a fully-written ``staging_dir``.

    Failed builds leave any previous ``out_dir`` untouched and remove staging.
    """
    out_dir = _as_path(out_dir)
    staging_dir = _as_path(staging_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    backup: Optional[Path] = None
    if out_dir.exists():
        backup = out_dir.with_name(f".{out_dir.name}.bak.{os.getpid()}")
        if backup.exists():
            shutil.rmtree(backup)
        out_dir.rename(backup)
    try:
        staging_dir.rename(out_dir)
    except Exception:
        if backup is not None and backup.exists() and not out_dir.exists():
            backup.rename(out_dir)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _summarize_invalid_stays(
    invalid_stays: Sequence[Mapping[str, Any]],
    *,
    sample_limit: int = 50,
) -> Dict[str, Any]:
    by_reason: Dict[str, int] = {}
    users: set[str] = set()
    for rec in invalid_stays:
        reason = str(rec.get("reason", "unknown"))
        by_reason[reason] = by_reason.get(reason, 0) + 1
        if "uid" in rec:
            users.add(str(rec["uid"]))
    return {
        "n_invalid_stays": len(invalid_stays),
        "n_users_with_invalid_stays": len(users),
        "by_reason": dict(sorted(by_reason.items())),
        "sample": list(invalid_stays[:sample_limit]),
    }


def resolve_timezone(area_name: str, timezone_name: Optional[str] = None):
    """Resolve a pytz timezone from an explicit name or CITY_CONFIGS[area_name]."""
    if timezone_name:
        import pytz

        return pytz.timezone(timezone_name)
    if area_name in CITY_CONFIGS:
        return resolve_city_timezone(area_name)
    raise ValueError(
        f"No timezone for area_name={area_name!r}. "
        "Pass --timezone / timezone=, or add the area to CITY_CONFIGS."
    )


def _hist_to_json(hist_bins: Tuple[np.ndarray, np.ndarray]) -> Dict[str, List[float]]:
    hist, bins = hist_bins
    return {"hist": [int(x) for x in hist.tolist()], "bins": [float(x) for x in bins.tolist()]}


def _duration_probs_to_json(duration_probs: Mapping[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Dict]:
    return {str(act): _hist_to_json(hb) for act, hb in duration_probs.items()}


def _transition_probs_to_json(transition_probs: Mapping[str, Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    return {
        str(src): {str(dst): float(p) for dst, p in dsts.items()}
        for src, dsts in transition_probs.items()
    }


def local_midnight_timestamp(day: date, tz: Any) -> int:
    """Unix timestamp of local midnight for ``day`` in ``tz``.

    Fails clearly if midnight itself is ambiguous/nonexistent (should not happen
    for standard zone midnights).
    """
    return civil_tod_to_unix_timestamp(day, 0, tz)


def _localize_naive(naive: datetime, tz: Any) -> datetime:
    """Localize a naive datetime; never guess DST — fail on ambiguous/nonexistent."""
    if hasattr(tz, "localize"):
        try:
            return tz.localize(naive, is_dst=None)
        except Exception as exc:  # pytz AmbiguousTimeError / NonExistentTimeError
            name = type(exc).__name__
            if name in ("AmbiguousTimeError", "NonExistentTimeError"):
                raise ValueError(
                    f"Cannot localize {naive.isoformat()} in {tz}: {name}. "
                    "Date-free timelines store civil local times and refuse to "
                    "silently shift across DST gaps/folds."
                ) from exc
            raise
    aware = naive.replace(tzinfo=tz)
    return aware


def civil_tod_to_unix_timestamp(day: date, tod_s: int, tz: Any) -> int:
    """Map civil seconds-from-local-midnight on ``day`` to a Unix timestamp.

    ``tod_s == 86400`` means exact next local midnight (end-of-day boundary).
    Ambiguous or nonexistent civil times raise ``ValueError`` (no silent shift).
    """
    tod_s = int(tod_s)
    if tod_s < 0 or tod_s > 86400:
        raise ValueError(f"civil tod_s must be in [0, 86400], got {tod_s}")
    if tod_s == 86400:
        from datetime import timedelta as _td

        day = day + _td(days=1)
        tod_s = 0

    h, rem = divmod(tod_s, 3600)
    m, sec = divmod(rem, 60)
    naive = datetime(day.year, day.month, day.day, h, m, sec)
    return int(_localize_naive(naive, tz).timestamp())


def unix_to_civil_tod_s(ts: int, day: date, tz: Any) -> int:
    """Civil seconds-from-midnight for ``ts`` on local ``day``.

    Exact next-midnight end boundaries are stored as 86400.
    """
    from datetime import timedelta

    dt = datetime.fromtimestamp(int(ts), tz)
    if dt.date() == day:
        return int(dt.hour * 3600 + dt.minute * 60 + dt.second)
    if (
        dt.date() == day + timedelta(days=1)
        and dt.hour == 0
        and dt.minute == 0
        and dt.second == 0
        and dt.microsecond == 0
    ):
        return 86400
    raise ValueError(
        f"timestamp {ts} localizes to {dt.isoformat()} which is not on local day "
        f"{day.isoformat()} (and is not that day's end midnight)"
    )


def shared_day_zero(stays_by_day_list: Sequence[Mapping[date, Sequence[Stay]]]) -> date:
    """Earliest local calendar day across all provided user stay maps.

    Used only while building date-free offsets; the absolute date is not saved.
    """
    days: List[date] = []
    for stays_by_day in stays_by_day_list:
        days.extend(stays_by_day.keys())
    if not days:
        raise ValueError("Cannot compute day-zero: no stay days present")
    return min(days)


def resolve_timeline_day_zero(
    stays_by_day_list: Sequence[Mapping[date, Sequence[Stay]]],
    timeline_day_zero: Optional[date] = None,
) -> date:
    """Choose the in-memory day-zero for offsets (never persisted).

    Default: earliest observed local day among users with timelines.
    If ``timeline_day_zero`` is provided (e.g. Exp3 target evaluation start),
    offsets are measured from that anchor so leading gaps before the first
    observation are preserved. The absolute date is not written to artifacts.

    Exp3 callers must pass the target city's evaluation start and build stays
    via ``read_stays_from_trips(..., tz=...)`` so the artificial first-origin
    pad cannot create a stay day before that anchor.
    """
    earliest = shared_day_zero(stays_by_day_list)
    if timeline_day_zero is None:
        return earliest
    if timeline_day_zero > earliest:
        raise ValueError(
            f"timeline_day_zero={timeline_day_zero.isoformat()} is after the "
            f"earliest observed day {earliest.isoformat()}; offsets would be "
            "negative. Remapped trip endpoints must not precede the target "
            "evaluation start; if only the artificial first-origin pad would "
            "cross midnight, pass tz= into read_stays_from_trips so that pad "
            "is clipped to local midnight of the first trip day."
        )
    return timeline_day_zero


def stays_by_day_to_date_free(
    stays_by_day: Mapping[date, Sequence[Stay]],
    day_zero: date,
    tz: Any,
) -> List[Dict[str, Any]]:
    """Serialize stays as day_offset + civil local seconds-from-midnight.

    Calendar gaps are preserved because day_offset uses full calendar deltas
    from ``day_zero`` (missing days simply have no entry). ``start_s``/``end_s``
    are civil wall-clock seconds (not raw Unix deltas), so DST transitions do
    not silently shift local times when rebasing onto a new calendar.
    """
    days_out: List[Dict[str, Any]] = []
    for day in sorted(stays_by_day.keys()):
        if day < day_zero:
            raise ValueError(
                f"Stay day {day.isoformat()} is before day_zero "
                f"{day_zero.isoformat()}"
            )
        stay_rows: List[Dict[str, Any]] = []
        for s in stays_by_day[day]:
            if s.start_time is None or s.end_time is None:
                raise ValueError(
                    f"Stay on {day} missing start/end time "
                    f"(loc={s.location_id!r}, act={s.activity_label!r})"
                )
            start_s = unix_to_civil_tod_s(int(s.start_time), day, tz)
            end_s = unix_to_civil_tod_s(int(s.end_time), day, tz)
            if end_s < start_s:
                raise ValueError(
                    f"Stay on {day} has civil end_s < start_s "
                    f"(loc={s.location_id!r}, start_s={start_s}, end_s={end_s})"
                )
            stay_rows.append(
                {
                    "location_id": s.location_id,
                    "activity_label": str(s.activity_label),
                    "start_s": start_s,
                    "end_s": end_s,
                    "duration_s": end_s - start_s,
                }
            )
        days_out.append(
            {
                "day_offset": int((day - day_zero).days),
                "stays": stay_rows,
            }
        )
    return days_out


def timeline_record(
    uid: Any,
    stays_by_day: Mapping[date, Sequence[Stay]],
    day_zero: date,
    tz: Any,
) -> Dict[str, Any]:
    return {
        "uid": uid,
        "days": stays_by_day_to_date_free(stays_by_day, day_zero, tz),
    }


def parse_start_date(start_date: Union[str, date]) -> date:
    """Parse required online ``start_date`` (YYYY-MM-DD or ``datetime.date``)."""
    if isinstance(start_date, date) and not isinstance(start_date, datetime):
        return start_date
    raw = str(start_date).strip()
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"start_date must be YYYY-MM-DD, got {start_date!r}"
        ) from exc


def materialize_stays_by_day(
    days: Sequence[Mapping[str, Any]],
    start_date: Union[str, date],
    tz: Any,
) -> Dict[date, List[Stay]]:
    """Map date-free day offsets onto calendar dates using ``start_date`` + tz.

    ``start_date`` is the output calendar date for offline day_offset 0.
    Gaps between offsets are preserved (offset 0 and 3 → three calendar days apart).
    ``start_s``/``end_s`` are civil local seconds-from-midnight; they are localized
    onto the target day and refuse ambiguous/nonexistent DST civil times rather
    than silently shifting wall-clock times.
    """
    origin = parse_start_date(start_date)
    stays_by_day: Dict[date, List[Stay]] = {}
    for day in days:
        offset = int(day["day_offset"])
        cal_day = origin + timedelta(days=offset)
        day_stays: List[Stay] = []
        for s in day["stays"]:
            start_ts = civil_tod_to_unix_timestamp(cal_day, int(s["start_s"]), tz)
            end_ts = civil_tod_to_unix_timestamp(cal_day, int(s["end_s"]), tz)
            if end_ts < start_ts:
                raise ValueError(
                    f"Materialized stay on {cal_day.isoformat()} has end < start "
                    f"(civil start_s={s['start_s']}, end_s={s['end_s']})"
                )
            day_stays.append(
                Stay(
                    s["location_id"],
                    str(s["activity_label"]),
                    start_ts,
                    end_ts,
                )
            )
        stays_by_day[cal_day] = day_stays
    if not stays_by_day:
        raise ValueError("materialize_stays_by_day produced an empty stay map")
    return stays_by_day


def stay_to_dict(stay: Stay) -> Dict[str, Any]:
    """Legacy absolute stay dict (tests / debug); not written to timelines."""
    return {
        "location_id": stay.location_id,
        "activity_label": stay.activity_label,
        "start_time": stay.start_time,
        "end_time": stay.end_time,
        "duration": stay.duration,
    }


def stays_by_day_to_dict(stays_by_day: Mapping[Any, Sequence[Stay]]) -> Dict[str, List[Dict[str, Any]]]:
    """Legacy date-keyed stay serialization (not used for offline artifacts)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for day, stays in stays_by_day.items():
        out[str(day)] = [stay_to_dict(s) for s in stays]
    return out


def labeled_imn_record(uid: Any, enriched: Mapping[str, Any]) -> Dict[str, Any]:
    """Serialize an enriched IMN with materialized activity_label fields."""
    locations = {}
    for loc_id, loc in enriched["locations"].items():
        if "activity_label" not in loc:
            raise ValueError(f"uid={uid!r} location {loc_id!r} missing activity_label")
        locations[str(loc_id)] = {
            "coordinates": list(loc["coordinates"]),
            "frequency": float(loc["frequency"]),
            "activity_label": str(loc["activity_label"]),
        }
    return {
        "uid": uid,
        "locations": locations,
        "trips": [
            [str(frm), str(to), int(st), int(et)]
            for frm, to, st, et in enriched["trips"]
        ],
        "home": str(enriched["home"]),
        "work": str(enriched["work"]),
    }


def _write_jsonl_gz(records: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def select_user_ids(
    shared_uids: Sequence[Any],
    max_users: Optional[int] = None,
    seed: int = 42,
) -> List[Any]:
    uids = sorted(shared_uids)
    if max_users is None:
        return uids
    if max_users <= 0:
        raise ValueError(f"max_users must be positive, got {max_users}")
    if max_users > len(uids):
        raise ValueError(
            f"Requested max_users={max_users}, but only {len(uids)} shared users are available"
        )
    rng = random.Random(seed)
    return rng.sample(uids, max_users)


def build_offline_source_model(
    imn_file: PathLike,
    poi_file: PathLike,
    output_dir: PathLike,
    area_name: str,
    *,
    timezone_name: Optional[str] = None,
    max_users: Optional[int] = None,
    seed: int = 42,
    timeline_day_zero: Optional[Union[str, date]] = None,
) -> Dict[str, Any]:
    """
    Run offline II/III for a source area and write durable artifacts.

    Writes under ``{output_dir}/{area_name}/``:
      labeled_imns.json.gz
      timelines.json.gz   (date-free day_offset + civil local seconds-from-midnight)
      user_duration_distributions.json
      user_transition_distributions.json
      population_transition_distribution.json
      population_duration_distribution.json
      metadata.json
    """
    imn_path = _as_path(imn_file)
    poi_path = _as_path(poi_file)
    area = str(area_name).strip()
    if not area:
        raise ValueError("area_name must be a non-empty string")
    if not imn_path.is_file():
        raise FileNotFoundError(f"IMN file not found: {imn_path}")
    if not poi_path.is_file():
        raise FileNotFoundError(f"POI file not found: {poi_path}")

    t_wall0 = time.perf_counter()

    tz = resolve_timezone(area, timezone_name)
    day_zero_anchor: Optional[date] = None
    if timeline_day_zero is not None:
        if isinstance(timeline_day_zero, date) and not isinstance(
            timeline_day_zero, datetime
        ):
            day_zero_anchor = timeline_day_zero
        else:
            try:
                day_zero_anchor = date.fromisoformat(str(timeline_day_zero).strip())
            except ValueError as exc:
                raise ValueError(
                    f"timeline_day_zero must be YYYY-MM-DD or date, got "
                    f"{timeline_day_zero!r}"
                ) from exc
    out_dir = _as_path(output_dir) / area
    # Do not mkdir out_dir yet: only publish a fully written staging dir so a
    # failed build cannot leave an empty/partial city folder.

    print(f"Loading IMNs from {imn_path}...")
    t0 = time.perf_counter()
    imns_all = read_imn(str(imn_path))
    load_imn_s = time.perf_counter() - t0

    print(f"Loading POI+activity labels from {poi_path}...")
    t0 = time.perf_counter()
    pois_all = read_poi_data(str(poi_path))
    load_poi_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    imn_uids = set(imns_all)
    poi_uids = set(pois_all)
    if imn_uids != poi_uids:
        only_imn = sorted(imn_uids - poi_uids, key=lambda x: str(x))[:20]
        only_poi = sorted(poi_uids - imn_uids, key=lambda x: str(x))[:20]
        raise ValueError(
            f"IMN/POI user ID sets must match exactly "
            f"(imn={len(imn_uids)}, poi={len(poi_uids)}, "
            f"only_imn_sample={only_imn}, only_poi_sample={only_poi}). "
            "Rebuild POI with add_poi_to_imns.py on the same IMN file."
        )
    shared = sorted(imn_uids, key=lambda x: str(x))
    selected = select_user_ids(shared, max_users=max_users, seed=seed)
    validate_and_select_users_s = time.perf_counter() - t0
    print(
        f"Users: imn={len(imns_all)}, poi={len(pois_all)}, "
        f"matched={len(shared)}, selected={len(selected)}"
    )

    labeled_records: List[Dict[str, Any]] = []
    # Temporary dated stay maps; converted to date-free timelines after day-zero.
    dated_stays_by_uid: Dict[Any, Dict[date, List[Stay]]] = {}
    user_duration: Dict[str, Dict] = {}
    user_transition: Dict[str, Dict] = {}
    stays_for_population: List[Dict] = []
    activity_labels: set[str] = set()
    skipped: List[Dict[str, Any]] = []
    invalid_stays: List[Dict[str, Any]] = []

    enrich_and_label_s = 0.0
    stay_extraction_s = 0.0
    user_distribution_models_s = 0.0
    t_loop0 = time.perf_counter()
    for uid in selected:
        imn = imns_all[uid]
        poi_info = pois_all[uid]
        # Label / POI validation errors must propagate (no silent skip).
        t0 = time.perf_counter()
        enriched = enrich_imn_with_poi(imn, poi_info)
        for loc_id, loc in enriched["locations"].items():
            expected = str(poi_info["activity_label"][str(loc_id)])
            got = str(loc["activity_label"])
            if got != expected:
                raise RuntimeError(
                    f"uid={uid!r} loc={loc_id!r}: labeled IMN activity_label="
                    f"{got!r} != POI activity_label={expected!r}"
                )
            activity_labels.add(got)
        enrich_and_label_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        user_invalid: List[Dict[str, Any]] = []
        stays = read_stays_from_trips(
            enriched["trips"],
            enriched["locations"],
            invalid_stays=user_invalid,
            # Clip the artificial 1h first-origin pad to local midnight so it
            # cannot invent a stay day before an explicit timeline_day_zero
            # (Exp3 target evaluation start).
            tz=tz,
        )
        stays_by_day = extract_stays_by_day(
            stays, tz, invalid_stays=user_invalid
        )
        for rec in user_invalid:
            invalid_stays.append({"uid": uid, **rec})
        stay_extraction_s += time.perf_counter() - t0
        if not stays_by_day:
            skipped.append({"uid": uid, "reason": "no stays after day grouping"})
            continue

        t0 = time.perf_counter()
        duration_probs, transition_probs, _trip_duration_probs = build_stay_distributions(
            stays_by_day,
            include_trip_durations=False,
        )
        if not duration_probs and not transition_probs:
            user_distribution_models_s += time.perf_counter() - t0
            skipped.append({"uid": uid, "reason": "empty duration/transition models"})
            continue

        uid_key = str(uid)
        labeled_records.append(labeled_imn_record(uid, enriched))
        dated_stays_by_uid[uid] = stays_by_day
        user_duration[uid_key] = _duration_probs_to_json(duration_probs)
        user_transition[uid_key] = _transition_probs_to_json(transition_probs)
        stays_for_population.append(stays_by_day)
        user_distribution_models_s += time.perf_counter() - t0
    user_loop_total_s = time.perf_counter() - t_loop0

    if not labeled_records:
        raise RuntimeError("No users were successfully labeled")
    if not stays_for_population:
        raise RuntimeError("No users produced usable timelines/stays")

    t0 = time.perf_counter()
    population_transitions = build_population_transition_probs(stays_for_population)
    population_durations = build_population_duration_probs(stays_for_population)
    if not population_transitions:
        raise RuntimeError(
            "population_transition_distribution is empty after pooling source users"
        )
    if not population_durations:
        raise RuntimeError(
            "population_duration_distribution is empty after pooling source users"
        )
    population_models_s = time.perf_counter() - t0

    # Date-free timelines: day-zero is earliest observed day by default, or an
    # explicit in-memory anchor (e.g. Exp3 target evaluation start) so leading
    # gaps before the first observation are preserved. Absolute day-zero is
    # intentionally not persisted in the artifact or metadata.
    day_zero = resolve_timeline_day_zero(
        list(dated_stays_by_uid.values()),
        timeline_day_zero=day_zero_anchor,
    )
    timeline_records: List[Dict[str, Any]] = [
        timeline_record(uid, stays_by_day, day_zero, tz)
        for uid, stays_by_day in dated_stays_by_uid.items()
    ]
    invalid_stay_summary = _summarize_invalid_stays(invalid_stays)

    staging_dir = _as_path(output_dir) / f".tmp_{area}_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    labeled_path = staging_dir / LABELED_IMNS_FILENAME
    timelines_path = staging_dir / TIMELINES_FILENAME
    duration_path = staging_dir / USER_DURATION_FILENAME
    transition_path = staging_dir / USER_TRANSITION_FILENAME
    population_path = staging_dir / POPULATION_TRANSITION_FILENAME
    population_duration_path = staging_dir / POPULATION_DURATION_FILENAME
    meta_path = staging_dir / METADATA_FILENAME

    print(f"Writing offline artifacts to staging {staging_dir}...")
    t0 = time.perf_counter()
    try:
        _write_jsonl_gz(labeled_records, labeled_path)
        _write_jsonl_gz(timeline_records, timelines_path)
        _write_json(user_duration, duration_path)
        _write_json(user_transition, transition_path)
        _write_json(_transition_probs_to_json(population_transitions), population_path)
        _write_json(_duration_probs_to_json(population_durations), population_duration_path)
        if not population_duration_path.is_file():
            raise RuntimeError(
                f"Failed to write required offline artifact: {population_duration_path}"
            )
        write_artifacts_s = time.perf_counter() - t0

        total_wall_s = time.perf_counter() - t_wall0
        n_imn_users = len(imns_all)
        n_poi_users = len(pois_all)
        n_selected_users = len(selected)
        n_labeled_imns = len(labeled_records)
        n_users_with_timelines = len(timeline_records)
        n_skipped_users = len(skipped)

        metadata = {
            "area_name": area,
            "timezone": str(getattr(tz, "zone", tz)),
            "imn_file": str(imn_path),
            "poi_file": str(poi_path),
            "n_imn_users": n_imn_users,
            "n_poi_users": n_poi_users,
            "n_shared_users": len(shared),
            "n_selected_users": n_selected_users,
            "n_labeled_imns": n_labeled_imns,
            "n_users_with_timelines": n_users_with_timelines,
            "n_skipped_users": n_skipped_users,
            "skipped_users": skipped[:50],
            "invalid_stays": invalid_stay_summary,
            "activity_labels": sorted(activity_labels),
            "seed": int(seed),
            "max_users": max_users,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "timing_s": {
                "total_wall_s": total_wall_s,
                "load_imn_s": load_imn_s,
                "load_poi_s": load_poi_s,
                "validate_and_select_users_s": validate_and_select_users_s,
                "user_loop_total_s": user_loop_total_s,
                "enrich_and_label_s": enrich_and_label_s,
                "stay_extraction_s": stay_extraction_s,
                "user_distribution_models_s": user_distribution_models_s,
                "population_models_s": population_models_s,
                "write_artifacts_s": write_artifacts_s,
                "n_imn_users": n_imn_users,
                "n_poi_users": n_poi_users,
                "n_selected_users": n_selected_users,
                "n_labeled_imns": n_labeled_imns,
                "n_users_with_timelines": n_users_with_timelines,
                "n_skipped_users": n_skipped_users,
            },
            "timelines_schema_version": TIMELINES_SCHEMA_VERSION,
            "artifacts": {
                "labeled_imns": LABELED_IMNS_FILENAME,
                "timelines": TIMELINES_FILENAME,
                "user_duration_distributions": USER_DURATION_FILENAME,
                "user_transition_distributions": USER_TRANSITION_FILENAME,
                "population_transition_distribution": POPULATION_TRANSITION_FILENAME,
                "population_duration_distribution": POPULATION_DURATION_FILENAME,
            },
            "behavior_notes": {
                "source_temporal_models": (
                    "Offline artifacts built once from the prepared source-user pool: "
                    "per-user duration/transition distributions and population-level "
                    "duration/transition distributions. Online generation loads these "
                    "files and must not recompute them."
                ),
                "duration_and_transition_models": (
                    "per-user offline artifacts (user_duration_distributions.json, "
                    "user_transition_distributions.json)"
                ),
                "population_transitions": (
                    "offline artifact population_transition_distribution.json; "
                    "pooled once across users with timelines in this source pool"
                ),
                "population_durations": (
                    "offline artifact population_duration_distribution.json; "
                    "pooled 20-bin duration histograms once across users with timelines "
                    "(same final-stay exclusion as per-user models)"
                ),
                "duration_histograms": (
                    "20-bin raw count histograms from build_stay_distributions; "
                    "final stay of each day is excluded (range(len(day_stays)-1)), "
                    "matching production timeline code"
                ),
                "trip_duration_distributions": (
                    "not saved; production defaults include_trip_durations=False "
                    "and paper notes they are not sampled during synthesis"
                ),
                "invalid_stays": (
                    "Stays with non-positive duration (typically from overlapping or "
                    "arrival-disordered consecutive trips) are dropped in "
                    "read_stays_from_trips / extract_stays_by_day before duration/"
                    "transition models and timeline serialization. Counts and a sample "
                    "with trip indices are recorded in metadata.invalid_stays."
                ),
                "labeled_imns": (
                    "materialized IMNs with locations[].activity_label copied from "
                    "POI activity_label (home/work validated; no vector recompute). "
                    "Original trip timestamps remain in this file for structure; "
                    "online temporal scheduling must not use them."
                ),
                "timelines": (
                    "date-free artifact timelines.json.gz (schema version "
                    + str(TIMELINES_SCHEMA_VERSION)
                    + "): per user, days keyed by integer day_offset from an in-memory "
                    "day-zero (default: earliest observed local day among selected users; "
                    "Exp3 passes the target city's evaluation start so leading gaps "
                    "before the first observation are preserved). Stays use "
                    "start_s/end_s/duration_s as civil local seconds-from-midnight "
                    "(wall clock; not raw Unix deltas). Absolute day-zero date and Unix "
                    "timestamps are not stored. Calendar gaps are preserved as offset "
                    "deltas. Online maps offset 0 to the target evaluation start_date."
                ),
                "poi_uid_policy": "IMN and POI user ID sets must match exactly",
                "randomness_r": (
                    "online temporal synthesis: with prob 1-r keep original activity/"
                    "blend toward population duration; with prob r sample population "
                    "transitions/durations (per-activity fallback to user models only "
                    "when that activity is absent from the loaded population artifact)"
                ),
            },
        }
        _write_json(metadata, meta_path)
        _publish_offline_dir(staging_dir, out_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    labeled_path = out_dir / LABELED_IMNS_FILENAME
    timelines_path = out_dir / TIMELINES_FILENAME
    duration_path = out_dir / USER_DURATION_FILENAME
    transition_path = out_dir / USER_TRANSITION_FILENAME
    population_path = out_dir / POPULATION_TRANSITION_FILENAME
    population_duration_path = out_dir / POPULATION_DURATION_FILENAME
    meta_path = out_dir / METADATA_FILENAME

    print(
        f"✓ labeled={len(labeled_records)}, timelines={len(timeline_records)}, "
        f"population_from_acts={len(population_transitions)}, "
        f"population_duration_acts={len(population_durations)}, skipped={len(skipped)}, "
        f"invalid_stays={invalid_stay_summary['n_invalid_stays']} "
        f"(users={invalid_stay_summary['n_users_with_invalid_stays']})"
    )
    return {
        "output_dir": out_dir,
        "metadata": metadata,
        "labeled_imns_path": labeled_path,
        "timelines_path": timelines_path,
        "user_duration_path": duration_path,
        "user_transition_path": transition_path,
        "population_transition_path": population_path,
        "population_duration_path": population_duration_path,
        "metadata_path": meta_path,
    }


def load_offline_metadata(model_dir: PathLike) -> Dict[str, Any]:
    path = _as_path(model_dir) / METADATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing offline model metadata: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
