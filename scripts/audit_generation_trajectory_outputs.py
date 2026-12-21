#!/usr/bin/env python3
"""Read-only audit of generation-run trajectory CSVs (Exp1/Exp2/Exp3).

Checks provenance, per-user CSV presence/columns/finite values, day_date
values against the offsets actually materialized for that job, and
selected/generated/failed counts.

Exp1/Exp2 map each user's source offline ``day_offset`` values onto the
configured online start date. Exp3 uses the mix generation horizon and each
user's retained rebased offline timeline offsets. Neither check uses the
target city's evaluation period as the allowed generated span.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys

import gzip
import yaml
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.config.evaluation_calendars import INTENDED_EVALUATION_PERIODS  # noqa: E402
from src.synthetic.exp3_relative_calendar import (  # noqa: E402
    MIX_POLICIES,
    generation_horizon_for_mix,
    load_retained_timeline_offsets,
    retained_output_days,
)

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "trajectory_id",
    "lat",
    "lon",
    "time",
    "day_date",
)

TRAJ_NAME_RE = re.compile(r"^user_(.+)_(.+)_trajectory\.csv$")

EXP1_CITIES = ("milan", "zurich", "shenzhen")
EXP2_PAIRS = tuple(
    (s, t) for s in EXP1_CITIES for t in EXP1_CITIES if s != t
)


@dataclass(frozen=True)
class JobSpec:
    experiment: str  # exp1 | exp2 | exp3
    job_id: str
    rel_dir: Path
    target_city: str
    source_key: Optional[str] = None
    mix_id: Optional[str] = None


def _cohort_cities(config: Optional[Dict[str, Any]]) -> Tuple[str, ...]:
    if not config:
        return EXP1_CITIES
    effective = config.get("cohort_keys_runnable_effective")
    if isinstance(effective, list) and effective:
        return tuple(str(city) for city in effective)
    wanted = list((config.get("cohort") or {}).get("dataset_keys") or [])
    datasets = config.get("datasets") or {}
    cities = []
    for key in wanted:
        entry = datasets.get(key) if isinstance(datasets, dict) else None
        if isinstance(entry, dict) and not entry.get("enabled", True):
            continue
        cities.append(str(key))
    return tuple(cities) or EXP1_CITIES


def expected_jobs(config: Optional[Dict[str, Any]] = None) -> List[JobSpec]:
    cities = _cohort_cities(config)
    exp1_on = True if config is None else bool((config.get("experiment_1_local") or {}).get("enabled", False))
    exp2_on = True if config is None else bool((config.get("experiment_2_remote") or {}).get("enabled", False))
    exp3_on = True if config is None else bool((config.get("experiment_3_multi_source") or {}).get("enabled", False))
    jobs: List[JobSpec] = []
    if exp1_on:
        for city in cities:
            jobs.append(
                JobSpec(
                    experiment="exp1",
                    job_id=f"exp1_{city}__{city}",
                    rel_dir=Path("exp1_local_mobility") / city,
                    target_city=city,
                    source_key=city,
                )
            )
    if exp2_on:
        for src in cities:
            for tgt in cities:
                if src == tgt:
                    continue
                jobs.append(
                    JobSpec(
                        experiment="exp2",
                        job_id=f"exp2_{src}__{tgt}",
                        rel_dir=Path("exp2_remote_mobility") / f"{src}__{tgt}",
                        target_city=tgt,
                        source_key=src,
                    )
                )
    if exp3_on:
        mixes = ((config or {}).get("experiment_3_multi_source") or {}).get("mixes")
        mix_ids = (
            [str(mix.get("id")) for mix in mixes if isinstance(mix, dict) and mix.get("id")]
            if isinstance(mixes, list) and mixes
            else list(MIX_POLICIES)
        )
        for mix_id in mix_ids:
            policy = MIX_POLICIES.get(mix_id)
            if policy is None:
                continue
            jobs.append(
                JobSpec(
                    experiment="exp3",
                    job_id=f"exp3_{mix_id}__{policy.target_city}",
                    rel_dir=Path("exp3_multi_source") / mix_id,
                    target_city=policy.target_city,
                    source_key=None,
                    mix_id=mix_id,
                )
            )
    return jobs


def relcal_horizon(
    mix_id: str,
    mix_dir: Optional[Path] = None,
) -> Tuple[date, date, Tuple[str, str], str]:
    """Exp3 generation horizon plus sources and target."""
    policy = MIX_POLICIES[mix_id]
    lo, hi = generation_horizon_for_mix(mix_id, mix_dir)
    return lo, hi, policy.source_keys, policy.target_city


def job_calendar(
    spec: JobSpec,
    mix_dir: Optional[Path] = None,
    *,
    online_start: Optional[date] = None,
    horizon_hi: Optional[date] = None,
) -> Tuple[str, date, date]:
    """Return (plan_kind, lo, hi) for day_date checks on this job.

    Exp1/Exp2 use the configured online start date and the span implied by
    the source timeline offsets materialized for that job. Exp3 uses the mix
    generation horizon recorded for that run.
    """
    if spec.experiment == "exp3":
        assert spec.mix_id is not None
        lo, hi, _sources, _tgt = relcal_horizon(spec.mix_id, mix_dir)
        return "relcal_generation_horizon", lo, hi
    if online_start is None or horizon_hi is None:
        raise ValueError(
            f"{spec.job_id}: Exp1/Exp2 calendar requires the configured online "
            "start date and the source timeline offset span"
        )
    if horizon_hi < online_start:
        raise ValueError(
            f"{spec.job_id}: source timeline span ends before online start "
            f"{online_start.isoformat()}"
        )
    return "source_timeline_offsets_on_online_start", online_start, horizon_hi


def _parse_iso_date(raw: Any) -> Optional[date]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return date.fromisoformat(text[:10])


def configured_online_start_date(
    spec: JobSpec,
    *,
    meta: Dict[str, Any],
    job_meta: Dict[str, Any],
    config: Optional[Dict[str, Any]],
) -> date:
    """Online start date actually configured for an Exp1/Exp2 job.

    Prefer the date recorded by online generation, then the runner job record,
    then ``datasets[target].start_date``. The target evaluation period is not
    consulted.
    """
    for payload in (meta, job_meta):
        parsed = _parse_iso_date(payload.get("start_date") or payload.get("online_start_date"))
        if parsed is not None:
            return parsed
    if config:
        entry = (config.get("datasets") or {}).get(str(spec.target_city)) or {}
        if isinstance(entry, dict):
            parsed = _parse_iso_date(entry.get("start_date"))
            if parsed is not None:
                return parsed
    raise ValueError(
        f"{spec.job_id}: configured online start date not found in job metadata "
        f"or datasets.{spec.target_city}.start_date"
    )


def _resolve_existing_model_dir(raw: Any, run_root: Path) -> Optional[Path]:
    if raw is None or not str(raw).strip():
        return None
    path = Path(str(raw))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path(run_root) / path, _REPO / path])
    for candidate in candidates:
        if (candidate / "timelines.json.gz").is_file():
            return candidate
    return None


def source_offline_model_dir(
    spec: JobSpec,
    *,
    run_root: Path,
    meta: Dict[str, Any],
    job_meta: Dict[str, Any],
    config: Optional[Dict[str, Any]],
) -> Path:
    """Directory of the source offline model used to generate this Exp1/Exp2 job."""
    for payload in (meta, job_meta):
        found = _resolve_existing_model_dir(payload.get("offline_model_dir"), run_root)
        if found is not None:
            return found
    source = str(spec.source_key or meta.get("source_city") or job_meta.get("source_dataset_key") or "")
    if config and source:
        datasets = config.get("datasets") or {}
        entry = datasets.get(source) if isinstance(datasets, dict) else None
        if isinstance(entry, dict):
            found = _resolve_existing_model_dir(entry.get("offline_model_dir"), run_root)
            if found is not None:
                return found
        root = str((config.get("defaults") or {}).get("offline_models_root") or "data/offline_models")
        found = _resolve_existing_model_dir(str(Path(root) / source), run_root)
        if found is not None:
            return found
    raise FileNotFoundError(
        f"{spec.job_id}: source offline timelines not found for source={source or spec.source_key!r}"
    )


def load_source_timeline_offsets(model_dir: Path) -> Dict[str, Tuple[int, ...]]:
    """Load each source user's stored offline ``day_offset`` values."""
    path = Path(model_dir) / "timelines.json.gz"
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
    if not offsets:
        raise ValueError(f"no source timeline offsets in {path}")
    return offsets


def source_offset_horizon(
    offsets_by_uid: Dict[str, Tuple[int, ...]],
    uids: Iterable[str],
    *,
    online_start: date,
) -> date:
    """Last calendar day reachable from the given users' source offsets."""
    max_offset = 0
    saw_offset = False
    for uid in uids:
        offsets = offsets_by_uid.get(str(uid))
        if not offsets:
            continue
        if min(offsets) < 0:
            raise ValueError(f"uid={uid!r} has a negative source day_offset")
        saw_offset = True
        max_offset = max(max_offset, max(offsets))
    if not saw_offset:
        return online_start
    return online_start + timedelta(days=int(max_offset))


def parse_trajectory_filename(name: str) -> Optional[Tuple[str, str]]:
    m = TRAJ_NAME_RE.match(Path(name).name)
    if not m:
        return None
    return m.group(1), m.group(2)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def audit_csv_file(
    path: Path,
    *,
    calendar_lo: date,
    calendar_hi: date,
    expected_city: str,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "path": str(path),
        "ok": True,
        "issues": [],
        "n_rows": 0,
        "day_dates": [],
    }
    if not path.is_file():
        report["ok"] = False
        report["issues"].append("missing_file")
        return report
    if path.stat().st_size == 0:
        report["ok"] = False
        report["issues"].append("empty_file")
        return report
    parsed = parse_trajectory_filename(path.name)
    if parsed is None:
        report["ok"] = False
        report["issues"].append("bad_filename")
        return report
    _uid, city = parsed
    if city != expected_city:
        report["ok"] = False
        report["issues"].append(f"city_mismatch:{city}!={expected_city}")
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = list(reader.fieldnames or [])
            missing = [c for c in REQUIRED_COLUMNS if c not in fields]
            if missing:
                report["ok"] = False
                report["issues"].append(f"missing_columns:{missing}")
                return report
            days: List[str] = []
            for row in reader:
                report["n_rows"] += 1
                if not _finite(row.get("lat")) or not _finite(row.get("lon")):
                    report["ok"] = False
                    report["issues"].append("non_finite_lat_lon")
                day_s = str(row.get("day_date") or "").strip()
                if not day_s:
                    report["ok"] = False
                    report["issues"].append("missing_day_date")
                    continue
                try:
                    d = date.fromisoformat(day_s)
                except ValueError:
                    report["ok"] = False
                    report["issues"].append(f"bad_day_date:{day_s}")
                    continue
                days.append(day_s)
                if d < calendar_lo or d > calendar_hi:
                    report["ok"] = False
                    report["issues"].append(f"day_outside_calendar:{day_s}")
            report["day_dates"] = sorted(set(days))
    except Exception as exc:  # noqa: BLE001 — audit must keep going
        report["ok"] = False
        report["issues"].append(f"read_error:{type(exc).__name__}:{exc}")
    return report


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _traj_dir_for(spec: JobSpec, run_root: Path) -> Path:
    job_dir = run_root / spec.rel_dir
    if spec.experiment == "exp3":
        return job_dir / "generation" / "synthetic_trajectories"
    return job_dir / "synthetic_trajectories"


def _meta_dir_for(spec: JobSpec, run_root: Path) -> Path:
    job_dir = run_root / spec.rel_dir
    if spec.experiment == "exp3":
        return job_dir / "generation"
    return job_dir


def _check(
    name: str, ok: bool, detail: Any = None
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": name, "ok": bool(ok)}
    if detail is not None:
        out["detail"] = detail
    return out


def _audit_job(
    run_root: Path,
    spec: JobSpec,
    *,
    expected_n_selected: Optional[int],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    mix_dir = (run_root / spec.rel_dir) if spec.experiment == "exp3" else None
    traj_dir = _traj_dir_for(spec, run_root)
    meta_dir = _meta_dir_for(spec, run_root)
    meta = _load_json(meta_dir / "metadata.json")
    job_meta = _load_json(meta_dir / "job_meta.json")
    source_offsets: Dict[str, Tuple[int, ...]] = {}
    source_offset_error: Optional[str] = None
    online_start: Optional[date] = None
    if spec.experiment == "exp3":
        kind, lo, hi = job_calendar(spec, mix_dir)
    else:
        try:
            online_start = configured_online_start_date(
                spec, meta=meta, job_meta=job_meta, config=config
            )
            model_dir = source_offline_model_dir(
                spec,
                run_root=run_root,
                meta=meta,
                job_meta=job_meta,
                config=config,
            )
            source_offsets = load_source_timeline_offsets(model_dir)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            source_offset_error = str(exc)
        preview_uids = []
        if traj_dir.is_dir():
            for path in sorted(traj_dir.glob("user_*_*_trajectory.csv")):
                parsed = parse_trajectory_filename(path.name)
                if parsed:
                    preview_uids.append(parsed[0])
        if online_start is None:
            # Do not fall back to the target evaluation period.
            kind, lo, hi = "source_timeline_offsets_on_online_start", date.min, date.max
        else:
            try:
                hi = source_offset_horizon(
                    source_offsets, preview_uids, online_start=online_start
                )
            except ValueError as exc:
                source_offset_error = source_offset_error or str(exc)
                hi = online_start
            kind, lo, hi = job_calendar(
                spec, online_start=online_start, horizon_hi=hi
            )
    csv_paths = sorted(traj_dir.glob("user_*_*_trajectory.csv")) if traj_dir.is_dir() else []
    csv_uids = []
    csv_reports = []
    for p in csv_paths:
        parsed = parse_trajectory_filename(p.name)
        if parsed:
            csv_uids.append(parsed[0])
        csv_reports.append(
            audit_csv_file(p, calendar_lo=lo, calendar_hi=hi, expected_city=spec.target_city)
        )

    n_selected = int(meta.get("n_selected_users") or job_meta.get("n_selected_users") or 0)
    n_generated = int(meta.get("n_users_generated") or job_meta.get("n_users_generated") or 0)
    n_failed = int(meta.get("n_failed_users") or job_meta.get("n_failed_users") or 0)
    failed_users = list(meta.get("failed_users") or job_meta.get("failed_users") or [])
    n_csv = len(csv_paths)
    if expected_n_selected is not None:
        expect_sel = int(expected_n_selected)
    else:
        expect_sel = n_selected or 1000

    counts_ok = (n_selected == n_generated + n_failed) and (n_csv == n_generated)
    shortfall = max(0, expect_sel - n_csv)
    explained = shortfall == 0 or (
        n_failed >= shortfall and counts_ok and len(failed_users) >= shortfall
    )
    checks = [
        _check("job_directory_present", (run_root / spec.rel_dir).is_dir()),
        _check("trajectory_dir_present", traj_dir.is_dir()),
        _check(
            "counts_reconcile_selected_generated_failed_csv",
            counts_ok,
            {
                "n_selected": n_selected,
                "n_generated": n_generated,
                "n_failed": n_failed,
                "n_csv": n_csv,
            },
        ),
        _check(
            "not_unexplained_shortfall_of_1000",
            explained,
            {"expected_n_selected": expect_sel, "shortfall": shortfall},
        ),
        _check(
            "day_dates_within_calendar",
            all(r["ok"] or not any("day_outside_calendar" in i for i in r["issues"]) for r in csv_reports)
            if csv_reports
            else True,
            {
                "calendar": [
                    None if lo == date.min else lo.isoformat(),
                    None if hi == date.max else hi.isoformat(),
                ],
                "plan_kind": kind,
            },
        ),
        _check(
            "csv_structural_ok",
            all(
                r["ok"]
                or not any(
                    x.startswith(("missing_columns", "empty_file", "non_finite", "read_error"))
                    for x in r["issues"]
                )
                for r in csv_reports
            )
            if csv_reports
            else traj_dir.is_dir(),
        ),
    ]

    if spec.experiment == "exp3":
        man = _load_json(run_root / spec.rel_dir / "mix_manifest.json")
        composition = dict(man.get("composition") or {})
        sources = list(MIX_POLICIES[str(spec.mix_id)].source_keys)
        counts = [int(composition.get(sk, -1)) for sk in sources]
        balanced = (
            len(counts) == 2
            and counts[0] == counts[1]
            and counts[0] > 0
            and sum(counts) == n_selected
        )
        checks.append(
            _check(
                "exp3_composition_500_500",
                balanced,
                {"composition": composition, "sources": sources},
            )
        )
        selection = man.get("selection") or {}
        expected_uids = set()
        for sk, originals in selection.items():
            for orig in originals:
                expected_uids.add(f"{spec.mix_id}__{sk}__{orig}")
        # Also accept selected_user_ids from metadata when present.
        meta_uids = {str(u) for u in (meta.get("selected_user_ids") or [])}
        allowed = expected_uids or meta_uids
        failed_ids = {str(f.get("uid")) for f in failed_users if isinstance(f, dict)}
        csv_ok = allowed.issuperset(set(csv_uids)) and all(
            u in allowed or u in failed_ids for u in csv_uids
        )
        # Stray files not in manifest fail; missing generated files are covered by counts.
        if not allowed:
            csv_ok = False
        extra = [u for u in csv_uids if u not in allowed]
        checks.append(
            _check(
                "exp3_generated_users_correspond_to_manifest",
                csv_ok and not extra,
                {"extra_uids": extra[:20], "n_expected": len(allowed)},
            )
        )
        retained_ok = True
        retained_detail: Dict[str, Any] = {}
        try:
            retained = load_retained_timeline_offsets(run_root / spec.rel_dir, str(spec.mix_id))
        except (OSError, ValueError, KeyError) as exc:
            retained = {}
            retained_ok = False
            retained_detail["error"] = str(exc)
        violations = []
        if retained:
            for report, path in zip(csv_reports, csv_paths):
                parsed = parse_trajectory_filename(path.name)
                if parsed is None:
                    continue
                uid = parsed[0]
                offsets = retained.get(uid)
                if offsets is None:
                    retained_ok = False
                    violations.append({"user_id": uid, "reason": "missing_retained_timeline"})
                    continue
                try:
                    allowed_days = {
                        day.isoformat()
                        for day in retained_output_days(
                            offsets, day_zero=lo, horizon_hi=hi
                        )
                    }
                except ValueError as exc:
                    retained_ok = False
                    violations.append({"user_id": uid, "reason": str(exc)})
                    continue
                extra_days = [
                    day for day in report.get("day_dates") or [] if day not in allowed_days
                ]
                if extra_days:
                    retained_ok = False
                    report["ok"] = False
                    report["issues"].append(
                        "day_outside_retained_offsets:" + ",".join(extra_days[:10])
                    )
                    violations.append(
                        {
                            "user_id": uid,
                            "retained_offsets": list(offsets),
                            "dates_outside_retained_offsets": extra_days[:10],
                        }
                    )
        retained_detail["violations"] = violations[:20]
        retained_detail["n_users_with_retained_offsets"] = len(retained)
        checks.append(
            _check(
                "exp3_day_dates_match_retained_timeline_offsets",
                retained_ok and bool(retained),
                retained_detail,
            )
        )
    else:
        source_ok = source_offset_error is None and online_start is not None and bool(source_offsets)
        source_detail: Dict[str, Any] = {
            "online_start_date": online_start.isoformat() if online_start else None,
            "n_users_with_source_offsets": len(source_offsets),
        }
        if source_offset_error:
            source_detail["error"] = source_offset_error
        violations = []
        if source_ok and online_start is not None:
            span_hi = hi
            for report, path in zip(csv_reports, csv_paths):
                parsed = parse_trajectory_filename(path.name)
                if parsed is None:
                    continue
                uid = parsed[0]
                offsets = source_offsets.get(uid)
                if offsets is None:
                    source_ok = False
                    violations.append({"user_id": uid, "reason": "missing_source_timeline"})
                    continue
                try:
                    allowed_days = {
                        day.isoformat()
                        for day in retained_output_days(
                            offsets, day_zero=online_start, horizon_hi=span_hi
                        )
                    }
                except ValueError as exc:
                    source_ok = False
                    violations.append({"user_id": uid, "reason": str(exc)})
                    continue
                extra_days = [
                    day for day in report.get("day_dates") or [] if day not in allowed_days
                ]
                if extra_days:
                    source_ok = False
                    report["ok"] = False
                    report["issues"].append(
                        "day_outside_source_offsets:" + ",".join(extra_days[:10])
                    )
                    violations.append(
                        {
                            "user_id": uid,
                            "source_offsets": list(offsets),
                            "dates_outside_source_offsets": extra_days[:10],
                        }
                    )
        source_detail["violations"] = violations[:20]
        checks.append(
            _check(
                "day_dates_match_source_timeline_offsets",
                source_ok,
                source_detail,
            )
        )
        checks.append(
            _check(
                "online_start_date_configured",
                online_start is not None,
                {"online_start_date": online_start.isoformat() if online_start else None},
            )
        )

    structural_fail = any(
        (not c["ok"])
        and c["name"]
        in {
            "counts_reconcile_selected_generated_failed_csv",
            "not_unexplained_shortfall_of_1000",
            "csv_structural_ok",
            "job_directory_present",
            "trajectory_dir_present",
            "exp3_composition_500_500",
            "exp3_generated_users_correspond_to_manifest",
            "exp3_day_dates_match_retained_timeline_offsets",
            "day_dates_match_source_timeline_offsets",
            "online_start_date_configured",
        }
        for c in checks
    )
    calendar_fail = any(
        (not r["ok"]) and any("day_outside_calendar" in i for i in r["issues"])
        for r in csv_reports
    )
    # Job ok requires structural + Exp3 checks; calendar spill is reported but
    # still fails the job so fixture "passes" only when dates are in-range.
    ok = (not structural_fail) and (not calendar_fail) and all(
        r["ok"] for r in csv_reports
    ) if csv_reports or n_generated == 0 else (not structural_fail)

    # When there are recorded failures covering shortfall, csv_reports for remaining may all be ok.
    if csv_reports:
        ok = all(c["ok"] for c in checks) and all(r["ok"] for r in csv_reports)
    else:
        ok = all(c["ok"] for c in checks)

    return {
        "job_id": spec.job_id,
        "experiment": spec.experiment,
        "mix_id": spec.mix_id,
        "target_city": spec.target_city,
        "calendar_plan": kind,
        "calendar_lo": None if lo == date.min else lo.isoformat(),
        "calendar_hi": None if hi == date.max else hi.isoformat(),
        "online_start_date": (
            lo.isoformat()
            if spec.experiment == "exp3"
            else (online_start.isoformat() if online_start else None)
        ),
        "n_selected_users": n_selected,
        "n_users_generated": n_generated,
        "n_failed_users": n_failed,
        "n_csv": n_csv,
        "shortfall_explained_by_recorded_failures": explained and shortfall > 0,
        "checks": checks,
        "csv_reports": csv_reports,
        "ok": ok,
    }


def _load_run_config(run_root: Path) -> Optional[Dict[str, Any]]:
    for name in ("resolved_config.yaml", "source_config.yaml"):
        path = Path(run_root) / name
        if path.is_file():
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if isinstance(payload, dict):
                return payload
    return None


def audit_run_root(
    run_root: Path,
    *,
    expected_n_selected: Optional[int] = None,
    host_tag: str = "",
) -> Dict[str, Any]:
    run_root = Path(run_root)
    config = _load_run_config(run_root)
    if config is not None:
        from src.config.runtime_config import apply_runtime_config

        apply_runtime_config(config)
    jobs = [
        _audit_job(
            run_root,
            spec,
            expected_n_selected=expected_n_selected,
            config=config,
        )
        for spec in expected_jobs(config)
    ]
    failed = [j["job_id"] for j in jobs if not j["ok"]]
    return {
        "ok": not failed,
        "host_tag": host_tag,
        "run_root": str(run_root),
        "n_jobs": len(jobs),
        "n_jobs_ok": sum(1 for j in jobs if j["ok"]),
        "failed_job_ids": failed,
        "jobs": jobs,
        "known_calendars": {
            city: [a.isoformat(), b.isoformat()]
            for city, (a, b) in INTENDED_EVALUATION_PERIODS.items()
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, help="Generation run root")
    p.add_argument(
        "--expected-n-selected",
        type=int,
        default=None,
        help="Expected selected users per job (default: from metadata / 1000)",
    )
    p.add_argument("--host-tag", default="")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)
    if not args.run_root:
        p.error("--run-root is required")
    report = audit_run_root(
        args.run_root,
        expected_n_selected=args.expected_n_selected,
        host_tag=args.host_tag,
    )
    text = json.dumps(report, indent=2) + "\n"
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
