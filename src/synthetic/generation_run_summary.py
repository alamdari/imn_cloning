"""Run-level summary helpers for offline→online generation experiments.

Kept free of heavy spatial/OSM imports so unit tests can cover failure vs
soft user-drop classification without loading osmnx/rasterio.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple


def _nonneg_int(value: Any) -> Optional[int]:
    """Parse a required nonnegative int; reject bools / floats-with-fraction."""
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float) and not value.is_integer():
            return None
        i = int(value)
    except (TypeError, ValueError):
        return None
    if i < 0:
        return None
    return i


def parse_online_completion_counts(
    meta: Any,
) -> Optional[Tuple[int, int, int]]:
    """Return ``(n_selected_users, n_users_generated, n_failed_users)`` or None.

    Matches fields written by ``src.synthetic.online_generation`` into
    ``metadata.json``. A readable file path alone is never sufficient: counts
    must be present, nonnegative ints, and satisfy
    ``n_users_generated + n_failed_users == n_selected_users`` (including the
    legitimate all-zero case).

    Non-Mapping input (e.g. JSON ``[]``, ``null``, number, string) returns
    ``None`` — never raises ``AttributeError``.
    """
    if not isinstance(meta, Mapping):
        return None
    selected = _nonneg_int(meta.get("n_selected_users"))
    generated = _nonneg_int(meta.get("n_users_generated"))
    failed = _nonneg_int(meta.get("n_failed_users"))
    if selected is not None and generated is not None and failed is not None:
        if generated + failed == selected:
            return selected, generated, failed
        return None

    # Fall back to parsing online metadata.json when job_meta lacks counts.
    path = meta.get("online_metadata_path")
    if not path:
        return None
    p = Path(str(path))
    if not p.is_file():
        return None
    try:
        online = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(online, Mapping):
        return None
    selected = _nonneg_int(online.get("n_selected_users"))
    generated = _nonneg_int(online.get("n_users_generated"))
    failed = _nonneg_int(online.get("n_failed_users"))
    if selected is None or generated is None or failed is None:
        return None
    if generated + failed != selected:
        return None
    return selected, generated, failed


def _has_completion_evidence(meta: Mapping[str, Any]) -> bool:
    """True only when online completion counts are valid (zeros allowed)."""
    if meta.get("online_metadata_present") is False:
        return False
    return parse_online_completion_counts(meta) is not None


def classify_job_outcome(meta: Any) -> str:
    """Separate hard failures from soft per-user drops (e.g. 999/1000).

    Missing/unknown ``exit_code`` is never ``completed``. Exit 0 without
    valid online completion counts is treated as failed/incomplete.
    Explicit ``online_metadata_present=false`` is never ``completed``.
    """
    if not isinstance(meta, Mapping):
        return "failed"
    if meta.get("status") == "failed":
        return "failed"
    if meta.get("online_metadata_present") is False:
        return "failed"
    exit_code = meta.get("exit_code")
    if exit_code is None:
        return "failed"
    try:
        exit_i = int(exit_code)
    except (TypeError, ValueError):
        return "failed"
    if exit_i != 0:
        return "failed"
    counts = parse_online_completion_counts(meta)
    if counts is None:
        return "failed"
    _selected, _generated, n_failed_i = counts
    if n_failed_i > 0:
        return "completed_with_user_drops"
    return "completed"


def _failure_identity(record: Mapping[str, Any]) -> str:
    """Stable id for deduplicating the same Exp3 mix / job across record types."""
    for key in ("job_id", "mix_id"):
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    path = record.get("job_meta_path") or record.get("path")
    if path:
        return str(path)
    return json.dumps(record, sort_keys=True, default=str)


def write_run_summary(run_root: Path, *, exit_code: int) -> Path:
    """Write run_summary.json from job_meta files + skipped/failed records.

    Successful leaves keep their traj outputs; failed leaves are listed explicitly
    so a non-zero process exit cannot be mistaken for a fully complete run.
    Soft ``n_failed_users`` (e.g. 999/1000 generated) is a distinct outcome.

    Exp3 mix failures may appear in both ``skipped_jobs.jsonl`` and
    ``mix_failure.json``; ``n_failed_jobs_or_mixes`` counts each job/mix once.
    """
    run_root = Path(run_root)
    jobs: List[Dict[str, Any]] = []
    for meta_path in sorted(run_root.rglob("job_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            jobs.append(
                {
                    "job_meta_path": str(meta_path),
                    "status": "failed",
                    "error": f"job_meta_unreadable: {exc}",
                }
            )
            continue
        outcome = classify_job_outcome(meta)
        jobs.append(
            {
                "job_id": meta.get("job_id"),
                "experiment": meta.get("experiment"),
                "mix_id": meta.get("mix_id"),
                "source_dataset_key": meta.get("source_dataset_key"),
                "target_city": meta.get("target_city"),
                "exit_code": meta.get("exit_code"),
                "n_selected_users": meta.get("n_selected_users"),
                "n_users_generated": meta.get("n_users_generated"),
                "n_failed_users": meta.get("n_failed_users"),
                "status": outcome,
                "job_meta_path": str(meta_path),
                "error": meta.get("error"),
            }
        )

    skipped: List[Dict[str, Any]] = []
    skip_path = run_root / "skipped_jobs.jsonl"
    if skip_path.is_file():
        for line in skip_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                skipped.append(json.loads(line))
            except json.JSONDecodeError:
                skipped.append({"raw": line, "status": "unreadable_skip_record"})

    failed_mix_markers: List[Dict[str, Any]] = []
    for fail_path in sorted(run_root.rglob("mix_failure.json")):
        try:
            payload = json.loads(fail_path.read_text(encoding="utf-8"))
            payload.setdefault("path", str(fail_path))
            failed_mix_markers.append(payload)
        except Exception as exc:  # noqa: BLE001
            failed_mix_markers.append(
                {"path": str(fail_path), "error": str(exc), "status": "failed"}
            )

    failed_ids: Set[str] = set()
    for j in jobs:
        if j.get("status") == "failed":
            failed_ids.add(_failure_identity(j))
    for s in skipped:
        if s.get("reason") == "mix_disabled":
            continue
        if s.get("status") == "failed" or s.get("error"):
            failed_ids.add(_failure_identity(s))
    for m in failed_mix_markers:
        failed_ids.add(_failure_identity(m))

    n_failed = len(failed_ids)
    n_drops = sum(1 for j in jobs if j.get("status") == "completed_with_user_drops")
    n_ok = sum(1 for j in jobs if j.get("status") == "completed")
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_root": str(run_root),
        "exit_code": int(exit_code),
        "n_jobs_recorded": len(jobs),
        "n_completed": n_ok,
        "n_completed_with_user_drops": n_drops,
        "n_failed_jobs_or_mixes": n_failed,
        "failed_job_or_mix_ids": sorted(failed_ids),
        "jobs": jobs,
        "skipped_or_failed_records": skipped,
        "exp3_mix_failure_markers": failed_mix_markers,
        "notes": {
            "completed_with_user_drops": (
                "Leaf finished writing trajectories but metadata.n_failed_users > 0 "
                "(e.g. 999/1000). Distinct from a hard leaf/mix failure."
            ),
            "failed": (
                "Hard failure: non-zero/missing job exit_code, incomplete online "
                "metadata (readable {} or missing/invalid counts are incomplete), "
                "offline preflight / missing target start_date, and/or Exp3 mix "
                "exception. Duplicate Exp3 records (skipped_jobs + mix_failure.json) "
                "count once by job/mix identity. Successful sibling leaves remain "
                "on disk; this summary lists gaps."
            ),
        },
    }
    out = run_root / "run_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out} (completed={n_ok}, "
        f"with_user_drops={n_drops}, failed={n_failed}, exit_code={exit_code})"
    )
    return out
