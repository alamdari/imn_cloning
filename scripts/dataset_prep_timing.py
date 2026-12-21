#!/usr/bin/env python3
"""Shared helpers for dataset-preparation timing_summary.json files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


def write_timing_summary(
    report_dir: Path,
    *,
    city: str,
    script: str,
    input_files: Mapping[str, Any],
    output_files: Mapping[str, Any],
    counts: Mapping[str, Any],
    timing_s: Mapping[str, Any],
    extra: Optional[Mapping[str, Any]] = None,
    imn_build_reused: Optional[bool] = None,
    timing_valid_for_paper: Optional[bool] = None,
) -> Path:
    """Write ``report_dir/timing_summary.json`` with a common schema."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "city": city,
        "script": script,
        "input_files": dict(input_files),
        "output_files": dict(output_files),
        "counts": dict(counts),
        "timing_s": dict(timing_s),
    }
    if imn_build_reused is not None:
        payload["imn_build_reused"] = bool(imn_build_reused)
    if timing_valid_for_paper is not None:
        payload["timing_valid_for_paper"] = bool(timing_valid_for_paper)
    if extra:
        payload["extra"] = dict(extra)
    out = report_dir / "timing_summary.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out
