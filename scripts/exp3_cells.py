#!/usr/bin/env python3
"""Discover Experiment III (multi-source) cells under a generation run root.

Layout (from ``scripts/run_generation_experiments.py``)::

  <run-root>/exp3_multi_source/<mix_id>/
    mix_manifest.json
    generation/synthetic_trajectories/
    merge/...

IMN rebuilds write::

  <run-root>/<imn-root>/imn_cloning/exp3_multi_source/<mix_id>/imns.json.gz

Quality outputs write::

  <run-root>/<exp3-root>/<mix_id>/
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Exp3Cell:
    mix_id: str
    target_city: str
    source_dataset_keys: Tuple[str, ...]
    traj_dir: Path
    mix_dir: Path

    @property
    def source_label(self) -> str:
        """Audit / cohort 'source' token (always ≠ target → cross-city matched-size)."""
        return self.mix_id


def _load_mix_manifest(mix_dir: Path) -> Dict[str, Any]:
    path = mix_dir / "mix_manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def discover_exp3_cells(run_root: Path) -> List[Exp3Cell]:
    """Return Exp3 mixes that have a synthetic_trajectories directory."""
    root = run_root / "exp3_multi_source"
    if not root.is_dir():
        return []

    cells: List[Exp3Cell] = []
    for mix_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        traj_dir = mix_dir / "generation" / "synthetic_trajectories"
        if not traj_dir.is_dir():
            continue
        manifest = _load_mix_manifest(mix_dir)
        mix_id = str(manifest.get("mix_id") or mix_dir.name)
        target = str(manifest.get("target_city") or "").strip()
        if not target:
            # Fallback: last token after "_to_" (milan_shenzhen_to_zurich → zurich)
            if "_to_" in mix_id:
                target = mix_id.rsplit("_to_", 1)[-1]
            else:
                raise ValueError(
                    f"Exp3 mix {mix_dir}: missing target_city in mix_manifest.json"
                )
        keys = tuple(str(k) for k in (manifest.get("source_dataset_keys") or ()))
        cells.append(
            Exp3Cell(
                mix_id=mix_id,
                target_city=target,
                source_dataset_keys=keys,
                traj_dir=traj_dir,
                mix_dir=mix_dir,
            )
        )
    return cells


def filter_exp3_cells(
    cells: Sequence[Exp3Cell],
    only_cells: Optional[Sequence[Tuple[str, str]]],
) -> List[Exp3Cell]:
    """Filter by ``(mix_id, target)`` pairs when ``only_cells`` is set."""
    if only_cells is None:
        return list(cells)
    wanted = set(only_cells)
    return [c for c in cells if (c.mix_id, c.target_city) in wanted]


def exp3_generated_imn_path(run_root: Path, imn_root: str, mix_id: str) -> Path:
    return (
        run_root
        / imn_root
        / "imn_cloning"
        / "exp3_multi_source"
        / mix_id
        / "imns.json.gz"
    )


def exp3_output_dir(run_root: Path, exp3_root: str, mix_id: str) -> Path:
    return run_root / exp3_root / mix_id


def iter_exp3_imn_build_jobs(
    run_root: Path, *, output_root_name: str
) -> Iterator[Tuple[str, Path, Path]]:
    """Yield ``(label, traj_dir, out_dir)`` for Exp3 mixes (IMN builders)."""
    for cell in discover_exp3_cells(run_root):
        rel = Path("imn_cloning") / "exp3_multi_source" / cell.mix_id
        out_dir = run_root / output_root_name / rel
        yield f"exp3/{cell.mix_id}", cell.traj_dir, out_dir
