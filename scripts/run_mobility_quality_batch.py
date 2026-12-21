#!/usr/bin/env python3
"""
Run trajectory mobility quality measures for Exp1 (diagonal), Exp2 (off-diagonal),
and optionally Exp3 (multi-source mixes).

Outputs under ``<run-root>/<exp1-root>/<city>/``, ``<run-root>/<exp2-root>/<source>__<target>/``,
and ``<run-root>/<exp3-root>/<mix_id>/``.

Trajectory real-reference policy (JL, TL, SD, RG, VL, FL, HP, OD, PE, RE only):

- Exp1 same-city: real reference = exact same user IDs as the generated IMN-cloning run.
- Exp2 / Exp3 cross-city: real reference = target-city IMN, matched-size cohort of N target
  users (N = generated count), sampled deterministically from the run seed.

UrbanEPR and Smolak definitions are unchanged (per target city). Graph/IMN measures are not
supported here; run them separately if needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.compute_mobility_quality_measures import (  # noqa: E402
    RunConfig,
    run_trajectory_quality_cell,
)
from scripts.exp3_cells import (  # noqa: E402
    Exp3Cell,
    discover_exp3_cells,
    exp3_output_dir,
    filter_exp3_cells,
)
from src.io.imn_loading import read_imn  # noqa: E402
from src.metrics.imn_cloning_cohort import (  # noqa: E402
    CohortResolutionError,
    load_run_config,
    resolve_trajectory_real_reference,
    run_seed_from_config,
)
from src.metrics.equal_window import _CSV_FRAME_CACHE, _READ_IMN_CACHE  # noqa: E402

# Legacy paper-city id used in older collections.
FINAL_THREE = ("milan", "zurich", "shenzhen20km")
# Paper three-city evaluation cohort.
PAPER_FINAL_THREE = ("milan", "zurich", "shenzhen")

DEFAULT_REAL_IMN: Dict[str, str] = {
    "milan": "data/imn_generation/milan/imn.json.gz",
    "zurich": "data/imn_generation/zurich/imn.json.gz",
    "shenzhen20km": "data/imn_generation/shenzhen/imn.json.gz",
    "shenzhen": "data/imn_generation/shenzhen/imn.json.gz",
}

DEFAULT_WEEK_CITIES = ("milan",)
DEFAULT_MONTH_CITIES = ("zurich", "shenzhen20km", "shenzhen")

TRAJECTORY_MEASURES = ("JL", "TL", "SD", "RG", "VL", "FL", "HP", "OD", "PE", "RE")
GRAPH_MEASURES = (
    "NI_n_nodes",
    "NI_n_edges",
    "NI_total_transitions",
    "NI_density",
    "NI_reciprocity",
    "NI_avg_degree",
    "NI_diameter",
    "TM",
    "DM",
    "ST",
    "ST2",
    "ST5",
    "ST10",
    "ST15",
    "SA_HWO",
    "ETR",
    "FA",
)
DEFAULT_GRAPH_MEASURES = tuple(m for m in GRAPH_MEASURES if m != "ST")
REGISTERED_MEASURES = TRAJECTORY_MEASURES + GRAPH_MEASURES
ALL_MEASURES = TRAJECTORY_MEASURES + DEFAULT_GRAPH_MEASURES


def _load_datasets(run_root: Path) -> Tuple[Dict[str, Dict], Path, Dict[str, Any]]:
    raw, cfg_path = load_run_config(run_root)
    return raw.get("datasets") or {}, cfg_path, raw


def _resolve_real_imn(target: str, datasets: Dict[str, Dict], config_path: Path) -> Path:
    ds = datasets.get(target) or {}
    configured = ds.get("imn")
    if configured:
        candidate = Path(configured)
        if candidate.is_file():
            return candidate.resolve()
        repo_candidate = _REPO / configured
        if repo_candidate.is_file():
            return repo_candidate.resolve()
        raise FileNotFoundError(
            f"datasets.{target}.imn from {config_path.name} not found: {configured}"
        )

    default_rel = DEFAULT_REAL_IMN.get(target)
    if default_rel is None:
        raise FileNotFoundError(f"No DEFAULT_REAL_IMN entry for city {target!r}")

    fallback = _REPO / default_rel
    if not fallback.is_file():
        raise FileNotFoundError(f"DEFAULT_REAL_IMN for {target} not found: {fallback}")
    return fallback.resolve()


def _parse_city_set(raw: str, *, label: str) -> Tuple[str, ...]:
    cities = tuple(c.strip() for c in raw.split(",") if c.strip())
    if not cities:
        raise ValueError(f"--{label} resolved to an empty list")
    return cities


def _duration_class(
    city: str,
    *,
    week_cities: Sequence[str],
    month_cities: Sequence[str],
) -> str:
    if city in week_cities:
        return "week"
    if city in month_cities:
        return "month"
    raise ValueError(
        f"City {city!r} is not listed in --week-cities={list(week_cities)} "
        f"or --month-cities={list(month_cities)}"
    )


def _unique_competitor_csv(
    city_dir: Path,
    patterns: Sequence[str],
    *,
    label: str,
) -> Path:
    if not city_dir.is_dir():
        raise FileNotFoundError(f"Missing {label} directory: {city_dir}")

    tried: List[str] = []
    for pattern in patterns:
        matches = sorted(p for p in city_dir.glob(pattern) if p.is_file())
        tried.append(f"{pattern} -> {len(matches)} file(s)")
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            listed = "\n  - ".join(str(p) for p in matches)
            raise FileExistsError(
                f"Ambiguous {label} CSVs under {city_dir} "
                f"(pattern {pattern!r}); expected exactly one match:\n  - {listed}"
            )

    raise FileNotFoundError(
        f"Missing {label} CSV under {city_dir}; tried: {', '.join(tried)}"
    )


def _competitor_csvs(run_root: Path, target: str) -> Tuple[Path, Path]:
    epr_dir = run_root / "competitors" / "urban_epr" / target
    smolak_dir = run_root / "competitors" / "smolak" / target

    def _primary(dir_path: Path, patterns: Sequence[str], *, label: str) -> Path:
        """Prefer non-grid primary traj CSVs; 60m before 30m."""
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Missing {label} directory: {dir_path}")
        tried: List[str] = []
        for pattern in patterns:
            matches = sorted(
                p
                for p in dir_path.glob(pattern)
                if p.is_file() and "grid" not in p.name.lower()
            )
            tried.append(f"{pattern} -> {len(matches)} file(s)")
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                listed = "\n  - ".join(str(p) for p in matches)
                raise FileExistsError(
                    f"Ambiguous {label} CSVs under {dir_path} "
                    f"(pattern {pattern!r}); expected exactly one match:\n  - {listed}"
                )
        raise FileNotFoundError(
            f"Missing {label} CSV under {dir_path}; tried: {', '.join(tried)}"
        )

    epr = _primary(
        epr_dir,
        (
            f"urban_epr_{target}_*_60m.csv",
            f"urban_epr_{target}_*_30m.csv",
            f"urban_epr_{target}_*.csv",
        ),
        label=f"UrbanEPR ({target})",
    )
    smolak = _primary(
        smolak_dir,
        (
            f"synthetic_3w_{target}_*_60m.csv",
            f"synthetic_3w_{target}_*_30m_paper_aligned.csv",
            f"synthetic_3w_{target}_*_30m.csv",
            f"synthetic_3w_{target}_*.csv",
        ),
        label=f"Smolak/3W ({target})",
    )
    return epr, smolak


def _trajectories_dir(run_root: Path, source: str, target: str) -> Path:
    if source == target:
        return run_root / "exp1_local_mobility" / target / "synthetic_trajectories"
    return run_root / "exp2_remote_mobility" / f"{source}__{target}" / "synthetic_trajectories"


def _output_dir(run_root: Path, source: str, target: str, exp1_root: str, exp2_root: str) -> Path:
    if source == target:
        return run_root / exp1_root / target
    return run_root / exp2_root / f"{source}__{target}"


def _parse_cell_list(raw: Optional[str]) -> Optional[List[Tuple[str, str]]]:
    if not raw:
        return None
    cells: List[Tuple[str, str]] = []
    for part in raw.split(","):
        part = part.strip()
        if "__" not in part:
            continue
        source, target = part.split("__", 1)
        cells.append((source.strip(), target.strip()))
    return cells


def _effective_window_mode(
    *,
    source: str,
    target: str,
    window_mode: str,
    graph_imn_mode: str,
    week_cities: Sequence[str],
    month_cities: Sequence[str],
    force_equal_cells: Optional[Sequence[Tuple[str, str]]] = None,
) -> str:
    """Choose traj windowing for one cell.

    ``equal-week-fixed`` applies to **every** selected cell (Exp1 and Exp2), with no
    duration-class gate and without requiring ``graph_imn_mode=equal-week``.

    ``force_equal_cells`` remains an optional backward-compatible override that forces
    ``equal-week-fixed`` for listed cells under other window modes.

    Legacy ``raw`` / ``equal`` / ``auto-equal`` are returned unchanged unless forced.
    ``graph_imn_mode`` does not gate trajectory window selection.
    """
    del graph_imn_mode, week_cities, month_cities  # retained for call-site compatibility
    if window_mode == "equal-week-fixed":
        return "equal-week-fixed"
    if force_equal_cells and (source, target) in set(force_equal_cells):
        return "equal-week-fixed"
    return window_mode


def _prime_target_caches(
    *,
    target: str,
    real_imn_path: Path,
    epr_csv: Path,
    smolak_csv: Path,
) -> Tuple[float, float, float]:
    """Prime shared caches; return parse seconds (0 when already cached)."""
    from scripts.compute_mobility_quality_measures import (
        _read_smolak_frame,
        _read_urban_epr_frame,
    )

    real_key = str(real_imn_path.resolve())
    t0 = time.perf_counter()
    if real_key not in _READ_IMN_CACHE:
        _READ_IMN_CACHE[real_key] = read_imn(real_imn_path)
    real_s = time.perf_counter() - t0

    epr_key = ("urban_epr", str(epr_csv.resolve()))
    t0 = time.perf_counter()
    if epr_key not in _CSV_FRAME_CACHE:
        _CSV_FRAME_CACHE[epr_key] = _read_urban_epr_frame(epr_csv)
    epr_s = time.perf_counter() - t0

    smolak_key = ("smolak", str(smolak_csv.resolve()))
    t0 = time.perf_counter()
    if smolak_key not in _CSV_FRAME_CACHE:
        _CSV_FRAME_CACHE[smolak_key] = _read_smolak_frame(smolak_csv)
    smolak_s = time.perf_counter() - t0
    return real_s, epr_s, smolak_s


def _make_run_config(
    *,
    source: str,
    target: str,
    traj_dir: Path,
    out_dir: Path,
    real_imn: Path,
    epr_csv: Path,
    smolak_csv: Path,
    measures: Tuple[str, ...],
    window_mode: str,
    max_users: Optional[int],
    run_seed: int,
    cohort,
    equal_window_days: int = 7,
    equal_window_stride_days: int = 7,
    grid_cell_km: float = 1.0,
    epr_step_minutes: int = 60,
) -> RunConfig:
    config = RunConfig(
        generated_trajectories_dir=traj_dir,
        urban_epr_csv=epr_csv,
        smolak_csv=smolak_csv,
        real_imn_file=real_imn,
        real_graph_imn_file=None,
        output_dir=out_dir,
        target_city=target,
        source_city=source,
        round_decimals=5,
        epr_step_minutes=int(epr_step_minutes),
        jsd_bins=50,
        max_users=max_users,
        measures=measures,
        generated_imn_file=None,
        urban_epr_imn_file=None,
        smolak_imn_file=None,
        graph_top_m=3,
        k_tm=10,
        k_dm=10,
        kmeans_seed=42,
        window_mode=window_mode,
        st_delta=15,
        st_include_empty=False,
        etr_delta_edge=2,
        grid_cell_km=float(grid_cell_km),
        run_seed=run_seed,
        equal_window_days=int(equal_window_days),
        equal_window_stride_days=int(equal_window_stride_days),
    )
    config.cohort = cohort
    return config


def run_trajectory_batch_inprocess(
    *,
    cities: Sequence[str],
    run_root: Path,
    exp1_root: str,
    exp2_root: str,
    datasets: Dict[str, Dict],
    config_path: Path,
    run_raw: Dict[str, Any],
    dry_run: bool,
    max_users: Optional[int],
    measures: Tuple[str, ...],
    window_mode: str,
    graph_imn_mode: str,
    week_cities: Sequence[str],
    month_cities: Sequence[str],
    only_cells: Optional[List[Tuple[str, str]]],
    force_equal_cells: Optional[List[Tuple[str, str]]] = None,
    equal_window_days: int = 7,
    equal_window_stride_days: int = 7,
    grid_cell_km: float = 1.0,
    epr_step_minutes: int = 60,
    include_exp1_exp2: bool = True,
    include_exp3: bool = False,
    exp3_root: str = "mobility_quality_exp3",
    competitor_run_root: Optional[Path] = None,
) -> Tuple[int, List[Dict[str, object]], Dict[str, float]]:
    run_seed = run_seed_from_config(run_raw)
    phase_times: Dict[str, float] = defaultdict(float)
    audit_rows: List[Dict[str, object]] = []
    rc = 0
    force_equal_set = set(force_equal_cells or [])
    grid_cell_km = float(grid_cell_km)
    if grid_cell_km <= 0:
        raise ValueError(f"grid_cell_km must be positive, got {grid_cell_km}")
    epr_step_minutes = int(epr_step_minutes)
    if epr_step_minutes not in (30, 60):
        raise ValueError(f"epr_step_minutes must be 30 or 60, got {epr_step_minutes}")

    cells: List[Tuple[str, str]] = []
    if include_exp1_exp2:
        for source in cities:
            for target in cities:
                if only_cells is not None and (source, target) not in only_cells:
                    continue
                cells.append((source, target))

    exp3_cells: List[Exp3Cell] = []
    if include_exp3:
        exp3_cells = filter_exp3_cells(discover_exp3_cells(run_root), only_cells)

    targets = sorted(
        {target for _, target in cells} | {c.target_city for c in exp3_cells}
    )
    target_inputs: Dict[str, Dict[str, Path]] = {}

    for target in targets:
        real_imn = _resolve_real_imn(target, datasets, config_path)
        epr_csv, smolak_csv = _competitor_csvs(competitor_run_root or run_root, target)
        for path, label in (
            (real_imn, "real IMN"),
            (epr_csv, "UrbanEPR CSV"),
            (smolak_csv, "Smolak CSV"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {label} for target {target}: {path}")
        if not dry_run:
            real_s, epr_s, smolak_s = _prime_target_caches(
                target=target,
                real_imn_path=real_imn,
                epr_csv=epr_csv,
                smolak_csv=smolak_csv,
            )
            phase_times["loading_real_imns"] += real_s
            phase_times["loading_competitor_csvs"] += epr_s + smolak_s
        target_inputs[target] = {
            "real_imn": real_imn,
            "epr_csv": epr_csv,
            "smolak_csv": smolak_csv,
        }

    def _run_one_cell(
        *,
        tag: str,
        source: str,
        target: str,
        traj_dir: Path,
        out_dir: Path,
    ) -> None:
        nonlocal rc
        inputs = target_inputs[target]
        traj_window_mode = _effective_window_mode(
            source=source,
            target=target,
            window_mode=window_mode,
            graph_imn_mode=graph_imn_mode,
            week_cities=week_cities,
            month_cities=month_cities,
            force_equal_cells=force_equal_cells,
        )
        print(f"\n[{tag}] {source} -> {target} -> {out_dir}")
        forced = (source, target) in force_equal_set
        print(
            f"  traj_window effective={traj_window_mode}"
            + (" (force-equal-cells)" if forced else "")
        )

        audit: Dict[str, object] = {
            "experiment": tag,
            "source": source,
            "target": target,
            "trajectory_window_mode_requested": window_mode,
            "trajectory_window_mode_effective": traj_window_mode,
            "real_imn_file": str(inputs["real_imn"]),
            "urban_epr_csv": str(inputs["epr_csv"]),
            "smolak_csv": str(inputs["smolak_csv"]),
            "status": "ok",
        }

        if not traj_dir.is_dir():
            msg = f"missing trajectories: {traj_dir}"
            print(f"[skip] {source}->{target}: {msg}")
            audit["status"] = f"skipped: {msg}"
            audit_rows.append(audit)
            return

        summary_path = out_dir / "summary.json"
        if summary_path.is_file() and not dry_run:
            print(f"  skip existing {summary_path}")
            audit["status"] = "skipped_existing"
            audit_rows.append(audit)
            return

        if dry_run:
            print(
                f"  dry-run: would resolve cohort from {traj_dir} "
                f"with real={inputs['real_imn']} seed={run_seed}"
            )
            audit_rows.append(audit)
            return

        try:
            real_key = str(inputs["real_imn"].resolve())
            cached_imns = _READ_IMN_CACHE.get(real_key)

            t0 = time.perf_counter()
            cohort = resolve_trajectory_real_reference(
                source_city=source,
                target_city=target,
                generated_trajectories_dir=traj_dir,
                real_imn_file=inputs["real_imn"],
                run_seed=run_seed,
                max_users=max_users,
                real_imns=cached_imns,
            )
            phase_times["cohort_resolution"] += time.perf_counter() - t0

            config = _make_run_config(
                source=source,
                target=target,
                traj_dir=traj_dir,
                out_dir=out_dir,
                real_imn=inputs["real_imn"],
                epr_csv=inputs["epr_csv"],
                smolak_csv=inputs["smolak_csv"],
                measures=measures,
                window_mode=traj_window_mode,
                max_users=max_users,
                run_seed=run_seed,
                cohort=cohort,
                equal_window_days=equal_window_days,
                equal_window_stride_days=equal_window_stride_days,
                grid_cell_km=grid_cell_km,
                epr_step_minutes=epr_step_minutes,
            )

            cell_phase_times: Dict[str, float] = {}
            t0 = time.perf_counter()
            _results, cohort_audit, _window_meta = run_trajectory_quality_cell(
                config,
                traj_codes=measures,
                phase_times=cell_phase_times,
            )
            phase_times["loading_generated_trajectories"] += cell_phase_times.get(
                "loading_generated_trajectories", 0.0
            )
            phase_times["loading_real_imn_cohort"] += cell_phase_times.get(
                "loading_real_imn_cohort", 0.0
            )
            phase_times["loading_competitor_cohort"] += cell_phase_times.get(
                "loading_competitor_cohort", 0.0
            )
            phase_times["computing_measures"] += cell_phase_times.get(
                "computing_measures", 0.0
            )
            phase_times["writing_outputs"] += cell_phase_times.get("writing_outputs", 0.0)
            phase_times["measure_computation"] += time.perf_counter() - t0

            audit.update(cohort_audit)
            audit_rows.append(audit)
            print(
                f"  cohort: mode={cohort_audit['evaluation_mode']} "
                f"generated={cohort_audit['generated_user_count_after_max_users']} "
                f"(before_max_users={cohort_audit['generated_user_count_before_max_users']}) "
                f"real={cohort_audit['selected_real_user_count']}"
            )
        except (CohortResolutionError, FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[error] {source}->{target}: {exc}")
            audit["status"] = f"error: {exc}"
            audit_rows.append(audit)
            rc = 1

    for source, target in cells:
        traj_dir = _trajectories_dir(run_root, source, target)
        out_dir = _output_dir(run_root, source, target, exp1_root, exp2_root)
        tag = "exp1" if source == target else "exp2"
        _run_one_cell(
            tag=tag, source=source, target=target, traj_dir=traj_dir, out_dir=out_dir
        )

    for cell in exp3_cells:
        _run_one_cell(
            tag="exp3",
            source=cell.source_label,
            target=cell.target_city,
            traj_dir=cell.traj_dir,
            out_dir=exp3_output_dir(run_root, exp3_root, cell.mix_id),
        )

    return rc, audit_rows, dict(phase_times)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-root",
        type=Path,
        required=True,
    )
    p.add_argument("--cities", type=str, default=",".join(PAPER_FINAL_THREE))
    p.add_argument("--exp1-root", type=str, default="mobility_quality_exp1")
    p.add_argument("--exp2-root", type=str, default="mobility_quality_exp2")
    p.add_argument(
        "--exp3-root",
        type=str,
        default="mobility_quality_exp3",
        help="Output root for Exp3 multi-source cells (under --run-root).",
    )
    p.add_argument(
        "--include-exp3",
        action="store_true",
        help="Also evaluate Exp3 multi-source mixes under exp3_multi_source/.",
    )
    p.add_argument(
        "--exp3-only",
        action="store_true",
        help="Evaluate only Exp3 mixes (skip Exp1/Exp2 city×city cells).",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-users", type=int, default=None)
    p.add_argument(
        "--measures",
        nargs="+",
        default=list(TRAJECTORY_MEASURES),
        choices=sorted(set(REGISTERED_MEASURES)),
        help="Trajectory measures to compute (default: all trajectory measures).",
    )
    p.add_argument(
        "--only",
        type=str,
        default=None,
        help=(
            "Optional cells source__target (comma-separated). For Exp3 use "
            "mix_id__target_city, e.g. milan_shenzhen_to_zurich__zurich."
        ),
    )
    p.add_argument(
        "--window-mode",
        type=str,
        default="auto-equal",
        choices=("raw", "auto-equal", "equal", "equal-week-fixed"),
        help=(
            "Trajectory windowing for every selected cell (default: auto-equal). "
            "equal-week-fixed = fixed 7-day windows + Cartesian gen×real pair scoring "
            "(mean of per-pair scalars) on all Exp1/Exp2 cells (no duration-class gate). "
            "equal = legacy k=min(gen,real) pooling. raw = full spans."
        ),
    )
    p.add_argument(
        "--equal-window-days",
        type=int,
        default=7,
        help="Fixed window length when effective mode is equal-week-fixed (default: 7).",
    )
    p.add_argument(
        "--equal-window-stride-days",
        type=int,
        default=7,
        help="Window stride when effective mode is equal-week-fixed (default: 7).",
    )
    p.add_argument(
        "--graph-imn-mode",
        type=str,
        default="raw",
        choices=("raw", "equal-week"),
        help=(
            "Unused for trajectory window selection (kept for CLI compatibility with "
            "combined measure scripts). Pass --window-mode equal-week-fixed for the "
            "intended equal-week trajectory experiment."
        ),
    )

    p.add_argument(
        "--week-cities",
        type=str,
        default=",".join(DEFAULT_WEEK_CITIES),
    )
    p.add_argument(
        "--month-cities",
        type=str,
        default=",".join(DEFAULT_MONTH_CITIES),
    )
    p.add_argument(
        "--force-equal-cells",
        type=str,
        default=None,
        help=(
            "Optional backward-compatible override: comma-separated source__target cells "
            "forced to equal-week-fixed even when --window-mode is not equal-week-fixed. "
            "Not required for the intended equal-week trajectory batch."
        ),
    )
    p.add_argument(
        "--grid-cell-km",
        type=float,
        default=1.0,
        help="Metric grid cell size in km for HP/OD/PE (default: 1.0).",
    )
    p.add_argument(
        "--epr-step-minutes",
        type=int,
        default=60,
        choices=(30, 60),
        help="UrbanEPR/Smolak row timestep minutes (default: 60; must match CSVs).",
    )
    p.add_argument(
        "--competitor-run-root",
        type=Path,
        default=None,
        help=(
            "Optional donor run whose competitor CSVs are scored. "
            "Default: --run-root."
        ),
    )
    p.add_argument(
        "--fixed-real-user-ids",
        type=Path,
        default=None,
        help=(
            "JSON mapping target city to a fixed real user-id list. "
            "When omitted, cross-city cells keep the paper seed sampling."
        ),
    )
    args = p.parse_args()

    graph_requested = [m for m in args.measures if m in GRAPH_MEASURES]
    traj_requested = [m for m in args.measures if m in TRAJECTORY_MEASURES]
    if graph_requested:
        print(
            "error: graph/IMN measures are not supported in run_mobility_quality_batch "
            "under the trajectory real-reference policy. Requested graph measures: "
            f"{graph_requested}. Run graph measures via scripts/run_mobility_quality_graph_batch.py.",
            file=sys.stderr,
        )
        return 1
    if not traj_requested:
        print("error: no trajectory measures requested.", file=sys.stderr)
        return 1

    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    try:
        week_cities = _parse_city_set(args.week_cities, label="week-cities")
        month_cities = _parse_city_set(args.month_cities, label="month-cities")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    overlap = set(week_cities) & set(month_cities)
    if overlap:
        print(f"error: cities in both week and month sets: {sorted(overlap)}", file=sys.stderr)
        return 1

    try:
        datasets, config_path, run_raw = _load_datasets(args.run_root)
    except (FileNotFoundError, CohortResolutionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    from src.config.runtime_config import apply_runtime_config
    from src.metrics.fixed_reference import load_fixed_real_reference

    apply_runtime_config(run_raw)
    fixed_ref = args.fixed_real_user_ids
    eval_cfg = run_raw.get("evaluation") or {}
    fixed_cfg = eval_cfg.get("fixed_reference") or {}
    if fixed_ref is None and fixed_cfg.get("enabled") and fixed_cfg.get("real_user_ids_file"):
        fixed_ref = Path(str(fixed_cfg["real_user_ids_file"]))
    if fixed_ref is not None:
        load_fixed_real_reference(fixed_ref)
    competitor_run_root = args.competitor_run_root
    if competitor_run_root is None and fixed_cfg.get("competitor_donor_run"):
        competitor_run_root = Path(str(fixed_cfg["competitor_donor_run"]))

    only_cells = _parse_cell_list(args.only)
    force_equal_cells = _parse_cell_list(args.force_equal_cells) or []
    include_exp3 = bool(args.include_exp3 or args.exp3_only)
    include_exp1_exp2 = not bool(args.exp3_only)
    if args.exp3_only and args.include_exp3:
        print("note: --exp3-only implies Exp3 only; --include-exp3 is redundant")

    measures = tuple(traj_requested)
    print(f"Trajectory measures: {measures}")
    print(f"Config: {config_path.name} under {args.run_root}")
    print(
        f"include_exp1_exp2={include_exp1_exp2} include_exp3={include_exp3} "
        f"exp3_root={args.exp3_root}"
    )
    if force_equal_cells:
        print(
            "force_equal_cells="
            + ",".join(f"{s}__{t}" for s, t in force_equal_cells)
        )

    if int(args.equal_window_days) <= 0 or int(args.equal_window_stride_days) <= 0:
        print(
            "error: --equal-window-days and --equal-window-stride-days must be positive",
            file=sys.stderr,
        )
        return 1
    if float(args.grid_cell_km) <= 0:
        print("error: --grid-cell-km must be positive", file=sys.stderr)
        return 1

    print(f"grid_cell_km={float(args.grid_cell_km)}")
    print(f"epr_step_minutes={int(args.epr_step_minutes)}")

    t_batch = time.perf_counter()
    rc, audit_rows, phase_times = run_trajectory_batch_inprocess(
        cities=cities,
        run_root=args.run_root,
        exp1_root=args.exp1_root,
        exp2_root=args.exp2_root,
        datasets=datasets,
        config_path=config_path,
        run_raw=run_raw,
        dry_run=args.dry_run,
        max_users=args.max_users,
        measures=measures,
        window_mode=args.window_mode,
        graph_imn_mode=args.graph_imn_mode,
        week_cities=week_cities,
        month_cities=month_cities,
        only_cells=only_cells,
        force_equal_cells=force_equal_cells,
        equal_window_days=int(args.equal_window_days),
        equal_window_stride_days=int(args.equal_window_stride_days),
        grid_cell_km=float(args.grid_cell_km),
        epr_step_minutes=int(args.epr_step_minutes),
        include_exp1_exp2=include_exp1_exp2,
        include_exp3=include_exp3,
        exp3_root=args.exp3_root,
        competitor_run_root=competitor_run_root,
    )
    phase_times["total_batch_wall_s"] = time.perf_counter() - t_batch

    timing_name = (
        "mobility_quality_timing_summary_exp3.json"
        if args.exp3_only
        else "mobility_quality_timing_summary.json"
    )
    timing_path = args.run_root / timing_name
    timing_payload = {
        "execution": "in_process_trajectory_batch",
        "include_exp1_exp2": include_exp1_exp2,
        "include_exp3": include_exp3,
        "exp3_root": args.exp3_root,
        "phase_times_s": phase_times,
        "notes": {
            "cohort_resolution": (
                "Per-cell generated cohort discovery and real-reference matching "
                "(uses cached real IMN when primed)."
            ),
            "loading_real_imns": (
                "Per-target full real IMN parse on first use (cached via _READ_IMN_CACHE)."
            ),
            "loading_competitor_csvs": (
                "Per-target UrbanEPR/Smolak CSV parse on first use (cached via _CSV_FRAME_CACHE)."
            ),
            "loading_generated_trajectories": (
                "Per-cell generated trajectory CSV load/filter for the resolved cohort."
            ),
            "loading_real_imn_cohort": (
                "Per-cell filtering of the primed real IMN to the resolved real cohort."
            ),
            "loading_competitor_cohort": (
                "Per-cell UrbanEPR/Smolak frame filter to the evaluation cohort."
            ),
            "computing_measures": "Per-cell trajectory measure computation.",
            "writing_outputs": "Per-cell JSON/CSV writes.",
            "measure_computation": (
                "Wall time for run_trajectory_quality_cell (load+compute+write)."
            ),
            "total_batch_wall_s": "Full in-process batch wall time.",
        },
    }
    if not args.dry_run:
        timing_path.write_text(json.dumps(timing_payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote timing summary: {timing_path}")
        for key, val in phase_times.items():
            print(f"  timing.{key}: {val:.2f}s")

    audit_name = (
        "mobility_quality_path_audit_trajectory_exp3.csv"
        if args.exp3_only
        else "mobility_quality_path_audit_trajectory.csv"
    )
    audit_path = args.run_root / audit_name
    if audit_rows and not args.dry_run:
        fieldnames = [
            "experiment",
            "source",
            "target",
            "evaluation_mode",
            "generated_user_count_before_max_users",
            "generated_user_count_after_max_users",
            "generated_user_count",
            "max_users_limit",
            "selected_real_user_count",
            "matched_competitor_user_count",
            "competitor_max_users_behavior",
            "real_reference_city",
            "cross_city_sample_seed",
            "trajectory_window_mode_requested",
            "trajectory_window_mode_effective",
            "real_imn_file",
            "urban_epr_csv",
            "smolak_csv",
            "status",
        ]
        rows_out: List[Dict[str, object]] = list(audit_rows)
        if only_cells is not None and audit_path.is_file() and not args.exp3_only:
            existing = list(csv.DictReader(audit_path.open(encoding="utf-8")))
            updated = {(str(r.get("source")), str(r.get("target"))) for r in audit_rows}
            kept = [
                r
                for r in existing
                if (str(r.get("source")), str(r.get("target"))) not in updated
            ]
            rows_out = kept + [
                {k: row.get(k, "") for k in fieldnames} for row in audit_rows
            ]
        with audit_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows_out:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        print(f"Wrote path audit: {audit_path}")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
