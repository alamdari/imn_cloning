#!/usr/bin/env python3
"""
Run graph/IMN mobility quality measures for Exp1 (diagonal), Exp2 (off-diagonal),
and optionally Exp3 (multi-source mixes).

Uses pre-built IMN files under ``<run-root>/imn_from_trajectories/`` (full-period) and
optionally ``<run-root>/imn_from_trajectories_windowed/`` (equal-week: all cells).

Outputs under ``<run-root>/<exp1-root>/<city>/``, ``<run-root>/<exp2-root>/<source>__<target>/``,
and ``<run-root>/<exp3-root>/<mix_id>/``.

Real-reference policy (graph/IMN measures):

- Cohort is discovered from the generated IMN file (users that survived IMN reconstruction).
- Exp1 same-city: real = exact same user IDs as the generated IMN cohort.
- Exp2 / Exp3 cross-city: real = target-city IMN, matched-size cohort of N target users
  (N = generated IMN user count), sampled deterministically from the run seed.

UrbanEPR/Smolak competitor IMNs are per target city (sorted uid + optional --max-users).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.compute_mobility_quality_measures import (  # noqa: E402
    RunConfig,
    run_graph_quality_cell,
)
from scripts.exp3_cells import (  # noqa: E402
    Exp3Cell,
    discover_exp3_cells,
    exp3_generated_imn_path,
    exp3_output_dir,
    filter_exp3_cells,
)
from src.io.imn_loading import read_imn  # noqa: E402
from src.metrics.imn_cloning_cohort import (  # noqa: E402
    CohortResolutionError,
    load_run_config,
    resolve_graph_imn_real_reference,
    run_seed_from_config,
)
from src.metrics.equal_window import _READ_IMN_CACHE  # noqa: E402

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

DEFAULT_FULL_IMN_ROOT = "imn_from_trajectories"
DEFAULT_WINDOWED_IMN_ROOT = "imn_from_trajectories_windowed"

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


def _require_file(path: Path, *, context: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file ({context}): {path}")
    return path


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


def _trajectories_dir(run_root: Path, source: str, target: str) -> Path:
    if source == target:
        return run_root / "exp1_local_mobility" / target / "synthetic_trajectories"
    return run_root / "exp2_remote_mobility" / f"{source}__{target}" / "synthetic_trajectories"


def _output_dir(run_root: Path, source: str, target: str, exp1_root: str, exp2_root: str) -> Path:
    if source == target:
        return run_root / exp1_root / target
    return run_root / exp2_root / f"{source}__{target}"


def _generated_imn_path(run_root: Path, imn_root: str, source: str, target: str) -> Path:
    if source == target:
        return (
            run_root
            / imn_root
            / "imn_cloning"
            / "exp1_local_mobility"
            / target
            / "imns.json.gz"
        )
    return (
        run_root
        / imn_root
        / "imn_cloning"
        / "exp2_remote_mobility"
        / f"{source}__{target}"
        / "imns.json.gz"
    )


def _competitor_imn_paths(run_root: Path, imn_root: str, target: str) -> Tuple[Path, Path]:
    base = run_root / imn_root / "competitors"
    return (
        base / "urban_epr" / target / "imns.json.gz",
        base / "smolak" / target / "imns.json.gz",
    )


def _windowed_real_imn_path(real_imn: Path, target: str, run_root: Optional[Path] = None) -> Path:
    """Locate windowed real IMNs for *target*.

    Prefer ``inputs.imn_run_dir`` from the generation run config when present.
    Otherwise use the parent of ``datasets.<city>.imn`` when that IMN lives in
    ``<imn_run>/<city>/imn.json.gz``. A copy under the online run root is also
    accepted.
    """
    candidates: List[Path] = []
    if run_root is not None:
        try:
            raw, _cfg = load_run_config(run_root)
        except Exception:
            raw = {}
        imn_run = ((raw.get("inputs") or {}).get("imn_run_dir")) if isinstance(raw, dict) else None
        if imn_run:
            candidates.append(
                Path(str(imn_run))
                / "imn_from_trajectories_windowed"
                / target
                / "imns.json.gz"
            )
        candidates.append(
            Path(run_root)
            / "imn_from_trajectories_windowed"
            / target
            / "imns.json.gz"
        )
    candidates.append(
        real_imn.resolve().parent.parent
        / "imn_from_trajectories_windowed"
        / target
        / "imns.json.gz"
    )
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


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


def _effective_imn_root(
    *,
    source: str,
    target: str,
    graph_imn_mode: str,
    week_cities: Sequence[str],
    month_cities: Sequence[str],
    full_imn_root: str,
    windowed_imn_root: str,
    force_equal_cells: Optional[Sequence[Tuple[str, str]]] = None,
) -> str:
    """Choose IMN tree for graph measures.

    Under ``equal-week``, **every** selected cell (Exp1 and Exp2, including same-class
    month↔month such as Zurich↔Shenzhen) uses windowed IMNs. No duration-class gate.

    ``force_equal_cells`` is retained as an unused-compatible optional override that
    also selects the windowed root (redundant under equal-week).
    """
    del week_cities, month_cities  # retained for call-site compatibility
    if graph_imn_mode == "equal-week":
        return windowed_imn_root
    if force_equal_cells and (source, target) in set(force_equal_cells):
        return windowed_imn_root
    return full_imn_root


def _prime_real_imn_cache(real_imn_path: Path) -> None:
    key = str(real_imn_path.resolve())
    if key not in _READ_IMN_CACHE:
        _READ_IMN_CACHE[key] = read_imn(real_imn_path)


def _make_run_config(
    *,
    source: str,
    target: str,
    out_dir: Path,
    traj_dir: Path,
    real_imn: Path,
    real_graph_imn: Optional[Path],
    generated_imn: Path,
    urban_epr_imn: Path,
    smolak_imn: Path,
    measures: Tuple[str, ...],
    max_users: Optional[int],
    run_seed: int,
    cohort,
    graph_imn_mode: str = "raw",
) -> RunConfig:
    config = RunConfig(
        generated_trajectories_dir=traj_dir,
        urban_epr_csv=None,
        smolak_csv=None,
        real_imn_file=real_imn,
        real_graph_imn_file=real_graph_imn,
        output_dir=out_dir,
        target_city=target,
        source_city=source,
        round_decimals=5,
        epr_step_minutes=30,
        jsd_bins=50,
        max_users=max_users,
        measures=measures,
        generated_imn_file=generated_imn,
        urban_epr_imn_file=urban_epr_imn,
        smolak_imn_file=smolak_imn,
        graph_top_m=3,
        k_tm=10,
        k_dm=10,
        kmeans_seed=42,
        window_mode="raw",
        st_delta=15,
        st_include_empty=False,
        etr_delta_edge=2,
        grid_cell_km=1.0,
        run_seed=run_seed,
        graph_imn_mode=graph_imn_mode,
    )
    config.cohort = cohort
    return config


def run_graph_batch_inprocess(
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
    graph_imn_mode: str,
    full_imn_root: str,
    windowed_imn_root: str,
    week_cities: Sequence[str],
    month_cities: Sequence[str],
    only_cells: Optional[List[Tuple[str, str]]],
    force_equal_cells: Optional[List[Tuple[str, str]]] = None,
    include_exp1_exp2: bool = True,
    include_exp3: bool = False,
    exp3_root: str = "mobility_quality_exp3",
    competitor_run_root: Optional[Path] = None,
) -> Tuple[int, List[Dict[str, object]], Dict[str, float]]:
    run_seed = run_seed_from_config(run_raw)
    phase_times: Dict[str, float] = {}
    audit_rows: List[Dict[str, object]] = []
    rc = 0
    force_equal_set = set(force_equal_cells or [])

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
    target_real_imn: Dict[str, Path] = {}
    for target in targets:
        target_real_imn[target] = _resolve_real_imn(target, datasets, config_path)

    def _run_one_cell(
        *,
        tag: str,
        source: str,
        target: str,
        traj_dir: Path,
        out_dir: Path,
        generated_imn: Path,
    ) -> None:
        nonlocal rc
        imn_root = _effective_imn_root(
            source=source,
            target=target,
            graph_imn_mode=graph_imn_mode,
            week_cities=week_cities,
            month_cities=month_cities,
            full_imn_root=full_imn_root,
            windowed_imn_root=windowed_imn_root,
            force_equal_cells=force_equal_cells,
        )
        # generated_imn is passed in so Exp3 can use mix-specific paths while still
        # selecting full vs windowed root via graph_imn_mode.
        epr_imn, smolak_imn = _competitor_imn_paths(
            competitor_run_root or run_root, imn_root, target
        )
        real_imn = target_real_imn[target]
        real_graph_imn: Optional[Path] = None
        if imn_root == windowed_imn_root:
            real_graph_imn = _windowed_real_imn_path(real_imn, target, run_root)
        real_for_graph_cohort = real_graph_imn or real_imn

        print(f"\n[{tag}] {source} -> {target} -> {out_dir}")
        forced = (source, target) in force_equal_set
        print(
            f"  imn_root={imn_root} graph_imn_mode={graph_imn_mode}"
            + (" (force-equal-cells)" if forced else "")
        )
        if real_graph_imn is not None:
            print(f"  effective_graph_real_imn={real_for_graph_cohort}")

        audit: Dict[str, object] = {
            "experiment": tag,
            "source": source,
            "target": target,
            "graph_imn_mode": graph_imn_mode,
            "imn_root": imn_root,
            "generated_imn_file": str(generated_imn),
            "urban_epr_imn_file": str(epr_imn),
            "smolak_imn_file": str(smolak_imn),
            "configured_real_imn_file": str(real_imn),
            "effective_graph_real_imn_file": str(real_for_graph_cohort),
            "real_imn_file": str(real_imn),
            "real_graph_imn_file": str(real_graph_imn) if real_graph_imn else "",
            "generated_trajectories_dir": str(traj_dir),
            "status": "ok",
        }

        try:
            _require_file(generated_imn, context=f"generated IMN {source}->{target}")
            _require_file(epr_imn, context=f"UrbanEPR IMN ({target})")
            _require_file(smolak_imn, context=f"Smolak IMN ({target})")
            if real_graph_imn is not None:
                _require_file(real_graph_imn, context=f"windowed real IMN ({target})")
        except FileNotFoundError as exc:
            msg = str(exc)
            # Equal-week scoring uses windowed IMNs. Cells that only have a full-period
            # tree (Exp1, same-class Exp2) should not fail the whole seed.
            if "generated IMN" in msg:
                print(f"[skip] {source}->{target}: {exc}")
                audit["status"] = f"skipped_missing_generated: {exc}"
                audit_rows.append(audit)
                return
            print(f"[error] {source}->{target}: {exc}")
            audit["status"] = f"error: {exc}"
            audit_rows.append(audit)
            rc = 1
            return

        summary_path = out_dir / "summary.json"
        if summary_path.is_file() and not dry_run:
            print(f"  skip existing {summary_path}")
            audit["status"] = "skipped_existing"
            audit_rows.append(audit)
            return

        if dry_run:
            print(
                f"  dry-run: would resolve cohort from {generated_imn} "
                f"with effective_graph_real_imn={real_for_graph_cohort} seed={run_seed}"
            )
            audit_rows.append(audit)
            return

        try:
            _prime_real_imn_cache(real_for_graph_cohort)

            t0 = time.perf_counter()
            cohort = resolve_graph_imn_real_reference(
                source_city=source,
                target_city=target,
                generated_imn_file=generated_imn,
                real_imn_file=real_for_graph_cohort,
                run_seed=run_seed,
                generated_trajectories_dir=traj_dir if traj_dir.is_dir() else None,
                max_users=max_users,
                real_imns=_READ_IMN_CACHE.get(str(real_for_graph_cohort.resolve())),
            )
            phase_times["cohort_resolution"] = phase_times.get("cohort_resolution", 0.0) + (
                time.perf_counter() - t0
            )

            config = _make_run_config(
                source=source,
                target=target,
                out_dir=out_dir,
                traj_dir=traj_dir,
                real_imn=real_imn,
                real_graph_imn=real_graph_imn,
                generated_imn=generated_imn,
                urban_epr_imn=epr_imn,
                smolak_imn=smolak_imn,
                measures=measures,
                max_users=max_users,
                run_seed=run_seed,
                cohort=cohort,
                graph_imn_mode=graph_imn_mode,
            )

            t0 = time.perf_counter()
            _results, cohort_audit = run_graph_quality_cell(config, graph_codes=measures)
            phase_times["measure_computation"] = phase_times.get("measure_computation", 0.0) + (
                time.perf_counter() - t0
            )

            audit.update(cohort_audit)
            audit_rows.append(audit)
            print(
                f"  cohort: mode={cohort_audit['evaluation_mode']} "
                f"traj={cohort_audit.get('generated_trajectory_user_count')} "
                f"imn={cohort_audit.get('generated_imn_user_count')} "
                f"evaluated={cohort_audit['generated_user_count_after_max_users']} "
                f"imn_loaded={cohort_audit.get('matched_imn_user_count')} "
                f"real_loaded={cohort_audit.get('matched_real_graph_user_count')}"
            )
        except (CohortResolutionError, FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[error] {source}->{target}: {exc}")
            audit["status"] = f"error: {exc}"
            audit_rows.append(audit)
            rc = 1

    for source, target in cells:
        traj_dir = _trajectories_dir(run_root, source, target)
        out_dir = _output_dir(run_root, source, target, exp1_root, exp2_root)
        imn_root = _effective_imn_root(
            source=source,
            target=target,
            graph_imn_mode=graph_imn_mode,
            week_cities=week_cities,
            month_cities=month_cities,
            full_imn_root=full_imn_root,
            windowed_imn_root=windowed_imn_root,
            force_equal_cells=force_equal_cells,
        )
        generated_imn = _generated_imn_path(run_root, imn_root, source, target)
        tag = "exp1" if source == target else "exp2"
        _run_one_cell(
            tag=tag,
            source=source,
            target=target,
            traj_dir=traj_dir,
            out_dir=out_dir,
            generated_imn=generated_imn,
        )

    for cell in exp3_cells:
        imn_root = _effective_imn_root(
            source=cell.source_label,
            target=cell.target_city,
            graph_imn_mode=graph_imn_mode,
            week_cities=week_cities,
            month_cities=month_cities,
            full_imn_root=full_imn_root,
            windowed_imn_root=windowed_imn_root,
            force_equal_cells=force_equal_cells,
        )
        generated_imn = exp3_generated_imn_path(run_root, imn_root, cell.mix_id)
        _run_one_cell(
            tag="exp3",
            source=cell.source_label,
            target=cell.target_city,
            traj_dir=cell.traj_dir,
            out_dir=exp3_output_dir(run_root, exp3_root, cell.mix_id),
            generated_imn=generated_imn,
        )

    return rc, audit_rows, phase_times



def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-root",
        type=Path,
        required=True,
    )
    p.add_argument("--cities", type=str, default=",".join(PAPER_FINAL_THREE))
    p.add_argument("--exp1-root", type=str, default="mobility_quality_exp1_raw_imn_only")
    p.add_argument("--exp2-root", type=str, default="mobility_quality_exp2_raw_imn_only")
    p.add_argument(
        "--exp3-root",
        type=str,
        default="mobility_quality_exp3_raw_imn_only",
        help="Output root for Exp3 multi-source graph cells (under --run-root).",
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
        default=list(DEFAULT_GRAPH_MEASURES),
        choices=sorted(set(GRAPH_MEASURES)),
        help="Graph/IMN measures to compute.",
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
        "--graph-imn-mode",
        type=str,
        default="raw",
        choices=("raw", "equal-week"),
        help=(
            "IMN tree selection: raw=full-period imn_from_trajectories; "
            "equal-week=windowed IMNs for every selected cell (Exp1 and Exp2; "
            "Cartesian gen×real pair scoring when UIDs are windowed; "
            "no duration-class gate)."
        ),
    )
    p.add_argument(
        "--full-imn-root",
        type=str,
        default=DEFAULT_FULL_IMN_ROOT,
        help="Subdir under run-root with full-period built IMNs.",
    )
    p.add_argument(
        "--windowed-imn-root",
        type=str,
        default=DEFAULT_WINDOWED_IMN_ROOT,
        help=(
            "Subdir under the online run-root with windowed generated/competitor IMNs. "
            "Windowed real IMNs are resolved from the imn_generation run next to "
            "datasets.<city>.imn (…/imn_from_trajectories_windowed/<city>/)."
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
            "Optional backward-compatible override: comma-separated source__target "
            "cells forced onto windowed IMNs. Not required under "
            "graph-imn-mode=equal-week (all cells already use windowed IMNs)."
        ),
    )
    p.add_argument(
        "--competitor-run-root",
        type=Path,
        default=None,
        help="Optional donor run whose competitor IMNs are scored. Default: --run-root.",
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
    if not graph_requested:
        print("error: no graph measures requested.", file=sys.stderr)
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

    measures = tuple(graph_requested)
    print(f"Graph measures: {measures}")
    print(f"Config: {config_path.name} under {args.run_root}")
    print(f"graph_imn_mode={args.graph_imn_mode}")
    print(
        f"include_exp1_exp2={include_exp1_exp2} include_exp3={include_exp3} "
        f"exp3_root={args.exp3_root}"
    )
    if force_equal_cells:
        print(
            "force_equal_cells="
            + ",".join(f"{s}__{t}" for s, t in force_equal_cells)
        )

    t_batch = time.perf_counter()
    rc, audit_rows, phase_times = run_graph_batch_inprocess(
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
        graph_imn_mode=args.graph_imn_mode,
        full_imn_root=args.full_imn_root,
        windowed_imn_root=args.windowed_imn_root,
        week_cities=week_cities,
        month_cities=month_cities,
        only_cells=only_cells,
        force_equal_cells=force_equal_cells,
        include_exp1_exp2=include_exp1_exp2,
        include_exp3=include_exp3,
        exp3_root=args.exp3_root,
        competitor_run_root=competitor_run_root,
    )
    phase_times["total_batch_wall_s"] = time.perf_counter() - t_batch

    timing_name = (
        "mobility_quality_graph_timing_summary_exp3.json"
        if args.exp3_only
        else "mobility_quality_graph_timing_summary.json"
    )
    timing_path = args.run_root / timing_name
    timing_payload = {
        "execution": "in_process_graph_batch",
        "graph_imn_mode": args.graph_imn_mode,
        "full_imn_root": args.full_imn_root,
        "windowed_imn_root": args.windowed_imn_root,
        "include_exp1_exp2": include_exp1_exp2,
        "include_exp3": include_exp3,
        "exp3_root": args.exp3_root,
        "phase_times_s": phase_times,
    }
    if not args.dry_run:
        timing_path.write_text(json.dumps(timing_payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote timing summary: {timing_path}")
        for key, val in phase_times.items():
            print(f"  timing.{key}: {val:.2f}s")

    audit_name = (
        "mobility_quality_path_audit_graph_exp3.csv"
        if args.exp3_only
        else "mobility_quality_path_audit_graph.csv"
    )
    audit_path = args.run_root / audit_name
    if audit_rows and not args.dry_run:
        fieldnames = [
            "experiment",
            "source",
            "target",
            "graph_imn_mode",
            "imn_root",
            "evaluation_mode",
            "generated_trajectory_user_count",
            "generated_imn_user_count",
            "generated_user_count_before_max_users",
            "generated_user_count_after_max_users",
            "selected_real_user_count",
            "matched_imn_user_count",
            "matched_imn_base_user_count",
            "matched_real_graph_user_count",
            "matched_urban_epr_user_count",
            "matched_smolak_user_count",
            "generated_imn_file",
            "urban_epr_imn_file",
            "smolak_imn_file",
            "configured_real_imn_file",
            "effective_graph_real_imn_file",
            "real_imn_file",
            "real_graph_imn_file",
            "generated_trajectories_dir",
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
