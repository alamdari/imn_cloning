#!/usr/bin/env python3
"""Run IMN-Cloning pipeline stages independently or as the paper protocol.

Stages write trajectories, IMNs, numerical measures, road-load counts,
runtime statistics, and provenance. Plotting is not part of this tool.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.config.evaluation_calendars import intended_evaluation_period  # noqa: E402
from src.config.runtime_config import apply_runtime_config, load_yaml  # noqa: E402
from src.provenance import write_provenance  # noqa: E402

STAGES = (
    "build_imn",
    "poi",
    "offline",
    "generate",
    "competitors",
    "imn_full",
    "imn_windowed",
    "measures",
    "road_load",
    "audit",
)

PAPER_FULL_PERIOD_IMN = (
    "exp1/milan,exp1/zurich,exp1/shenzhen,exp2/zurich__shenzhen,exp2/shenzhen__zurich"
)
PAPER_WINDOWED_IMN = (
    "exp2/milan__zurich,exp2/milan__shenzhen,exp2/zurich__milan,exp2/shenzhen__milan,"
    "exp2/zurich__shenzhen,exp2/shenzhen__zurich,"
    "exp3/relcal_milan_shenzhen_to_zurich,exp3/relcal_milan_zurich_to_shenzhen,"
    "exp3/relcal_zurich_shenzhen_to_milan"
)
TRAJ_MEASURES = ("JL", "TL", "SD", "RG", "VL", "FL", "HP", "OD", "PE", "RE")
GRAPH_MEASURES = (
    "FA",
    "NI_n_nodes",
    "NI_n_edges",
    "NI_total_transitions",
    "NI_density",
    "NI_reciprocity",
    "NI_avg_degree",
    "NI_diameter",
    "TM",
    "DM",
    "ST2",
    "ST5",
    "ST10",
    "ST15",
    "SA_HWO",
    "ETR",
)


def _python() -> str:
    return sys.executable


def _run(cmd: Sequence[str], *, dry_run: bool) -> int:
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return 0
    proc = subprocess.run(list(cmd), cwd=str(_REPO))
    return int(proc.returncode)


def _cities(config: Dict[str, Any]) -> List[str]:
    keys = list((config.get("cohort") or {}).get("dataset_keys") or [])
    if keys:
        return [str(k) for k in keys]
    return [str(k) for k in (config.get("datasets") or {})]


def _duration_city_lists(cities: Sequence[str]) -> tuple[str, str]:
    week: List[str] = []
    month: List[str] = []
    for city in cities:
        start, end = intended_evaluation_period(city)
        days = (end - start).days + 1
        (week if days <= 7 else month).append(city)
    return ",".join(week), ",".join(month)


def _latest_run(output_root: Path) -> Path:
    runs = sorted((p for p in output_root.iterdir() if p.is_dir()), key=lambda p: p.name)
    if not runs:
        raise FileNotFoundError(f"No generation runs under {output_root}")
    return runs[-1]


def _resolve_run_root(config: Dict[str, Any], explicit: Optional[Path]) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    output_root = Path(str(config.get("output_root") or "results/online_generation"))
    if not output_root.is_absolute():
        output_root = (_REPO / output_root).resolve()
    run_id = config.get("run_id")
    if run_id:
        return (output_root / str(run_id)).resolve()
    return _latest_run(output_root)


def _evaluation(config: Dict[str, Any]) -> Dict[str, Any]:
    return dict(config.get("evaluation") or {})


def _inputs(config: Dict[str, Any]) -> Dict[str, Any]:
    return dict(config.get("inputs") or {})


def stage_build_imn(config: Dict[str, Any], *, dry_run: bool) -> int:
    cities = _cities(config)
    builders = {
        "milan": [
            _python(),
            str(_REPO / "scripts" / "build_imn_milan_no_border_hw.py"),
        ],
        "zurich": [
            _python(),
            str(_REPO / "scripts" / "build_imn_mobis_city_trips.py"),
            "--city",
            "zurich",
        ],
        "shenzhen": [
            _python(),
            str(_REPO / "scripts" / "build_imn_shenzhen.py"),
        ],
    }
    rc = 0
    for city in cities:
        cmd = list(builders.get(city) or [])
        if not cmd:
            print(
                f"ERROR: no built-in IMN builder for {city!r}. "
                "Build the IMN with the city dataset tools, then continue.",
                file=sys.stderr,
            )
            return 2
        datasets = config.get("datasets") or {}
        entry = datasets.get(city) or {}
        if entry.get("imn"):
            if city == "milan":
                cmd.extend(["--final-imn-out", str(entry["imn"])])
            elif city == "shenzhen":
                cmd.extend(["--imn-out", str(entry["imn"])])
            else:
                cmd.extend(["--output", str(entry["imn"])])
        if entry.get("original_trajectories_dir"):
            if city == "zurich":
                cmd.extend(["--trajectories-dir", str(entry["original_trajectories_dir"])])
            else:
                cmd.extend(["--traj-dir", str(entry["original_trajectories_dir"])])
        if city == "milan" and entry.get("raw_gps"):
            cmd.extend(["--gps-csv", str(entry["raw_gps"])])
        if city == "shenzhen" and entry.get("raw_csv"):
            cmd.extend(["--raw-csv", str(entry["raw_csv"])])
        if city == "zurich":
            if entry.get("legs_csv"):
                cmd.extend(["--legs-path", str(entry["legs_csv"])])
            if entry.get("participants_csv"):
                cmd.extend(["--participants-path", str(entry["participants_csv"])])
        rc = _run(cmd, dry_run=dry_run) or rc
        if rc:
            return rc
    return rc


def stage_poi(config: Dict[str, Any], config_path: Path, *, dry_run: bool) -> int:
    defaults = config.get("defaults") or {}
    rc = 0
    for city in _cities(config):
        entry = (config.get("datasets") or {}).get(city) or {}
        imn = entry.get("imn")
        poi = entry.get("poi")
        if not imn or not poi:
            print(f"ERROR: datasets.{city} needs imn and poi paths", file=sys.stderr)
            return 2
        cmd = [
            _python(),
            str(_REPO / "add_poi_to_imns.py"),
            str(imn),
            str(poi),
            "--city",
            "shenzhen" if city == "shenzhen" else city,
            "--config",
            str(config_path),
            "--osm-backend",
            str(defaults.get("osm_backend") or "pbf"),
        ]
        if defaults.get("pbf_cache_dir"):
            cmd.extend(["--pbf-cache-dir", str(defaults["pbf_cache_dir"])])
        if defaults.get("pbf_feature_mode"):
            cmd.extend(["--pbf-feature-mode", str(defaults["pbf_feature_mode"])])
        if defaults.get("pbf_processing_mode"):
            cmd.extend(["--pbf-processing-mode", str(defaults["pbf_processing_mode"])])
        if defaults.get("pbf_allow_download") is False:
            cmd.append("--pbf-no-download")
        if defaults.get("osmium_bin"):
            cmd.extend(["--osmium-bin", str(defaults["osmium_bin"])])
        timing = _REPO / "results" / "poi_timing" / f"{city}.json"
        cmd.extend(["--area-name", city, "--timing-json", str(timing)])
        rc = _run(cmd, dry_run=dry_run) or rc
        if rc:
            return rc
    return rc


def stage_offline(config: Dict[str, Any], *, dry_run: bool) -> int:
    defaults = config.get("defaults") or {}
    root = Path(str(defaults.get("offline_models_root") or "data/offline_models"))
    rc = 0
    for city in _cities(config):
        entry = (config.get("datasets") or {}).get(city) or {}
        cmd = [
            _python(),
            str(_REPO / "scripts" / "build_offline_source_model.py"),
            "--imn-file",
            str(entry.get("imn")),
            "--poi-file",
            str(entry.get("poi")),
            "--output-dir",
            str(root),
            "--area-name",
            city,
            "--seed",
            str(int(defaults.get("seed") or 42)),
        ]
        rc = _run(cmd, dry_run=dry_run) or rc
        if rc:
            return rc
    return rc


def stage_generate(config_path: Path, config: Dict[str, Any], *, dry_run: bool) -> int:
    cmd = [
        _python(),
        str(_REPO / "scripts" / "run_generation_experiments.py"),
        "--config",
        str(config_path),
    ]
    defaults = config.get("defaults") or {}
    if defaults.get("seed") is not None:
        cmd.extend(["--override", f"defaults.seed={int(defaults['seed'])}"])
    if dry_run:
        cmd.append("--dry-run")
    return _run(cmd, dry_run=False)


def stage_competitors(
    config: Dict[str, Any],
    run_root: Path,
    *,
    dry_run: bool,
) -> int:
    defaults = config.get("defaults") or {}
    inputs = _inputs(config)
    imn_run_dir = inputs.get("imn_run_dir")
    if not imn_run_dir:
        print("ERROR: inputs.imn_run_dir is required for the competitors stage", file=sys.stderr)
        return 2
    imn_run_dir = str(Path(str(imn_run_dir)).expanduser().resolve())
    cmd = [
        _python(),
        str(_REPO / "scripts" / "run_competitors_for_generation_run.py"),
        "--run-root",
        str(run_root),
        "--seed",
        str(int(defaults.get("seed") or 42)),
        "--imn-run-dir",
        str(imn_run_dir),
        "--n-users",
        str(int(_evaluation(config).get("max_users") or defaults.get("num_users") or 1000)),
        "--cities",
        ",".join(_cities(config)),
        "--run-log-dir",
        str(
            run_root
            / "logs"
            / f"competitors_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        ),
    ]
    data_dir = ((config.get("datasets") or {}).get(_cities(config)[0]) or {}).get("data_dir")
    if data_dir:
        cmd.extend(["--data-dir", str(data_dir)])
    if dry_run:
        cmd.append("--dry-run")
    return _run(cmd, dry_run=False)


def _max_users_args(config: Dict[str, Any]) -> List[str]:
    evaluation = _evaluation(config)
    if evaluation.get("max_users") is None:
        return []
    return ["--max-users", str(int(evaluation["max_users"]))]


def stage_imn_full(config: Dict[str, Any], run_root: Path, *, dry_run: bool) -> int:
    evaluation = _evaluation(config)
    cells = evaluation.get("full_period_cells")
    if cells is None:
        cells = PAPER_FULL_PERIOD_IMN.split(",")
    cmd = [
        _python(),
        str(_REPO / "scripts" / "build_imns_from_generation_run.py"),
        "--run-root",
        str(run_root),
        "--only",
        "all",
        "--generated-cells",
        ",".join(str(c) for c in cells),
        *_max_users_args(config),
    ]
    if dry_run:
        cmd.append("--dry-run")
    return _run(cmd, dry_run=False)


def stage_imn_windowed(config: Dict[str, Any], run_root: Path, *, dry_run: bool) -> int:
    evaluation = _evaluation(config)
    cells = evaluation.get("windowed_cells")
    if cells is None:
        cells = PAPER_WINDOWED_IMN.split(",")
    cmd = [
        _python(),
        str(_REPO / "scripts" / "build_windowed_imns_from_generation_run.py"),
        "--run-root",
        str(run_root),
        "--only",
        "all",
        "--window-days",
        str(int(evaluation.get("window_days") or 7)),
        "--window-stride-days",
        str(int(evaluation.get("window_stride_days") or 7)),
        "--generated-cells",
        ",".join(str(c) for c in cells),
        *_max_users_args(config),
    ]
    if dry_run:
        cmd.append("--dry-run")
    rc = _run(cmd, dry_run=False)
    if rc:
        return rc
    inputs = _inputs(config)
    imn_run_dir = inputs.get("imn_run_dir")
    real_root = Path(str(imn_run_dir)).expanduser().resolve() if imn_run_dir else run_root
    real_cmd = [
        _python(),
        str(_REPO / "scripts" / "build_windowed_imns_from_generation_run.py"),
        "--run-root",
        str(real_root),
        "--only",
        "real",
        "--window-days",
        str(int(evaluation.get("window_days") or 7)),
        "--window-stride-days",
        str(int(evaluation.get("window_stride_days") or 7)),
    ]
    have_real = False
    for city in _cities(config):
        traj = ((config.get("datasets") or {}).get(city) or {}).get("original_trajectories_dir")
        if imn_run_dir:
            candidate = Path(str(imn_run_dir)).expanduser().resolve() / city / "trajectories"
            if candidate.is_dir() or dry_run:
                traj = str(candidate)
        if traj:
            real_cmd.extend(["--real-trajectories", f"{city}={traj}"])
            have_real = True
    if not have_real:
        return rc
    if dry_run:
        real_cmd.append("--dry-run")
    return _run(real_cmd, dry_run=False)


def _measure_common(config: Dict[str, Any], run_root: Path) -> List[str]:
    cities = _cities(config)
    week, month = _duration_city_lists(cities)
    # The batch CLIs require both lists and reject overlap. Unused labels are fine.
    if not week:
        week = "milan" if "milan" not in month.split(",") else "week_city"
    if not month:
        month = "zurich" if "zurich" not in week.split(",") else "month_city"
    evaluation = _evaluation(config)
    cmd = [
        "--run-root",
        str(run_root),
        "--cities",
        ",".join(cities),
        *_max_users_args(config),
        "--week-cities",
        week,
        "--month-cities",
        month,
    ]
    fixed = evaluation.get("fixed_reference") or {}
    if fixed.get("enabled") and fixed.get("real_user_ids_file"):
        cmd.extend(["--fixed-real-user-ids", str(fixed["real_user_ids_file"])])
    if fixed.get("competitor_donor_run"):
        cmd.extend(["--competitor-run-root", str(fixed["competitor_donor_run"])])
    return cmd


def stage_measures(config: Dict[str, Any], run_root: Path, *, dry_run: bool) -> int:
    evaluation = _evaluation(config)
    raw_cells = evaluation.get("raw_measure_cells")
    if raw_cells is None:
        raw_cells = []
    equal_cells = evaluation.get("equal_week_measure_cells")
    if equal_cells is None:
        equal_cells = []
    epr = str(int(evaluation.get("epr_step_minutes") or 60))
    grid = str(float(evaluation.get("grid_cell_km") or 1.0))
    days = str(int(evaluation.get("window_days") or 7))
    stride = str(int(evaluation.get("window_stride_days") or 7))
    common = _measure_common(config, run_root)
    jobs: List[List[str]] = []
    if raw_cells:
        jobs.append(
            [
                _python(),
                str(_REPO / "scripts" / "run_mobility_quality_batch.py"),
                *common,
                "--only",
                ",".join(str(c) for c in raw_cells),
                "--exp1-root",
                "mobility_quality_exp1_raw_traj_only",
                "--exp2-root",
                "mobility_quality_exp2_raw_traj_only",
                "--window-mode",
                "raw",
                "--epr-step-minutes",
                epr,
                "--grid-cell-km",
                grid,
                "--measures",
                *TRAJ_MEASURES,
            ]
        )
        jobs.append(
            [
                _python(),
                str(_REPO / "scripts" / "run_mobility_quality_graph_batch.py"),
                *common,
                "--only",
                ",".join(str(c) for c in raw_cells),
                "--exp1-root",
                "mobility_quality_exp1_raw_imn_only",
                "--exp2-root",
                "mobility_quality_exp2_raw_imn_only",
                "--graph-imn-mode",
                "raw",
                "--measures",
                *GRAPH_MEASURES,
            ]
        )
    if equal_cells:
        jobs.append(
            [
                _python(),
                str(_REPO / "scripts" / "run_mobility_quality_batch.py"),
                *common,
                "--only",
                ",".join(str(c) for c in equal_cells),
                "--exp1-root",
                "mobility_quality_exp1_equal_week_traj_only",
                "--exp2-root",
                "mobility_quality_exp2_equal_week_traj_only",
                "--window-mode",
                "equal-week-fixed",
                "--equal-window-days",
                days,
                "--equal-window-stride-days",
                stride,
                "--epr-step-minutes",
                epr,
                "--grid-cell-km",
                grid,
                "--measures",
                *TRAJ_MEASURES,
            ]
        )
        jobs.append(
            [
                _python(),
                str(_REPO / "scripts" / "run_mobility_quality_graph_batch.py"),
                *common,
                "--only",
                ",".join(str(c) for c in equal_cells),
                "--exp1-root",
                "mobility_quality_exp1_equal_week_imn_only",
                "--exp2-root",
                "mobility_quality_exp2_equal_week_imn_only",
                "--graph-imn-mode",
                "equal-week",
                "--measures",
                *GRAPH_MEASURES,
            ]
        )
    exp3_enabled = bool((config.get("experiment_3_multi_source") or {}).get("enabled", False))
    if evaluation.get("equal_week_exp3", True) and exp3_enabled:
        jobs.append(
            [
                _python(),
                str(_REPO / "scripts" / "run_mobility_quality_batch.py"),
                *common,
                "--exp3-only",
                "--exp3-root",
                "mobility_quality_exp3_equal_week_traj_only",
                "--window-mode",
                "equal-week-fixed",
                "--equal-window-days",
                days,
                "--equal-window-stride-days",
                stride,
                "--epr-step-minutes",
                epr,
                "--grid-cell-km",
                grid,
                "--measures",
                *TRAJ_MEASURES,
            ]
        )
        jobs.append(
            [
                _python(),
                str(_REPO / "scripts" / "run_mobility_quality_graph_batch.py"),
                *common,
                "--exp3-only",
                "--exp3-root",
                "mobility_quality_exp3_equal_week_imn_only",
                "--graph-imn-mode",
                "equal-week",
                "--measures",
                *GRAPH_MEASURES,
            ]
        )
    rc = 0
    for cmd in jobs:
        if dry_run:
            print("+", " ".join(cmd), flush=True)
            continue
        rc = _run(cmd, dry_run=False) or rc
        if rc:
            return rc
    return rc


def stage_road_load(config: Dict[str, Any], run_root: Path, *, dry_run: bool) -> int:
    road = config.get("road_load") or {}
    if road.get("enabled") is False:
        print("road_load disabled in config")
        return 0
    cities = _cities(config)
    methods = road.get("methods") or ["imn", "real", "urban_epr", "smolak"]
    data_dir = ((config.get("datasets") or {}).get(cities[0]) or {}).get("data_dir")
    cmd = [
        _python(),
        str(_REPO / "scripts" / "compute_road_load_td_for_run.py"),
        "--run-root",
        str(run_root),
        "--cities",
        ",".join(cities),
        "--methods",
        ",".join(str(m) for m in methods),
        "--max-users",
        str(int(_evaluation(config).get("max_users") or road.get("max_users") or 1000)),
    ]
    if data_dir:
        cmd.extend(["--data-dir", str(data_dir)])
    if dry_run:
        cmd.append("--dry-run")
    rc = _run(cmd, dry_run=False)
    if rc:
        return rc
    equal_cells = _evaluation(config).get("equal_week_measure_cells") or []
    cross = [c for c in equal_cells if "__" in str(c)]
    if cross:
        cmd2 = [
            _python(),
            str(_REPO / "scripts" / "compute_road_load_td_for_run.py"),
            "--run-root",
            str(run_root),
            "--exp2-only",
            "--exp2-cells",
            ",".join(str(c) for c in cross),
            "--max-users",
            str(int(road.get("max_users") or 1000)),
        ]
        if data_dir:
            cmd2.extend(["--data-dir", str(data_dir)])
        if dry_run:
            cmd2.append("--dry-run")
        rc = _run(cmd2, dry_run=False)
        if rc:
            return rc
    exp3_enabled = bool((config.get("experiment_3_multi_source") or {}).get("enabled", False))
    if not exp3_enabled:
        return rc
    cmd3 = [
        _python(),
        str(_REPO / "scripts" / "compute_road_load_td_for_run.py"),
        "--run-root",
        str(run_root),
        "--exp3-only",
        "--max-users",
        str(int(road.get("max_users") or 1000)),
    ]
    if data_dir:
        cmd3.extend(["--data-dir", str(data_dir)])
    if dry_run:
        cmd3.append("--dry-run")
    return _run(cmd3, dry_run=False)


def stage_audit(run_root: Path, *, dry_run: bool) -> int:
    cmd = [
        _python(),
        str(_REPO / "scripts" / "audit_generation_trajectory_outputs.py"),
        "--run-root",
        str(run_root),
    ]
    return _run(cmd, dry_run=dry_run)


def _ensure_osmium(config: Dict[str, Any]) -> None:
    defaults = config.get("defaults") or {}
    if defaults.get("osmium_bin"):
        os.environ["OSMIUM_BIN"] = str(defaults["osmium_bin"])
        return
    if os.environ.get("OSMIUM_BIN"):
        return
    found = shutil.which("osmium")
    if found:
        os.environ["OSMIUM_BIN"] = found


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO / "config" / "example_paper.yaml",
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=STAGES + ("all",),
        help="Stage to run. Repeatable. Default: all stages in order.",
    )
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="Print stage names and exit.",
    )
    args = parser.parse_args(argv)
    if args.list_stages:
        print("\n".join(STAGES))
        return 0
    if not args.config.is_file():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 2

    config = load_yaml(args.config)
    apply_runtime_config(config)
    _ensure_osmium(config)
    stages = list(args.stage or ["all"])
    if "all" in stages:
        stages = list(STAGES)

    started = time.perf_counter()
    run_root: Optional[Path] = args.run_root
    stage_records: List[Dict[str, Any]] = []
    rc = 0
    for stage in stages:
        t0 = time.perf_counter()
        print(f"=== stage {stage} ===", flush=True)
        if stage == "build_imn":
            rc = stage_build_imn(config, dry_run=args.dry_run)
        elif stage == "poi":
            rc = stage_poi(config, args.config, dry_run=args.dry_run)
        elif stage == "offline":
            rc = stage_offline(config, dry_run=args.dry_run)
        elif stage == "generate":
            rc = stage_generate(args.config, config, dry_run=args.dry_run)
            if rc == 0 and not args.dry_run:
                run_root = _resolve_run_root(config, args.run_root)
        else:
            if run_root is None:
                try:
                    run_root = _resolve_run_root(config, args.run_root)
                except FileNotFoundError as exc:
                    print(f"ERROR: {exc}", file=sys.stderr)
                    return 2
            if stage == "competitors":
                rc = stage_competitors(config, run_root, dry_run=args.dry_run)
            elif stage == "imn_full":
                rc = stage_imn_full(config, run_root, dry_run=args.dry_run)
            elif stage == "imn_windowed":
                rc = stage_imn_windowed(config, run_root, dry_run=args.dry_run)
            elif stage == "measures":
                rc = stage_measures(config, run_root, dry_run=args.dry_run)
            elif stage == "road_load":
                rc = stage_road_load(config, run_root, dry_run=args.dry_run)
            elif stage == "audit":
                rc = stage_audit(run_root, dry_run=args.dry_run)
            else:
                print(f"Unknown stage {stage}", file=sys.stderr)
                return 2
        stage_records.append(
            {
                "stage": stage,
                "exit_code": rc,
                "runtime_s": round(time.perf_counter() - t0, 4),
            }
        )
        if rc:
            break

    out_dir = run_root if run_root is not None else (_REPO / "results")
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = out_dir / "pipeline_resolved_config.yaml"
        resolved_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        summary = {
            "written_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "stages": stage_records,
            "runtime_s": round(time.perf_counter() - started, 4),
            "exit_code": rc,
            "seed": (config.get("defaults") or {}).get("seed"),
        }
        (out_dir / "pipeline_runtime.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        inputs = [args.config.resolve()]
        for city in _cities(config):
            entry = (config.get("datasets") or {}).get(city) or {}
            for field in ("imn", "poi", "raw_gps", "raw_csv", "legs_csv"):
                if entry.get(field):
                    inputs.append(Path(str(entry[field])))
        write_provenance(
            out_dir / "pipeline_provenance.json",
            stage="pipeline",
            seed=(config.get("defaults") or {}).get("seed"),
            resolved_config=config,
            inputs=inputs,
            runtime_s=summary["runtime_s"],
            extra={"stages": stage_records, "exit_code": rc},
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
