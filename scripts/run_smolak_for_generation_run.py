#!/usr/bin/env python3
"""Standalone Smolak 3W-Full runner for an existing IMN-Cloning online run.

Writes hourly competitor trajectories under::

    <run-root>/competitors/smolak/{milan,shenzhen,zurich}/

Does not call the generation runner, does not write to stable ``data/``
aliases, and refuses existing Smolak outputs by default.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_SMOLAK_CODE = _REPO / "competitors" / "SmolakK-sCDR"
if str(_SMOLAK_CODE) not in sys.path:
    sys.path.insert(0, str(_SMOLAK_CODE))

import smolak_imn_adapter as adapter  # noqa: E402

PUBLIC_CITIES: Tuple[str, ...] = adapter.PUBLIC_TARGET_CITIES


class RunnerError(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_yaml(path: Path) -> Dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise RunnerError(f"YAML is not a mapping: {path}")
    return raw


def _seed_from_mapping(payload: Dict[str, Any]) -> Optional[int]:
    defaults = payload.get("defaults")
    if isinstance(defaults, dict) and defaults.get("seed") is not None:
        return int(defaults["seed"])
    if payload.get("seed") is not None:
        return int(payload["seed"])
    return None


def absolutize_without_follow(path: Path, *, base: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = base / expanded
    return expanded.absolute()


def assert_no_symlink_path_components(path: Path, *, what: str) -> None:
    if not path.is_absolute():
        raise RunnerError(f"{what} must be an absolute path before symlink checks: {path}")
    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RunnerError(f"Refusing symlink in {what}: {cursor}")


def assert_output_paths_symlink_safe(run_root: Path, paths: Dict[str, Path]) -> None:
    assert_no_symlink_path_components(run_root, what="--run-root / output path")
    out_dir = paths["out_dir"]
    try:
        rel_city = out_dir.relative_to(run_root)
    except ValueError as exc:
        raise RunnerError(
            f"Smolak output directory {out_dir} is not under run_root {run_root}."
        ) from exc
    cursor = run_root
    for part in rel_city.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RunnerError(f"Refusing symlink in Smolak output path: {cursor}")
    for key, path in paths.items():
        if key == "out_dir":
            continue
        if path.is_symlink():
            raise RunnerError(f"Refusing symlink in Smolak output path ({key}): {path}")


def resolve_seed_from_run_root(
    run_root: Path, *, explicit_seed: Optional[int] = None
) -> int:
    if explicit_seed is not None:
        return int(explicit_seed)

    seeds: Set[int] = set()
    sources: List[str] = []
    for name in ("resolved_config.yaml", "source_config.yaml"):
        path = run_root / name
        if not path.is_file():
            continue
        try:
            seed = _seed_from_mapping(_load_yaml(path))
        except Exception as exc:  # noqa: BLE001
            raise RunnerError(f"Failed reading seed from {path}: {exc}") from exc
        if seed is not None:
            seeds.add(int(seed))
            sources.append(f"{path.name}={seed}")

    summary = run_root / "run_summary.json"
    if summary.is_file():
        try:
            payload = json.loads(summary.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise RunnerError(f"Failed reading {summary}: {exc}") from exc
        if isinstance(payload, dict) and payload.get("seed") is not None:
            seeds.add(int(payload["seed"]))
            sources.append(f"run_summary.json={payload['seed']}")

    job_seeds: Set[int] = set()
    for jm in run_root.rglob("job_meta.json"):
        try:
            meta = json.loads(jm.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(meta, dict) and meta.get("seed") is not None:
            job_seeds.add(int(meta["seed"]))
    if len(job_seeds) == 1:
        only = next(iter(job_seeds))
        seeds.add(only)
        sources.append(f"job_meta.json={only}")
    elif len(job_seeds) > 1:
        raise RunnerError(
            f"Ambiguous seeds in job_meta.json under {run_root}: {sorted(job_seeds)}. "
            "Pass --seed explicitly."
        )

    if len(seeds) == 1:
        return next(iter(seeds))
    if len(seeds) > 1:
        raise RunnerError(
            f"Ambiguous seeds for {run_root}: {sorted(seeds)} "
            f"(from {sources}). Pass --seed explicitly."
        )
    raise RunnerError(
        f"Could not resolve seed for {run_root}. Pass --seed explicitly."
    )


def load_datasets_from_run_root(run_root: Path) -> Dict[str, Any]:
    for name in ("resolved_config.yaml", "source_config.yaml", "pipeline_effective_config.yaml"):
        cand = run_root / name
        if not cand.is_file():
            continue
        loaded = _load_yaml(cand)
        datasets = loaded.get("datasets")
        if isinstance(datasets, dict) and datasets:
            return dict(datasets)
    raise RunnerError(
        f"Could not resolve datasets from {run_root}. "
        "Expected datasets in resolved_config.yaml / source_config.yaml."
    )


def resolve_original_trajectories_dir(
    *,
    public_city: str,
    datasets: Dict[str, Any],
    repo: Path,
    explicit: Optional[Path] = None,
) -> Path:
    if explicit is not None:
        path = absolutize_without_follow(explicit, base=repo)
        if not path.is_dir():
            raise RunnerError(f"--traj-folder is not a directory: {path}")
        return path

    # Prefer public label; never treat shenzhen20km/shenzhen25km as active labels.
    entry = datasets.get(public_city)
    if not isinstance(entry, dict):
        raise RunnerError(
            f"No datasets[{public_city!r}] entry for original_trajectories_dir. "
            "Pass --traj-folder explicitly."
        )
    rel = entry.get("original_trajectories_dir")
    if not rel:
        raise RunnerError(
            f"datasets[{public_city!r}] missing original_trajectories_dir. "
            "Pass --traj-folder explicitly."
        )
    path = absolutize_without_follow(Path(str(rel)), base=repo)
    if not path.is_dir():
        raise RunnerError(
            f"original_trajectories_dir for {public_city} is missing: {path}"
        )
    return path


def city_output_paths(
    run_root: Path,
    public_city: str,
    *,
    n_users: int,
    time_res_min: int = adapter.SUPPORTED_TIME_RES_MIN,
) -> Dict[str, Path]:
    out_dir = run_root / "competitors" / "smolak" / public_city
    stem = adapter.output_stem(public_city, n_users, time_res_min)
    return {
        "out_dir": out_dir,
        "csv": out_dir / f"{stem}.csv",
        "log": out_dir / f"{stem}.log",
        "meta": out_dir / f"{stem}_meta.json",
        "grid_csv": out_dir / f"{stem}_grid.csv",
        "grid_meta": out_dir / f"{stem}_grid_meta.json",
        "temporal_ref": out_dir / f"{stem}_temporal_reference.csv",
        "intermediate_dir": out_dir / f"{stem}_intermediate",
    }


def preflight_city(
    *,
    public_city: str,
    run_root: Path,
    traj_folder: Path,
    paths: Dict[str, Path],
    allow_existing: bool,
) -> Dict[str, Any]:
    spec = adapter.city_evaluation_spec(public_city)
    if not traj_folder.is_dir():
        raise RunnerError(f"Trajectory folder missing for {public_city}: {traj_folder}")
    json_count = sum(1 for p in traj_folder.iterdir() if p.suffix == ".json")
    if json_count <= 0:
        raise RunnerError(
            f"No .json trajectories in {traj_folder} for city={public_city}"
        )

    assert_output_paths_symlink_safe(run_root, paths)

    existing = [p for p in paths.values() if p != paths["out_dir"] and p.exists()]
    if paths["out_dir"].exists():
        if any(paths["out_dir"].iterdir()) and not allow_existing:
            raise RunnerError(
                f"Refusing to overwrite existing Smolak output directory: "
                f"{paths['out_dir']}"
            )
    if existing and not allow_existing:
        raise RunnerError(
            "Refusing to overwrite existing Smolak outputs: "
            + ", ".join(str(p) for p in existing)
        )

    ticks = adapter.build_intended_calendar_ticks(public_city)
    tick_meta = adapter.validate_intended_calendar_ticks(ticks, public_city)
    return {
        "public_city": public_city,
        "bbox_city_key": spec["bbox_city_key"],
        "timezone": spec["timezone"],
        "start_date": spec["start_date"].isoformat(),
        "end_date": spec["end_date"].isoformat(),
        "days": spec["days"],
        "time_res_min": spec["time_res_min"],
        "expected_ticks": spec["expected_ticks"],
        "traj_folder": str(traj_folder),
        "n_traj_json_files": int(json_count),
        "output_csv": str(paths["csv"]),
        "temporal_reference": tick_meta,
    }


def preflight_all(
    *,
    run_root: Path,
    cities: Iterable[str],
    datasets: Dict[str, Any],
    allow_existing: bool,
    n_users: int,
    traj_overrides: Optional[Dict[str, Path]] = None,
) -> List[Dict[str, Any]]:
    if not run_root.is_dir():
        raise RunnerError(f"--run-root is not a directory: {run_root}")
    assert_no_symlink_path_components(run_root, what="--run-root")
    reports = []
    for city in cities:
        paths = city_output_paths(run_root, city, n_users=n_users)
        traj = resolve_original_trajectories_dir(
            public_city=city,
            datasets=datasets,
            repo=_REPO,
            explicit=(traj_overrides or {}).get(city),
        )
        reports.append(
            preflight_city(
                public_city=city,
                run_root=run_root,
                traj_folder=traj,
                paths=paths,
                allow_existing=allow_existing,
            )
        )
    return reports


def run_one_city(
    *,
    public_city: str,
    run_root: Path,
    traj_folder: Path,
    seed: int,
    n_users: int,
    allow_existing: bool,
) -> Dict[str, Any]:
    import threew_generator_v5 as smolak

    paths = city_output_paths(run_root, public_city, n_users=n_users)
    preflight = preflight_city(
        public_city=public_city,
        run_root=run_root,
        traj_folder=traj_folder,
        paths=paths,
        allow_existing=allow_existing,
    )

    paths["out_dir"].mkdir(parents=True, exist_ok=True)
    ticks = adapter.build_intended_calendar_ticks(public_city)
    adapter.write_temporal_reference_csv(paths["temporal_ref"], ticks)
    tick_meta = adapter.validate_intended_calendar_ticks(ticks, public_city)
    tick_meta["csv_path"] = str(paths["temporal_ref"])

    log_lines: List[str] = []

    def log(msg: str) -> None:
        line = f"[{_utc_now()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    hwo_neighbors = 1 if public_city == "shenzhen" else 0
    t0 = time.perf_counter()
    log(
        f"START city={public_city} days={preflight['days']} "
        f"ticks={preflight['expected_ticks']} seed={seed} traj={traj_folder}"
    )
    try:
        run_meta = smolak.run_smolak_pipeline(
            traj_folder=str(traj_folder),
            target_city=public_city,
            home_work_csv=None,
            temporal_reference_csv=str(paths["temporal_ref"]),
            time_res_min=adapter.SUPPORTED_TIME_RES_MIN,
            cell_size_km=adapter.DEFAULT_CELL_SIZE_KM,
            n_syn_users=n_users,
            seed=seed,
            output_csv=str(paths["csv"]),
            save_intermediate_dir=str(paths["intermediate_dir"]),
            hwo_neighbor_cells=hwo_neighbors,
            require_evaluation_calendar=True,
            progress_every=max(1, min(50, n_users)),
        )
        elapsed = time.perf_counter() - t0
        meta = {
            "status": "ok",
            "run_root": str(run_root),
            "public_city": public_city,
            "seed": int(seed),
            "elapsed_s": float(elapsed),
            "traj_folder": str(traj_folder),
            "preflight": preflight,
            "temporal_reference": tick_meta,
            "effective_settings": {
                "n_syn_users": int(n_users),
                "time_res_min": adapter.SUPPORTED_TIME_RES_MIN,
                "cell_size_km": adapter.DEFAULT_CELL_SIZE_KM,
                "hwo_neighbor_cells": hwo_neighbors,
                "home_work": "inferred_locf_night_day_fallback",
            },
            "smolak": run_meta,
            "output_csv": str(paths["csv"]),
            "n_rows": run_meta.get("n_rows"),
            "n_syn_users": run_meta.get("n_syn_users"),
            "finished_at_utc": _utc_now(),
        }
        paths["meta"].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        log(
            f"DONE city={public_city} rows={meta['n_rows']} "
            f"elapsed_s={elapsed:.2f} csv={paths['csv']}"
        )
        paths["log"].write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        return meta
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        log(f"FAILED city={public_city}: {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        paths["log"].write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        fail_meta = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "run_root": str(run_root),
            "public_city": public_city,
            "seed": int(seed),
            "elapsed_s": float(elapsed),
            "preflight": preflight,
            "temporal_reference": tick_meta,
            "finished_at_utc": _utc_now(),
            "log_path": str(paths["log"]),
        }
        paths["meta"].write_text(json.dumps(fail_meta, indent=2) + "\n", encoding="utf-8")
        raise


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Smolak 3W-Full for milan/zurich/shenzhen into an existing online "
            "generation --run-root (hourly; evaluation calendars)."
        )
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--n-users",
        type=int,
        default=adapter.DEFAULT_N_SYN_USERS,
        help=f"Synthetic users per city (default: {adapter.DEFAULT_N_SYN_USERS}).",
    )
    parser.add_argument(
        "--cities",
        type=str,
        default=",".join(PUBLIC_CITIES),
        help="Comma-separated public city labels (default: milan,zurich,shenzhen).",
    )
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Allow writing over existing Smolak outputs (default: refuse).",
    )
    parser.add_argument(
        "--dry-run-preflight",
        action="store_true",
        help="Only resolve seed + preflight inputs; do not run the model.",
    )
    parser.add_argument(
        "--traj-folder-milan",
        type=Path,
        default=None,
        help="Override milan original_trajectories_dir.",
    )
    parser.add_argument(
        "--traj-folder-zurich",
        type=Path,
        default=None,
        help="Override zurich original_trajectories_dir.",
    )
    parser.add_argument(
        "--traj-folder-shenzhen",
        type=Path,
        default=None,
        help="Override shenzhen original_trajectories_dir.",
    )
    parser.add_argument(
        "--traj-folder",
        action="append",
        default=None,
        metavar="CITY=PATH",
        help="Override a city's trajectory folder. Repeatable.",
    )
    args = parser.parse_args(argv)

    run_root = absolutize_without_follow(args.run_root, base=_REPO)
    from src.config.runtime_config import apply_run_runtime_config

    apply_run_runtime_config(run_root)
    cities = [c.strip() for c in str(args.cities).split(",") if c.strip()]
    if not cities:
        raise SystemExit("--cities resolved to an empty list")
    for city in cities:
        if not adapter.is_supported_public_city(city):
            raise SystemExit(
                f"Unsupported city {city!r}; expected one of "
                f"{list(adapter.supported_public_cities())}"
            )
    cities = [adapter.public_city_label(c) for c in cities]

    traj_overrides: Dict[str, Path] = {}
    if args.traj_folder_milan is not None:
        traj_overrides["milan"] = args.traj_folder_milan
    if args.traj_folder_zurich is not None:
        traj_overrides["zurich"] = args.traj_folder_zurich
    if args.traj_folder_shenzhen is not None:
        traj_overrides["shenzhen"] = args.traj_folder_shenzhen
    for item in args.traj_folder or []:
        if "=" not in str(item):
            raise SystemExit(f"--traj-folder must be CITY=PATH, got {item!r}")
        city, path = str(item).split("=", 1)
        traj_overrides[adapter.public_city_label(city.strip())] = Path(path)

    try:
        assert_no_symlink_path_components(run_root, what="--run-root")
        seed = resolve_seed_from_run_root(run_root, explicit_seed=args.seed)
        datasets = load_datasets_from_run_root(run_root)
        preflight_reports = preflight_all(
            run_root=run_root,
            cities=cities,
            datasets=datasets,
            allow_existing=bool(args.allow_existing),
            n_users=int(args.n_users),
            traj_overrides=traj_overrides or None,
        )
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"run_root={run_root}")
    print(f"seed={seed}")
    for report in preflight_reports:
        print(
            "preflight "
            f"city={report['public_city']} days={report['days']} "
            f"ticks={report['expected_ticks']} traj={report['traj_folder']} "
            f"out={report['output_csv']}"
        )

    if args.dry_run_preflight:
        print("dry-run-preflight: OK (model not executed)")
        return 0

    failures: List[str] = []
    for city in cities:
        try:
            traj = resolve_original_trajectories_dir(
                public_city=city,
                datasets=datasets,
                repo=_REPO,
                explicit=traj_overrides.get(city),
            )
            run_one_city(
                public_city=city,
                run_root=run_root,
                traj_folder=traj,
                seed=seed,
                n_users=int(args.n_users),
                allow_existing=bool(args.allow_existing),
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{city}: {type(exc).__name__}: {exc}")
            print(f"city failed: {city}: {exc}", file=sys.stderr)

    if failures:
        print(
            f"Smolak runner finished with {len(failures)} failure(s):",
            file=sys.stderr,
        )
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("Smolak runner finished OK for all cities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
