#!/usr/bin/env python3
"""Standalone UrbanEPR-only runner for an existing IMN-Cloning online run.

Writes hourly competitor trajectories under::

    <run-root>/competitors/urban_epr/{milan,shenzhen,zurich}/

Does not rerun IMN Cloning, does not write to stable ``data/`` aliases, and
refuses existing UrbanEPR output paths by default.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_URBAN_CODE = _REPO / "competitors" / "UrbanEPR" / "code"
if str(_URBAN_CODE) not in sys.path:
    sys.path.insert(0, str(_URBAN_CODE))

import urban_epr_imn_adapter as adapter  # noqa: E402

PUBLIC_CITIES: Tuple[str, ...] = adapter.PUBLIC_TARGET_CITIES


def default_data_dir() -> Path:
    """Prefer ``data/spatial`` (IMN layout); fall back to ``data/`` legacy GPW."""
    spatial = _REPO / "data" / "spatial"
    legacy = _REPO / "data"
    if adapter.prefer_gpw_tiff_path(spatial).is_file():
        return spatial
    if adapter.prefer_gpw_tiff_path(legacy).is_file():
        return legacy
    return spatial


DEFAULT_DATA_DIR = default_data_dir()


def _urban_epr_module():
    """Lazy-import the GIS wrapper (geopandas/rasterio/Urban_EPR)."""
    import run_urban_epr_milan as urban_epr

    return urban_epr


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


def resolve_seed_from_run_root(
    run_root: Path, *, explicit_seed: Optional[int] = None
) -> int:
    """Read seed from resolved experiment config, or require an explicit value."""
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


def city_output_paths(
    run_root: Path,
    public_city: str,
    *,
    n_users: int,
    time_step_minutes: int = adapter.SUPPORTED_TIME_STEP_MINUTES,
) -> Dict[str, Path]:
    out_dir = run_root / "competitors" / "urban_epr" / public_city
    stem = adapter.output_stem(public_city, n_users, time_step_minutes)
    return {
        "out_dir": out_dir,
        "csv": out_dir / f"{stem}.csv",
        "log": out_dir / f"{stem}.log",
        "meta": out_dir / f"{stem}_meta.json",
        "grid_csv": out_dir / f"{stem}_grid.csv",
        "grid_meta": out_dir / f"{stem}_grid_meta.json",
    }


def absolutize_without_follow(path: Path, *, base: Path) -> Path:
    """Make *path* absolute without resolving symlinks (unlike ``Path.resolve``)."""
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = base / expanded
    return expanded.absolute()


def assert_no_symlink_path_components(path: Path, *, what: str) -> None:
    """Reject *path* if it or any ancestor component is a symlink (incl. dangling)."""
    if not path.is_absolute():
        raise RunnerError(f"{what} must be an absolute path before symlink checks: {path}")
    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RunnerError(f"Refusing symlink in {what}: {cursor}")


def assert_output_paths_symlink_safe(
    run_root: Path, paths: Dict[str, Path]
) -> None:
    """Reject any symlink on the UrbanEPR output path before mkdir/write.

    Checks ``run_root`` through ``competitors/urban_epr/<city>`` and every
    planned output file path, including dangling symlinks. Independent of
    ``--allow-existing``: that flag must never authorize writes through links.

    ``run_root`` must still be the caller-supplied absolute path (not
    ``resolve()``-followed); use ``absolutize_without_follow`` first.
    """
    assert_no_symlink_path_components(run_root, what="--run-root / output path")

    out_dir = paths["out_dir"]
    try:
        rel_city = out_dir.relative_to(run_root)
    except ValueError as exc:
        raise RunnerError(
            f"UrbanEPR output directory {out_dir} is not under run_root {run_root}."
        ) from exc

    # Walk logical path components without following links (is_symlink uses lstat).
    cursor = run_root
    for part in rel_city.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RunnerError(
                f"Refusing symlink in UrbanEPR output path: {cursor}"
            )

    for key, path in paths.items():
        if key == "out_dir":
            continue
        if path.is_symlink():
            raise RunnerError(
                f"Refusing symlink in UrbanEPR output path ({key}): {path}"
            )


def preflight_city(
    *,
    public_city: str,
    run_root: Path,
    data_dir: Path,
    paths: Dict[str, Path],
    allow_existing: bool,
    require_gpw: bool = True,
) -> Dict[str, Any]:
    spec = adapter.city_evaluation_spec(public_city)
    if not data_dir.is_dir():
        raise RunnerError(f"data_dir is missing or not a directory: {data_dir}")

    tiff = adapter.prefer_gpw_tiff_path(data_dir)
    # Reuse cached GPW only; do not download during runner preflight/verification.
    if require_gpw and not tiff.is_file():
        raise RunnerError(
            f"Required GPW raster missing at {tiff}. "
            "Reuse the configured/cached IMN Cloning raster; refusing download."
        )

    # Symlink safety first, before any mkdir/write and even with --allow-existing.
    assert_output_paths_symlink_safe(run_root, paths)

    existing = [p for p in paths.values() if p != paths["out_dir"] and p.exists()]
    if paths["out_dir"].exists():
        # Refuse non-empty existing city dirs / any UrbanEPR artifacts by default.
        if any(paths["out_dir"].iterdir()) and not allow_existing:
            raise RunnerError(
                f"Refusing to overwrite existing UrbanEPR output directory: "
                f"{paths['out_dir']}"
            )
    if existing and not allow_existing:
        raise RunnerError(
            "Refusing to overwrite existing UrbanEPR outputs: "
            + ", ".join(str(p) for p in existing)
        )

    return {
        "public_city": public_city,
        "bbox_city_key": spec["bbox_city_key"],
        "bbox_lonlat": spec["bbox_lonlat"],
        "start_date": spec["start_date"].isoformat(),
        "end_date": spec["end_date"].isoformat(),
        "days": spec["days"],
        "time_step_minutes": spec["time_step_minutes"],
        "expected_steps_per_user": spec["expected_steps_per_user"],
        "data_dir": str(data_dir.resolve()),
        "population_tiff_path": str(tiff),
        "population_source_note": (
            "Same GPW raster as IMN Cloning (adaptation for cross-method "
            "consistency; not claimed to reproduce the UrbanEPR paper source)."
        ),
        "output_csv": str(paths["csv"]),
    }


def os_access_writable(path: Path) -> bool:
    import os

    return os.access(path, os.W_OK)


def run_one_city(
    *,
    public_city: str,
    run_root: Path,
    data_dir: Path,
    seed: int,
    n_users: int,
    allow_existing: bool,
) -> Dict[str, Any]:
    paths = city_output_paths(run_root, public_city, n_users=n_users)
    spec = adapter.city_evaluation_spec(public_city)
    preflight = preflight_city(
        public_city=public_city,
        run_root=run_root,
        data_dir=data_dir,
        paths=paths,
        allow_existing=allow_existing,
        require_gpw=True,
    )

    paths["out_dir"].mkdir(parents=True, exist_ok=True)
    log_lines: List[str] = []

    def log(msg: str) -> None:
        line = f"[{_utc_now()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log(
        f"START city={public_city} bbox_key={spec['bbox_city_key']} "
        f"days={spec['days']} start={spec['start_date']} seed={seed}"
    )
    try:
        urban_epr = _urban_epr_module()
        rows, tess, cell_size_km, run_meta = urban_epr.simulate_urban_epr_city(
            n_users=n_users,
            days=int(spec["days"]),
            start_date=spec["start_date"],
            data_dir=str(data_dir),
            target_city=public_city,
            cell_size_km=adapter.DEFAULT_CELL_SIZE_KM,
            s=adapter.DEFAULT_S,
            loc=adapter.DEFAULT_LOC,
            scale=adapter.DEFAULT_SCALE,
            alpha=adapter.DEFAULT_UO_ALPHA,
            beta=adapter.DEFAULT_UO_BETA,
            seed=seed,
            time_step_minutes=adapter.SUPPORTED_TIME_STEP_MINUTES,
            allow_population_download=False,
        )
        urban_epr.write_trajectories_csv(rows, str(paths["csv"]))
        urban_epr.write_grid_sidecar(
            tess,
            str(paths["csv"]),
            target_city=public_city,
            cell_size_km=cell_size_km,
        )
        meta = dict(run_meta)
        meta.update(
            {
                "run_root": str(run_root.resolve()),
                "public_city": public_city,
                "bbox_city_key": spec["bbox_city_key"],
                "output_path": str(paths["csv"].resolve()),
                "output_dir": str(paths["out_dir"].resolve()),
                "log_path": str(paths["log"].resolve()),
                "n_rows": len(rows),
                "preflight": preflight,
                "finished_at_utc": _utc_now(),
                "status": "ok",
            }
        )
        urban_epr.write_run_metadata(meta, str(paths["csv"]))
        log(
            f"DONE city={public_city} rows={len(rows)} "
            f"csv={paths['csv']}"
        )
        paths["log"].write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        return meta
    except Exception as exc:  # noqa: BLE001
        log(f"FAILED city={public_city}: {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        paths["log"].write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        fail_meta = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "run_root": str(run_root.resolve()),
            "public_city": public_city,
            "bbox_city_key": spec["bbox_city_key"],
            "seed": int(seed),
            "preflight": preflight,
            "finished_at_utc": _utc_now(),
            "log_path": str(paths["log"].resolve()),
        }
        paths["meta"].write_text(json.dumps(fail_meta, indent=2) + "\n", encoding="utf-8")
        raise


def preflight_all(
    *,
    run_root: Path,
    data_dir: Path,
    cities: Iterable[str],
    allow_existing: bool,
    n_users: int,
) -> List[Dict[str, Any]]:
    if not run_root.is_dir():
        raise RunnerError(f"--run-root is not a directory: {run_root}")
    reports = []
    for city in cities:
        paths = city_output_paths(run_root, city, n_users=n_users)
        reports.append(
            preflight_city(
                public_city=city,
                run_root=run_root,
                data_dir=data_dir,
                paths=paths,
                allow_existing=allow_existing,
                require_gpw=True,
            )
        )
    return reports


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run UrbanEPR for milan/zurich/shenzhen into an existing online "
            "generation --run-root (hourly; evaluation calendars)."
        )
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Existing IMN-Cloning online generation run directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override seed (required if run config seed is missing/ambiguous).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"GPW / spatial data dir (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--n-users",
        type=int,
        default=adapter.DEFAULT_N_USERS,
        help=f"Users per city (default: {adapter.DEFAULT_N_USERS}).",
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
        help="Allow writing over existing UrbanEPR outputs (default: refuse).",
    )
    parser.add_argument(
        "--dry-run-preflight",
        action="store_true",
        help="Only resolve seed + preflight inputs; do not run the model.",
    )
    args = parser.parse_args(argv)

    # Keep symlink identity: do not Path.resolve() --run-root before safety checks.
    run_root = absolutize_without_follow(args.run_root, base=_REPO)
    from src.config.runtime_config import apply_run_runtime_config

    apply_run_runtime_config(run_root)

    data_dir = args.data_dir.expanduser()
    if not data_dir.is_absolute():
        data_dir = (_REPO / data_dir).resolve()
    else:
        data_dir = data_dir.resolve()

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

    try:
        assert_no_symlink_path_components(run_root, what="--run-root")
        seed = resolve_seed_from_run_root(run_root, explicit_seed=args.seed)
        preflight_reports = preflight_all(
            run_root=run_root,
            data_dir=data_dir,
            cities=cities,
            allow_existing=bool(args.allow_existing),
            n_users=int(args.n_users),
        )
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"run_root={run_root}")
    print(f"seed={seed}")
    print(f"data_dir={data_dir}")
    for report in preflight_reports:
        print(
            "preflight "
            f"city={report['public_city']} bbox={report['bbox_city_key']} "
            f"days={report['days']} start={report['start_date']} "
            f"out={report['output_csv']}"
        )

    if args.dry_run_preflight:
        print("dry-run-preflight: OK (model not executed)")
        return 0

    failures: List[str] = []
    for city in cities:
        try:
            run_one_city(
                public_city=city,
                run_root=run_root,
                data_dir=data_dir,
                seed=seed,
                n_users=int(args.n_users),
                allow_existing=bool(args.allow_existing),
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{city}: {type(exc).__name__}: {exc}")
            print(f"city failed: {city}: {exc}", file=sys.stderr)

    if failures:
        print(
            f"UrbanEPR runner finished with {len(failures)} failure(s):",
            file=sys.stderr,
        )
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("UrbanEPR runner finished OK for all cities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
