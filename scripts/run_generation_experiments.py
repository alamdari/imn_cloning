#!/usr/bin/env python3
"""
Batch-run IMN-cloning generation from a YAML experiment plan (offline→online).

  I   — Local:   offline model per source city → online generation.
  II  — Remote:  offline model (source) → target city online generation.
  III — Multi:   relative-calendar 50/50 mix → mixed offline model → online at r=0.

Exp1/Exp2 invoke ``scripts/generate_from_offline_model.py``. Exp3 reuses
``src.synthetic.exp3_relative_calendar`` (not the legacy historical-calendar
mixer in ``scripts.build_exp3_mixed_offline_model``).

Usage:
  python3 scripts/run_generation_experiments.py --config experiments/generation_experiments.yaml
  python3 scripts/run_generation_experiments.py --only 1,2 --dry-run
  python3 scripts/run_generation_experiments.py --only 3
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ONLINE = _REPO_ROOT / "scripts" / "generate_from_offline_model.py"
_DEFAULT_OFFLINE_MODELS_ROOT = "data/offline_models"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config.cities import study_city_bbox_lonlat  # noqa: E402
from src.config.runtime_config import apply_runtime_config  # noqa: E402
from src.provenance import write_provenance  # noqa: E402
from src.synthetic.generation_run_summary import (  # noqa: E402
    classify_job_outcome as _classify_job_outcome,
    parse_online_completion_counts as _parse_online_completion_counts,
    write_run_summary as _write_run_summary,
)
from src.synthetic.exp3_relative_calendar import (  # noqa: E402
    GENERATION_PATH as EXP3_GENERATION_PATH,
    MIX_POLICIES as RELCAL_MIX_POLICIES,
    RANDOMNESS_R as EXP3_RANDOMNESS_R,
    USERS_PER_SOURCE as EXP3_USERS_PER_SOURCE,
    generated_trajectories_dir,
    get_mix_policy as get_relcal_mix_policy,
    online_start_date_for_mix,
    output_horizon,
    intended_generated_windows,
    prepare_relative_mix,
    r0_online_generation_kwargs,
    validate_generated_trajectory_calendars,
)
from src.synthetic.online_generation import (  # noqa: E402
    TRAJECTORY_OUTPUT_PER_USER,
    generate_from_offline_model,
    validate_offline_model_artifacts,
)


def _deep_merge_defaults(defaults: Dict[str, Any], overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(defaults)
    if overrides:
        out.update({k: v for k, v in overrides.items() if v is not None})
    return out


def _parse_override_item(item: str) -> tuple[str, Any]:
    """Parse ``dotted.path=value``; value via ``yaml.safe_load``."""
    if "=" not in item:
        raise ValueError(
            f"Invalid --override {item!r}: expected KEY=VALUE with a dotted YAML path"
        )
    key, raw_val = item.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Invalid --override {item!r}: empty key path")
    try:
        value = yaml.safe_load(raw_val)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid --override value for {key!r}: cannot yaml.safe_load {raw_val!r}: {exc}"
        ) from exc
    return key, value


def _apply_dotted_override(cfg: Dict[str, Any], dotted_path: str, value: Any) -> None:
    """Set an existing dotted path in ``cfg``. Fail if any segment is missing."""
    parts = [p for p in dotted_path.split(".") if p]
    if not parts:
        raise ValueError(f"Invalid override path {dotted_path!r}: empty")
    cur: Any = cfg
    for i, part in enumerate(parts[:-1]):
        path_so_far = ".".join(parts[: i + 1])
        if not isinstance(cur, dict):
            raise KeyError(
                f"Override path {dotted_path!r} failed at {path_so_far!r}: "
                f"parent is {type(cur).__name__}, not a mapping"
            )
        if part not in cur:
            raise KeyError(
                f"Override path {dotted_path!r} does not exist: missing key {path_so_far!r} "
                f"(refusing to create new keys)"
            )
        cur = cur[part]
    leaf = parts[-1]
    path_parent = ".".join(parts[:-1]) if len(parts) > 1 else "<root>"
    if not isinstance(cur, dict):
        raise KeyError(
            f"Override path {dotted_path!r} failed: parent {path_parent!r} is "
            f"{type(cur).__name__}, not a mapping"
        )
    if leaf not in cur:
        raise KeyError(
            f"Override path {dotted_path!r} does not exist: missing key {dotted_path!r} "
            f"(refusing to create new keys)"
        )
    cur[leaf] = value


def apply_cli_overrides(cfg: Dict[str, Any], overrides: Optional[List[str]]) -> List[str]:
    """Apply repeated ``KEY=VALUE`` overrides onto ``cfg`` in order. Returns applied paths."""
    if not overrides:
        return []
    applied: List[str] = []
    for item in overrides:
        path, value = _parse_override_item(item)
        _apply_dotted_override(cfg, path, value)
        applied.append(path)
        print(f"[override] {path} = {value!r}")
    return applied


def _write_resolved_config(run_root: Path, payload: Dict[str, Any]) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    out = run_root / "resolved_config.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, default_flow_style=False, sort_keys=False)


def _append_timing(run_root: Path, record: Dict[str, Any]) -> None:
    path = run_root / "timings.jsonl"
    run_root.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_skip(run_root: Path, record: Dict[str, Any]) -> None:
    path = run_root / "skipped_jobs.jsonl"
    run_root.mkdir(parents=True, exist_ok=True)
    record.setdefault("ts", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _imn_path_ready(imn_path: str) -> bool:
    return bool(imn_path) and Path(imn_path).is_file()


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (_REPO_ROOT / p).resolve()


def resolve_generation_start_date(
    *,
    target_city: str,
    datasets: Mapping[str, Any],
) -> str:
    """Require ``datasets[target_city].start_date`` for the online output calendar.

    Online generation materializes date-free ``day_offset`` 0 onto the **target**
    city's evaluation start (Exp1: target == source; Exp2: target differs).
    Source-city dates and ``defaults.start_date`` are never used as fallbacks.
    Does not invent dates from UrbanEPR or IMN timestamps.
    """
    city = str(target_city or "").strip()
    if not city:
        raise ValueError(
            "Missing target/output city for generation start_date resolution."
        )
    if city not in datasets:
        raise ValueError(
            f"Missing datasets entry for target/output city={city!r}. "
            f"Cannot resolve online --start-date."
        )
    entry = datasets[city] or {}
    raw = entry.get("start_date")
    if raw is None or not str(raw).strip():
        raise ValueError(
            f"Missing required generation start_date for target/output city={city!r}. "
            f"Set datasets.{city}.start_date to YYYY-MM-DD (target evaluation "
            "calendar). Online day_offset 0 materializes on this date; it is not "
            "taken from the source city or defaults.start_date."
        )
    value = str(raw).strip()
    try:
        from datetime import date as _date

        _date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid start_date {value!r} for target/output city={city!r} "
            "(expected YYYY-MM-DD)"
        ) from exc
    return value


def resolve_offline_model_dir(
    *,
    source_key: str,
    dataset_entry: Dict[str, Any],
    run_defaults: Dict[str, Any],
) -> Path:
    """Resolve already-built offline model for a source city.

    Preference:
      1. ``datasets.<source>.offline_model_dir``
      2. ``{defaults.offline_models_root}/{source}`` (default root: data/offline_models)
    """
    explicit = dataset_entry.get("offline_model_dir")
    if explicit:
        return _resolve_repo_path(str(explicit))
    root = str(run_defaults.get("offline_models_root") or _DEFAULT_OFFLINE_MODELS_ROOT)
    return _resolve_repo_path(str(Path(root) / source_key))


def _format_bbox(target_city: str) -> str:
    bbox = study_city_bbox_lonlat(target_city)
    return ",".join(str(float(x)) for x in bbox)


def _build_online_command(
    *,
    offline_model_dir: Path,
    source_city: str,
    target_city: str,
    results_dir: Path,
    data_dir: str,
    run_defaults: Dict[str, Any],
    start_date: str,
) -> List[str]:
    """Build ``generate_from_offline_model.py`` argv for one Exp1/Exp2 cell."""
    num_users = run_defaults.get("num_users")
    if num_users is None:
        raise ValueError("defaults.num_users is required for offline→online generation")
    if not start_date:
        raise ValueError("start_date is required for offline→online generation")
    cmd: List[str] = [
        sys.executable,
        str(_ONLINE),
        "--offline-model-dir",
        str(offline_model_dir),
        "--target-city",
        target_city,
        "--target-bbox",
        _format_bbox(target_city),
        "--output-dir",
        str(results_dir),
        "--results-dir",
        str(results_dir),
        "--source-city",
        source_city,
        "--start-date",
        str(start_date),
        "--num-users",
        str(int(num_users)),
        "--seed",
        str(int(run_defaults["seed"])),
        "--spatial-randomness",
        str(run_defaults["spatial_randomness"]),
        "--population-mix",
        str(run_defaults["population_mix"]),
        "--data-dir",
        str(data_dir),
        "--mapping-strategy",
        str(run_defaults.get("mapping_strategy") or "samp_all_k90"),
        "--trajectory-output-mode",
        TRAJECTORY_OUTPUT_PER_USER,
    ]
    osm_backend = str(run_defaults.get("osm_backend") or "pbf")
    cmd.extend(["--osm-backend", osm_backend])
    if osm_backend == "pbf":
        cmd.extend(
            [
                "--pbf-processing-mode",
                str(run_defaults.get("pbf_processing_mode") or "osmium_extract"),
                "--pbf-feature-mode",
                str(run_defaults.get("pbf_feature_mode") or "full"),
            ]
        )
        pbf_cache = run_defaults.get("pbf_cache_dir")
        if not pbf_cache:
            pbf_cache = str(Path(data_dir) / "pbf_cache")
        cmd.extend(["--pbf-cache-dir", str(pbf_cache)])
        osmium_bin = run_defaults.get("osmium_bin")
        if osmium_bin:
            cmd.extend(["--osmium-bin", str(osmium_bin)])
        if run_defaults.get("pbf_region_id"):
            cmd.extend(["--pbf-region-id", str(run_defaults["pbf_region_id"])])
        if run_defaults.get("pbf_allow_download") is False:
            cmd.append("--no-pbf-allow-download")
        else:
            cmd.append("--pbf-allow-download")
    return cmd


def _remote_dataset_entry(
    datasets: Dict[str, Any], source_key: str, target_key: str
) -> Dict[str, Any]:
    """Spatial cache from target; offline model resolved from source key separately.

    ``start_date`` here is the **target** evaluation start (online output calendar).
    Source IMN/POI paths remain on the source entry.
    """
    s = datasets[source_key]
    t = datasets[target_key]
    return {
        "imn": s.get("imn"),
        "poi": s.get("poi"),
        "data_dir": t["data_dir"],
        "original_trajectories_dir": s.get("original_trajectories_dir"),
        "offline_model_dir": s.get("offline_model_dir"),
        # Online materialization calendar = target evaluation start.
        "start_date": t.get("start_date"),
    }


def _write_job_failure_meta(
    job_dir: Path,
    *,
    job_id: str,
    experiment: str,
    source_key: str,
    target_city: str,
    exit_code: int,
    error: str,
    extras: Optional[Mapping[str, Any]] = None,
) -> None:
    """Durable hard-failure record (preflight / missing start_date / etc.)."""
    job_dir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {
        "job_id": job_id,
        "experiment": experiment,
        "source_dataset_key": source_key,
        "target_city": target_city,
        "status": "failed",
        "exit_code": int(exit_code),
        "error": error,
        "generation_path": "offline_to_online",
    }
    if extras:
        meta.update(dict(extras))
    (job_dir / "job_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def _run_job(
    *,
    run_root: Path,
    job_id: str,
    experiment: str,
    source_key: str,
    target_city: str,
    dataset_entry: Dict[str, Any],
    datasets: Mapping[str, Any],
    job_dir: Path,
    run_defaults: Dict[str, Any],
    dry_run: bool,
) -> int:
    """Validate offline model and invoke online generation into ``job_dir``."""
    job_dir.mkdir(parents=True, exist_ok=True)
    t_validate0 = time.perf_counter()
    offline_model_dir = resolve_offline_model_dir(
        source_key=source_key,
        dataset_entry=dataset_entry,
        run_defaults=run_defaults,
    )
    try:
        offline_preflight = validate_offline_model_artifacts(
            offline_model_dir,
            num_users=int(run_defaults["num_users"]) if run_defaults.get("num_users") is not None else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        err = f"{type(exc).__name__}: {exc}"
        _write_job_failure_meta(
            job_dir,
            job_id=job_id,
            experiment=experiment,
            source_key=source_key,
            target_city=target_city,
            exit_code=3,
            error=err,
            extras={"offline_model_dir": str(offline_model_dir), "defaults": run_defaults},
        )
        print(f"ERROR: offline model preflight failed for {job_id}: {exc}", file=sys.stderr)
        return 3
    validate_s = round(time.perf_counter() - t_validate0, 4)

    try:
        start_date = resolve_generation_start_date(
            target_city=target_city,
            datasets=datasets,
        )
    except ValueError as exc:
        err = f"{type(exc).__name__}: {exc}"
        _write_job_failure_meta(
            job_dir,
            job_id=job_id,
            experiment=experiment,
            source_key=source_key,
            target_city=target_city,
            exit_code=3,
            error=err,
            extras={"offline_model_dir": str(offline_model_dir), "defaults": run_defaults},
        )
        print(f"ERROR: {job_id}: {exc}", file=sys.stderr)
        return 3
    cmd = _build_online_command(
        offline_model_dir=offline_model_dir,
        source_city=source_key,
        target_city=target_city,
        results_dir=job_dir,
        data_dir=str(dataset_entry["data_dir"]),
        run_defaults=run_defaults,
        start_date=start_date,
    )
    if Path(str(cmd[1])).resolve() != _ONLINE.resolve():
        raise RuntimeError(
            f"Official batch path must invoke {_ONLINE}, got {cmd[1]!r}"
        )

    meta = {
        "job_id": job_id,
        "experiment": experiment,
        "source_dataset_key": source_key,
        "target_city": target_city,
        "target_bbox": _format_bbox(target_city),
        "dataset_entry": dataset_entry,
        "defaults": run_defaults,
        "generation_path": "offline_to_online",
        "start_date": start_date,
        "offline_model_dir": str(offline_model_dir),
        "offline_model_preflight": {
            k: offline_preflight[k]
            for k in (
                "area_name",
                "timezone",
                "n_labeled_imns",
                "n_users_with_timelines",
                "n_selected_users",
                "artifacts_present",
            )
            if k in offline_preflight
        },
        "online_script": str(_ONLINE),
        "online_command": cmd,
        "trajectory_output_mode": TRAJECTORY_OUTPUT_PER_USER,
        "seed": int(run_defaults["seed"]),
        "num_users_requested": int(run_defaults["num_users"]),
        "phase_timings_s": {"offline_model_validate_s": validate_s},
    }
    (job_dir / "job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (job_dir / "online_invocation.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")

    if dry_run:
        print(f"[dry-run] {' '.join(cmd)}")
        return 0

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT))
    wall_s = round(time.perf_counter() - t0, 4)

    online_meta: Dict[str, Any] = {}
    online_meta_path = job_dir / "metadata.json"
    online_meta_present = online_meta_path.is_file()
    online_meta_wrong_shape = False
    if online_meta_present:
        try:
            loaded = json.loads(online_meta_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            online_meta = {"metadata_read_error": str(exc)}
        else:
            if isinstance(loaded, dict):
                online_meta = loaded
            else:
                # Valid JSON but not an object — treat as incomplete, keep
                # online_meta as a Mapping so later .get calls are safe.
                online_meta_wrong_shape = True
                online_meta = {
                    "metadata_wrong_shape": type(loaded).__name__,
                }

    online_meta_readable = bool(online_meta_present) and (
        "metadata_read_error" not in online_meta
        and not online_meta_wrong_shape
    )
    # Completion requires producer counts from online_generation metadata.json
    # (n_selected_users / n_users_generated / n_failed_users). A readable {} or
    # wrong top-level JSON shape is incomplete — path existence alone is not enough.
    completion_counts = (
        _parse_online_completion_counts(online_meta) if online_meta_readable else None
    )
    online_meta_ok = completion_counts is not None
    recorded_exit = int(proc.returncode)
    status = "completed" if recorded_exit == 0 else "failed"
    incomplete_error: Optional[str] = None
    # Interrupted / empty-metadata runs must not look complete.
    if recorded_exit == 0 and not online_meta_ok:
        recorded_exit = 4
        status = "failed"
        if not online_meta_present:
            incomplete_error = (
                "Online process exit_code=0 but metadata.json is missing; "
                "treating job as incomplete/failed."
            )
        elif "metadata_read_error" in online_meta:
            incomplete_error = (
                "Online process exit_code=0 but metadata.json is unreadable; "
                "treating job as incomplete/failed."
            )
        elif online_meta_wrong_shape:
            incomplete_error = (
                "Online process exit_code=0 but metadata.json has wrong top-level "
                f"JSON shape ({online_meta.get('metadata_wrong_shape')}); "
                "expected an object with completion counts; treating job as "
                "incomplete/failed."
            )
        else:
            incomplete_error = (
                "Online process exit_code=0 but metadata.json lacks valid "
                "nonnegative n_selected_users / n_users_generated / n_failed_users "
                "completion counts (or counts are inconsistent); treating job as "
                "incomplete/failed."
            )

    timing_path = job_dir / "pipeline_phases.json"
    timing_record: Dict[str, Any] = {
        "job_id": job_id,
        "experiment": experiment,
        "source_dataset_key": source_key,
        "target_city": target_city,
        "exit_code": recorded_exit,
        "status": status,
        "job_wall_time_s": wall_s,
        "offline_model_validate_s": validate_s,
        "results_dir": str(job_dir),
        "offline_model_dir": str(offline_model_dir),
        "seed": int(run_defaults["seed"]),
        "n_selected_users": online_meta.get("n_selected_users"),
        "n_users_generated": online_meta.get("n_users_generated"),
        "n_failed_users": online_meta.get("n_failed_users"),
        "trajectory_output_mode": online_meta.get(
            "trajectory_output_mode", TRAJECTORY_OUTPUT_PER_USER
        ),
    }
    if incomplete_error:
        timing_record["error"] = incomplete_error
    if timing_path.is_file():
        try:
            timing_record["pipeline_phases"] = json.loads(
                timing_path.read_text(encoding="utf-8")
            )
        except Exception as e:  # noqa: BLE001
            timing_record["pipeline_phases_error"] = str(e)
    _append_timing(run_root, timing_record)

    # Refresh job_meta with post-run counts / phase timings.
    meta["exit_code"] = recorded_exit
    meta["status"] = status
    meta["job_wall_time_s"] = wall_s
    meta["n_selected_users"] = online_meta.get("n_selected_users")
    meta["n_users_generated"] = online_meta.get("n_users_generated")
    meta["n_failed_users"] = online_meta.get("n_failed_users")
    meta["failed_users"] = online_meta.get("failed_users")
    meta["online_metadata_path"] = str(online_meta_path) if online_meta_present else None
    meta["online_metadata_present"] = online_meta_ok
    if incomplete_error:
        meta["error"] = incomplete_error
    meta["phase_timings_s"]["online_generation_wall_s"] = wall_s
    if isinstance(timing_record.get("pipeline_phases"), dict):
        meta["phase_timings_s"]["online_phases"] = timing_record["pipeline_phases"]
    (job_dir / "job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return recorded_exit


def _parse_only(spec: Optional[str]) -> Optional[Set[int]]:
    if not spec:
        return None
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if part:
            out.add(int(part))
    return out


def _read_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _index_by_uid(rows: Sequence[Mapping[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    return {row["uid"]: dict(row) for row in rows}


def _exp3_users_per_source(source_triples: Sequence[Tuple[str, int, Path, Path]]) -> int:
    counts = {k: n for k, n, _, _ in source_triples}
    unique = set(counts.values())
    if len(unique) != 1:
        raise ValueError(
            f"Exp3 requires equal max_users per source (50/50), got {counts}"
        )
    n = next(iter(unique))
    if n <= 0:
        raise ValueError(f"Exp3 max_users must be positive, got {counts}")
    return n


def _run_exp3_mix(
    *,
    run_root: Path,
    mix: Dict[str, Any],
    datasets: Dict[str, Any],
    run_defaults: Dict[str, Any],
    seed: int,
    dry_run: bool,
) -> int:
    mix_id = str(mix["id"])
    try:
        policy = get_relcal_mix_policy(mix_id)
    except KeyError as exc:
        raise ValueError(
            f"Exp3 mix {mix_id!r} is not a relative-calendar mix. "
            f"Supported: {list(RELCAL_MIX_POLICIES)}. "
            "The legacy historical-calendar mixer "
            "(build_exp3_mixed_offline_model / exp3_calendar) is not used."
        ) from exc
    target_city = str(mix.get("target_city") or policy.target_city)
    if target_city != policy.target_city:
        raise ValueError(
            f"mix {mix_id}: YAML target_city={target_city!r} != policy "
            f"{policy.target_city!r}"
        )
    yaml_r = run_defaults.get("spatial_randomness")
    if yaml_r is not None and float(yaml_r) != float(EXP3_RANDOMNESS_R):
        raise ValueError(
            f"Exp3 requires r={EXP3_RANDOMNESS_R}, "
            f"YAML spatial_randomness={yaml_r}"
        )
    job_root = run_root / "exp3_multi_source" / mix_id
    gen_dir = job_root / "generation"
    sources_specs = list(mix.get("sources") or [])
    yaml_keys = [str(s["dataset_key"]) for s in sources_specs]
    if tuple(yaml_keys) != policy.source_keys:
        print(
            f"ERROR: Exp3 mix {mix_id}: YAML sources {yaml_keys} != "
            f"policy sources {list(policy.source_keys)}",
            file=sys.stderr,
        )
        return 3
    source_triples = []
    for spec in sources_specs:
        dkey = str(spec["dataset_key"])
        ent = datasets[dkey]
        imn = _resolve_repo_path(str(ent["imn"]))
        poi = _resolve_repo_path(str(ent["poi"]))
        max_u = int(spec.get("max_users") or EXP3_USERS_PER_SOURCE)
        if not imn.is_file() or not poi.is_file():
            print(
                f"ERROR: Exp3 mix {mix_id}: missing IMN/POI for {dkey} "
                f"(imn={imn}, poi={poi})",
                file=sys.stderr,
            )
            return 3
        source_triples.append((dkey, max_u, imn, poi))
    users_per_source = _exp3_users_per_source(source_triples)
    out_horizon = output_horizon(policy.horizon_days, policy.target_city)
    exp3_start = online_start_date_for_mix(mix_id)
    r0 = r0_online_generation_kwargs()

    if dry_run:
        print(
            f"[dry-run] Exp3 {mix_id}: relative-calendar 50/50 "
            f"{[(k, n) for k, n, _, _ in source_triples]} seed={seed} "
            f"timeline_day_zero={exp3_start} "
            f"output={out_horizon[0].isoformat()}..{out_horizon[1].isoformat()} "
            f"r={EXP3_RANDOMNESS_R} → "
            f"prepare_relative_mix + offline model (tz={policy.target_city}) → "
            f"generate_from_offline_model per_user → {gen_dir}"
        )
        job_root.mkdir(parents=True, exist_ok=True)
        (job_root / "dry_run_plan.json").write_text(
            json.dumps(
                {
                    "mix_id": mix_id,
                    "target_city": target_city,
                    "source_dataset_keys": list(policy.source_keys),
                    "seed": seed,
                    "users_per_source": users_per_source,
                    "n_merged_users": users_per_source * 2,
                    "randomness_r": EXP3_RANDOMNESS_R,
                    "timeline_day_zero": exp3_start,
                    "remap_horizon": [d.isoformat() for d in out_horizon],
                    "output_horizon": [d.isoformat() for d in out_horizon],
                    "online_start_date": exp3_start,
                    "start_date": exp3_start,
                    "intended_generated_windows": [
                        {
                            "start": a.isoformat(),
                            "end": b.isoformat(),
                            "calendar_span_days": span,
                            "is_short_final": short,
                        }
                        for a, b, span, short in intended_generated_windows(mix_id)
                    ],
                    "sources": [
                        {"dataset_key": k, "max_users": n, "imn": str(i), "poi": str(p)}
                        for k, n, i, p in source_triples
                    ],
                    "generation_path": EXP3_GENERATION_PATH,
                    "legacy_exp3_calendar_not_used": True,
                    "legacy_builder_not_called": "build_exp3_mixed_offline_model",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    source_offline_dirs: Dict[str, Path] = {}
    for dkey, _n, _imn_path, _poi_path in source_triples:
        offline_dir = resolve_offline_model_dir(
            source_key=dkey,
            dataset_entry=datasets[dkey],
            run_defaults=run_defaults,
        )
        if not offline_dir.is_dir():
            print(
                f"ERROR: Exp3 mix {mix_id}: offline model dir missing for {dkey}: "
                f"{offline_dir}",
                file=sys.stderr,
            )
            return 3
        for req in ("timelines.json.gz", "labeled_imns.json.gz", "metadata.json"):
            if not (offline_dir / req).is_file():
                print(
                    f"ERROR: Exp3 mix {mix_id}: {offline_dir} missing {req}",
                    file=sys.stderr,
                )
                return 3
        source_offline_dirs[dkey] = offline_dir

    t0 = time.perf_counter()
    prepared = prepare_relative_mix(
        mix_id=mix_id,
        seed=seed,
        source_offline_model_dirs=source_offline_dirs,
        output_mix_dir=job_root,
        users_per_source=users_per_source,
        build_offline=True,
    )
    build_s = round(time.perf_counter() - t0, 4)
    offline_dir = Path(prepared["offline_model_dir"])
    data_dir = mix.get("data_dir") or datasets[target_city]["data_dir"]
    t1 = time.perf_counter()
    gen = generate_from_offline_model(
        offline_model_dir=offline_dir,
        target_city=target_city,
        target_bbox=list(study_city_bbox_lonlat(target_city)),
        output_dir=gen_dir,
        results_dir=gen_dir,
        start_date=exp3_start,
        num_users=None,
        seed=seed,
        spatial_randomness=float(r0["spatial_randomness"]),
        population_mix=float(r0["population_mix"]),
        data_dir=Path(str(data_dir)),
        source_city=target_city,
        mapping_strategy=str(run_defaults.get("mapping_strategy") or "samp_all_k90"),
        osm_backend=str(run_defaults.get("osm_backend") or "pbf"),
        pbf_processing_mode=str(run_defaults.get("pbf_processing_mode") or "osmium_extract"),
        pbf_feature_mode=str(run_defaults.get("pbf_feature_mode") or "full"),
        pbf_cache_dir=Path(str(run_defaults["pbf_cache_dir"]))
        if run_defaults.get("pbf_cache_dir")
        else None,
        osmium_bin=str(run_defaults["osmium_bin"])
        if run_defaults.get("osmium_bin")
        else None,
        pbf_allow_download=bool(run_defaults.get("pbf_allow_download", True)),
        pbf_region_id=str(run_defaults["pbf_region_id"])
        if run_defaults.get("pbf_region_id")
        else None,
        trajectory_output_mode=TRAJECTORY_OUTPUT_PER_USER,
    )
    gen_s = round(time.perf_counter() - t1, 4)
    calendar_report = validate_generated_trajectory_calendars(
        mix_id,
        generated_trajectories_dir(job_root),
        mix_dir=job_root,
        out_root=run_root / "exp3_multi_source",
    )
    meta = {
        "job_id": f"exp3_{mix_id}__{target_city}",
        "experiment": "experiment_3_multi_source",
        "generation_path": EXP3_GENERATION_PATH,
        "mix_id": mix_id,
        "target_city": target_city,
        "source_dataset_keys": list(policy.source_keys),
        "seed": seed,
        "users_per_source": users_per_source,
        "randomness_r": EXP3_RANDOMNESS_R,
        "timeline_day_zero": exp3_start,
        "remap_horizon": [d.isoformat() for d in out_horizon],
        "output_horizon": [d.isoformat() for d in out_horizon],
        "online_start_date": exp3_start,
        "start_date": exp3_start,
        "intended_generated_windows": [
            {
                "start": a.isoformat(),
                "end": b.isoformat(),
                "calendar_span_days": span,
                "is_short_final": short,
            }
            for a, b, span, short in intended_generated_windows(mix_id)
        ],
        "offline_model_dir": str(offline_dir),
        "n_selected_users": gen["metadata"].get("n_selected_users"),
        "n_users_generated": gen["metadata"].get("n_users_generated"),
        "n_failed_users": gen["metadata"].get("n_failed_users"),
        "exit_code": 0,
        "phase_timings_s": {
            "exp3_relative_prepare_offline_build_s": build_s,
            "online_generation_wall_s": gen_s,
        },
        "calendar_audit": str(job_root / "merge" / "user_relative_calendar_plans.json"),
        "relative_calendar_policy": str(job_root / "relative_calendar_policy.json"),
        "mix_manifest": str(job_root / "mix_manifest.json"),
        "generated_calendar_validation": str(
            job_root / "generated_calendar_validation.json"
        ),
        "legacy_exp3_calendar_not_used": True,
        "n_planned_generated_weeks": calendar_report.get("n_planned_generated_weeks"),
    }
    gen_dir.mkdir(parents=True, exist_ok=True)
    (gen_dir / "job_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _append_timing(
        run_root,
        {
            "job_id": meta["job_id"],
            "experiment": "experiment_3_multi_source",
            "mix_id": mix_id,
            "generation_path": EXP3_GENERATION_PATH,
            "exit_code": 0,
            "status": _classify_job_outcome(meta),
            "job_wall_time_s": round(build_s + gen_s, 4),
            "offline_model_dir": str(offline_dir),
            "n_users_generated": meta["n_users_generated"],
            "n_failed_users": meta["n_failed_users"],
            "seed": seed,
        },
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run IMN-cloning Exp1–Exp3 generation via offline→online. "
            "Exp3 uses relative-calendar mixes (relcal_*), not the legacy "
            "historical-calendar mixer."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "config" / "example_paper.yaml",
        help="Path to experiment YAML.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate offline models and print online commands without executing.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help=(
            "Comma-separated experiment indices: 1=local, 2=remote, 3=multi-source. "
            "Default: all enabled experiments in YAML."
        ),
    )
    parser.add_argument(
        "--override",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Override an existing YAML value via dotted path (repeatable). "
            "Example: --override defaults.num_users=100. "
            "Values are parsed with yaml.safe_load. Unknown paths fail loudly."
        ),
    )
    args = parser.parse_args(argv)

    if not args.config.is_file():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 2
    if not _ONLINE.is_file():
        print(f"Online generator not found: {_ONLINE}", file=sys.stderr)
        return 2

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        print(f"Config root must be a mapping, got {type(raw).__name__}", file=sys.stderr)
        return 1
    try:
        applied_overrides = apply_cli_overrides(raw, args.override)
    except (ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    version = raw.get("version", 1)
    if version != 1:
        print(f"Unsupported config version: {version}", file=sys.stderr)
        return 1
    try:
        apply_runtime_config(raw)
    except (ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    started = time.perf_counter()

    only = _parse_only(args.only)
    exp1 = raw.get("experiment_1_local") or {}
    exp2 = raw.get("experiment_2_remote") or {}
    exp3 = raw.get("experiment_3_multi_source") or {}
    run_exp1 = bool(exp1.get("enabled")) and (only is None or 1 in only)
    run_exp2 = bool(exp2.get("enabled")) and (only is None or 2 in only)
    run_exp3 = bool(exp3.get("enabled")) and (only is None or 3 in only)
    need_single_source_offline = run_exp1 or run_exp2

    output_root = Path(raw.get("output_root", "results/online_generation"))
    run_id = raw.get("run_id") or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = (_REPO_ROOT / output_root / str(run_id)).resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    defaults = raw.get("defaults") or {}
    datasets: Dict[str, Any] = raw.get("datasets") or {}
    require_poi = bool(defaults.get("require_poi", False))
    wanted = list((raw.get("cohort") or {}).get("dataset_keys") or [])
    cohort_keys: List[str] = []
    for key in wanted:
        entry = datasets.get(key)
        if not entry:
            _append_skip(run_root, {"phase": "cohort", "dataset_key": key, "reason": "missing_dataset_entry"})
            continue
        if not entry.get("enabled", True):
            _append_skip(run_root, {"phase": "cohort", "dataset_key": key, "reason": "dataset_disabled"})
            continue
        imn = entry.get("imn") or ""
        if not _imn_path_ready(str(imn)) and not args.dry_run:
            _append_skip(
                run_root,
                {"phase": "cohort", "dataset_key": key, "reason": "imn_file_missing", "imn": imn},
            )
            continue
        if require_poi and not args.dry_run:
            poi = entry.get("poi") or ""
            if not poi or not Path(str(poi)).is_file():
                _append_skip(
                    run_root,
                    {
                        "phase": "cohort",
                        "dataset_key": key,
                        "reason": "poi_file_missing",
                        "poi": poi or None,
                        "require_poi": True,
                    },
                )
                continue
        # Exp1/Exp2 need prebuilt single-source offline models. Exp3 builds mixed ones.
        if need_single_source_offline:
            try:
                offline_dir = resolve_offline_model_dir(
                    source_key=key,
                    dataset_entry=entry,
                    run_defaults=defaults,
                )
                validate_offline_model_artifacts(
                    offline_dir,
                    num_users=int(defaults["num_users"])
                    if defaults.get("num_users") is not None
                    else None,
                )
            except (FileNotFoundError, ValueError) as exc:
                _append_skip(
                    run_root,
                    {
                        "phase": "cohort",
                        "dataset_key": key,
                        "reason": "offline_model_invalid",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                continue
        cohort_keys.append(key)

    (run_root / "cohort_report.json").write_text(
        json.dumps(
            {
                "cohort_keys_requested": wanted,
                "cohort_keys_runnable": cohort_keys,
                "generation_path": "offline_to_online",
                "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    resolved = dict(raw)
    resolved["run_id_effective"] = str(run_id)
    resolved["output_root_resolved"] = str(run_root)
    resolved["cohort_keys_runnable_effective"] = cohort_keys
    resolved["generation_path"] = "offline_to_online"
    resolved["online_script"] = str(_ONLINE)
    if run_exp3:
        resolved["exp3_generation_path"] = EXP3_GENERATION_PATH
        resolved["exp3_legacy_calendar_not_used"] = True
    if applied_overrides:
        resolved["cli_overrides"] = list(args.override or [])
        resolved["cli_overrides_paths"] = list(applied_overrides)
    _write_resolved_config(run_root, resolved)
    shutil.copy2(args.config, run_root / "source_config.yaml")

    if need_single_source_offline and not cohort_keys:
        print(
            "ERROR: no runnable cohort cities (offline models / IMN-POI checks failed). "
            f"See {run_root / 'skipped_jobs.jsonl'}",
            file=sys.stderr,
        )
        return 2
    if not (run_exp1 or run_exp2 or run_exp3):
        print("ERROR: no experiments selected/enabled.", file=sys.stderr)
        return 2

    exit_codes: List[int] = []

    if run_exp1:
        run_defaults = _deep_merge_defaults(defaults, exp1.get("overrides"))
        for city in cohort_keys:
            job_id = f"exp1_{city}__{city}"
            job_dir = run_root / "exp1_local_mobility" / city
            rc = _run_job(
                run_root=run_root,
                job_id=job_id,
                experiment="experiment_1_local",
                source_key=city,
                target_city=city,
                dataset_entry=datasets[city],
                datasets=datasets,
                job_dir=job_dir,
                run_defaults=run_defaults,
                dry_run=args.dry_run,
            )
            exit_codes.append(rc)

    if run_exp2:
        run_defaults = _deep_merge_defaults(defaults, exp2.get("overrides"))
        for s in cohort_keys:
            for t in cohort_keys:
                if s == t:
                    continue
                job_id = f"exp2_{s}__{t}"
                job_dir = run_root / "exp2_remote_mobility" / f"{s}__{t}"
                rc = _run_job(
                    run_root=run_root,
                    job_id=job_id,
                    experiment="experiment_2_remote",
                    source_key=s,
                    target_city=t,
                    dataset_entry=_remote_dataset_entry(datasets, s, t),
                    datasets=datasets,
                    job_dir=job_dir,
                    run_defaults=run_defaults,
                    dry_run=args.dry_run,
                )
                exit_codes.append(rc)

    if run_exp3:
        merge_seed = int(exp3.get("merge_seed", defaults.get("seed", 42)))
        run_defaults = _deep_merge_defaults(defaults, exp3.get("overrides"))
        for mix in exp3.get("mixes") or []:
            if not mix.get("enabled", True):
                _append_skip(
                    run_root,
                    {"phase": "exp3", "mix_id": mix.get("id"), "reason": "mix_disabled"},
                )
                continue
            try:
                rc = _run_exp3_mix(
                    run_root=run_root,
                    mix=mix,
                    datasets=datasets,
                    run_defaults=run_defaults,
                    seed=merge_seed,
                    dry_run=args.dry_run,
                )
            except Exception as exc:  # noqa: BLE001
                mix_id = str(mix.get("id") or "unknown_mix")
                err = f"{type(exc).__name__}: {exc}"
                print(f"ERROR: Exp3 mix failed: {err}", file=sys.stderr)
                fail_rec = {
                    "phase": "exp3",
                    "mix_id": mix_id,
                    "status": "failed",
                    "error": err,
                }
                _append_skip(run_root, fail_rec)
                mix_dir = run_root / "exp3_multi_source" / mix_id
                mix_dir.mkdir(parents=True, exist_ok=True)
                (mix_dir / "mix_failure.json").write_text(
                    json.dumps(
                        {
                            **fail_rec,
                            "ts": datetime.now(timezone.utc)
                            .isoformat()
                            .replace("+00:00", "Z"),
                            "note": (
                                "Mix did not complete offline→online generation. "
                                "merge/ artifacts may exist without generation/."
                            ),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                _append_timing(
                    run_root,
                    {
                        "job_id": f"exp3_{mix_id}",
                        "experiment": "experiment_3_multi_source",
                        "mix_id": mix_id,
                        "exit_code": 1,
                        "status": "failed",
                        "error": err,
                    },
                )
                rc = 1
            exit_codes.append(rc)

    final_exit = 1 if (exit_codes and any(c != 0 for c in exit_codes)) else 0
    if not args.dry_run:
        _write_run_summary(run_root, exit_code=final_exit)
        input_paths = [args.config.resolve()]
        for key in cohort_keys:
            entry = datasets.get(key) or {}
            for field in ("imn", "poi"):
                if entry.get(field):
                    input_paths.append(Path(str(entry[field])))
        write_provenance(
            run_root / "provenance.json",
            stage="generate",
            seed=int(defaults["seed"]) if defaults.get("seed") is not None else None,
            resolved_config=resolved,
            inputs=input_paths,
            runtime_s=round(time.perf_counter() - started, 4),
            extra={"exit_code": final_exit, "cohort_keys": cohort_keys},
        )
    return final_exit


if __name__ == "__main__":
    raise SystemExit(main())
