"""Orchestrate temporal synthesis, IMN→OSM mapping, routing, and trajectory export."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.io.data import load_datasets
from src.io.paths import (
    MAPS_DIR,
    PROB_REPORTS_DIR,
    TIMELINE_VIS_DIR,
    PathsConfig,
    ensure_output_structure,
)
from src.population.utils import generate_cumulative_map
from src.spatial.mapping import (
    build_mapping_context,
    clear_route_caches,
    map_imn_to_osm,
    precompute_user_routes,
)
from src.config.cities import CITY_CONFIGS
from src.spatial.resources import (
    ensure_spatial_resources,
    resolve_city_timezone,
)
from src.synthetic.enrich import enrich_imn_with_poi
from src.synthetic.spatial_sim import simulate_synthetic_trips
from src.synthetic.stays import extract_stays_by_day, read_stays_from_trips
from src.synthetic.timelines import (
    build_population_duration_probs as _population_durations_from_stays,
    build_population_transition_probs as _population_transitions_from_stays,
    build_stay_distributions,
    prepare_day_data,
)
from src.visualization.maps import (
    create_split_map_html,
    generate_interactive_city_map_multi,
    generate_interactive_original_city_map,
)
from src.visualization.reports import user_probs_report
from src.visualization.timelines import save_user_timelines

# Tuple layouts (plain tuples, no dataclasses):
# _PipelineInputs = (imns, poi_data, G, gdf_cumulative_p, activity_pools, mapping_context,
#                    population_transition_probs, population_duration_probs)
# _UserTemporal = (enriched, stays_by_day, day_data)
# _UserMapping = (map_loc_imn, rmse, fixed_home, fixed_work)
# _UserTrajectories = (combined_traj, per_day_outputs, any_success)


class _PipelinePhaseTimer:
    """Wall-clock phase bookkeeping for optional experiment timing JSON."""

    def __init__(self, paths: PathsConfig) -> None:
        self._paths = paths
        self.timing_meta: Dict[str, Any] = {
            "results_dir": paths.results_dir,
            "target_city": paths.target_city,
            "source_city": paths.effective_source_city(),
            "imn_path": paths.imn_path,
            "status": "ok",
            "phases_s": {},
        }
        self._wall0 = time.perf_counter()
        self._phase_start = self._wall0
        # Silent per-user stage timings (no per-op logging; flushed once at end).
        self.user_timings: List[Dict[str, Any]] = []

    def commit(self, name: str) -> None:
        now = time.perf_counter()
        self.timing_meta["phases_s"][name] = round(now - self._phase_start, 4)
        self._phase_start = now

    def write_final(self) -> None:
        if self._paths.experiment_timing_json:
            self.timing_meta["phases_s"]["total_wall_s"] = round(
                time.perf_counter() - self._wall0, 4
            )
            out = Path(self._paths.experiment_timing_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                json.dump(self.timing_meta, f, indent=2)
        _write_user_stage_timings(self._paths, self.user_timings)


def _write_user_stage_timings(
    paths: PathsConfig, rows: List[Dict[str, Any]]
) -> None:
    """Flush collected per-user timings once (JSONL + summary JSON). No-op if empty."""
    if not rows:
        return
    out_dir = Path(paths.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "user_stage_timings.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Numeric stage keys ending in _s for a compact summary (mean / p50 / p90 / sum).
    stage_keys = sorted(
        {
            k
            for row in rows
            for k, v in row.items()
            if k.endswith("_s") and isinstance(v, (int, float))
        }
    )
    summary: Dict[str, Any] = {
        "results_dir": paths.results_dir,
        "source_city": paths.effective_source_city(),
        "target_city": paths.target_city,
        "n_users": len(rows),
        "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "stages": {},
    }
    for key in stage_keys:
        vals = [
            float(r[key])
            for r in rows
            if isinstance(r.get(key), (int, float)) and r.get(key) == r.get(key)
        ]
        if not vals:
            continue
        arr = sorted(vals)
        n = len(arr)

        def _pct(p: float) -> float:
            if n == 1:
                return arr[0]
            idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
            return arr[idx]

        summary["stages"][key] = {
            "sum_s": round(sum(arr), 4),
            "mean_s": round(sum(arr) / n, 4),
            "p50_s": round(_pct(50), 4),
            "p90_s": round(_pct(90), 4),
            "max_s": round(arr[-1], 4),
        }
    summary_path = out_dir / "user_stage_timings_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    # Single end-of-run notice (not per-user).
    print(
        f"User stage timings: {jsonl_path.name} "
        f"({len(rows)} users) + {summary_path.name}"
    )


def _tick() -> float:
    return time.perf_counter()


def _mark(timing: Optional[Dict[str, Any]], key: str, t0: float) -> float:
    """Record elapsed seconds into timing dict; return a fresh tick. No-op if timing is None."""
    now = _tick()
    if timing is not None:
        timing[key] = round(now - t0, 6)
    return now



def _classify_day_failure(synthetic_for_r, original_day_stays) -> str:
    """Return a one-word reason for why a day produced fewer than 2 stay nodes."""
    if not original_day_stays:
        return "no_stays"
    has_non_home = any(
        str(getattr(s, "activity_label", "")).lower() != "home"
        for s in original_day_stays
    )
    if not has_non_home:
        return "home_only"
    n_syn = len(synthetic_for_r) if synthetic_for_r else 0
    if n_syn == 0:
        return "no_synthetic"
    if n_syn == 1:
        return "single_stay"
    return "assign_failed"


def _compute_global_diversity_requirements(stays_by_day: Dict) -> Dict[str, int]:
    per_activity: Dict[str, set] = {}
    for day_stays in stays_by_day.values():
        for stay in day_stays:
            if hasattr(stay, "location_id") and hasattr(stay, "activity_label"):
                act = str(stay.activity_label).lower()
                per_activity.setdefault(act, set()).add(stay.location_id)
    return {act: len(loc_set) for act, loc_set in per_activity.items()}


def _prepare_run_context(paths: PathsConfig) -> Any:
    """Validate run parameters, print configuration, return source IMN timezone."""
    ensure_output_structure(paths)
    print(f"Results will be saved to: {paths.results_dir}")
    if paths.generate_visual_artifacts:
        print(f"  - User probability reports: {paths.results_dir}/{PROB_REPORTS_DIR}/")
        print(f"  - Timeline visualizations: {paths.results_dir}/{TIMELINE_VIS_DIR}/")
        print(f"  - Interactive maps: {paths.results_dir}/{MAPS_DIR}/*.html")
    else:
        print("  - Visual/debug artifacts: disabled (CSV-focused output)")
    print()

    if not (0.0 <= paths.spatial_randomness <= 1.0):
        print(
            f"⚠ Warning: spatial_randomness={paths.spatial_randomness} is outside [0.0, 1.0] range"
        )
        print("  Clamping to valid range...")
        paths.spatial_randomness = max(0.0, min(1.0, paths.spatial_randomness))

    if not (0.0 <= paths.population_mix <= 1.0):
        print(f"⚠ Warning: population_mix={paths.population_mix} is outside [0.0, 1.0] range")
        print("  Clamping to valid range...")
        paths.population_mix = max(0.0, min(1.0, paths.population_mix))

    source_city = paths.effective_source_city()
    source_tz = resolve_city_timezone(source_city)
    print("Randomness Configuration:")
    print(f"  - Temporal & spatial randomness: {paths.spatial_randomness}")
    print(f"  - Source IMN timezone: {source_tz} (city '{source_city}')")
    if source_city != paths.target_city:
        print(
            f"  - Target spatial city: {paths.target_city.upper()} "
            "(OSM / mapping / routing)"
        )
    else:
        print(f"  - Target city: {paths.target_city.upper()} (local clone)")
    print("  - Spatial mapping: Activity-aware (using activity pools)")
    print(
        f"  - Activity/landuse OSM backend: {paths.osm_backend}"
        + (
            f" (pbf_processing_mode={paths.pbf_processing_mode})"
            if str(paths.osm_backend).lower() == "pbf"
            else ""
        )
    )
    print(
        f"  - Population-weighted sampling: mix = {paths.population_mix:.2f} "
        f"({paths.population_mix * 100:.0f}% population-weighted, "
        f"{(1 - paths.population_mix) * 100:.0f}% uniform)"
    )
    uc_cfg = paths.urban_context_config()
    if uc_cfg.enabled:
        print(
            "  - Urban-context rerank: ON "
            f"(top_k={uc_cfg.top_k}, geometry_w={uc_cfg.geometry_weight:.2f}, "
            f"context_w={uc_cfg.context_weight:.2f}, radius_m={uc_cfg.radius_m:g})"
        )
        if uc_cfg.log_dir:
            print(f"  - Urban-context logs: {uc_cfg.log_dir}")
    else:
        print("  - Urban-context rerank: OFF (ablation / baseline mapper)")
    print()
    return source_tz


def _apply_imn_preprocessor(
    imns: Dict[Any, Dict],
    imn_preprocessor: Callable[[str | int, Dict], Dict],
    timer: _PipelinePhaseTimer,
) -> None:
    n = len(imns)
    print(f"\nApplying IMN preprocessor to {n} users...")
    for idx, uid in enumerate(sorted(imns.keys()), 1):
        print(f"  Pre-mapping user {idx}/{n} (uid={uid})...", flush=True)
        imns[uid] = imn_preprocessor(uid, imns[uid])
    print("✓ Pre-mapping done\n")
    timer.commit("imn_preprocessor")


def _load_spatial_resources(
    paths: PathsConfig, timer: _PipelinePhaseTimer
) -> Tuple[Any, Any, Dict[str, List[int]], Any, Any, Any]:
    """Load target-city OSM graph, population map, pools; optional urban-context pair."""
    print(
        f"Preparing spatial resources for {paths.target_city.upper()} "
        "(OSM graph + population + activity pools)..."
    )
    spatial_meta: Dict[str, Any] = {}
    G, gdf_cumulative_p, activity_pools, poi_proximity_nodes = ensure_spatial_resources(
        paths.data_dir,
        generate_cumulative_map,
        target_city=paths.target_city,
        out_meta=spatial_meta,
        **paths.spatial_osm_kwargs(),
    )
    if G is None:
        raise RuntimeError("ensure_spatial_resources returned no OSM graph (G is None)")
    timer.timing_meta["spatial_osm"] = spatial_meta
    print("✓ Spatial resources ready")
    mapping_context = build_mapping_context(
        G,
        gdf_cumulative_p,
        activity_pools,
        paths.population_mix,
        poi_proximity_nodes=poi_proximity_nodes,
    )
    print(f"  ✓ Mapping context ready (prep {mapping_context.build_prep_s:.2f}s)")

    from src.spatial.mapping_strategy import (
        normalize_mapping_strategy,
        prepare_context_sampling_for_strategy,
        strategy_needs_context_sampling,
    )

    mapping_strategy = normalize_mapping_strategy(
        getattr(paths, "mapping_strategy", "legacy") or "legacy"
    )
    if strategy_needs_context_sampling(mapping_strategy):
        print(
            f"Preparing context sampling for mapping_strategy={mapping_strategy!r} "
            f"(source={paths.effective_source_city()}, target={paths.target_city})..."
        )
        prepare_context_sampling_for_strategy(
            mapping_strategy=mapping_strategy,
            G=G,
            activity_pools=activity_pools,
            mapping_context=mapping_context,
            data_dir=paths.data_dir,
            source_city=paths.effective_source_city(),
            target_city=paths.target_city,
            population_mix=float(paths.population_mix),
        )
        print("  ✓ Context sampling index ready")

    urban_pair = None
    urban_log = None
    uc_cfg = paths.urban_context_config()
    if uc_cfg.enabled:
        from src.spatial.urban_context import (
            UrbanContextError,
            UrbanContextRunLog,
            ensure_urban_context_pair,
        )

        source_city = paths.effective_source_city()
        print(
            f"Preparing urban-context fingerprints "
            f"(source={source_city}, target={paths.target_city})..."
        )
        try:
            urban_pair = ensure_urban_context_pair(
                Path(paths.data_dir),
                source_city=source_city,
                target_city=paths.target_city,
                config=uc_cfg,
                target_G=G,
            )
        except UrbanContextError:
            raise
        except Exception as exc:
            raise UrbanContextError(
                f"Failed to build urban-context resources "
                f"(source={source_city}, target={paths.target_city}): {exc}"
            ) from exc
        if uc_cfg.log_dir:
            urban_log = UrbanContextRunLog(
                uc_cfg.log_dir,
                source_city=source_city,
                target_city=paths.target_city,
            )
            urban_log.set_meta(
                geometry_weight=uc_cfg.geometry_weight,
                context_weight=uc_cfg.context_weight,
                top_k=uc_cfg.top_k,
                radius_m=uc_cfg.radius_m,
                source_center=(
                    float(urban_pair.source.prior.center_lat),
                    float(urban_pair.source.prior.center_lon),
                ),
                target_center=(
                    float(urban_pair.target.prior.center_lat),
                    float(urban_pair.target.prior.center_lon),
                ),
            )
        print("✓ Urban-context resources ready")

    timer.commit("spatial_resources")
    return G, gdf_cumulative_p, activity_pools, mapping_context, urban_pair, urban_log


def _build_population_temporal_models(
    imns: Dict[Any, Dict],
    poi_data: Dict,
    source_tz: Any,
    timer: _PipelinePhaseTimer,
) -> Tuple[Dict, Dict]:
    """Return (population_transition_probs, population_duration_probs)."""
    print("\nComputing population-level transition/duration models...")
    all_users_stays_by_day = []
    for uid, imn in imns.items():
        try:
            poi_info = poi_data.get(uid, {}) if poi_data else {}
            enriched = enrich_imn_with_poi(imn, poi_info)
            stays = read_stays_from_trips(enriched["trips"], enriched["locations"])
            stays_by_day = extract_stays_by_day(stays, source_tz)
            if stays_by_day:
                all_users_stays_by_day.append(stays_by_day)
        except Exception:
            continue
    population_transition_probs = _population_transitions_from_stays(
        all_users_stays_by_day
    )
    population_duration_probs = _population_durations_from_stays(all_users_stays_by_day)
    print(
        f"✓ Computed population transitions for "
        f"{len(population_transition_probs)} activity types; "
        f"duration hists for {len(population_duration_probs)} activity types"
    )
    timer.commit("population_transitions")
    return population_transition_probs, population_duration_probs


def _load_and_prepare_inputs(
    paths: PathsConfig,
    source_tz: Any,
    imn_preprocessor: Optional[Callable[[str | int, Dict], Dict]],
    timer: _PipelinePhaseTimer,
) -> Optional[Tuple[Any, ...]]:
    """Load IMN/POI, spatial resources, population temporal models.

    Returns
    -------
    tuple or None
        (imns, poi_data, G, gdf_cumulative_p, activity_pools, mapping_context,
         population_transition_probs, population_duration_probs, urban_pair,
         urban_log) on success; None if IMN/POI loading fails.

    Raises
    ------
    Exception
        Re-raises after logging if spatial resource preparation fails (so
        ``run_pipeline`` exits with traceback and nonzero status).
    """
    try:
        imns, poi_data = load_datasets(paths)
        timer.commit("load_datasets")
    except Exception as e:
        print(f"!! Error loading data: {e}")
        timer.timing_meta["status"] = f"error_load_datasets:{e}"
        return None

    if imn_preprocessor is not None:
        _apply_imn_preprocessor(imns, imn_preprocessor, timer)

    try:
        (
            G,
            gdf_cumulative_p,
            activity_pools,
            mapping_context,
            urban_pair,
            urban_log,
        ) = _load_spatial_resources(paths, timer)
    except Exception as e:
        print(f"!! Error preparing spatial resources: {e}")
        timer.timing_meta["status"] = f"error_spatial_resources:{e}"
        # Fail loudly: do not return None and let run_pipeline report success.
        raise

    population_transition_probs, population_duration_probs = (
        _build_population_temporal_models(imns, poi_data, source_tz, timer)
    )

    return (
        imns,
        poi_data,
        G,
        gdf_cumulative_p,
        activity_pools,
        mapping_context,
        population_transition_probs,
        population_duration_probs,
        urban_pair,
        urban_log,
    )


def _process_users(
    paths: PathsConfig,
    source_tz: Any,
    inputs: Tuple[Any, ...],
    timer: _PipelinePhaseTimer,
) -> None:
    (
        imns,
        poi_data,
        G,
        gdf_cumulative_p,
        activity_pools,
        mapping_context,
        population_transition_probs,
        population_duration_probs,
        urban_pair,
        urban_log,
    ) = inputs

    user_ids = list(imns.keys())
    print(f"\nProcessing {len(user_ids)} users...")
    print("-" * 40)
    failed_users: List[Any] = []
    for idx, uid in enumerate(user_ids, 1):
        print(f"[{idx}/{len(user_ids)}] ")
        try:
            poi_info = poi_data.get(uid, {}) if poi_data else {}
            user_timing: Dict[str, Any] = {}
            process_single_user(
                uid,
                imns[uid],
                poi_info,
                paths,
                source_tz,
                G,
                gdf_cumulative_p,
                activity_pools,
                population_transition_probs=population_transition_probs,
                population_duration_probs=population_duration_probs,
                population_mix=paths.population_mix,
                mapping_context=mapping_context,
                urban_context_pair=urban_pair,
                urban_context_log=urban_log,
                timing=user_timing,
            )
            if user_timing:
                timer.user_timings.append(user_timing)
        except Exception as e:
            from src.spatial.urban_context import UrbanContextError

            if isinstance(e, UrbanContextError):
                raise UrbanContextError(
                    f"Urban-context rerank aborted job on user {uid}: {e}"
                ) from e
            print(f"!! Error processing user {uid}: {e}")
            failed_users.append(uid)
            timer.user_timings.append(
                {
                    "user_id": uid,
                    "source_city": paths.effective_source_city(),
                    "target_city": paths.target_city,
                    "status": f"error:{type(e).__name__}",
                    "error": str(e)[:500],
                }
            )

    if failed_users:
        print(
            f"\n⚠ {len(failed_users)} user(s) failed during processing: "
            + ", ".join(str(uid) for uid in failed_users)
        )
    if user_ids and len(failed_users) == len(user_ids):
        raise RuntimeError(
            f"All {len(user_ids)} selected user(s) failed during processing."
        )
    if urban_log is not None:
        urban_log.finalize()
    timer.commit("process_users")


def _prepare_user_inputs(
    user_id: str | int,
    imn: Dict,
    poi_info: Dict,
    paths: PathsConfig,
    source_tz: Any,
    population_transition_probs: Dict,
    population_duration_probs: Optional[Dict] = None,
    timing: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[Dict, Dict, Dict]]:
    """Return (enriched, stays_by_day, day_data) or None if the user has no valid stays."""
    t0 = _tick()
    enriched = enrich_imn_with_poi(imn, poi_info)
    t0 = _mark(timing, "enrich_imn_with_poi_s", t0)

    stays = read_stays_from_trips(enriched["trips"], enriched["locations"])
    t0 = _mark(timing, "read_stays_from_trips_s", t0)

    stays_by_day = extract_stays_by_day(stays, source_tz)
    t0 = _mark(timing, "extract_stays_by_day_s", t0)
    if timing is not None:
        timing["n_valid_days"] = len(stays_by_day)
    if not stays_by_day:
        print(f"  ⚠ No valid stays found for user {user_id}")
        return None

    user_duration_probs, user_transition_probs, user_trip_duration_probs = (
        build_stay_distributions(
            stays_by_day,
            include_trip_durations=paths.generate_visual_artifacts,
        )
    )
    t0 = _mark(timing, "build_stay_distributions_s", t0)

    if paths.generate_visual_artifacts:
        user_probs_report(
            user_duration_probs,
            user_transition_probs,
            user_trip_duration_probs,
            user_id,
            paths.prob_dir(),
        )
        print(
            f"  ✓ Probability report saved: user_probs_report_{user_id}.png, "
            f"user_probs_report_{user_id}.json"
        )

    day_data = prepare_day_data(
        stays_by_day,
        user_duration_probs,
        user_transition_probs,
        paths.spatial_randomness,
        source_tz,
        population_transition_probs=population_transition_probs,
        population_duration_probs=population_duration_probs,
        include_timeline_fields=paths.generate_visual_artifacts,
    )
    t0 = _mark(timing, "prepare_day_data_s", t0)

    if paths.generate_visual_artifacts:
        try:
            save_user_timelines(day_data, user_id, paths)
            print(f"  ✓ Timeline visualization saved: user_{user_id}_timelines.png")
        except Exception as e:
            print(f"  ⚠ Failed to save timeline visualization for user {user_id}: {e}")

    return enriched, stays_by_day, day_data


def _map_user_locations(
    user_id: str | int,
    temporal: Tuple[Dict, Dict, Dict],
    paths: PathsConfig,
    G: Any,
    gdf_cumulative_p: Any,
    activity_pools: Dict[str, List[int]],
    population_mix: float,
    mapping_context: Any,
    urban_context_pair: Any = None,
    urban_context_log: Any = None,
    timing: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict, float, Optional[int], Optional[int]]:
    """Return (map_loc_imn, rmse, fixed_home, fixed_work)."""
    enriched, _stays_by_day, _day_data = temporal
    print(
        f"  ↳ Running spatial simulation in {paths.target_city.upper()} "
        "(synthetic stays, all days)..."
    )

    t0 = _tick()
    map_loc_imn, rmse = map_imn_to_osm(
        enriched,
        G,
        gdf_cumulative_p=gdf_cumulative_p,
        activity_pools=activity_pools,
        random_seed=user_id,
        population_mix=population_mix,
        mapping_context=mapping_context,
        urban_context_pair=urban_context_pair,
        urban_context_log=urban_context_log,
        user_id=user_id,
        source_city=paths.effective_source_city(),
        target_city=paths.target_city,
        mapping_strategy=getattr(paths, "mapping_strategy", "legacy") or "legacy",
    )
    _mark(timing, "map_imn_to_osm_s", t0)
    fixed_home = map_loc_imn.get(enriched["home"])
    fixed_work = map_loc_imn.get(enriched["work"])
    print(f"  ↳ Relative RMSE for user {user_id}: {rmse:.2f}")
    if timing is not None:
        timing["map_rmse"] = float(rmse) if rmse == rmse else None
    return map_loc_imn, rmse, fixed_home, fixed_work


def _generate_user_trajectories(
    user_id: str | int,
    temporal: Tuple[Dict, Dict, Dict],
    mapping: Tuple[Dict, float, Optional[int], Optional[int]],
    paths: PathsConfig,
    G: Any,
    activity_pools: Dict[str, List[int]],
    mapping_context: Any = None,
    timing: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[int, float, float, int, str]], Optional[Dict[Any, Dict[str, Any]]], bool]:
    """Return (combined_traj, per_day_outputs, any_success)."""
    enriched, stays_by_day, day_data = temporal
    map_loc_imn, rmse, fixed_home, fixed_work = mapping
    chosen_r = paths.spatial_randomness

    global_used_locations: Dict[str, set] = {}
    global_diversity_requirements = _compute_global_diversity_requirements(stays_by_day)

    clear_route_caches()

    precomputed_map = (map_loc_imn, rmse)
    sim_kwargs = dict(
        imn=enriched,
        G=G,
        randomness=chosen_r,
        fixed_home_node=fixed_home,
        fixed_work_node=fixed_work,
        precomputed_map_loc_rmse=precomputed_map,
        activity_pools=activity_pools,
        mapping_context=mapping_context,
        user_id=user_id,
        global_used_locations=global_used_locations,
        global_diversity_requirements=global_diversity_requirements,
    )

    day_jobs: List[Tuple[Any, List, List, List[int]]] = []
    all_od_pairs: List[Tuple[int, int]] = []
    t_assign = _tick()
    for some_day, ddata in day_data.items():
        synthetic_for_r = ddata["synthetic"]
        original_day_stays = stays_by_day.get(some_day, [])
        _, _, _, _, _, stay_nodes = simulate_synthetic_trips(
            synthetic_stays=synthetic_for_r,
            original_stays=original_day_stays,
            assign_only=True,
            include_visual_outputs=False,
            day_label=some_day,
            **sim_kwargs,
        )
        if stay_nodes and len(stay_nodes) >= 2:
            for i in range(len(stay_nodes) - 1):
                all_od_pairs.append((stay_nodes[i], stay_nodes[i + 1]))
        day_jobs.append((some_day, synthetic_for_r, original_day_stays, stay_nodes))
    t0 = _mark(timing, "assign_stays_s", t_assign)

    precompute_user_routes(G, all_od_pairs)
    t0 = _mark(timing, "precompute_routes_s", t0)

    per_day_outputs: Optional[Dict[Any, Dict[str, Any]]] = (
        {} if paths.generate_visual_artifacts else None
    )
    combined_traj: List[Tuple[int, float, float, int, str]] = []
    any_success = False
    trajectory_id = 0
    n_days_ok = 0
    n_days_failed = 0

    t_sim = _tick()
    for some_day, synthetic_for_r, original_day_stays, stay_nodes in day_jobs:
        if not stay_nodes or len(stay_nodes) < 2:
            reason = _classify_day_failure(synthetic_for_r, original_day_stays)
            print(
                f"  ⚠ Spatial simulation failed ({reason}) "
                f"for user {user_id} on day {some_day}"
            )
            n_days_failed += 1
            continue

        traj, _osm_usage, pseudo_map_loc, _rmse, legs_coords, _ = simulate_synthetic_trips(
            synthetic_stays=synthetic_for_r,
            original_stays=original_day_stays,
            preassigned_stay_nodes=stay_nodes,
            include_visual_outputs=paths.generate_visual_artifacts,
            day_label=some_day,
            **sim_kwargs,
        )
        if traj is None or not legs_coords:
            reason = _classify_day_failure(synthetic_for_r, original_day_stays)
            if reason == "assign_failed":
                reason = "routing"
            print(
                f"  ⚠ Spatial simulation failed ({reason}) "
                f"for user {user_id} on day {some_day}"
            )
            n_days_failed += 1
            continue

        any_success = True
        n_days_ok += 1
        day_date_str = str(some_day)
        for leg in legs_coords:
            if leg:
                trajectory_id += 1
                combined_traj.extend(
                    [
                        (trajectory_id, lat, lon, time, day_date_str)
                        for lat, lon, time in leg
                    ]
                )

        if per_day_outputs is not None:
            per_day_outputs[some_day] = {
                "trajectory": traj,
                "pseudo_map_loc": pseudo_map_loc,
                "synthetic_stays": synthetic_for_r,
                "legs_coords": legs_coords,
            }

    _mark(timing, "simulate_trips_s", t_sim)
    if timing is not None:
        timing["n_days_simulated_ok"] = n_days_ok
        timing["n_days_simulated_failed"] = n_days_failed
        timing["n_trajectory_legs"] = trajectory_id
        timing["n_trajectory_rows"] = len(combined_traj)
        # Aggregate of spatial-sim stage for convenience.
        timing["generate_trajectories_s"] = round(
            float(timing.get("assign_stays_s") or 0.0)
            + float(timing.get("precompute_routes_s") or 0.0)
            + float(timing.get("simulate_trips_s") or 0.0),
            6,
        )

    return combined_traj, per_day_outputs, any_success


def _write_user_outputs(
    user_id: str | int,
    paths: PathsConfig,
    temporal: Tuple[Dict, Dict, Dict],
    trajectories: Tuple[
        List[Tuple[int, float, float, int, str]],
        Optional[Dict[Any, Dict[str, Any]]],
        bool,
    ],
    source_tz: Any,
    G: Any,
    timing: Optional[Dict[str, Any]] = None,
) -> None:
    """Write trajectory CSV and optional interactive map artifacts."""
    combined_traj, per_day_outputs, any_success = trajectories
    enriched, stays_by_day, _day_data = temporal

    if not any_success:
        print("  ⚠ Spatial simulation failed for all days for this user")
        return

    t0 = _tick()
    traj_path = os.path.join(
        paths.results_dir,
        "synthetic_trajectories",
        f"user_{user_id}_{paths.target_city}_trajectory.csv",
    )
    os.makedirs(os.path.dirname(traj_path), exist_ok=True)
    pd.DataFrame(
        combined_traj,
        columns=["trajectory_id", "lat", "lon", "time", "day_date"],
    ).to_csv(traj_path, index=False)
    _mark(timing, "csv_write_s", t0)
    print(
        f"  ✓ Spatial trajectory saved (all days combined): "
        f"{os.path.basename(traj_path)}"
    )

    if not paths.generate_visual_artifacts:
        return

    os.makedirs(paths.maps_dir(), exist_ok=True)
    map_path = os.path.join(
        paths.maps_dir(), f"user_{user_id}_{paths.target_city}_map.html"
    )
    try:
        generate_interactive_city_map_multi(user_id, per_day_outputs, G, map_path)
        print(f"  ✓ Interactive multi-day map saved: {os.path.basename(map_path)}")
    except Exception as e:
        print(f"  ⚠ Failed to create interactive multi-day map: {e}")

    if not paths.original_trajectories_dir:
        print(
            "  ⚠ Skipping original-city and split maps "
            "(set --original-trajectories-dir or dataset original_trajectories_dir)"
        )
        return

    try:
        orig_map_path = os.path.join(
            paths.maps_dir(), f"user_{user_id}_original_city_map.html"
        )
        map_source_city = paths.effective_source_city()
        source_city_name = CITY_CONFIGS.get(map_source_city, {}).get(
            "display_name", map_source_city.upper()
        )
        generate_interactive_original_city_map(
            user_id,
            enriched,
            stays_by_day,
            orig_map_path,
            trajectories_dir=paths.original_trajectories_dir,
            tz=source_tz,
            source_city=map_source_city,
        )
        print(f"  ✓ Original-city map saved: {os.path.basename(orig_map_path)}")
        try:
            split_path = os.path.join(paths.maps_dir(), f"user_{user_id}_split_map.html")
            create_split_map_html(
                f"Original IMN ({source_city_name})",
                os.path.basename(orig_map_path),
                f"Simulated Trajectory ({paths.target_city.upper()})",
                os.path.basename(map_path),
                split_path,
            )
            print(f"  ✓ Split map saved: {os.path.basename(split_path)}")
        except Exception as e:
            print(f"  ⚠ Failed to create split map: {e}")
    except Exception as e:
        print(f"  ⚠ Failed to create original-city map: {e}")


def process_single_user(
    user_id: str | int,
    imn: Dict,
    poi_info: Dict,
    paths: PathsConfig,
    source_tz,
    G,
    gdf_cumulative_p,
    activity_pools: Dict[str, List[int]],
    population_transition_probs: Dict = None,
    population_duration_probs: Dict = None,
    population_mix: float = 0.5,
    mapping_context=None,
    urban_context_pair=None,
    urban_context_log=None,
    timing: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Process one user. Optionally fill ``timing`` with silent stage timings."""
    print(f"Processing user {user_id}...")
    row: Dict[str, Any] = timing if timing is not None else {}
    row.update(
        {
            "user_id": user_id,
            "source_city": paths.effective_source_city(),
            "target_city": paths.target_city,
            "n_imn_locations": len(imn.get("locations") or {}),
            "n_imn_trips": len(imn.get("trips") or []),
            "status": "ok",
        }
    )
    t_user = _tick()

    temporal = _prepare_user_inputs(
        user_id,
        imn,
        poi_info,
        paths,
        source_tz,
        population_transition_probs,
        population_duration_probs=population_duration_probs,
        timing=row,
    )
    if temporal is None:
        row["status"] = "no_valid_stays"
        row["total_user_s"] = round(_tick() - t_user, 6)
        return row

    # Coarse stage rollups (also have finer keys from helpers).
    prepare_keys = (
        "enrich_imn_with_poi_s",
        "read_stays_from_trips_s",
        "extract_stays_by_day_s",
        "build_stay_distributions_s",
        "prepare_day_data_s",
    )
    row["prepare_inputs_s"] = round(
        sum(float(row.get(k) or 0.0) for k in prepare_keys), 6
    )

    mapping = _map_user_locations(
        user_id,
        temporal,
        paths,
        G,
        gdf_cumulative_p,
        activity_pools,
        population_mix,
        mapping_context,
        urban_context_pair=urban_context_pair,
        urban_context_log=urban_context_log,
        timing=row,
    )
    trajectories = _generate_user_trajectories(
        user_id,
        temporal,
        mapping,
        paths,
        G,
        activity_pools,
        mapping_context,
        timing=row,
    )
    _write_user_outputs(
        user_id, paths, temporal, trajectories, source_tz, G, timing=row
    )
    row["total_user_s"] = round(_tick() - t_user, 6)
    return row


def run_pipeline(
    paths: PathsConfig,
    imn_preprocessor: Optional[Callable[[str | int, Dict], Dict]] = None,
) -> None:
    print("Starting Individual Mobility Network Generation Process")
    print("=" * 60)

    timer = _PipelinePhaseTimer(paths)
    try:
        source_tz = _prepare_run_context(paths)
        inputs = _load_and_prepare_inputs(paths, source_tz, imn_preprocessor, timer)
        if inputs is None:
            return
        _process_users(paths, source_tz, inputs, timer)
        print("\n" + "=" * 60)
        print("Processing complete!")
        print(f"Results saved to: {paths.results_dir}")
    except Exception as e:
        timer.timing_meta["status"] = f"error:{type(e).__name__}:{e}"
        raise
    finally:
        timer.write_final()
