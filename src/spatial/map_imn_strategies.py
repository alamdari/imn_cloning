"""Production IMN→OSM mapping strategies beyond legacy.

Currently promotes ``samp_all_k90`` from the diagnostic sampling ablation into
``src/`` so ``--mapping-strategy samp_all_k90`` generation does not import
``diagnose_scripts``.

Behavior matches the diagnostic ``samp_all_k90`` configuration:
- home/work mapping identical to legacy (no urban-context HW scoring)
- remaining locations use the same geometry objective as legacy
- remaining candidate sampling uses sample_n=270, keep_n=90, wide_scope=all
- no adaptive widening, context sampling, or other experimental branches
"""

from __future__ import annotations

import time as _time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .map_imn_core import (
    HAS_SKLEARN,
    _acc,
    _log_mapping_fallback,
    _relative_pair_error,
    _unknown_imn_anchor_and_radius,
    _valid_work_pool_nodes,
    haversine_distance,
    user_id_to_seed,
)
from .mapping_context import TargetMappingContext, build_mapping_context, haversine_rad

try:
    from sklearn.neighbors import BallTree
except Exception:  # pragma: no cover
    BallTree = None  # type: ignore

# Diagnostic-proven samp_all_k90 remaining-location pool sizes.
SAMP_ALL_K90_SAMPLE_N = 270
SAMP_ALL_K90_KEEP_N = 90


def map_imn_to_osm_samp_all_k90(
    imn,
    target_osm,
    n_trials: int = 10,
    gdf_cumulative_p=None,
    activity_pools=None,
    random_seed=None,
    population_mix: float = 0.5,
    mapping_context: Optional[TargetMappingContext] = None,
    timing: Optional[Dict[str, Any]] = None,
    trace: Optional[Dict[str, Any]] = None,
    stop_before_loc_id: Any = None,
    urban_context_pair=None,
    urban_context_log=None,
    user_id: Any = None,
    source_city: Optional[str] = None,
    target_city: Optional[str] = None,
) -> Tuple[Dict[Any, int], float]:
    """Map IMN→OSM with ``samp_all_k90`` remaining-location sampling.

    Home/work mapping follows legacy. Remaining locations sample
    ``SAMP_ALL_K90_SAMPLE_N`` activity candidates and keep
    ``SAMP_ALL_K90_KEEP_N`` (wide_scope=all). Final pick is pure geometry.
    ``n_trials`` still controls home/work candidate breadth (legacy).
    """
    from pandas import DataFrame

    t_total = _time.perf_counter()
    # Production samp_all_k90: geometry objective only (matches diagnostic dispatch).
    # Intentionally ignore any urban_context_* arguments.
    _ = (urban_context_pair, urban_context_log, source_city, target_city)

    if random_seed is not None:
        home_coords = imn["locations"][imn["home"]]["coordinates"]
        work_coords = imn["locations"][imn["work"]]["coordinates"]
        coord_hash = hash((tuple(home_coords), tuple(work_coords))) % 1000000
        seed_base = user_id_to_seed(random_seed)
        unique_seed = (seed_base * 1000000 + coord_hash) % (2**31)
        np.random.seed(unique_seed)
        if trace is not None:
            trace["unique_seed"] = int(unique_seed)

    t0 = _time.perf_counter()
    if mapping_context is None:
        if gdf_cumulative_p is None:
            nodes = list(target_osm.nodes())
            gdf_cumulative_p = DataFrame({"cumulative_p": [1.0], "intersecting_nodes": [nodes]})
        ctx = build_mapping_context(
            target_osm,
            gdf_cumulative_p,
            activity_pools,
            population_mix,
            use_cache=True,
        )
        _acc(timing, "map_population_density_s", ctx.build_prep_s)
    else:
        ctx = mapping_context
        if gdf_cumulative_p is None:
            gdf_cumulative_p = ctx.gdf_cumulative_p
    _acc(timing, "map_prep_s", _time.perf_counter() - t0)

    nodes = ctx.nodes

    def get_activity_candidates(activity_label: str, n: int) -> List[int]:
        return ctx.sample_activity(activity_label, n)

    home_id = imn["home"]
    work_id = imn["work"]
    home_coords = imn["locations"][home_id]["coordinates"]

    imn_scale = 0.0
    num_other_locs = 0
    for loc_id, loc_data in imn["locations"].items():
        if loc_id != home_id:
            imn_scale += (
                haversine_distance(
                    home_coords[0],
                    home_coords[1],
                    loc_data["coordinates"][0],
                    loc_data["coordinates"][1],
                )
                / 1000.0
            )
            num_other_locs += 1
    if num_other_locs > 0:
        imn_scale /= num_other_locs

    imn_hw_dist = haversine_distance(
        imn["locations"][home_id]["coordinates"][0],
        imn["locations"][home_id]["coordinates"][1],
        imn["locations"][work_id]["coordinates"][0],
        imn["locations"][work_id]["coordinates"][1],
    )

    t0 = _time.perf_counter()
    n_candidates = max(n_trials * 3, 30)
    home_candidates = get_activity_candidates("home", n_candidates)
    np.random.shuffle(home_candidates)

    imn_hw_km = imn_hw_dist / 1000.0
    n_work_candidates = 2000 if imn_hw_km < 1.0 else max(n_trials * 3, 30)
    work_candidates = get_activity_candidates("work", n_work_candidates)
    np.random.shuffle(work_candidates)
    if trace is not None:
        trace["home_candidates"] = list(home_candidates)
        trace["work_candidates"] = list(work_candidates)
    _acc(timing, "map_candidate_sampling_s", _time.perf_counter() - t0)

    def osm_dist_m(n1: int, n2: int) -> float:
        i1, i2 = ctx.node_to_idx[int(n1)], ctx.node_to_idx[int(n2)]
        return float(
            haversine_rad(
                ctx.lon_rad[i1],
                ctx.lat_rad[i1],
                ctx.lon_rad[i2],
                ctx.lat_rad[i2],
            )
        )

    def scale_penalty_hw(home_node: int, work_node: int) -> float:
        if imn_scale <= 0:
            return 0.0
        osm_hw_km = osm_dist_m(home_node, work_node) / 1000.0
        dev = (osm_hw_km - imn_scale) / imn_scale
        return dev * dev

    t0 = _time.perf_counter()
    work_tree = None
    work_coords_rad = None
    if HAS_SKLEARN and work_candidates:
        work_arr = np.asarray(work_candidates, dtype=np.int64)
        w_idx = np.array([ctx.node_to_idx[int(n)] for n in work_arr], dtype=np.int64)
        work_coords_rad = np.column_stack([ctx.lat_rad[w_idx], ctx.lon_rad[w_idx]])
        work_tree = BallTree(work_coords_rad, metric="haversine")

    def collect_pairs(min_factor: float, max_factor: float) -> List[Tuple[float, int, int]]:
        local_pairs: List[Tuple[float, int, int]] = []
        if imn_hw_dist <= 0:
            return local_pairs
        min_allowed = min_factor * imn_hw_dist
        max_allowed = max_factor * imn_hw_dist if np.isfinite(max_factor) else None

        home_slice = home_candidates[: n_trials * 2]

        if work_tree is not None and max_allowed is not None:
            max_radius_rad = max_allowed / 6371000.0
            for home_node in home_slice:
                hi = ctx.node_to_idx[home_node]
                home_coord_rad = np.array([[ctx.lat_rad[hi], ctx.lon_rad[hi]]])
                indices, distances_rad = work_tree.query_radius(
                    home_coord_rad, r=max_radius_rad, return_distance=True
                )
                for idx, dist_rad in zip(indices[0], distances_rad[0]):
                    work_node = int(work_candidates[idx])
                    if home_node == work_node:
                        continue
                    dist_m = float(dist_rad * 6371000.0)
                    if dist_m < min_allowed:
                        continue
                    err = _relative_pair_error(dist_m, imn_hw_dist)
                    err += scale_penalty_hw(home_node, work_node)
                    local_pairs.append((err, home_node, work_node))
        else:
            fallback_work = get_activity_candidates("work", n_candidates)
            np.random.shuffle(fallback_work)
            fw = np.asarray(fallback_work[: n_trials * 2], dtype=np.int64)
            if fw.size:
                fwi = np.array([ctx.node_to_idx[int(n)] for n in fw], dtype=np.int64)
                for home_node in home_slice:
                    hi = ctx.node_to_idx[int(home_node)]
                    hl, ht = ctx.lon_rad[hi], ctx.lat_rad[hi]
                    dists_m = haversine_rad(
                        hl, ht, ctx.lon_rad[fwi], ctx.lat_rad[fwi]
                    )
                    for dist_m, work_node in zip(dists_m, fw):
                        work_node = int(work_node)
                        if home_node == work_node:
                            continue
                        d = float(dist_m)
                        if max_allowed is not None:
                            if d < min_allowed or d > max_allowed:
                                continue
                        elif d < min_allowed:
                            continue
                        err = _relative_pair_error(d, imn_hw_dist)
                        err += scale_penalty_hw(home_node, work_node)
                        local_pairs.append((err, home_node, work_node))
        return local_pairs

    pair_errors: List[Tuple[float, int, int]] = []
    for min_f, max_f in ((0.5, 1.5), (0.25, 2.0), (0.0, np.inf)):
        pair_errors = collect_pairs(min_f, max_f)
        if pair_errors:
            break

    hw_choice_idx = None
    hw_top_k = None
    if not pair_errors:
        _log_mapping_fallback(
            "no valid home-work pair found; entering fallback home/work selection",
            random_seed=random_seed,
            home_candidates=len(home_candidates),
            work_candidates=len(work_candidates),
            fallback_type="home_work_pair_fallback",
        )
        best_home = home_candidates[0] if home_candidates else nodes[0]
        pool_arr, pool_source = _valid_work_pool_nodes(ctx)
        if pool_source == "ctx.nodes":
            work_sampler = ctx.activity_samplers.get("work")
            if work_sampler is not None and work_sampler.pool_nodes.size == 0:
                _log_mapping_fallback(
                    "work activity pool is empty after graph validation; "
                    "using all graph nodes for work fallback",
                    random_seed=random_seed,
                    fallback_type="work_pool_empty_all_nodes",
                )
            elif work_sampler is None:
                _log_mapping_fallback(
                    "no work activity sampler available; using all graph nodes "
                    "for work fallback",
                    random_seed=random_seed,
                    fallback_type="work_sampler_missing_all_nodes",
                )
        best_work = None
        best_hw_error = float("inf")
        bhi = ctx.node_to_idx[int(best_home)]
        bh_lon, bh_lat = ctx.lon_rad[bhi], ctx.lat_rad[bhi]
        if pool_arr.size > 0:
            pi = np.array([ctx.node_to_idx[int(n)] for n in pool_arr], dtype=np.int64)
            dists = haversine_rad(bh_lon, bh_lat, ctx.lon_rad[pi], ctx.lat_rad[pi])
            for dist_m, work_node in zip(dists, pool_arr):
                work_node = int(work_node)
                if work_node == best_home:
                    continue
                err = _relative_pair_error(float(dist_m), imn_hw_dist)
                err += scale_penalty_hw(best_home, work_node)
                if err < best_hw_error:
                    best_hw_error = err
                    best_work = work_node
        if best_work is None:
            if pool_arr.size > 0:
                best_work = int(pool_arr[0])
            else:
                _log_mapping_fallback(
                    "work fallback pool is empty; assigning first graph node",
                    random_seed=random_seed,
                    fallback_type="work_pool_empty_first_graph_node",
                    pool_source=pool_source,
                )
                best_work = int(nodes[0])
        best_hw_error = best_hw_error if best_hw_error < float("inf") else 0.0
    else:
        pair_errors.sort(key=lambda x: x[0])
        if random_seed is not None:
            pair_errors = [
                (err * (1.0 + np.random.random() * 0.01), h, w)
                for err, h, w in pair_errors
            ]
            pair_errors.sort(key=lambda x: x[0])
        top_k = max(20, min(len(pair_errors) // 5, 100))
        top_k = min(top_k, len(pair_errors))
        choice_idx = np.random.randint(top_k)
        best_hw_error, best_home, best_work = pair_errors[choice_idx]
        hw_choice_idx = int(choice_idx)
        hw_top_k = int(top_k)

    if trace is not None:
        trace["home_work"] = {
            "best_home": int(best_home),
            "best_work": int(best_work),
            "best_hw_error": float(best_hw_error),
            "pair_errors_count": len(pair_errors),
            "top_k": hw_top_k,
            "choice_idx": hw_choice_idx,
            "urban_context_enabled": False,
            "strategy": "samp_all_k90",
        }

    _acc(timing, "map_home_work_s", _time.perf_counter() - t0)

    map_loc = {home_id: best_home, work_id: best_work}
    SE = best_hw_error

    remaining_locs = [
        (loc_id, loc_data)
        for loc_id, loc_data in imn["locations"].items()
        if loc_id not in map_loc
    ]
    remaining_locs.sort(key=lambda x: x[1].get("frequency", 0), reverse=True)

    if trace is not None:
        trace["remaining_steps"] = []

    from src.spatial.unknown_assignment import build_unknown_mapping_candidates

    t0 = _time.perf_counter()
    for loc_id, loc_data in remaining_locs:
        if stop_before_loc_id is not None and loc_id == stop_before_loc_id:
            break
        activity_label = loc_data.get("activity_label", "unknown")
        anchor_source = None
        imn_dist_from_home_km = (
            haversine_distance(
                home_coords[0],
                home_coords[1],
                loc_data["coordinates"][0],
                loc_data["coordinates"][1],
            )
            / 1000.0
        )

        if activity_label == "unknown":
            anchor_node, local_radius_m, anchor_source = _unknown_imn_anchor_and_radius(
                imn, loc_data, map_loc
            )
            candidates, unknown_kind = build_unknown_mapping_candidates(
                ctx,
                anchor_node,
                n=SAMP_ALL_K90_SAMPLE_N,
                local_radius_m=local_radius_m,
                log_details={
                    "phase": "imn_mapping",
                    "loc_id": loc_id,
                    "random_seed": random_seed,
                    "anchor_source": anchor_source,
                },
            )
            # Match diagnostic samp_all_k90: request sample_n, then keep keep_n.
            candidates = list(candidates)[: SAMP_ALL_K90_KEEP_N]
            n_sampled = len(candidates)
            print(
                "  unknown IMN mapping: "
                f"loc_id={loc_id} | kind={unknown_kind} | anchor={anchor_node} | "
                f"anchor_source={anchor_source} | candidates={n_sampled}"
            )
        else:
            candidates = get_activity_candidates(activity_label, SAMP_ALL_K90_SAMPLE_N)
            n_sampled = len(candidates)

            if imn_dist_from_home_km < 1.0 and home_id in map_loc:
                max_radius_m = max(imn_dist_from_home_km * 2.0, 2.0) * 1000.0
                filtered = ctx.filter_within_radius_m(
                    map_loc[home_id], candidates, max_radius_m
                )
                if filtered:
                    candidates = filtered[: SAMP_ALL_K90_KEEP_N]
                elif n_sampled > 0:
                    _log_mapping_fallback(
                        "radius filter removed all activity candidates; "
                        "continuing with unfiltered sampled pool",
                        random_seed=random_seed,
                        loc_id=loc_id,
                        activity_label=activity_label,
                        candidates_before_filter=n_sampled,
                        candidates_after_filter=0,
                        max_radius_m=max_radius_m,
                        fallback_type="radius_filter_empty_keep_sampled",
                    )
                    candidates = candidates[: SAMP_ALL_K90_KEEP_N]
            else:
                candidates = candidates[: SAMP_ALL_K90_KEEP_N]

        if not candidates:
            if activity_label == "unknown":
                anchor, _, anchor_source = _unknown_imn_anchor_and_radius(
                    imn, loc_data, map_loc
                )
                _log_mapping_fallback(
                    "unknown mapping had no candidates; assigning anchor node locally",
                    random_seed=random_seed,
                    loc_id=loc_id,
                    activity_label=activity_label,
                    anchor_node=anchor,
                    anchor_source=anchor_source,
                    fallback_type="unknown_anchor_only",
                )
                map_loc[loc_id] = anchor
                continue
            _log_mapping_fallback(
                "no activity candidates remain; assigning random graph node",
                random_seed=random_seed,
                loc_id=loc_id,
                activity_label=activity_label,
                candidates_sampled=n_sampled,
                fallback_type="random_graph_node",
            )
            map_loc[loc_id] = nodes[np.random.randint(len(nodes))]
            continue

        mapped_items = list(map_loc.items())
        mapped_loc_ids = [lid for lid, _ in mapped_items]
        mapped_idx = np.array(
            [ctx.node_to_idx[int(n)] for _, n in mapped_items], dtype=np.int64
        )
        dist_imn_km = np.array(
            [
                haversine_distance(
                    loc_data["coordinates"][0],
                    loc_data["coordinates"][1],
                    imn["locations"][ml]["coordinates"][0],
                    imn["locations"][ml]["coordinates"][1],
                )
                / 1000.0
                for ml in mapped_loc_ids
            ],
            dtype=np.float64,
        )

        cand_arr = np.asarray(candidates, dtype=np.int64)
        cand_idx = np.array([ctx.node_to_idx[int(n)] for n in cand_arr], dtype=np.int64)
        lon_c = ctx.lon_rad[cand_idx][:, np.newaxis]
        lat_c = ctx.lat_rad[cand_idx][:, np.newaxis]
        lon_m = ctx.lon_rad[mapped_idx][np.newaxis, :]
        lat_m = ctx.lat_rad[mapped_idx][np.newaxis, :]
        dist_osm_km = haversine_rad(lon_c, lat_c, lon_m, lat_m) / 1000.0

        with np.errstate(divide="ignore", invalid="ignore"):
            rel_err = np.where(
                dist_imn_km > 0,
                ((dist_osm_km - dist_imn_km) / dist_imn_km) ** 2,
                (dist_osm_km - dist_imn_km) ** 2,
            )
        total_errors = rel_err.sum(axis=1)

        scale_pen = np.zeros(cand_arr.shape[0], dtype=np.float64)
        if home_id in map_loc and imn_scale > 0:
            home_node = map_loc[home_id]
            hi = ctx.node_to_idx[int(home_node)]
            hl, ht = ctx.lon_rad[hi], ctx.lat_rad[hi]
            osm_from_home_km = haversine_rad(hl, ht, lon_c[:, 0], lat_c[:, 0]) / 1000.0
            others_sum = 0.0
            n_other = 0
            for other_loc_id, other_osm in mapped_items:
                if other_loc_id != home_id:
                    oi = ctx.node_to_idx[int(other_osm)]
                    others_sum += float(
                        haversine_rad(hl, ht, ctx.lon_rad[oi], ctx.lat_rad[oi]) / 1000.0
                    )
                    n_other += 1
            num_mapped = 1 + n_other
            avg_scale = (osm_from_home_km + others_sum) / num_mapped
            scale_pen = ((avg_scale - imn_scale) / imn_scale) ** 2
            total_errors = total_errors + scale_pen

        best_i = int(np.argmin(total_errors))
        best_error = float(total_errors[best_i])
        best_node = int(cand_arr[best_i])

        if trace is not None:
            trace["remaining_steps"].append(
                {
                    "loc_id": loc_id,
                    "activity_label": activity_label,
                    "imn_dist_from_home_km": float(imn_dist_from_home_km),
                    "candidates": [int(x) for x in cand_arr.tolist()],
                    "objective_scores": [float(x) for x in total_errors.tolist()],
                    "best_node": best_node,
                    "best_error": best_error,
                    "best_rank": 0,
                    "min_error": float(np.min(total_errors)),
                    "second_min_error": float(np.partition(total_errors, 1)[1])
                    if len(total_errors) > 1
                    else float(np.min(total_errors)),
                    "urban_context_enabled": False,
                    "sample_n": SAMP_ALL_K90_SAMPLE_N,
                    "keep_n": SAMP_ALL_K90_KEEP_N,
                }
            )

        map_loc[loc_id] = best_node
        SE += best_error

    _acc(timing, "map_remaining_s", _time.perf_counter() - t0)

    num_locations = len(map_loc)
    if num_locations > 1:
        num_pairs = num_locations * (num_locations - 1) / 2
        rmse = float(np.sqrt(SE / num_pairs))
    else:
        rmse = 0.0

    _acc(timing, "map_total_s", _time.perf_counter() - t_total)
    return map_loc, rmse
