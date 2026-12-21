from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict
import math
import time as _time
import numpy as np
from ..spatial.mapping import create_trajectory, user_id_to_seed
from ..spatial.activity_pools import sample_from_activity_pool
from .sim_timing import acc, inc, timed_block

# 6-tuple: trajectory, osm_segments_usage, pseudo_map, rmse, legs_coords, stay_nodes
SimResult = Tuple[
    Optional[List[Tuple[float, float, int]]],
    Optional[Dict[Any, int]],
    Optional[Dict[str, int]],
    float,
    List[List[Tuple[float, float, int]]],
    List[int],
]


def _print_assignment_fallback_summary(
    *,
    user_id: Optional[str | int],
    day_label: Optional[Any],
    random_all_nodes: int,
    activity_pool: int,
    unknown_local: int = 0,
    unknown_local_fallback: int = 0,
    unknown_emergency: int = 0,
) -> None:
    if (
        random_all_nodes == 0
        and activity_pool == 0
        and unknown_local == 0
        and unknown_local_fallback == 0
        and unknown_emergency == 0
    ):
        return
    who = f"user {user_id}" if user_id is not None else "user"
    if day_label is not None:
        who = f"{who} day {day_label}"
    parts: List[str] = []
    if unknown_local:
        parts.append(f"{unknown_local} unknown stay(s) → local POI-proximity assignment")
    if unknown_local_fallback:
        parts.append(
            f"{unknown_local_fallback} unknown stay(s) → widened local POI fallback"
        )
    if unknown_emergency:
        parts.append(
            f"{unknown_emergency} unknown stay(s) → emergency local-radius fallback"
        )
    if random_all_nodes:
        parts.append(f"{random_all_nodes} stay(s) → random all-node selection")
    if activity_pool:
        parts.append(f"{activity_pool} stay(s) → known-class activity-pool fallback")
    print(f"  ⚠ {who}: assignment summary — {'; '.join(parts)}")


def _pack_sim_result(
    rmse: float,
    legs_coords: List[List[Tuple[float, float, int]]],
    stay_nodes: List[int],
    *,
    include_visual_outputs: bool,
    trajectory: Optional[List[Tuple[float, float, int]]] = None,
    osm_segments_usage: Optional[Dict[Any, int]] = None,
    pseudo_map: Optional[Dict[str, int]] = None,
    failed: bool = False,
) -> SimResult:
    """Build return tuple; omit visual-only fields when not requested."""
    if failed:
        if include_visual_outputs:
            return (None, {}, {}, rmse, legs_coords, stay_nodes)
        return (None, None, None, rmse, legs_coords, stay_nodes)

    if include_visual_outputs:
        return (
            trajectory if trajectory is not None else [],
            osm_segments_usage if osm_segments_usage is not None else {},
            pseudo_map if pseudo_map is not None else {},
            rmse,
            legs_coords,
            stay_nodes,
        )
    # CSV path: legs_coords + non-None first element (often []) marks routed success.
    return ([], None, None, rmse, legs_coords, stay_nodes)


DAY_END_S = 86400
BORROW_RETAIN_S = 1200


def _print_day_rejection(
    *,
    user_id: Optional[str | int],
    day_label: Optional[Any],
    reason: str,
) -> None:
    who = f"user {user_id}" if user_id is not None else "user"
    if day_label is not None:
        who = f"{who} day {day_label}"
    print(f"  ⚠ Rejected {who}: {reason}")


def _required_travel_seconds(duration_p: float) -> int:
    """Integer seconds reserved for a routed duration.

    Exported GPS timestamps are whole seconds. A fractional duration is rounded
    up so allocation never reserves less time than the routed trip. Values that
    are already whole seconds, within floating-point noise, stay unchanged.
    """
    duration = float(duration_p)
    if duration <= 0:
        return 0
    nearest = round(duration)
    if abs(duration - nearest) <= 1e-6:
        return int(nearest)
    return int(math.ceil(duration))


def _shift_stays_from(stays_mut: List[List[Any]], start_index: int, delta: int) -> None:
    if delta <= 0:
        return
    for stay in stays_mut[start_index:]:
        stay[1] = int(stay[1]) + delta
        stay[2] = int(stay[2]) + delta


def _timeline_reject_reason(
    stays_mut: List[List[Any]],
    legs_coords: List[List[Tuple[float, float, int]]],
) -> Optional[str]:
    for _act, start, end in stays_mut:
        if int(start) != start or int(end) != end:
            return "non-integer stay time"
        if int(end) - int(start) <= 0:
            return "nonpositive stay duration"
        if int(start) < 0 or int(end) > DAY_END_S:
            return "stay outside the day"
    for prev, nxt in zip(stays_mut, stays_mut[1:]):
        if int(prev[2]) > int(nxt[1]):
            return "overlapping stays"
    prev_trip_end = None
    for i, leg in enumerate(legs_coords):
        if not leg:
            return "empty trip"
        trip_start = int(leg[0][2])
        trip_end = int(leg[-1][2])
        if trip_end < trip_start:
            return "trip ends before it starts"
        if trip_start < 0 or trip_end > DAY_END_S:
            return "trip exceeds midnight"
        if trip_start != int(stays_mut[i][2]):
            return "trip departure does not match exported stay end"
        if trip_end > int(stays_mut[i + 1][1]):
            return "trip arrives after next stay start"
        if prev_trip_end is not None and trip_start <= prev_trip_end:
            return "intervening stay is not positive"
        prev_trip_end = trip_end
    return None


def route_synthetic_day(
    synthetic_stays: List[Tuple[str, int, int]],
    stay_nodes: List[int],
    G,
    *,
    timing: Optional[Dict[str, Any]] = None,
    include_visual_outputs: bool = False,
    user_id: Optional[str | int] = None,
    day_label: Optional[Any] = None,
) -> Dict[str, Any]:
    """Route one synthetic day, borrowing travel time without collapsing stays.

    Normal borrowing is unchanged when the preceding stay can absorb the trip.
    If that borrow would consume the whole preceding stay, retain
    ``min(1200, original planned duration)`` seconds, borrow only the time above
    that floor, and shift every later stay start and end by the remaining delay.
    Overflow past midnight shortens only the final stay. Routed trip timestamps
    are never clipped. A route failure or an invalid resulting timeline rejects
    the day and returns no legs.
    """
    planned_durations = [int(et) - int(st) for _act, st, et in synthetic_stays]
    stays_mut = [[act, int(st), int(et)] for act, st, et in synthetic_stays]
    trajectory: Optional[List[Tuple[float, float, int]]] = (
        [] if include_visual_outputs else None
    )
    osm_segments_usage: Optional[Dict[Any, int]] = (
        {} if include_visual_outputs else None
    )
    legs_coords: List[List[Tuple[float, float, int]]] = []
    reject_reason: Optional[str] = None

    for i in range(len(stays_mut) - 1):
        _act_from, st_from, et_from = stays_mut[i]
        _act_to, st_to, _et_to = stays_mut[i + 1]
        origin_node = stay_nodes[i]
        dest_node = stay_nodes[i + 1]

        if timing is not None:
            inc(timing, "sim_n_legs_attempted")

        allocated_gap = max(0, int(st_to) - int(et_from))
        departure_time = int(et_from)
        shortest_p, duration_p, osm_segments = create_trajectory(
            G, origin_node, dest_node, departure_time, use_cache=True, timing=timing
        )
        if shortest_p is None:
            if timing is not None:
                inc(timing, "sim_n_legs_failed")
            reject_reason = "route failed"
            break

        required_s = _required_travel_seconds(duration_p)
        if required_s > allocated_gap:
            if timing is not None:
                inc(timing, "sim_n_legs_time_retry")
            excess = required_s - allocated_gap
            normal_end = max(int(st_from), int(et_from) - excess)
            consumes_preceding = normal_end <= int(st_from)
            if consumes_preceding:
                retain = min(BORROW_RETAIN_S, max(0, planned_durations[i]))
                current_duration = int(et_from) - int(st_from)
                if current_duration < retain:
                    retain = current_duration
                available = max(0, current_duration - retain)
                borrow = min(available, excess)
                stays_mut[i][2] = int(et_from) - borrow
                departure_time = int(stays_mut[i][2])
                arrival_time = departure_time + required_s
                _shift_stays_from(
                    stays_mut, i + 1, arrival_time - int(stays_mut[i + 1][1])
                )
            else:
                stays_mut[i][2] = normal_end
                departure_time = int(stays_mut[i][2])
                arrival_time = departure_time + required_s
                stays_mut[i + 1][1] = arrival_time
            shortest_p, duration_p, osm_segments = create_trajectory(
                G, origin_node, dest_node, departure_time, use_cache=True, timing=timing
            )
            if shortest_p is None:
                if timing is not None:
                    inc(timing, "sim_n_legs_failed")
                reject_reason = "reroute failed after travel-time borrowing"
                break

        t_append = _time.perf_counter()
        if include_visual_outputs:
            trajectory.extend(shortest_p)
            for oss in osm_segments:
                osm_segments_usage[oss] = osm_segments_usage.get(oss, 0) + 1
        legs_coords.append(shortest_p)
        if timing is not None:
            acc(timing, "sim_route_append_s", _time.perf_counter() - t_append)
            inc(timing, "sim_n_legs_routed_ok")

    if reject_reason is None:
        for leg in legs_coords:
            if leg and (int(leg[0][2]) < 0 or int(leg[-1][2]) > DAY_END_S):
                reject_reason = "trip exceeds midnight"
                break

    if reject_reason is None and stays_mut and int(stays_mut[-1][2]) > DAY_END_S:
        if int(stays_mut[-1][1]) >= DAY_END_S:
            reject_reason = "final stay starts at or after midnight"
        else:
            stays_mut[-1][2] = DAY_END_S

    if reject_reason is None:
        reject_reason = _timeline_reject_reason(stays_mut, legs_coords)
    if reject_reason is None and not legs_coords:
        reject_reason = "no routed legs"

    if reject_reason is not None:
        _print_day_rejection(user_id=user_id, day_label=day_label, reason=reject_reason)
        return {
            "legs_coords": [],
            "trajectory": [] if include_visual_outputs else None,
            "osm_segments_usage": {} if include_visual_outputs else None,
            "stays": stays_mut,
            "rejected": True,
            "reject_reason": reject_reason,
        }

    return {
        "legs_coords": legs_coords,
        "trajectory": trajectory,
        "osm_segments_usage": osm_segments_usage,
        "stays": stays_mut,
        "rejected": False,
        "reject_reason": None,
    }


def simulate_synthetic_trips(
    imn: Dict,
    synthetic_stays: List[Tuple[str, int, int]],
    G,
    randomness: float = 0.5,
    fixed_home_node: Optional[int] = None,
    fixed_work_node: Optional[int] = None,
    precomputed_map_loc_rmse: Optional[Tuple[Dict[int, int], float]] = None,
    activity_pools: Optional[Dict[str, List[int]]] = None,
    user_id: Optional[str | int] = None,
    original_stays: Optional[List] = None,
    global_used_locations: Optional[Dict[str, set]] = None,
    global_diversity_requirements: Optional[Dict[str, int]] = None,
    timing: Optional[Dict[str, Any]] = None,
    route_request_log: Optional[List[Dict[str, Any]]] = None,
    preassigned_stay_nodes: Optional[List[int]] = None,
    assign_only: bool = False,
    include_visual_outputs: bool = False,
    day_label: Optional[Any] = None,
    mapping_context: Optional[Any] = None,
) -> SimResult:
    """
    Simulate spatial trips for synthetic stays using precomputed IMN→OSM mapping.

    When ``preassigned_stay_nodes`` is set (route pass after assignment), assignment
    helpers are skipped and those nodes are used unchanged. When
    ``include_visual_outputs`` is False, only ``legs_coords`` and routing metadata
    needed for CSV export are built; ``trajectory``, ``osm_segments_usage``, and
    ``pseudo_map`` are omitted.

    ``route_request_log`` is reserved for diagnostics (currently unused; no-op).
    """
    del route_request_log  # diagnostic-only hook; does not affect routing

    t_sim_all = _time.perf_counter()
    if not synthetic_stays:
        if timing is not None:
            acc(timing, "sim_total_s", _time.perf_counter() - t_sim_all)
        return _pack_sim_result(
            0.0, [], [], include_visual_outputs=include_visual_outputs, failed=True
        )

    if precomputed_map_loc_rmse is None:
        raise ValueError("precomputed_map_loc_rmse must be provided")

    map_loc_imn, rmse = precomputed_map_loc_rmse
    route_only = preassigned_stay_nodes is not None and not assign_only

    if len(synthetic_stays) < 2:
        if timing is not None:
            inc(timing, "sim_n_stays", len(synthetic_stays))
            acc(timing, "sim_total_s", _time.perf_counter() - t_sim_all)
        return _pack_sim_result(
            rmse, [], [], include_visual_outputs=include_visual_outputs, failed=True
        )

    if route_only:
        stay_nodes = list(preassigned_stay_nodes)
    else:
        with timed_block(timing, "sim_setup_s"):
            origin_to_dests: Dict[str, set] = defaultdict(set)
            for o, d, _st, _et in imn.get("trips", []):
                origin_to_dests[str(o)].add(str(d))
            origin_to_dests = dict(origin_to_dests)

            node_to_imn_locs: Dict[int, List[str]] = defaultdict(list)
            for loc_id, osm_node in map_loc_imn.items():
                node_to_imn_locs[osm_node].append(str(loc_id))
            node_to_imn_locs = dict(node_to_imn_locs)

            if randomness is not None:
                if user_id is None:
                    user_id = imn.get("uid", imn.get("user_id", 0))
                    if user_id == 0:
                        try:
                            home_coords = tuple(imn["locations"][imn["home"]]["coordinates"])
                            work_coords = tuple(imn["locations"][imn["work"]]["coordinates"])
                            user_id = hash((home_coords, work_coords)) % 1000000
                        except Exception:
                            user_id = 0
                unique_seed = (int(randomness * 10000) + user_id_to_seed(user_id)) % (
                    2**31
                )
                np.random.seed(unique_seed)

            home_node = (
                fixed_home_node
                if fixed_home_node is not None
                else map_loc_imn.get(imn["home"])
            )
            work_node = (
                fixed_work_node
                if fixed_work_node is not None
                else map_loc_imn.get(imn["work"])
            )

        with timed_block(timing, "sim_diversity_prep_s"):
            all_nodes = list(G.nodes())

            if global_diversity_requirements is not None:
                diversity_requirements = global_diversity_requirements
            else:
                diversity_requirements: Dict[str, int] = {}
                if original_stays is not None:
                    original_locations_by_activity = defaultdict(set)
                    for stay in original_stays:
                        if hasattr(stay, "location_id") and hasattr(
                            stay, "activity_label"
                        ):
                            act = str(stay.activity_label).lower()
                            original_locations_by_activity[act].add(stay.location_id)
                    for act, loc_set in original_locations_by_activity.items():
                        diversity_requirements[act] = len(loc_set)

            if global_used_locations is not None:
                used_locations_per_activity = global_used_locations
            else:
                used_locations_per_activity: Dict[str, set] = {}

            max_distinct_this_day: Dict[str, int] = {}
            if original_stays is not None:
                day_loc_by_act = defaultdict(set)
                for stay in original_stays:
                    if hasattr(stay, "location_id") and hasattr(stay, "activity_label"):
                        act = str(stay.activity_label).lower()
                        day_loc_by_act[act].add(stay.location_id)
                for act, loc_set in day_loc_by_act.items():
                    max_distinct_this_day[act] = len(loc_set)

            used_this_day_per_activity: Dict[str, set] = {}
            required_diversity_per_activity: Dict[str, int] = {}

        fallback_random_all_nodes = 0
        fallback_activity_pool = 0
        unknown_local = 0
        unknown_local_fallback = 0
        unknown_emergency = 0
        stay_nodes = []
        for idx, (act, st, et) in enumerate(synthetic_stays):
            act_label = str(act).lower() if act is not None else "unknown"
            t_assign = _time.perf_counter()

            if act_label == "home" and home_node is not None:
                stay_nodes.append(home_node)
                if timing is not None:
                    acc(timing, "sim_assign_home_work_s", _time.perf_counter() - t_assign)
                    inc(timing, "sim_n_assign_home_work")
            elif act_label == "work" and work_node is not None:
                stay_nodes.append(work_node)
                if timing is not None:
                    acc(timing, "sim_assign_home_work_s", _time.perf_counter() - t_assign)
                    inc(timing, "sim_n_assign_home_work")
            elif act in imn.get("locations", {}):
                mapped_node = map_loc_imn.get(act)
                if mapped_node is not None:
                    stay_nodes.append(mapped_node)
                    if timing is not None:
                        acc(timing, "sim_assign_loc_id_s", _time.perf_counter() - t_assign)
                        inc(timing, "sim_n_assign_loc_id")
                else:
                    stay_nodes.append(all_nodes[np.random.randint(len(all_nodes))])
                    fallback_random_all_nodes += 1
                    if timing is not None:
                        acc(
                            timing,
                            "sim_assign_loc_id_random_fallback_s",
                            _time.perf_counter() - t_assign,
                        )
                        inc(timing, "sim_n_assign_loc_id")
            else:
                user_mapped_locations_for_activity = []
                for loc_id, loc_data in imn.get("locations", {}).items():
                    loc_activity = str(loc_data.get("activity_label", "unknown")).lower()
                    if loc_activity == act_label and loc_id in map_loc_imn:
                        frequency = loc_data.get("frequency", 0)
                        mapped_osm_node = map_loc_imn[loc_id]
                        user_mapped_locations_for_activity.append(
                            (mapped_osm_node, frequency)
                        )

                if user_mapped_locations_for_activity:
                    full_set = user_mapped_locations_for_activity
                    if idx > 0 and stay_nodes:
                        curr_osm_node = stay_nodes[-1]
                        curr_imn_locs = node_to_imn_locs.get(curr_osm_node, [])
                        allowed_dest_loc_ids = set()
                        for o in curr_imn_locs:
                            allowed_dest_loc_ids |= origin_to_dests.get(o, set())
                        feasible = [
                            (n, f)
                            for n, f in user_mapped_locations_for_activity
                            if any(
                                loc in allowed_dest_loc_ids
                                for loc in node_to_imn_locs.get(n, [])
                            )
                        ]
                        if feasible:
                            user_mapped_locations_for_activity = feasible

                    nodes_list = [node for node, _ in user_mapped_locations_for_activity]
                    frequencies = [freq for _, freq in user_mapped_locations_for_activity]

                    if act_label not in used_locations_per_activity:
                        used_locations_per_activity[act_label] = set()
                    if act_label not in required_diversity_per_activity:
                        required_diversity_per_activity[act_label] = (
                            diversity_requirements.get(act_label, 0)
                        )

                    unused_nodes = [
                        node
                        for node in nodes_list
                        if node not in used_locations_per_activity[act_label]
                    ]
                    used_nodes = [
                        node
                        for node in nodes_list
                        if node in used_locations_per_activity[act_label]
                    ]

                    current_distinct_count = len(used_locations_per_activity[act_label])
                    required_diversity = required_diversity_per_activity[act_label]
                    remaining_diversity = required_diversity - current_distinct_count

                    if (
                        remaining_diversity > 0
                        and len(unused_nodes) == 0
                        and len(full_set) > len(nodes_list)
                    ):
                        user_mapped_locations_for_activity = full_set
                        nodes_list = [node for node, _ in user_mapped_locations_for_activity]
                        frequencies = [freq for _, freq in user_mapped_locations_for_activity]
                        unused_nodes = [
                            node
                            for node in nodes_list
                            if node not in used_locations_per_activity[act_label]
                        ]
                        used_nodes = [
                            node
                            for node in nodes_list
                            if node in used_locations_per_activity[act_label]
                        ]

                    used_this_day = used_this_day_per_activity.get(act_label, set())
                    current_distinct_this_day = len(used_this_day)
                    max_cap = max_distinct_this_day.get(act_label)
                    at_cap_this_day = (
                        max_cap is not None and current_distinct_this_day >= max_cap
                    )

                    if at_cap_this_day:
                        used_nodes_this_day = [n for n in nodes_list if n in used_this_day]
                        if used_nodes_this_day:
                            indices = [i for i, n in enumerate(nodes_list) if n in used_this_day]
                            used_freqs = [frequencies[i] for i in indices]
                            total = sum(used_freqs)
                            probs = [f / total for f in used_freqs] if total > 0 else None
                            selected_node = (
                                np.random.choice(used_nodes_this_day, p=probs)
                                if probs
                                else used_nodes_this_day[0]
                            )
                            used_locations_per_activity[act_label].add(selected_node)
                            used_this_day_per_activity.setdefault(act_label, set()).add(
                                selected_node
                            )
                            stay_nodes.append(selected_node)
                            if timing is not None:
                                acc(
                                    timing,
                                    "sim_assign_label_diversity_s",
                                    _time.perf_counter() - t_assign,
                                )
                                inc(timing, "sim_n_assign_label_diversity")
                            continue

                    max_attempts = 10
                    selected_node = None

                    for attempt in range(max_attempts):
                        total_freq = sum(frequencies)
                        if total_freq > 0:
                            probabilities = [f / total_freq for f in frequencies]
                            candidate_node = np.random.choice(nodes_list, p=probabilities)
                        else:
                            candidate_node = np.random.choice(nodes_list)

                        is_new_distinct = (
                            candidate_node not in used_locations_per_activity[act_label]
                        )

                        if remaining_diversity > 0:
                            if is_new_distinct:
                                selected_node = candidate_node
                                break
                        elif remaining_diversity == 0:
                            if not is_new_distinct:
                                selected_node = candidate_node
                                break
                            if used_nodes:
                                used_indices = [
                                    i
                                    for i, node in enumerate(nodes_list)
                                    if node in used_nodes
                                ]
                                used_frequencies = [frequencies[i] for i in used_indices]
                                total_used_freq = sum(used_frequencies)
                                if total_used_freq > 0:
                                    used_probs = [
                                        f / total_used_freq for f in used_frequencies
                                    ]
                                    selected_node = np.random.choice(
                                        used_nodes, p=used_probs
                                    )
                                else:
                                    selected_node = np.random.choice(used_nodes)
                                break
                        else:
                            if not is_new_distinct:
                                selected_node = candidate_node
                                break
                            if used_nodes:
                                selected_node = np.random.choice(used_nodes)
                                break

                    if selected_node is None:
                        if remaining_diversity > 0 and unused_nodes:
                            selected_node = np.random.choice(unused_nodes)
                        elif used_nodes:
                            selected_node = np.random.choice(used_nodes)
                        else:
                            selected_node = np.random.choice(nodes_list)

                    used_locations_per_activity[act_label].add(selected_node)
                    used_this_day_per_activity.setdefault(act_label, set()).add(
                        selected_node
                    )
                    stay_nodes.append(selected_node)
                    if timing is not None:
                        acc(
                            timing,
                            "sim_assign_label_diversity_s",
                            _time.perf_counter() - t_assign,
                        )
                        inc(timing, "sim_n_assign_label_diversity")
                else:
                    if act_label == "unknown" and mapping_context is not None:
                        from src.spatial.unknown_assignment import assign_unknown_stay_node

                        anchor = (
                            stay_nodes[-1]
                            if stay_nodes
                            else home_node if home_node is not None else None
                        )
                        if anchor is None:
                            anchor = int(list(G.nodes())[0])
                        sampled, kind = assign_unknown_stay_node(
                            mapping_context,
                            int(anchor),
                            n=1,
                            log_details={
                                "phase": "spatial_sim",
                                "user_id": user_id,
                                "day_label": day_label,
                                "activity_label": act_label,
                            },
                        )
                        if kind == "unknown_local":
                            unknown_local += 1
                        elif kind == "unknown_local_fallback":
                            unknown_local_fallback += 1
                        else:
                            unknown_emergency += 1
                        stay_nodes.append(sampled[0])
                        if timing is not None:
                            acc(
                                timing,
                                "sim_assign_unknown_local_s",
                                _time.perf_counter() - t_assign,
                            )
                            inc(timing, "sim_n_assign_unknown_local")
                    elif activity_pools is not None:
                        fallback_activity_pool += 1
                        sampled = sample_from_activity_pool(
                            act_label, activity_pools, n=1, all_nodes=all_nodes
                        )
                        if sampled:
                            stay_nodes.append(sampled[0])
                        elif act_label == "unknown":
                            print(
                                f"  WARNING: unknown stay has no mapping_context and empty pool; "
                                f"skipping city-wide fallback (user={user_id}, day={day_label})"
                            )
                            if stay_nodes:
                                stay_nodes.append(stay_nodes[-1])
                            elif home_node is not None:
                                stay_nodes.append(home_node)
                            else:
                                stay_nodes.append(all_nodes[np.random.randint(len(all_nodes))])
                                fallback_random_all_nodes += 1
                        else:
                            stay_nodes.append(all_nodes[np.random.randint(len(all_nodes))])
                            fallback_random_all_nodes += 1
                        if timing is not None:
                            acc(timing, "sim_assign_pool_fallback_s", _time.perf_counter() - t_assign)
                            inc(timing, "sim_n_assign_pool_fallback")
                    else:
                        if act_label == "unknown":
                            print(
                                f"  WARNING: unknown stay without mapping_context/activity_pools; "
                                f"using previous/home anchor only (user={user_id}, day={day_label})"
                            )
                            if stay_nodes:
                                stay_nodes.append(stay_nodes[-1])
                            elif home_node is not None:
                                stay_nodes.append(home_node)
                            else:
                                stay_nodes.append(all_nodes[np.random.randint(len(all_nodes))])
                                fallback_random_all_nodes += 1
                        else:
                            stay_nodes.append(all_nodes[np.random.randint(len(all_nodes))])
                            fallback_random_all_nodes += 1
                        if timing is not None:
                            acc(
                                timing,
                                "sim_assign_random_fallback_s",
                                _time.perf_counter() - t_assign,
                            )
                            inc(timing, "sim_n_assign_random_fallback")

        _print_assignment_fallback_summary(
            user_id=user_id,
            day_label=day_label,
            random_all_nodes=fallback_random_all_nodes,
            activity_pool=fallback_activity_pool,
            unknown_local=unknown_local,
            unknown_local_fallback=unknown_local_fallback,
            unknown_emergency=unknown_emergency,
        )

    if timing is not None:
        inc(timing, "sim_n_stays", len(synthetic_stays))
        if not route_only:
            acc(
                timing,
                "sim_assign_stays_s",
                float(timing.get("sim_assign_home_work_s", 0.0))
                + float(timing.get("sim_assign_loc_id_s", 0.0))
                + float(timing.get("sim_assign_loc_id_random_fallback_s", 0.0))
                + float(timing.get("sim_assign_label_diversity_s", 0.0))
                + float(timing.get("sim_assign_pool_fallback_s", 0.0))
                + float(timing.get("sim_assign_random_fallback_s", 0.0)),
            )

    if assign_only:
        if timing is not None:
            acc(timing, "sim_total_s", _time.perf_counter() - t_sim_all)
        return _pack_sim_result(
            rmse,
            [],
            stay_nodes,
            include_visual_outputs=include_visual_outputs,
            trajectory=None,
        )

    if len(stay_nodes) < 2:
        if timing is not None:
            acc(timing, "sim_total_s", _time.perf_counter() - t_sim_all)
        return _pack_sim_result(
            rmse, [], stay_nodes, include_visual_outputs=include_visual_outputs, failed=True
        )

    with timed_block(timing, "sim_route_legs_s"):
        routed = route_synthetic_day(
            synthetic_stays,
            stay_nodes,
            G,
            timing=timing,
            include_visual_outputs=include_visual_outputs,
            user_id=user_id,
            day_label=day_label,
        )

    legs_coords = routed["legs_coords"]
    trajectory = routed["trajectory"]
    osm_segments_usage = routed["osm_segments_usage"]
    pseudo_map = (
        {i: node for i, node in enumerate(stay_nodes)} if include_visual_outputs else None
    )

    if timing is not None:
        acc(timing, "sim_total_s", _time.perf_counter() - t_sim_all)

    if routed["rejected"] or not legs_coords:
        return _pack_sim_result(
            rmse, [], stay_nodes, include_visual_outputs=include_visual_outputs, failed=True
        )

    return _pack_sim_result(
        rmse,
        legs_coords,
        stay_nodes,
        include_visual_outputs=include_visual_outputs,
        trajectory=trajectory,
        osm_segments_usage=osm_segments_usage,
        pseudo_map=pseudo_map,
    )
