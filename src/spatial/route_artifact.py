"""Cached route geometry for repeated OD departures (no timestamp)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np

# Routing always uses travel-time shortest paths; slow_factor applies only at instantiation.
OdCacheKey = Tuple[int, int]


@dataclass(frozen=True)
class RouteArtifact:
    """Geometry and edge attributes for one origin–destination pair.

    Stores base edge travel_time at slow_factor=1. For normal multi-hop routes,
    ``len(edge_travel_times) == len(gps_points) - 1`` (one hop per consecutive node pair).

    The ``slow_factor`` argument in ``instantiate()`` only scales cumulative travel
    times and integer GPS timestamps for multi-hop routes; it does not affect path
    geometry or edge selection.

    Same-node artifacts (``is_same_node=True``) are a fixed 60-second stationary
    placeholder: ``instantiate()`` always uses a 60.0s duration and ignores
    ``slow_factor``.
    """

    route_nodes: Tuple[int, ...]
    gps_points: Tuple[Tuple[float, float], ...]  # (lat, lon) per route node
    edge_travel_times: Tuple[float, ...]  # seconds per hop; len == len(gps_points) - 1
    road_segments_osmid: Tuple[Any, ...]  # (u, v, key) index tuples like route_to_gdf
    total_duration: float  # sum(edge_travel_times) at slow_factor=1; 60.0 if same-node
    is_same_node: bool = False

    def __post_init__(self) -> None:
        if self.is_same_node:
            return
        n_hops = len(self.gps_points) - 1
        if len(self.edge_travel_times) != n_hops:
            raise ValueError(
                "RouteArtifact invariant violated: "
                f"len(edge_travel_times)={len(self.edge_travel_times)} "
                f"!= len(gps_points)-1={n_hops}"
            )

    def instantiate(
        self, start_time: float, slow_factor: float = 1.0
    ) -> Tuple[List[Tuple[float, float, int]], float, List[Any]]:
        """Apply departure time to cached geometry (GPS timestamp expansion only).

        Same-node: always 60s stationary trace; ``slow_factor`` is not applied.
        """
        if self.is_same_node:
            lat, lon = self.gps_points[0]
            return (
                [(lat, lon, int(start_time)), (lat, lon, int(start_time) + 60)],
                60.0,
                [],
            )
        travel = np.asarray(self.edge_travel_times, dtype=float) * slow_factor
        list_seconds = [0.0] + list(np.cumsum(travel))
        trajectory = [
            (gps[0], gps[1], int(t + start_time))
            for gps, t in zip(self.gps_points, list_seconds)
        ]
        return trajectory, float(list_seconds[-1]), list(self.road_segments_osmid)
