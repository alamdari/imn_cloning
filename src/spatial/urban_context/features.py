"""OSM feature points + BallTree indexes for urban-context fingerprints."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0

CONTEXT_GROUPS: Tuple[str, ...] = (
    "commercial",
    "residential",
    "transit",
    "green_leisure",
    "institutional",
    "industrial_utility",
    "major_road",
)
NON_ROAD_GROUPS: Tuple[str, ...] = tuple(g for g in CONTEXT_GROUPS if g != "major_road")

ACTIVITY_TO_CONTEXT: Dict[str, str] = {
    "eat": "commercial",
    "shop": "commercial",
    "finance": "commercial",
    "work": "commercial",
    "transit": "transit",
    "leisure": "green_leisure",
    "health": "institutional",
    "school": "institutional",
    "admin": "institutional",
    "utility": "industrial_utility",
}

MAJOR_HIGHWAYS = frozenset(
    {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link"}
)

FINE_POI_CATEGORIES: Tuple[str, ...] = (
    "eat",
    "shop",
    "finance",
    "work",
    "leisure",
    "transit",
    "health",
    "school",
    "admin",
    "utility",
)


def _feature_latlon(geom, *, context: str) -> Tuple[float, float]:
    if geom is None:
        raise ValueError(f"Missing geometry ({context})")
    if hasattr(geom, "is_empty") and geom.is_empty:
        raise ValueError(f"Empty geometry ({context})")
    try:
        c = geom.centroid
        lat, lon = float(c.y), float(c.x)
    except Exception as exc:
        raise ValueError(f"Invalid geometry ({context}): {exc}") from exc
    if not (np.isfinite(lat) and np.isfinite(lon)):
        raise ValueError(f"Non-finite centroid ({context}): lat={lat} lon={lon}")
    return lat, lon


def build_context_feature_points(
    amenities_gdf,
    residential_gdf,
    work_gdf,
    G,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Classify OSM amenities/landuse/highway midpoints into context feature points.

    Same activity taxonomy as activity_pools / diagnostic feasibility.
    ``major_road`` points are kept only for soft road-access distance, not as
    count dimensions in the fingerprint amenity density.
    """
    import osmnx as ox
    from src.spatial.activity_pools import _ordered_tag_rules, label_feature_activity

    rules = _ordered_tag_rules()
    rows: List[Dict[str, Any]] = []
    skipped_unlabeled = 0
    for idx, feat in amenities_gdf.iterrows():
        label = label_feature_activity(feat, rules)
        if label is None:
            skipped_unlabeled += 1
            continue
        group = ACTIVITY_TO_CONTEXT.get(label)
        if group is None:
            skipped_unlabeled += 1
            continue
        lat, lon = _feature_latlon(feat.geometry, context=f"amenities[{idx}]")
        rows.append(
            {
                "lat": lat,
                "lon": lon,
                "context_group": group,
                "activity_label": str(label),
                "source": "amenities",
            }
        )
    for idx, feat in residential_gdf.iterrows():
        lat, lon = _feature_latlon(feat.geometry, context=f"residential[{idx}]")
        rows.append(
            {
                "lat": lat,
                "lon": lon,
                "context_group": "residential",
                "activity_label": "residential",
                "source": "residential",
            }
        )
    for idx, feat in work_gdf.iterrows():
        lat, lon = _feature_latlon(feat.geometry, context=f"work[{idx}]")
        landuse = str(feat.get("landuse") or "").lower()
        group = "industrial_utility" if landuse == "industrial" else "commercial"
        act = "utility" if landuse == "industrial" else "work"
        rows.append(
            {
                "lat": lat,
                "lon": lon,
                "context_group": group,
                "activity_label": act,
                "source": "work_landuse",
            }
        )
    edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
    if "highway" not in edges.columns:
        raise ValueError("Graph edges lack highway attribute; cannot compute road_access")
    major_n = 0
    for idx, e in edges.iterrows():
        hw = e["highway"]
        tags = {str(x) for x in hw} if isinstance(hw, list) else {str(hw)}
        if not (tags & MAJOR_HIGHWAYS):
            continue
        lat, lon = _feature_latlon(e.geometry, context=f"major_highway_edge[{idx}]")
        rows.append(
            {
                "lat": lat,
                "lon": lon,
                "context_group": "major_road",
                "activity_label": "major_road",
                "source": "graph_highway",
            }
        )
        major_n += 1
    if not rows:
        raise ValueError("No urban-context features extracted")
    if major_n == 0:
        raise ValueError("No major_road features found on graph (needed for road_access)")
    df = pd.DataFrame(rows)
    for g in CONTEXT_GROUPS:
        if int((df.context_group == g).sum()) <= 0:
            raise ValueError(f"Context group {g!r} has zero features")
    meta = {
        "n_features": int(len(df)),
        "counts_by_group": {g: int((df.context_group == g).sum()) for g in CONTEXT_GROUPS},
        "counts_by_activity_label": df["activity_label"].value_counts().to_dict(),
        "skipped_unlabeled_amenities": int(skipped_unlabeled),
        "n_major_road_edge_midpoints": int(major_n),
    }
    return df, meta


class ContextIndex:
    """Radius counts by context group + nearest distance to major_road."""

    def __init__(
        self,
        groups: Tuple[str, ...],
        group_ids: np.ndarray,
        tree: Any,
        major_tree: Any,
    ) -> None:
        self.groups = groups
        self.group_ids = group_ids
        self.tree = tree
        self.major_tree = major_tree

    @classmethod
    def from_feature_frame(cls, features: pd.DataFrame, ball_tree_cls) -> "ContextIndex":
        if features.empty:
            raise ValueError("Cannot build ContextIndex from empty features")
        g2i = {g: i for i, g in enumerate(CONTEXT_GROUPS)}
        coords = np.radians(features[["lat", "lon"]].to_numpy(dtype=float))
        gids = np.asarray([g2i[g] for g in features["context_group"]], dtype=int)
        major = features[features["context_group"] == "major_road"]
        if major.empty:
            raise ValueError("Cannot build ContextIndex: no major_road features")
        major_tree = ball_tree_cls(
            np.radians(major[["lat", "lon"]].to_numpy(dtype=float)),
            metric="haversine",
        )
        return cls(
            CONTEXT_GROUPS,
            gids,
            ball_tree_cls(coords, metric="haversine"),
            major_tree,
        )

    def query_counts(self, lat: float, lon: float, radius_m: float) -> np.ndarray:
        idxs = self.tree.query_radius(
            np.radians([[lat, lon]]), r=float(radius_m) / EARTH_RADIUS_M
        )[0]
        counts = np.zeros(len(self.groups), dtype=float)
        if idxs.size:
            for gid, n in zip(*np.unique(self.group_ids[idxs], return_counts=True)):
                counts[int(gid)] = float(n)
        return counts

    def nearest_major_road_m(self, lat: float, lon: float) -> float:
        dist_rad, _ = self.major_tree.query(np.radians([[lat, lon]]), k=1)
        return float(dist_rad[0, 0] * EARTH_RADIUS_M)


class FinePOIIndex:
    def __init__(self, categories: Tuple[str, ...], category_ids: np.ndarray, tree: Any):
        self.categories = categories
        self.category_ids = category_ids
        self.tree = tree

    @classmethod
    def from_feature_frame(cls, features: pd.DataFrame, ball_tree_cls) -> "FinePOIIndex":
        required = ("lat", "lon", "activity_label")
        missing = [c for c in required if c not in features.columns]
        if missing:
            raise ValueError(f"FinePOIIndex missing columns {missing}")
        sub = features[features["activity_label"].isin(FINE_POI_CATEGORIES)]
        if sub.empty:
            raise ValueError("FinePOIIndex: no fine POI activity labels present")
        present = set(sub["activity_label"].unique())
        missing_cats = [c for c in FINE_POI_CATEGORIES if c not in present]
        if missing_cats:
            raise ValueError(
                f"FinePOIIndex: city has zero features for fine categories {missing_cats}"
            )
        c2i = {c: i for i, c in enumerate(FINE_POI_CATEGORIES)}
        coords = np.radians(sub[["lat", "lon"]].to_numpy(dtype=float))
        gids = np.asarray([c2i[str(c)] for c in sub["activity_label"]], dtype=int)
        return cls(FINE_POI_CATEGORIES, gids, ball_tree_cls(coords, metric="haversine"))

    def query_counts(self, lat: float, lon: float, radius_m: float) -> np.ndarray:
        idxs = self.tree.query_radius(
            np.radians([[lat, lon]]), r=float(radius_m) / EARTH_RADIUS_M
        )[0]
        counts = np.zeros(len(self.categories), dtype=float)
        if idxs.size:
            for gid, n in zip(*np.unique(self.category_ids[idxs], return_counts=True)):
                counts[int(gid)] = float(n)
        return counts


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def require_feature_cache_paths(data_dir: Path, city: str) -> Dict[str, Path]:
    from src.spatial.activity_pools import activity_pool_cache_dir

    pool_dir = Path(activity_pool_cache_dir(str(data_dir), city))
    paths = {
        "amenities": pool_dir / "amenities.pkl",
        "residential": pool_dir / "residential.pkl",
        "work": pool_dir / "work.pkl",
        "pool_dir": pool_dir,
    }
    missing = [f"{k}={v}" for k, v in paths.items() if k != "pool_dir" and not v.is_file()]
    if missing:
        raise FileNotFoundError(
            "Urban-context rerank requires raw OSM feature caches; missing:\n  - "
            + "\n  - ".join(missing)
            + f"\nBuild them under {pool_dir} (e.g. via ensure_spatial_resources / "
            "activity pool build, or the urban_center_definition_experiment repair path)."
        )
    return paths
