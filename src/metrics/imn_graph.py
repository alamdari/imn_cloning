"""Graph-view measures from reconstructed IMN JSONL files (NI, TM, DM)."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple

import networkx as nx
import numpy as np

from src.metrics.imn_cloning_cohort import load_filtered_imn_objects
from src.metrics.trajectory_stats import haversine_distance

NI_METRIC_FIELDS: Dict[str, str] = {
    "n_nodes": "n_nodes",
    "n_edges": "n_edges",
    "total_transitions": "total_transitions",
    "density": "density",
    "reciprocity": "reciprocity",
    "avg_degree": "avg_total_degree",
    "diameter": "diameter_lcc",
}


def iter_imn_objects(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_trip_edges(obj: dict) -> List[Tuple[str, str]]:
    tf = obj.get("traj_location_from_to", {}) or {}
    edges: List[Tuple[str, str]] = []
    for _, od in tf.items():
        if not isinstance(od, (list, tuple)) or len(od) < 2:
            continue
        edges.append((str(od[0]), str(od[1])))
    return edges


def extract_location_coords(obj: dict) -> Dict[str, Tuple[float, float]]:
    """location_id -> (lat, lon); IMN stores [lon, lat]."""
    lp = obj.get("location_prototype", {}) or {}
    out: Dict[str, Tuple[float, float]] = {}
    for key, v in lp.items():
        if not isinstance(v, (list, tuple)) or len(v) < 2:
            continue
        out[str(key)] = (float(v[1]), float(v[0]))
    return out


def extract_loc_support(obj: dict) -> Dict[str, float]:
    lf = obj.get("location_features", {}) or {}
    out: Dict[str, float] = {}
    for key, feats in lf.items():
        if not isinstance(feats, dict):
            continue
        sup = feats.get("loc_support", 0)
        try:
            val = float(sup)
        except (TypeError, ValueError):
            val = 0.0
        if val > 0:
            out[str(key)] = val
    return out


def loc_to_state_index(loc_id: str, m_top: int) -> int:
    """
    Map IMN location id to state index in {0..m_top-1, others}.

    Location ids are frequency-sorted at build time: 0=home, 1=work, 2=third, ...
  """
    try:
        lid = int(loc_id)
    except ValueError:
        return m_top
    return lid if 0 <= lid < m_top else m_top


def state_labels(m_top: int) -> List[str]:
    labels = [f"L{i}" for i in range(m_top)]
    labels.append("others")
    return labels


def build_directed_trip_graph(edges: List[Tuple[str, str]]) -> nx.DiGraph:
    """Full trip multigraph as DiGraph (includes self-loop edges o == d)."""
    g = nx.DiGraph()
    for o, d in edges:
        if g.has_edge(o, d):
            g.edges[o, d]["weight"] += 1
        else:
            g.add_edge(o, d, weight=1)
    return g


def build_topology_trip_graph(edges: List[Tuple[str, str]]) -> nx.DiGraph:
    """
    NI topology graph: all locations that appear in any trip, but edges only for o != d.
    """
    g = nx.DiGraph()
    for o, d in edges:
        g.add_node(o)
        g.add_node(d)
    for o, d in edges:
        if o == d:
            continue
        if g.has_edge(o, d):
            g.edges[o, d]["weight"] += 1
        else:
            g.add_edge(o, d, weight=1)
    return g


def network_indexes(g: nx.DiGraph, *, total_transitions: Optional[float] = None) -> Dict[str, float]:
    n = g.number_of_nodes()
    m = g.number_of_edges()
    if n == 0:
        return {
            "n_nodes": 0.0,
            "n_edges": 0.0,
            "total_transitions": 0.0,
            "density": float("nan"),
            "reciprocity": float("nan"),
            "avg_total_degree": float("nan"),
            "diameter_lcc": float("nan"),
        }

    reciprocal = sum(1 for u, v in g.edges() if g.has_edge(v, u))
    one_way_ratio = float((m - reciprocal) / m) if m > 0 else float("nan")
    if total_transitions is None:
        total_transitions = float(
            sum(float(d.get("weight", 1)) for _, _, d in g.edges(data=True))
        )
    else:
        total_transitions = float(total_transitions)

    avg_total_degree = float(np.mean([d for _, d in g.degree()])) if n else float("nan")

    gu = g.to_undirected()
    if gu.number_of_nodes() > 0:
        lcc_nodes = max(nx.connected_components(gu), key=len)
        lcc = gu.subgraph(lcc_nodes).copy()
        if lcc.number_of_nodes() >= 2:
            diam = float(nx.diameter(lcc))
        else:
            diam = 0.0
    else:
        diam = float("nan")

    return {
        "n_nodes": float(n),
        "n_edges": float(m),
        "total_transitions": float(total_transitions),
        "density": float(nx.density(g)),
        "reciprocity": float(nx.reciprocity(g)) if m > 0 else float("nan"),
        "one_way_edge_ratio": float(one_way_ratio),
        "avg_total_degree": float(avg_total_degree),
        "diameter_lcc": float(diam),
    }


def transition_matrix_vector(
    edges: List[Tuple[str, str]],
    m_top: int,
) -> np.ndarray:
    """
    (m_top+1) x (m_top+1) transition shares: counts / total transitions.

    States L0..L{m_top-1} use location ids 0..m_top-1; all other ids -> others.
    """
    n_states = m_top + 1
    counts = np.zeros((n_states, n_states), dtype=float)
    for o, d in edges:
        i = loc_to_state_index(o, m_top)
        j = loc_to_state_index(d, m_top)
        counts[i, j] += 1.0
    total = float(counts.sum())
    if total <= 0:
        return counts.reshape(-1)
    return (counts / total).reshape(-1)


def _locations_by_state(
    coords: Dict[str, Tuple[float, float]],
    supports: Dict[str, float],
    m_top: int,
) -> List[List[Tuple[float, float, float]]]:
    """Per state: list of (lat, lon, loc_support weight). Empty list if state has no locations."""
    states: List[List[Tuple[float, float, float]]] = []
    for i in range(m_top):
        loc_id = str(i)
        if loc_id in coords:
            lat, lon = coords[loc_id]
            w = float(supports.get(loc_id, 1.0))
            states.append([(lat, lon, w)])
        else:
            states.append([])

    others: List[Tuple[float, float, float]] = []
    for loc_id, (lat, lon) in coords.items():
        try:
            lid = int(loc_id)
        except ValueError:
            continue
        if lid >= m_top:
            w = float(supports.get(loc_id, 1.0))
            others.append((lat, lon, w))
    states.append(others)
    return states


def _state_pair_distance(
    state_a: List[Tuple[float, float, float]],
    state_b: List[Tuple[float, float, float]],
) -> float:
    """loc_support-weighted mean haversine over all location pairs in A x B."""
    if not state_a or not state_b:
        return float("nan")
    dist_sum = 0.0
    weight_sum = 0.0
    for lat_a, lon_a, w_a in state_a:
        for lat_b, lon_b, w_b in state_b:
            dist = haversine_distance(lat_a, lon_a, lat_b, lon_b)
            w = w_a * w_b
            dist_sum += dist * w
            weight_sum += w
    if weight_sum <= 0:
        return float("nan")
    return dist_sum / weight_sum


def distance_matrix_vector(
    coords: Dict[str, Tuple[float, float]],
    supports: Dict[str, float],
    m_top: int,
) -> np.ndarray:
    """
    (m_top+1) x (m_top+1) geometric distance matrix (meters), flattened.

    States L0..L{m_top-1} are singletons (location ids 0..m_top-1).
    State ``others`` aggregates all locations with id >= m_top.

    Cell (A, B) is the loc_support-weighted mean haversine distance over all
    location pairs (a, b) with a in A and b in B. If either state has no
    locations with coordinates, the cell is NaN.
    """
    n_states = m_top + 1
    states = _locations_by_state(coords, supports, m_top)
    dm = np.full((n_states, n_states), float("nan"), dtype=float)
    for i in range(n_states):
        for j in range(n_states):
            dm[i, j] = _state_pair_distance(states[i], states[j])
    return dm.reshape(-1)


@dataclass
class ImnUserGraph:
    user_id: Any
    ni: Dict[str, float]
    tm_vector: np.ndarray
    dm_vector: np.ndarray
    tm_prototype: Optional[int] = None
    dm_prototype: Optional[int] = None


@dataclass
class ImnMethodData:
    key: str
    users: Dict[Any, ImnUserGraph]
    notes: Dict[str, str] = field(default_factory=dict)


def imn_user_from_object(obj: dict, *, m_top: int) -> ImnUserGraph:
    uid = obj.get("uid")
    edges = extract_trip_edges(obj)
    g_topo = build_topology_trip_graph(edges)
    ni = network_indexes(g_topo, total_transitions=float(len(edges)))
    coords = extract_location_coords(obj)
    supports = extract_loc_support(obj)
    return ImnUserGraph(
        user_id=uid,
        ni=ni,
        tm_vector=transition_matrix_vector(edges, m_top),
        dm_vector=distance_matrix_vector(coords, supports, m_top),
    )


def load_imn_method(
    path: Path,
    key: str,
    *,
    m_top: int,
    max_users: Optional[int],
    cohort_user_ids: Optional[FrozenSet[str]] = None,
) -> ImnMethodData:
    objects = load_filtered_imn_objects(
        path,
        role=key,
        cohort_user_ids=cohort_user_ids,
        max_users=max_users,
    )
    users: Dict[Any, ImnUserGraph] = {}
    for obj in objects:
        user = imn_user_from_object(obj, m_top=m_top)
        users[user.user_id] = user
    return ImnMethodData(
        key=key,
        users=users,
        notes={
            "imn_file": str(path),
            "n_users_loaded": str(len(users)),
            "state_mapping": (
                f"location id i in 0..{m_top - 1} -> Li; all other ids -> others "
                f"(ids are frequency-sorted at IMN build: 0=home, 1=work, 2=third, ...)."
            ),
        },
    )


def kmeans_fit_predict(
    X: np.ndarray,
    k: int,
    *,
    seed: int,
    n_init: int = 10,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fit KMeans on X and return (centers, labels, k_effective)."""
    n = X.shape[0]
    if n == 0:
        return np.zeros((0, X.shape[1])), np.zeros(0, dtype=int), 0
    k_eff = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    best_centers: Optional[np.ndarray] = None
    best_labels: Optional[np.ndarray] = None
    best_inertia = float("inf")

    for _ in range(n_init):
        centers = X[rng.choice(n, size=k_eff, replace=False)].copy()
        labels = np.full(n, -1, dtype=int)
        for _it in range(max_iter):
            d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(d2, axis=1)
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            for c in range(k_eff):
                mask = labels == c
                if not np.any(mask):
                    centers[c] = X[rng.integers(0, n)]
                else:
                    centers[c] = X[mask].mean(axis=0)
        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()
            best_labels = labels.copy()

    assert best_centers is not None and best_labels is not None
    return best_centers, best_labels, k_eff


def predict_nearest_centers(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return np.zeros(0, dtype=int)
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def prototype_histogram(labels: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(labels.astype(int), minlength=k).astype(float)


@dataclass
class PrototypeFits:
    tm_centers: np.ndarray
    tm_k_effective: int
    tm_k_requested: int
    dm_centers: np.ndarray
    dm_k_effective: int
    dm_k_requested: int
    seed: int


def sanitize_dm_for_kmeans(X: np.ndarray) -> np.ndarray:
    """Empty-state DM cells are NaN; KMeans requires finite values (filled with 0)."""
    return np.nan_to_num(X, nan=0.0)


def fit_prototypes(
    real_users: Dict[Any, ImnUserGraph],
    *,
    k_tm: int,
    k_dm: int,
    seed: int,
) -> PrototypeFits:
    real_tm = np.asarray([u.tm_vector for u in real_users.values()], dtype=float)
    real_dm = sanitize_dm_for_kmeans(
        np.asarray([u.dm_vector for u in real_users.values()], dtype=float)
    )
    if real_tm.size == 0 or real_dm.size == 0:
        raise ValueError("No real IMN users available for prototype fitting.")

    tm_centers, _, tm_k_eff = kmeans_fit_predict(real_tm, k_tm, seed=seed)
    dm_centers, _, dm_k_eff = kmeans_fit_predict(real_dm, k_dm, seed=seed)
    return PrototypeFits(
        tm_centers=tm_centers,
        tm_k_effective=tm_k_eff,
        tm_k_requested=k_tm,
        dm_centers=dm_centers,
        dm_k_effective=dm_k_eff,
        dm_k_requested=k_dm,
        seed=seed,
    )


def assign_prototypes(methods: Dict[str, ImnMethodData], fits: PrototypeFits) -> None:
    """Assign TM/DM prototype ids in batches (same argmin as per-user calls)."""
    for data in methods.values():
        users = list(data.users.values())
        if not users:
            continue
        tm = np.asarray([u.tm_vector for u in users], dtype=float)
        dm = sanitize_dm_for_kmeans(
            np.asarray([u.dm_vector for u in users], dtype=float)
        )
        tm_labels = predict_nearest_centers(tm, fits.tm_centers)
        dm_labels = predict_nearest_centers(dm, fits.dm_centers)
        for user, tm_lab, dm_lab in zip(users, tm_labels, dm_labels):
            user.tm_prototype = int(tm_lab)
            user.dm_prototype = int(dm_lab)
