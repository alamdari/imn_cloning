"""Geometry + urban-context candidate reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bundle import UrbanContextPair
from .errors import UrbanContextError
from .fingerprint import FINGERPRINT_DIMS, cosine_similarity


@dataclass
class RerankResult:
    chosen_node: int
    chosen_index_final: int
    chosen_index_geometry: int
    geometry_scores: np.ndarray  # lower/error is better (raw)
    geometry_scores_normalized: np.ndarray  # higher is better [0,1]; NaN outside shortlist
    context_similarities: np.ndarray
    final_scores: np.ndarray  # higher is better; -inf outside shortlist
    rank_geometry: np.ndarray  # 0 = best geometry
    rank_final: np.ndarray
    candidate_nodes: np.ndarray
    source_fingerprint: Dict[str, float]
    source_vector: np.ndarray
    candidate_fingerprints: List[Dict[str, float]]
    top_k_used: int
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HomeWorkRerankResult:
    chosen_home: int
    chosen_work: int
    chosen_geometry_error: float
    chosen_final_score: float
    chosen_pair_context_similarity: float
    chosen_home_context_similarity: float
    chosen_work_context_similarity: float
    before_home: int
    before_work: int
    before_geometry_error: float
    rank_before: int
    rank_after: int
    top_k_used: int
    pair_rows: List[Dict[str, Any]]
    meta: Dict[str, Any] = field(default_factory=dict)


def _normalize_geometry_errors(errors: np.ndarray) -> np.ndarray:
    """Map geometry errors (lower better) to [0,1] higher-is-better scores."""
    err = np.asarray(errors, dtype=float)
    if err.size == 0:
        raise UrbanContextError("Cannot normalize empty geometry error array")
    if not np.isfinite(err).all():
        raise UrbanContextError("Non-finite geometry errors in urban-context rerank")
    e_min = float(np.min(err))
    e_max = float(np.max(err))
    if e_max - e_min <= 1e-12:
        return np.ones_like(err, dtype=float)
    return (e_max - err) / (e_max - e_min)


def rerank_candidates(
    *,
    candidate_nodes: Sequence[int],
    geometry_errors: Sequence[float],
    source_lon: float,
    source_lat: float,
    target_G,
    urban: UrbanContextPair,
    activity_pool_label: Optional[str] = None,
) -> RerankResult:
    """Rerank top-K geometry candidates with urban-context cosine similarity.

    Geometry normalization is computed **only on the top-K shortlist**, so outliers
    outside the shortlist cannot collapse score separation among plausible candidates.
    """
    cfg = urban.config
    if not cfg.enabled:
        raise UrbanContextError("rerank_candidates called with urban context disabled")
    try:
        nodes = np.asarray(list(candidate_nodes), dtype=np.int64)
        errors = np.asarray(list(geometry_errors), dtype=float)
        if nodes.size == 0:
            raise UrbanContextError("rerank_candidates: empty candidate set")
        if nodes.shape[0] != errors.shape[0]:
            raise UrbanContextError(
                f"candidate_nodes ({nodes.shape[0]}) != geometry_errors ({errors.shape[0]})"
            )

        order_geom = np.argsort(errors)  # ascending error
        rank_geometry = np.empty(nodes.shape[0], dtype=int)
        rank_geometry[order_geom] = np.arange(nodes.shape[0])

        top_k = min(int(cfg.top_k), int(nodes.shape[0]))
        shortlist = order_geom[:top_k]
        short_errors = errors[shortlist]
        geom_norm_short = _normalize_geometry_errors(short_errors)

        src_fp, src_vec = urban.source_fingerprint(float(source_lon), float(source_lat))

        sims = np.full(nodes.shape[0], np.nan, dtype=float)
        geom_norm_full = np.full(nodes.shape[0], np.nan, dtype=float)
        fps: List[Optional[Dict[str, float]]] = [None] * int(nodes.shape[0])
        final = np.full(nodes.shape[0], -np.inf, dtype=float)

        for local_i, idx in enumerate(shortlist):
            idx = int(idx)
            node = int(nodes[idx])
            fp, vec = urban.target_node_fingerprint(target_G, node)
            fps[idx] = fp
            sim = cosine_similarity(src_vec, vec)
            sims[idx] = sim
            gnorm = float(geom_norm_short[local_i])
            geom_norm_full[idx] = gnorm
            final[idx] = (
                float(cfg.geometry_weight) * gnorm
                + float(cfg.context_weight) * float(sim)
            )

        best_short_local = int(np.argmax(final[shortlist]))
        best_i = int(shortlist[best_short_local])
        geom_best_i = int(order_geom[0])

        rank_final = np.full(nodes.shape[0], nodes.shape[0] - 1, dtype=int)
        short_order = shortlist[np.argsort(-final[shortlist])]
        for r, idx in enumerate(short_order):
            rank_final[int(idx)] = int(r)

        cand_fps: List[Dict[str, float]] = []
        for i in range(nodes.shape[0]):
            cand_fps.append(fps[i] if fps[i] is not None else {})

        return RerankResult(
            chosen_node=int(nodes[best_i]),
            chosen_index_final=best_i,
            chosen_index_geometry=geom_best_i,
            geometry_scores=errors,
            geometry_scores_normalized=geom_norm_full,
            context_similarities=sims,
            final_scores=final,
            rank_geometry=rank_geometry,
            rank_final=rank_final,
            candidate_nodes=nodes,
            source_fingerprint=src_fp,
            source_vector=src_vec,
            candidate_fingerprints=cand_fps,
            top_k_used=top_k,
            meta={
                "activity_pool_label": activity_pool_label,
                "fingerprint_dims": list(FINGERPRINT_DIMS),
                "geometry_weight": float(cfg.geometry_weight),
                "context_weight": float(cfg.context_weight),
                "radius_m": float(cfg.radius_m),
                "top_k": int(cfg.top_k),
                "geometry_norm_scope": "shortlist_only",
                "source_center": (
                    float(urban.source.prior.center_lat),
                    float(urban.source.prior.center_lon),
                ),
                "target_center": (
                    float(urban.target.prior.center_lat),
                    float(urban.target.prior.center_lon),
                ),
            },
        )
    except UrbanContextError:
        raise
    except Exception as exc:
        raise UrbanContextError(
            f"Urban-context location rerank failed: {type(exc).__name__}: {exc}"
        ) from exc


def rerank_home_work_pairs(
    *,
    pair_errors: Sequence[Tuple[float, int, int]],
    source_home_lon: float,
    source_home_lat: float,
    source_work_lon: float,
    source_work_lat: float,
    target_G,
    urban: UrbanContextPair,
    shortlist_k: Optional[int] = None,
) -> HomeWorkRerankResult:
    """Rerank geometrically plausible home/work pairs with averaged context similarity.

    ``pair_errors`` entries are ``(geometry_error, home_node, work_node)`` with lower
    geometry_error better. Shortlist is the top-K by geometry; geometry normalization
    is computed only inside that shortlist.
    """
    cfg = urban.config
    if not cfg.enabled:
        raise UrbanContextError("rerank_home_work_pairs called with urban context disabled")
    try:
        if not pair_errors:
            raise UrbanContextError("rerank_home_work_pairs: empty pair_errors")
        # Stable geometry order (ascending error); no random jitter when context is ON.
        ordered = sorted(
            [(float(err), int(h), int(w)) for err, h, w in pair_errors],
            key=lambda t: t[0],
        )
        k = int(shortlist_k) if shortlist_k is not None else int(cfg.top_k)
        if k < 1:
            raise UrbanContextError(f"home/work shortlist_k must be >= 1, got {k}")
        k = min(k, len(ordered))
        shortlist = ordered[:k]
        before_err, before_home, before_work = shortlist[0]

        short_errors = np.asarray([e for e, _, _ in shortlist], dtype=float)
        geom_norm = _normalize_geometry_errors(short_errors)

        home_fp, home_vec = urban.source_fingerprint(
            float(source_home_lon), float(source_home_lat)
        )
        work_fp, work_vec = urban.source_fingerprint(
            float(source_work_lon), float(source_work_lat)
        )

        pair_rows: List[Dict[str, Any]] = []
        best_i = 0
        best_final = -np.inf
        for i, (err, h_node, w_node) in enumerate(shortlist):
            h_fp, h_vec = urban.target_node_fingerprint(target_G, h_node)
            w_fp, w_vec = urban.target_node_fingerprint(target_G, w_node)
            home_sim = cosine_similarity(home_vec, h_vec)
            work_sim = cosine_similarity(work_vec, w_vec)
            pair_sim = 0.5 * (home_sim + work_sim)
            gnorm = float(geom_norm[i])
            final = (
                float(cfg.geometry_weight) * gnorm
                + float(cfg.context_weight) * float(pair_sim)
            )
            pair_rows.append(
                {
                    "rank_geometry": int(i),
                    "geometry_error": float(err),
                    "geometry_score_normalized": gnorm,
                    "home_node": int(h_node),
                    "work_node": int(w_node),
                    "home_context_similarity": float(home_sim),
                    "work_context_similarity": float(work_sim),
                    "pair_context_similarity": float(pair_sim),
                    "final_score": float(final),
                    "home_fingerprint": h_fp,
                    "work_fingerprint": w_fp,
                    "candidate_selected_before_context": bool(i == 0),
                }
            )
            if final > best_final:
                best_final = float(final)
                best_i = i

        for r, idx in enumerate(np.argsort([-row["final_score"] for row in pair_rows])):
            pair_rows[int(idx)]["rank_final"] = int(r)
            pair_rows[int(idx)]["candidate_selected_after_context"] = bool(
                int(idx) == best_i
            )

        chosen = pair_rows[best_i]
        return HomeWorkRerankResult(
            chosen_home=int(chosen["home_node"]),
            chosen_work=int(chosen["work_node"]),
            chosen_geometry_error=float(chosen["geometry_error"]),
            chosen_final_score=float(chosen["final_score"]),
            chosen_pair_context_similarity=float(chosen["pair_context_similarity"]),
            chosen_home_context_similarity=float(chosen["home_context_similarity"]),
            chosen_work_context_similarity=float(chosen["work_context_similarity"]),
            before_home=int(before_home),
            before_work=int(before_work),
            before_geometry_error=float(before_err),
            rank_before=0,
            rank_after=int(chosen["rank_final"]),
            top_k_used=k,
            pair_rows=pair_rows,
            meta={
                "fingerprint_dims": list(FINGERPRINT_DIMS),
                "geometry_weight": float(cfg.geometry_weight),
                "context_weight": float(cfg.context_weight),
                "radius_m": float(cfg.radius_m),
                "top_k": int(cfg.top_k),
                "geometry_norm_scope": "shortlist_only",
                "source_home_fingerprint": home_fp,
                "source_work_fingerprint": work_fp,
                "source_center": (
                    float(urban.source.prior.center_lat),
                    float(urban.source.prior.center_lon),
                ),
                "target_center": (
                    float(urban.target.prior.center_lat),
                    float(urban.target.prior.center_lon),
                ),
            },
        )
    except UrbanContextError:
        raise
    except Exception as exc:
        raise UrbanContextError(
            f"Urban-context home/work pair rerank failed: {type(exc).__name__}: {exc}"
        ) from exc
