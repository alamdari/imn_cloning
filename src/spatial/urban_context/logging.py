"""Optional detailed urban-context reranker logs (CSV + JSONL).

When ``--urban-context-log-dir`` is set, writes:
  - Summary CSVs / shortlist JSONL (unchanged contract for existing diagnostics)
  - Full candidate tables (heavy; intended for single-user diagnostic runs):
      urban_context_all_location_candidates.jsonl
      urban_context_all_home_work_pair_candidates.jsonl
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .errors import UrbanContextError
from .fingerprint import FINGERPRINT_DIMS, cosine_similarity
from .rerank import HomeWorkRerankResult, RerankResult


def _require_finite(value: Any, where: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise UrbanContextError(f"{where}: non-numeric value {value!r}") from exc
    if not math.isfinite(v):
        raise UrbanContextError(f"{where}: non-finite value {value!r}")
    return v


def _node_lonlat(target_G, node: int, where: str) -> Tuple[float, float]:
    try:
        nn = target_G.nodes[int(node)]
        lon = _require_finite(nn["x"], f"{where} lon")
        lat = _require_finite(nn["y"], f"{where} lat")
    except Exception as exc:
        raise UrbanContextError(
            f"{where}: failed to read node {node} lon/lat: {exc}"
        ) from exc
    return lon, lat


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _relative_pair_error(dist_osm_m: float, dist_imn_m: float) -> float:
    if dist_imn_m > 0:
        rel = (dist_osm_m - dist_imn_m) / dist_imn_m
        err = rel * rel
        return err * 2.0 if dist_osm_m > dist_imn_m else err
    return (dist_osm_m - dist_imn_m) ** 2


class UrbanContextRunLog:
    """Buffers per-location and per-candidate rows; flushes on close/finalize."""

    def __init__(self, log_dir: str, *, source_city: str, target_city: str) -> None:
        self.log_dir = Path(log_dir)
        self.source_city = source_city
        self.target_city = target_city
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._summary_rows: List[Dict[str, Any]] = []
        self._hw_rows: List[Dict[str, Any]] = []
        self._candidate_path = self.log_dir / "urban_context_candidates.jsonl"
        self._hw_candidate_path = self.log_dir / "urban_context_home_work_pairs.jsonl"
        self._all_loc_path = self.log_dir / "urban_context_all_location_candidates.jsonl"
        self._all_hw_path = (
            self.log_dir / "urban_context_all_home_work_pair_candidates.jsonl"
        )
        self._candidate_path.write_text("", encoding="utf-8")
        self._hw_candidate_path.write_text("", encoding="utf-8")
        self._all_loc_path.write_text("", encoding="utf-8")
        self._all_hw_path.write_text("", encoding="utf-8")
        self._summary_path = self.log_dir / "urban_context_mappings.csv"
        self._hw_summary_path = self.log_dir / "urban_context_home_work.csv"
        self._meta_path = self.log_dir / "urban_context_run_meta.json"
        self._meta: Dict[str, Any] = {
            "source_city": source_city,
            "target_city": target_city,
            "fingerprint_dimension_names": list(FINGERPRINT_DIMS),
            "full_candidate_logs": True,
            "full_candidate_logs_note": (
                "urban_context_all_*.jsonl are heavy; intended for small "
                "single-user diagnostic runs (--only-user-id)."
            ),
        }
        self._n_all_loc_rows = 0
        self._n_all_hw_rows = 0

    def set_meta(self, **kwargs: Any) -> None:
        self._meta.update(kwargs)

    def record_location(
        self,
        *,
        user_id: Any,
        source_location_id: Any,
        activity_label: Any,
        mapping_kind: str,
        anchor_source: Optional[str],
        source_lon: float,
        source_lat: float,
        result: RerankResult,
        nearest_source_graph_node: Optional[int] = None,
        same_city: bool = False,
        target_G=None,
    ) -> None:
        geom_i = int(result.chosen_index_geometry)
        fin_i = int(result.chosen_index_final)
        before_node = int(result.candidate_nodes[geom_i])
        after_node = int(result.chosen_node)
        chosen_fp = (
            result.candidate_fingerprints[fin_i]
            if fin_i < len(result.candidate_fingerprints)
            else {}
        )
        row = {
            "user_id": user_id,
            "source_city": self.source_city,
            "target_city": self.target_city,
            "source_location_id": source_location_id,
            "activity_label": activity_label,
            "mapping_kind": mapping_kind,
            "anchor_source": anchor_source or "",
            "source_lon": float(source_lon),
            "source_lat": float(source_lat),
            "chosen_before_context_node": before_node,
            "chosen_after_context_node": after_node,
            "rank_before_context": int(result.rank_geometry[fin_i]),
            "rank_after_context": int(result.rank_final[fin_i]),
            "geometry_score_before_context": float(result.geometry_scores[geom_i]),
            "context_similarity_chosen": float(result.context_similarities[fin_i]),
            "final_score_chosen": float(result.final_scores[fin_i]),
            "candidate_count_total": int(result.candidate_nodes.shape[0]),
            "candidate_count_reranked": int(result.top_k_used),
            "urban_context_radius_m": float(result.meta.get("radius_m", float("nan"))),
            "urban_context_top_k": int(result.meta.get("top_k", 0)),
            "geometry_weight": float(result.meta.get("geometry_weight", float("nan"))),
            "context_weight": float(result.meta.get("context_weight", float("nan"))),
            "source_fingerprint_json": json.dumps(
                result.source_fingerprint, sort_keys=True
            ),
            "chosen_candidate_fingerprint_json": json.dumps(chosen_fp, sort_keys=True),
            "fingerprint_dimension_names": json.dumps(list(FINGERPRINT_DIMS)),
            "source_city_center_lat": float(result.meta["source_center"][0]),
            "source_city_center_lon": float(result.meta["source_center"][1]),
            "target_city_center_lat": float(result.meta["target_center"][0]),
            "target_city_center_lon": float(result.meta["target_center"][1]),
            "fingerprint_radius_m": float(result.meta.get("radius_m", float("nan"))),
            "nearest_source_graph_node": (
                int(nearest_source_graph_node)
                if nearest_source_graph_node is not None
                else ""
            ),
        }
        if same_city and target_G is not None:
            # Distance from chosen node to original source position via nearest graph node if given.
            try:
                n = target_G.nodes[after_node]
                dlat = float(n["y"]) - float(source_lat)
                dlon = float(n["x"]) - float(source_lon)
                row["candidate_distance_to_source_original_node_m"] = float(
                    math.hypot(
                        dlat * 111_320.0,
                        dlon * 111_320.0 * math.cos(math.radians(source_lat)),
                    )
                )
            except Exception:
                row["candidate_distance_to_source_original_node_m"] = ""
        else:
            row["candidate_distance_to_source_original_node_m"] = ""
        self._summary_rows.append(row)

        with self._candidate_path.open("a", encoding="utf-8") as f:
            for i, node in enumerate(result.candidate_nodes.tolist()):
                # Only shortlisted candidates have context similarity filled.
                sim = result.context_similarities[i]
                if not (sim == sim):  # NaN → not reranked
                    continue
                cand_lon = cand_lat = None
                if target_G is not None:
                    nn = target_G.nodes[int(node)]
                    cand_lon, cand_lat = float(nn["x"]), float(nn["y"])
                rec = {
                    "user_id": user_id,
                    "source_location_id": source_location_id,
                    "candidate_node_id": int(node),
                    "candidate_lon": cand_lon,
                    "candidate_lat": cand_lat,
                    "activity_pool_label": activity_label,
                    "geometry_score": float(result.geometry_scores[i]),
                    "geometry_score_normalized": float(
                        result.geometry_scores_normalized[i]
                    ),
                    "context_similarity": float(sim),
                    "final_score": float(result.final_scores[i]),
                    "rank_geometry": int(result.rank_geometry[i]),
                    "rank_final": int(result.rank_final[i]),
                    "candidate_selected_before_context": bool(i == geom_i),
                    "candidate_selected_after_context": bool(i == fin_i),
                    "fingerprint": result.candidate_fingerprints[i],
                }
                f.write(json.dumps(rec) + "\n")

    def record_all_location_candidates(
        self,
        *,
        user_id: Any,
        source_location_id: Any,
        activity_label: Any,
        mapping_kind: str,
        source_lon: float,
        source_lat: float,
        result: RerankResult,
        target_G,
        urban,
        sampled_from_activity_pool: bool,
        sampled_from_unknown_local_pool: bool,
        n_sampled_before_filter: int,
        n_candidates_after_filter: int,
        mapped_loc_ids: Sequence[Any],
        candidate_to_mapped_dist_m: np.ndarray,
        expected_imn_dist_m: np.ndarray,
        anchor_rel_error_contributions: np.ndarray,
        scale_penalty_per_candidate: np.ndarray,
    ) -> None:
        """Write one JSONL row per sampled (post-filter) candidate for diagnostics.

        Does not affect mapping. Missing required fields fail loudly.
        """
        if target_G is None:
            raise UrbanContextError(
                "record_all_location_candidates requires target_G"
            )
        if urban is None:
            raise UrbanContextError(
                "record_all_location_candidates requires urban context pair"
            )
        nodes = result.candidate_nodes
        n = int(nodes.shape[0])
        if n != int(n_candidates_after_filter):
            raise UrbanContextError(
                "n_candidates_after_filter "
                f"({n_candidates_after_filter}) != rerank candidate count ({n})"
            )
        if int(n_sampled_before_filter) < n:
            raise UrbanContextError(
                f"n_sampled_before_filter ({n_sampled_before_filter}) < "
                f"after-filter count ({n})"
            )
        mapped_loc_ids = [str(x) for x in mapped_loc_ids]
        n_mapped = len(mapped_loc_ids)
        if candidate_to_mapped_dist_m.shape != (n, n_mapped):
            raise UrbanContextError(
                "candidate_to_mapped_dist_m shape "
                f"{candidate_to_mapped_dist_m.shape} != ({n}, {n_mapped})"
            )
        if expected_imn_dist_m.shape != (n_mapped,):
            raise UrbanContextError(
                f"expected_imn_dist_m shape {expected_imn_dist_m.shape} != ({n_mapped},)"
            )
        if anchor_rel_error_contributions.shape != (n, n_mapped):
            raise UrbanContextError(
                "anchor_rel_error_contributions shape "
                f"{anchor_rel_error_contributions.shape} != ({n}, {n_mapped})"
            )
        if scale_penalty_per_candidate.shape != (n,):
            raise UrbanContextError(
                "scale_penalty_per_candidate shape "
                f"{scale_penalty_per_candidate.shape} != ({n},)"
            )

        gw = _require_finite(result.meta.get("geometry_weight"), "geometry_weight")
        cw = _require_finite(result.meta.get("context_weight"), "context_weight")
        short_mask = np.isfinite(result.context_similarities)
        if not short_mask.any():
            raise UrbanContextError(
                f"user={user_id} loc={source_location_id}: empty shortlist in RerankResult"
            )
        short_errors = result.geometry_scores[short_mask]
        # Same shortlist-scoped normalization used by the reranker; applied to all
        # candidates for diagnostic final scores (does not change the chosen node).
        e_min = float(np.min(short_errors))
        e_max = float(np.max(short_errors))

        src_fp = result.source_fingerprint
        if not isinstance(src_fp, dict) or not src_fp:
            raise UrbanContextError(
                f"user={user_id} loc={source_location_id}: empty source fingerprint"
            )
        src_vec = result.source_vector
        if src_vec is None or not np.isfinite(src_vec).all():
            raise UrbanContextError(
                f"user={user_id} loc={source_location_id}: invalid source_vector"
            )

        geom_i = int(result.chosen_index_geometry)
        fin_i = int(result.chosen_index_final)

        # Fill diagnostic scores for every candidate.
        context_sims = np.array(result.context_similarities, dtype=float, copy=True)
        geom_norms = np.array(result.geometry_scores_normalized, dtype=float, copy=True)
        finals = np.array(result.final_scores, dtype=float, copy=True)
        fingerprints: List[Dict[str, float]] = []
        for i in range(n):
            fp = result.candidate_fingerprints[i]
            if short_mask[i]:
                if not fp:
                    raise UrbanContextError(
                        f"user={user_id} loc={source_location_id}: "
                        f"shortlist candidate {i} missing fingerprint"
                    )
                fingerprints.append(fp)
                continue
            # Outside shortlist: compute fingerprint + scores for the full log only.
            node = int(nodes[i])
            try:
                fp_i, vec_i = urban.target_node_fingerprint(target_G, node)
            except Exception as exc:
                raise UrbanContextError(
                    f"user={user_id} loc={source_location_id}: fingerprint failed "
                    f"for candidate node {node}: {exc}"
                ) from exc
            if not fp_i:
                raise UrbanContextError(
                    f"user={user_id} loc={source_location_id}: empty fingerprint "
                    f"for candidate node {node}"
                )
            fingerprints.append(fp_i)
            sim = float(cosine_similarity(src_vec, vec_i))
            if not math.isfinite(sim):
                raise UrbanContextError(
                    f"user={user_id} loc={source_location_id}: non-finite context "
                    f"similarity for node {node}"
                )
            context_sims[i] = sim
            err = float(result.geometry_scores[i])
            if e_max - e_min <= 1e-12:
                gnorm = 1.0
            else:
                gnorm = (e_max - err) / (e_max - e_min)
            geom_norms[i] = float(gnorm)
            finals[i] = float(gw * gnorm + cw * sim)

        if not np.isfinite(context_sims).all():
            raise UrbanContextError(
                f"user={user_id} loc={source_location_id}: non-finite context_sims "
                "after full-candidate fill"
            )
        if not np.isfinite(geom_norms).all():
            raise UrbanContextError(
                f"user={user_id} loc={source_location_id}: non-finite geom_norms "
                "after full-candidate fill"
            )
        if not np.isfinite(finals).all():
            raise UrbanContextError(
                f"user={user_id} loc={source_location_id}: non-finite final scores "
                "after full-candidate fill"
            )

        order_final = np.argsort(-finals)
        rank_final_all = np.empty(n, dtype=int)
        rank_final_all[order_final] = np.arange(n)

        expected_json = {
            str(lid): _require_finite(expected_imn_dist_m[j], f"expected_imn_dist[{lid}]")
            for j, lid in enumerate(mapped_loc_ids)
        }

        with self._all_loc_path.open("a", encoding="utf-8") as f:
            for i in range(n):
                node = int(nodes[i])
                cand_lon, cand_lat = _node_lonlat(
                    target_G, node, f"user={user_id} loc={source_location_id} cand={node}"
                )
                cand_dists = {
                    str(lid): _require_finite(
                        candidate_to_mapped_dist_m[i, j],
                        f"cand_dist[{node}->{lid}]",
                    )
                    for j, lid in enumerate(mapped_loc_ids)
                }
                anchor_err = {
                    str(lid): _require_finite(
                        anchor_rel_error_contributions[i, j],
                        f"anchor_rel_err[{node}->{lid}]",
                    )
                    for j, lid in enumerate(mapped_loc_ids)
                }
                rec = {
                    "user_id": user_id,
                    "source_city": self.source_city,
                    "target_city": self.target_city,
                    "source_location_id": source_location_id,
                    "activity_label": activity_label,
                    "mapping_kind": mapping_kind,
                    "source_lon": _require_finite(source_lon, "source_lon"),
                    "source_lat": _require_finite(source_lat, "source_lat"),
                    "candidate_node_id": node,
                    "candidate_lon": cand_lon,
                    "candidate_lat": cand_lat,
                    "sampled_from_activity_pool": bool(sampled_from_activity_pool),
                    "sampled_from_unknown_local_pool": bool(
                        sampled_from_unknown_local_pool
                    ),
                    "total_sampled_candidate_count_before_filtering": int(
                        n_sampled_before_filter
                    ),
                    "total_candidate_count_after_filtering": int(
                        n_candidates_after_filter
                    ),
                    "candidate_index_in_sampled_list": int(i),
                    "geometry_rank": int(result.rank_geometry[i]),
                    "geometry_raw_score": _require_finite(
                        result.geometry_scores[i], f"geometry_raw[{i}]"
                    ),
                    "geometry_normalized_score": _require_finite(
                        geom_norms[i], f"geometry_norm[{i}]"
                    ),
                    "context_similarity": _require_finite(
                        context_sims[i], f"context_sim[{i}]"
                    ),
                    "final_score": _require_finite(finals[i], f"final[{i}]"),
                    "final_rank": int(rank_final_all[i]),
                    "selected_before_context": bool(i == geom_i),
                    "selected_after_context": bool(i == fin_i),
                    "candidate_fingerprint_json": json.dumps(
                        fingerprints[i], sort_keys=True
                    ),
                    "source_fingerprint_json": json.dumps(src_fp, sort_keys=True),
                    "distances_to_mapped_locations_m_json": json.dumps(
                        cand_dists, sort_keys=True
                    ),
                    "expected_imn_distances_to_mapped_locations_m_json": json.dumps(
                        expected_json, sort_keys=True
                    ),
                    "anchor_relative_geometry_error_contributions_json": json.dumps(
                        anchor_err, sort_keys=True
                    ),
                    "imn_scale_penalty_component": _require_finite(
                        scale_penalty_per_candidate[i], f"scale_pen[{i}]"
                    ),
                    "in_geometry_shortlist": bool(short_mask[i]),
                }
                f.write(json.dumps(rec) + "\n")
                self._n_all_loc_rows += 1

    def record_home_work(
        self,
        *,
        user_id: Any,
        home_location_id: Any,
        work_location_id: Any,
        result: HomeWorkRerankResult,
        target_G=None,
    ) -> None:
        row = {
            "user_id": user_id,
            "source_city": self.source_city,
            "target_city": self.target_city,
            "home_location_id": home_location_id,
            "work_location_id": work_location_id,
            "mapping_kind": "home_work_pair",
            "chosen_before_context_home": int(result.before_home),
            "chosen_before_context_work": int(result.before_work),
            "chosen_after_context_home": int(result.chosen_home),
            "chosen_after_context_work": int(result.chosen_work),
            "rank_before_context": int(result.rank_before),
            "rank_after_context": int(result.rank_after),
            "geometry_score_before_context": float(result.before_geometry_error),
            "geometry_score_chosen": float(result.chosen_geometry_error),
            "home_context_similarity": float(result.chosen_home_context_similarity),
            "work_context_similarity": float(result.chosen_work_context_similarity),
            "pair_context_similarity": float(result.chosen_pair_context_similarity),
            "final_score_chosen": float(result.chosen_final_score),
            "candidate_pair_count_reranked": int(result.top_k_used),
            "urban_context_radius_m": float(result.meta.get("radius_m", float("nan"))),
            "urban_context_top_k": int(result.meta.get("top_k", 0)),
            "geometry_weight": float(result.meta.get("geometry_weight", float("nan"))),
            "context_weight": float(result.meta.get("context_weight", float("nan"))),
            "source_home_fingerprint_json": json.dumps(
                result.meta.get("source_home_fingerprint", {}), sort_keys=True
            ),
            "source_work_fingerprint_json": json.dumps(
                result.meta.get("source_work_fingerprint", {}), sort_keys=True
            ),
            "fingerprint_dimension_names": json.dumps(list(FINGERPRINT_DIMS)),
            "source_city_center_lat": float(result.meta["source_center"][0]),
            "source_city_center_lon": float(result.meta["source_center"][1]),
            "target_city_center_lat": float(result.meta["target_center"][0]),
            "target_city_center_lon": float(result.meta["target_center"][1]),
        }
        self._hw_rows.append(row)

        with self._hw_candidate_path.open("a", encoding="utf-8") as f:
            for pr in result.pair_rows:
                rec = {
                    "user_id": user_id,
                    "home_location_id": home_location_id,
                    "work_location_id": work_location_id,
                    "home_node": int(pr["home_node"]),
                    "work_node": int(pr["work_node"]),
                    "geometry_score": float(pr["geometry_error"]),
                    "geometry_score_normalized": float(pr["geometry_score_normalized"]),
                    "home_context_similarity": float(pr["home_context_similarity"]),
                    "work_context_similarity": float(pr["work_context_similarity"]),
                    "pair_context_similarity": float(pr["pair_context_similarity"]),
                    "final_score": float(pr["final_score"]),
                    "rank_geometry": int(pr["rank_geometry"]),
                    "rank_final": int(pr["rank_final"]),
                    "candidate_selected_before_context": bool(
                        pr["candidate_selected_before_context"]
                    ),
                    "candidate_selected_after_context": bool(
                        pr["candidate_selected_after_context"]
                    ),
                }
                if target_G is not None:
                    hn = target_G.nodes[int(pr["home_node"])]
                    wn = target_G.nodes[int(pr["work_node"])]
                    rec["home_lon"] = float(hn["x"])
                    rec["home_lat"] = float(hn["y"])
                    rec["work_lon"] = float(wn["x"])
                    rec["work_lat"] = float(wn["y"])
                f.write(json.dumps(rec) + "\n")

    def record_all_home_work_pair_candidates(
        self,
        *,
        user_id: Any,
        home_location_id: Any,
        work_location_id: Any,
        source_home_lon: float,
        source_home_lat: float,
        source_work_lon: float,
        source_work_lat: float,
        source_home_work_distance_m: float,
        imn_scale_km: float,
        pair_errors: Sequence[Tuple[float, int, int]],
        result: HomeWorkRerankResult,
        target_G,
        urban,
    ) -> None:
        """Write one JSONL row per home/work pair candidate (full geometry pool)."""
        if target_G is None:
            raise UrbanContextError(
                "record_all_home_work_pair_candidates requires target_G"
            )
        if urban is None:
            raise UrbanContextError(
                "record_all_home_work_pair_candidates requires urban context pair"
            )
        if not pair_errors:
            raise UrbanContextError(
                f"user={user_id}: empty pair_errors for full HW candidate log"
            )

        src_home_fp = result.meta.get("source_home_fingerprint")
        src_work_fp = result.meta.get("source_work_fingerprint")
        if not isinstance(src_home_fp, dict) or not src_home_fp:
            raise UrbanContextError(
                f"user={user_id}: missing source_home_fingerprint in HW result meta"
            )
        if not isinstance(src_work_fp, dict) or not src_work_fp:
            raise UrbanContextError(
                f"user={user_id}: missing source_work_fingerprint in HW result meta"
            )

        gw = _require_finite(result.meta.get("geometry_weight"), "geometry_weight")
        cw = _require_finite(result.meta.get("context_weight"), "context_weight")
        src_hw_dist = _require_finite(
            source_home_work_distance_m, "source_home_work_distance_m"
        )
        imn_scale = _require_finite(imn_scale_km, "imn_scale_km")

        # Geometry order (ascending error) — same as reranker input ordering.
        ordered = sorted(
            [(float(err), int(h), int(w)) for err, h, w in pair_errors],
            key=lambda t: t[0],
        )
        n = len(ordered)
        shortlist_k = int(result.top_k_used)
        if shortlist_k < 1 or shortlist_k > n:
            raise UrbanContextError(
                f"user={user_id}: invalid HW shortlist_k={shortlist_k} for n={n}"
            )

        short_by_nodes = {
            (int(pr["home_node"]), int(pr["work_node"])): pr for pr in result.pair_rows
        }
        if len(short_by_nodes) != len(result.pair_rows):
            raise UrbanContextError(
                f"user={user_id}: duplicate home/work nodes in shortlist pair_rows"
            )

        short_errors = np.asarray(
            [e for e, _, _ in ordered[:shortlist_k]], dtype=float
        )
        # Diagnostic geom-norm for all pairs using shortlist min/max (mapping unchanged).
        e_min = float(np.min(short_errors))
        e_max = float(np.max(short_errors))

        home_vec = None
        work_vec = None
        # Rebuild source vectors via fingerprints already in meta by re-fingerprinting
        # source coordinates (deterministic; required for non-shortlist scoring).
        try:
            _, home_vec = urban.source_fingerprint(
                float(source_home_lon), float(source_home_lat)
            )
            _, work_vec = urban.source_fingerprint(
                float(source_work_lon), float(source_work_lat)
            )
        except Exception as exc:
            raise UrbanContextError(
                f"user={user_id}: failed source H/W fingerprint for full HW log: {exc}"
            ) from exc

        rows_out: List[Dict[str, Any]] = []
        for idx, (err, h_node, w_node) in enumerate(ordered):
            where = f"user={user_id} hw_pair[{idx}] h={h_node} w={w_node}"
            h_lon, h_lat = _node_lonlat(target_G, h_node, f"{where} home")
            w_lon, w_lat = _node_lonlat(target_G, w_node, f"{where} work")
            cand_hw_dist = _haversine_m(h_lon, h_lat, w_lon, w_lat)
            hw_dist_err = _relative_pair_error(cand_hw_dist, src_hw_dist)
            if imn_scale <= 0:
                scale_pen = 0.0
            else:
                osm_hw_km = cand_hw_dist / 1000.0
                dev = (osm_hw_km - imn_scale) / imn_scale
                scale_pen = float(dev * dev)
            recomputed = hw_dist_err + scale_pen
            if abs(recomputed - float(err)) > 1e-6 * max(1.0, abs(float(err))):
                raise UrbanContextError(
                    f"{where}: geometry error mismatch "
                    f"stored={err} recomputed={recomputed} "
                    f"(hw_dist_err={hw_dist_err}, scale_pen={scale_pen})"
                )

            key = (h_node, w_node)
            if key in short_by_nodes:
                pr = short_by_nodes[key]
                home_sim = _require_finite(
                    pr["home_context_similarity"], f"{where} home_sim"
                )
                work_sim = _require_finite(
                    pr["work_context_similarity"], f"{where} work_sim"
                )
                pair_sim = _require_finite(
                    pr["pair_context_similarity"], f"{where} pair_sim"
                )
                gnorm = _require_finite(
                    pr["geometry_score_normalized"], f"{where} gnorm"
                )
                final = _require_finite(pr["final_score"], f"{where} final")
                h_fp = pr.get("home_fingerprint")
                w_fp = pr.get("work_fingerprint")
                if not isinstance(h_fp, dict) or not h_fp:
                    raise UrbanContextError(f"{where}: shortlist missing home_fingerprint")
                if not isinstance(w_fp, dict) or not w_fp:
                    raise UrbanContextError(f"{where}: shortlist missing work_fingerprint")
                selected_before = bool(pr["candidate_selected_before_context"])
                selected_after = bool(pr["candidate_selected_after_context"])
                in_shortlist = True
            else:
                try:
                    h_fp, h_vec = urban.target_node_fingerprint(target_G, h_node)
                    w_fp, w_vec = urban.target_node_fingerprint(target_G, w_node)
                except Exception as exc:
                    raise UrbanContextError(
                        f"{where}: target fingerprint failed: {exc}"
                    ) from exc
                if not h_fp or not w_fp:
                    raise UrbanContextError(f"{where}: empty candidate H/W fingerprints")
                home_sim = float(cosine_similarity(home_vec, h_vec))
                work_sim = float(cosine_similarity(work_vec, w_vec))
                pair_sim = 0.5 * (home_sim + work_sim)
                if not all(math.isfinite(x) for x in (home_sim, work_sim, pair_sim)):
                    raise UrbanContextError(f"{where}: non-finite context similarities")
                if e_max - e_min <= 1e-12:
                    gnorm = 1.0
                else:
                    gnorm = (e_max - float(err)) / (e_max - e_min)
                final = float(gw * gnorm + cw * pair_sim)
                selected_before = False
                selected_after = False
                in_shortlist = False

            rows_out.append(
                {
                    "user_id": user_id,
                    "source_city": self.source_city,
                    "target_city": self.target_city,
                    "home_location_id": home_location_id,
                    "work_location_id": work_location_id,
                    "source_home_lon": _require_finite(
                        source_home_lon, "source_home_lon"
                    ),
                    "source_home_lat": _require_finite(
                        source_home_lat, "source_home_lat"
                    ),
                    "source_work_lon": _require_finite(
                        source_work_lon, "source_work_lon"
                    ),
                    "source_work_lat": _require_finite(
                        source_work_lat, "source_work_lat"
                    ),
                    "candidate_home_node": h_node,
                    "candidate_home_lon": h_lon,
                    "candidate_home_lat": h_lat,
                    "candidate_work_node": w_node,
                    "candidate_work_lon": w_lon,
                    "candidate_work_lat": w_lat,
                    "candidate_index": int(idx),
                    "geometry_rank": int(idx),
                    "geometry_raw_error": _require_finite(err, f"{where} raw_err"),
                    "geometry_normalized_score": _require_finite(
                        gnorm, f"{where} gnorm_out"
                    ),
                    "home_context_similarity": home_sim,
                    "work_context_similarity": work_sim,
                    "pair_context_similarity": pair_sim,
                    "final_score": _require_finite(final, f"{where} final_out"),
                    "selected_before_context": selected_before,
                    "selected_after_context": selected_after,
                    "source_home_fingerprint_json": json.dumps(
                        src_home_fp, sort_keys=True
                    ),
                    "source_work_fingerprint_json": json.dumps(
                        src_work_fp, sort_keys=True
                    ),
                    "candidate_home_fingerprint_json": json.dumps(h_fp, sort_keys=True),
                    "candidate_work_fingerprint_json": json.dumps(w_fp, sort_keys=True),
                    "source_home_work_distance_m": src_hw_dist,
                    "candidate_home_work_distance_m": _require_finite(
                        cand_hw_dist, f"{where} cand_hw_dist"
                    ),
                    "home_work_distance_error_component": _require_finite(
                        hw_dist_err, f"{where} hw_dist_err"
                    ),
                    "imn_scale_penalty_component": _require_finite(
                        scale_pen, f"{where} scale_pen"
                    ),
                    "in_geometry_shortlist": in_shortlist,
                }
            )

        # Final ranks over diagnostic finals (mapping choice unchanged).
        finals = np.asarray([r["final_score"] for r in rows_out], dtype=float)
        order = np.argsort(-finals)
        ranks = np.empty(n, dtype=int)
        ranks[order] = np.arange(n)
        for i, rec in enumerate(rows_out):
            rec["final_rank"] = int(ranks[i])

        with self._all_hw_path.open("a", encoding="utf-8") as f:
            for rec in rows_out:
                f.write(json.dumps(rec) + "\n")
                self._n_all_hw_rows += 1

    def finalize(self) -> None:
        if not self._summary_rows:
            fieldnames = [
                "user_id",
                "source_city",
                "target_city",
                "source_location_id",
                "activity_label",
                "mapping_kind",
                "anchor_source",
                "source_lon",
                "source_lat",
                "chosen_before_context_node",
                "chosen_after_context_node",
                "rank_before_context",
                "rank_after_context",
                "geometry_score_before_context",
                "context_similarity_chosen",
                "final_score_chosen",
                "candidate_count_total",
                "candidate_count_reranked",
                "urban_context_radius_m",
                "urban_context_top_k",
                "geometry_weight",
                "context_weight",
            ]
            with self._summary_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        else:
            fieldnames = list(self._summary_rows[0].keys())
            with self._summary_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(self._summary_rows)

        if not self._hw_rows:
            hw_fields = [
                "user_id",
                "source_city",
                "target_city",
                "home_location_id",
                "work_location_id",
                "chosen_before_context_home",
                "chosen_before_context_work",
                "chosen_after_context_home",
                "chosen_after_context_work",
                "rank_before_context",
                "rank_after_context",
                "geometry_score_before_context",
                "home_context_similarity",
                "work_context_similarity",
                "pair_context_similarity",
                "final_score_chosen",
            ]
            with self._hw_summary_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=hw_fields).writeheader()
        else:
            hw_fields = list(self._hw_rows[0].keys())
            with self._hw_summary_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=hw_fields)
                w.writeheader()
                w.writerows(self._hw_rows)

        self._meta["n_mapped_locations"] = len(self._summary_rows)
        self._meta["n_home_work_pairs"] = len(self._hw_rows)
        self._meta["n_all_location_candidate_rows"] = self._n_all_loc_rows
        self._meta["n_all_home_work_pair_candidate_rows"] = self._n_all_hw_rows
        self._meta_path.write_text(json.dumps(self._meta, indent=2), encoding="utf-8")
        print(
            f"  ✓ Urban-context logs written under {self.log_dir} "
            f"({len(self._summary_rows)} location rows, "
            f"{len(self._hw_rows)} home/work pair rows; "
            f"full-candidate rows: loc={self._n_all_loc_rows}, "
            f"hw={self._n_all_hw_rows})"
        )
