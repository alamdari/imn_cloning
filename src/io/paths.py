"""CLI and path layout for the IMN-cloning pipeline."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional, Tuple

from src.config.cities import CITY_CONFIGS, list_city_keys
from src.spatial.mapping_strategy import MAPPING_STRATEGY_CHOICES
from src.spatial.resources import DEFAULT_SPATIAL_DATA_DIR

# Fixed layout under results_dir when visual artifacts are enabled.
VISUAL_ARTIFACTS_ROOT = "visual_artifacts"
PROB_REPORTS_DIR = os.path.join(VISUAL_ARTIFACTS_ROOT, "probability_reports")
TIMELINE_VIS_DIR = os.path.join(VISUAL_ARTIFACTS_ROOT, "timeline_visualizations")
MAPS_DIR = os.path.join(VISUAL_ARTIFACTS_ROOT, "maps")

def _city_choices() -> list[str]:
    return list_city_keys()


@dataclass
class PathsConfig:
    """Resolved paths and run options (from CLI or programmatic construction)."""

    imn_path: str
    target_city: str
    source_city: Optional[str] = None
    poi_path: Optional[str] = None
    results_dir: str = "./results"
    num_users: Optional[int] = None
    spatial_randomness: float = 0.0
    data_dir: str = DEFAULT_SPATIAL_DATA_DIR
    population_mix: float = 0.5
    original_trajectories_dir: Optional[str] = None
    generate_visual_artifacts: bool = False
    experiment_timing_json: Optional[str] = None
    urban_context_rerank: bool = False
    urban_context_top_k: int = 40
    urban_context_geometry_weight: float = 0.8
    urban_context_context_weight: float = 0.2
    urban_context_log_dir: Optional[str] = None
    only_user_id: Optional[str] = None
    # Named IMN→OSM mapping strategy (default legacy = unchanged production mapper).
    mapping_strategy: str = "legacy"
    # Target amenity/landuse pools: local Geofabrik PBF (official paper default).
    osm_backend: str = "pbf"
    pbf_cache_dir: Optional[str] = None
    pbf_processing_mode: str = "osmium_extract"
    pbf_feature_mode: str = "full"
    pbf_allow_download: bool = True
    pbf_region_id: Optional[str] = None
    osmium_bin: Optional[str] = None

    def visual_root(self) -> str:
        return os.path.join(self.results_dir, VISUAL_ARTIFACTS_ROOT)

    def prob_dir(self) -> str:
        return os.path.join(self.results_dir, PROB_REPORTS_DIR)

    def vis_dir(self) -> str:
        return os.path.join(self.results_dir, TIMELINE_VIS_DIR)

    def maps_dir(self) -> str:
        return os.path.join(self.results_dir, MAPS_DIR)

    def effective_source_city(self) -> str:
        """City key for source IMN calendar-day / timezone handling."""
        return self.source_city or self.target_city

    def urban_context_config(self):
        """Build UrbanContextConfig from CLI/path fields (validated when enabled)."""
        from src.spatial.urban_context import UrbanContextConfig

        cfg = UrbanContextConfig(
            enabled=bool(self.urban_context_rerank),
            top_k=int(self.urban_context_top_k),
            geometry_weight=float(self.urban_context_geometry_weight),
            context_weight=float(self.urban_context_context_weight),
            log_dir=self.urban_context_log_dir,
        )
        if cfg.enabled:
            cfg.validate()
        return cfg

    def spatial_osm_kwargs(self) -> dict:
        """Kwargs for ``ensure_spatial_resources`` (activity/landuse backend only)."""
        return {
            "osm_backend": self.osm_backend,
            "pbf_cache_dir": self.pbf_cache_dir,
            "pbf_processing_mode": self.pbf_processing_mode,
            "pbf_feature_mode": self.pbf_feature_mode,
            "pbf_allow_download": bool(self.pbf_allow_download),
            "pbf_region_id": self.pbf_region_id,
            "osmium_bin": self.osmium_bin,
        }


def ensure_output_structure(paths: PathsConfig) -> None:
    os.makedirs(paths.results_dir, exist_ok=True)
    os.makedirs(os.path.join(paths.results_dir, "synthetic_trajectories"), exist_ok=True)
    if paths.generate_visual_artifacts:
        os.makedirs(paths.prob_dir(), exist_ok=True)
        os.makedirs(paths.vis_dir(), exist_ok=True)
        os.makedirs(paths.maps_dir(), exist_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic timelines from IMNs.")

    # Core inputs
    parser.add_argument("--imn", required=True, help="Path to IMN file.")
    parser.add_argument(
        "--target-city",
        required=True,
        choices=_city_choices(),
        help="Target city for spatial simulation (OSM graph, mapping, routing).",
    )
    parser.add_argument(
        "--source-city",
        default=None,
        choices=_city_choices(),
        help=(
            "Source city for IMN stay reconstruction (timezone, day boundaries). "
            "Defaults to --target-city (local clone). Set for remote runs, e.g. "
            "shenzhen20km IMN with --target-city milan."
        ),
    )
    parser.add_argument(
        "--poi",
        default=None,
        help="Path to POI enrichment data (optional).",
    )
    parser.add_argument(
        "--results-dir",
        default="./results",
        help="Base directory for results.",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_SPATIAL_DATA_DIR,
        help=(
            "Unified cache for spatial resources (per-city graph/pools pickles; "
            f"global population TIFF under {DEFAULT_SPATIAL_DATA_DIR}/shared/). "
            "Safe to reuse across experiments and target cities."
        ),
    )
    parser.add_argument(
        "--num-users",
        type=int,
        default=None,
        help="Number of users to randomly sample (default: all users).",
    )
    parser.add_argument(
        "--only-user-id",
        type=str,
        default=None,
        help=(
            "If set, process only this user id (after IMN/POI intersection, "
            "before --num-users sampling). Fails if the user is absent. "
            "Useful for single-user urban-context diagnostic runs."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for Python random and NumPy (reproducible sampling).",
    )
    parser.add_argument(
        "--spatial-randomness",
        type=float,
        default=0.0,
        help="Randomness level for spatial simulation, 0.0–1.0 (default: 0.0).",
    )
    parser.add_argument(
        "--population-mix",
        type=float,
        default=0.5,
        help=(
            "Population-weighted activity pool sampling mix, 0.0–1.0 (default: 0.5). "
            "0.0 = uniform, 1.0 = fully population-weighted."
        ),
    )
    parser.add_argument(
        "--urban-context-rerank",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable urban-context fingerprint reranking after geometry scoring "
            "(default: off / ablation baseline)."
        ),
    )
    parser.add_argument(
        "--urban-context-top-k",
        type=int,
        default=40,
        help="Top-K geometrically plausible candidates to rerank (default: 40).",
    )
    parser.add_argument(
        "--urban-context-geometry-weight",
        type=float,
        default=0.8,
        help="Weight for normalized geometry score in final blend (default: 0.8).",
    )
    parser.add_argument(
        "--urban-context-context-weight",
        type=float,
        default=0.2,
        help="Weight for urban-context cosine similarity in final blend (default: 0.2).",
    )
    parser.add_argument(
        "--urban-context-log-dir",
        type=str,
        default=None,
        help=(
            "If set, write urban-context reranker diagnostics under this directory "
            "(summary CSV + shortlist JSONL, plus heavy full-candidate JSONL tables). "
            "Full candidate logs are intended only for small single-user diagnostic "
            "runs (pair with --only-user-id)."
        ),
    )
    parser.add_argument(
        "--mapping-strategy",
        default="legacy",
        choices=list(MAPPING_STRATEGY_CHOICES),
        help=(
            "IMN→OSM mapping strategy (default: legacy production mapper). "
            "samp_all_k90 is also a production strategy; other non-legacy names "
            "remain diagnostic and may load diagnose_scripts."
        ),
    )
    parser.add_argument(
        "--original-trajectories-dir",
        type=str,
        default=None,
        help=(
            "Directory with original GPS trajectories (user_{id}_trajectories.json). "
            "Required for original-city / split maps when --generate-visual-artifacts is set."
        ),
    )

    # Experimental / diagnostic (non-core)
    parser.add_argument(
        "--experiment-timing-json",
        type=str,
        default=None,
        help="If set, write pipeline sub-step wall times (JSON) for benchmarking.",
    )
    parser.add_argument(
        "--generate-visual-artifacts",
        action="store_true",
        default=False,
        help=(
            "Generate optional visual/debug artifacts under results_dir/visual_artifacts/ "
            "(probability reports, timeline PNGs, interactive maps). "
            "Default: CSV-focused output only."
        ),
    )
    parser.add_argument(
        "--osm-backend",
        choices=["overpass", "pbf"],
        default="pbf",
        help=(
            "Backend for target amenity/activity pools and home/work landuse "
            "(default: pbf, official paper path). Use overpass only for "
            "comparison/diagnostics. Road graph remains OSMnx/GraphML either way."
        ),
    )
    parser.add_argument(
        "--pbf-cache-dir",
        type=str,
        default=None,
        help="Geofabrik/osmium cache root when --osm-backend=pbf (default: <data-dir>/pbf_cache).",
    )
    parser.add_argument(
        "--pbf-processing-mode",
        choices=["osmium_extract", "python_stream"],
        default="osmium_extract",
        help="PBF processing mode (default: osmium_extract).",
    )
    parser.add_argument(
        "--pbf-feature-mode",
        choices=["full", "no_area", "nodes_only"],
        default="full",
        help="pyosmium feature interpretation mode (default: full).",
    )
    parser.add_argument(
        "--pbf-allow-download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow Geofabrik regional PBF download on cache miss (default: allow).",
    )
    parser.add_argument(
        "--pbf-region-id",
        type=str,
        default=None,
        help="Optional Geofabrik region id override (e.g. dach, europe/italy/nord-ovest).",
    )
    parser.add_argument(
        "--osmium-bin",
        type=str,
        default=None,
        help=(
            "Path to osmium-tool binary for --pbf-processing-mode=osmium_extract. "
            "If omitted, uses environment variable OSMIUM_BIN "
            "(e.g. export OSMIUM_BIN=~/osmium-env/bin/osmium)."
        ),
    )

    return parser


def parse_args(argv=None) -> Tuple[PathsConfig, Optional[int]]:
    args = _build_parser().parse_args(argv)
    paths = PathsConfig(
        imn_path=args.imn,
        target_city=args.target_city,
        source_city=args.source_city,
        poi_path=args.poi,
        results_dir=args.results_dir,
        num_users=args.num_users,
        spatial_randomness=args.spatial_randomness,
        data_dir=args.data_dir,
        population_mix=args.population_mix,
        original_trajectories_dir=args.original_trajectories_dir,
        generate_visual_artifacts=args.generate_visual_artifacts,
        experiment_timing_json=args.experiment_timing_json,
        urban_context_rerank=args.urban_context_rerank,
        urban_context_top_k=args.urban_context_top_k,
        urban_context_geometry_weight=args.urban_context_geometry_weight,
        urban_context_context_weight=args.urban_context_context_weight,
        urban_context_log_dir=args.urban_context_log_dir,
        only_user_id=args.only_user_id,
        mapping_strategy=str(args.mapping_strategy or "legacy"),
        osm_backend=str(args.osm_backend or "pbf"),
        pbf_cache_dir=args.pbf_cache_dir,
        pbf_processing_mode=str(args.pbf_processing_mode or "osmium_extract"),
        pbf_feature_mode=str(args.pbf_feature_mode or "full"),
        pbf_allow_download=bool(args.pbf_allow_download),
        pbf_region_id=args.pbf_region_id,
        osmium_bin=args.osmium_bin,
    )
    return paths, args.seed
