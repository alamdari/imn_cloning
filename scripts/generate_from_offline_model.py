#!/usr/bin/env python3
"""
Generate synthetic trajectories from an offline source model (online I–IV).

Consumes only offline artifacts + target spatial resources + generation params.
Does not read source POI files or recompute source labels/stays/population models.

Example:
  python3 scripts/generate_from_offline_model.py \\
    --offline-model-dir data/offline_models/milan \\
    --target-city milan \\
    --target-bbox 9.037056094214105,45.360634505246495,9.293801238853076,45.56933812654498 \\
    --output-dir data/generated \\
    --num-users 5 \\
    --seed 42 \\
    --start-date 2007-04-01 \\
    --spatial-randomness 0 \\
    --data-dir data_new/spatial
  # Default --mapping-strategy is samp_all_k90.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.config.cities import city_bbox_lonlat, list_city_keys
from src.config.runtime_config import apply_runtime_config_file
from src.spatial.mapping_strategy import MAPPING_STRATEGY_CHOICES
from src.synthetic.online_generation import (
    TRAJECTORY_OUTPUT_COMBINED,
    TRAJECTORY_OUTPUT_MODES,
    generate_from_offline_model,
)


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, _ = pre.parse_known_args()
    if known.config is not None:
        apply_runtime_config_file(known.config)
    p = argparse.ArgumentParser(
        description="Generate synthetic trajectories from offline source-model artifacts."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment YAML that registers cities and calendars.",
    )
    p.add_argument(
        "--offline-model-dir",
        type=Path,
        required=True,
        help="Directory with labeled_imns / timelines / distribution JSONs",
    )
    p.add_argument(
        "--target-city",
        type=str,
        required=True,
        choices=list_city_keys(),
        help="Target city key in CITY_CONFIGS",
    )
    p.add_argument(
        "--target-bbox",
        type=str,
        required=True,
        help="min_lon,min_lat,max_lon,max_lat (must match CITY_CONFIGS study bbox)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory for generation runs",
    )
    p.add_argument(
        "--start-date",
        type=str,
        required=True,
        help=(
            "Required YYYY-MM-DD. Output calendar date for offline day_offset 0; "
            "gaps between offsets are preserved. Not inferred from IMN timestamps."
        ),
    )
    p.add_argument("--num-users", type=int, default=None, help="Optional user cap")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spatial-randomness", type=float, default=0.0)
    p.add_argument("--population-mix", type=float, default=0.5)
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data_new/spatial"),
        help="Spatial resource cache root",
    )
    p.add_argument(
        "--source-city",
        type=str,
        default=None,
        help="Source timezone/city key (default: offline metadata area_name)",
    )
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument(
        "--mapping-strategy",
        type=str,
        default="samp_all_k90",
        choices=list(MAPPING_STRATEGY_CHOICES),
        help="IMN→OSM mapping strategy (default: samp_all_k90).",
    )
    p.add_argument(
        "--osm-backend",
        choices=["overpass", "pbf"],
        default="pbf",
        help="Backend for target amenity/landuse pools (default: pbf, official paper path).",
    )
    p.add_argument(
        "--pbf-cache-dir",
        type=Path,
        default=None,
        help="Geofabrik/osmium cache when --osm-backend=pbf.",
    )
    p.add_argument(
        "--pbf-processing-mode",
        choices=["osmium_extract", "python_stream"],
        default="osmium_extract",
    )
    p.add_argument(
        "--pbf-feature-mode",
        choices=["full", "no_area", "nodes_only"],
        default="full",
    )
    p.add_argument(
        "--pbf-allow-download",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--pbf-region-id", type=str, default=None)
    p.add_argument(
        "--osmium-bin",
        type=str,
        default=None,
        help="osmium-tool binary (required for osmium_extract).",
    )
    p.add_argument(
        "--trajectory-output-mode",
        type=str,
        default=TRAJECTORY_OUTPUT_COMBINED,
        choices=list(TRAJECTORY_OUTPUT_MODES),
        help=(
            "combined: one synthetic_trajectories.csv (default). "
            "per_user: synthetic_trajectories/user_{uid}_{target}_trajectory.csv "
            "for IMN builders / experiment layout."
        ),
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            "If set, write outputs directly into this directory "
            "(skips {output-dir}/{run-name}/ nesting). Used by the experiment runner."
        ),
    )
    args = p.parse_args()

    try:
        bbox = [float(x.strip()) for x in args.target_bbox.split(",")]
    except ValueError as exc:
        raise SystemExit(
            "ERROR: --target-bbox must be min_lon,min_lat,max_lon,max_lat"
        ) from exc

    # Helpful default hint when users omit commas incorrectly.
    if len(bbox) != 4:
        expected = city_bbox_lonlat(args.target_city)
        raise SystemExit(
            f"ERROR: --target-bbox must have 4 values; "
            f"CITY_CONFIGS[{args.target_city}] lon/lat bbox is {list(expected)}"
        )

    result = generate_from_offline_model(
        offline_model_dir=args.offline_model_dir,
        target_city=args.target_city,
        target_bbox=bbox,
        output_dir=args.output_dir,
        start_date=args.start_date,
        num_users=args.num_users,
        seed=args.seed,
        spatial_randomness=args.spatial_randomness,
        population_mix=args.population_mix,
        data_dir=args.data_dir,
        source_city=args.source_city,
        run_name=args.run_name,
        mapping_strategy=args.mapping_strategy,
        osm_backend=args.osm_backend,
        pbf_cache_dir=args.pbf_cache_dir,
        pbf_processing_mode=args.pbf_processing_mode,
        pbf_feature_mode=args.pbf_feature_mode,
        pbf_allow_download=args.pbf_allow_download,
        pbf_region_id=args.pbf_region_id,
        osmium_bin=args.osmium_bin,
        trajectory_output_mode=args.trajectory_output_mode,
        results_dir=args.results_dir,
    )
    meta = result["metadata"]
    print(
        f"users_generated={meta['n_users_generated']} "
        f"gps_points={meta['n_gps_points']} "
        f"mode={meta.get('trajectory_output_mode')} "
        f"out={result['run_dir']}"
    )


if __name__ == "__main__":
    main()
