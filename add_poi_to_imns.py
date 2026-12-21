#!/usr/bin/env python3
"""
Add POI (Point of Interest) data to IMN files.

Thin CLI wrapper around ``src.spatial.osm_context``.

Uses the shared taxonomy ``src.config.activity_taxonomy.ACTIVITY_TAGS`` (same as
generation activity pools). Output rows store:

  ``uid``, ``poi_classes``, ``poi_freq``, ``activity_label``

where ``activity_label`` is a per-location map materialized with the same rules as
``activity_label_from_poi_vector`` (other/unknown + structural home/work).
``poi_freq`` is kept for auditability. Home/work are IMN structural anchors
(``\"0\"`` / ``\"1\"``), not OSM POIs.

Usage:
    python3 add_poi_to_imns.py data/imn_generation/milan/imn.json.gz data/imn_generation/milan/imn_poi.json.gz \\
      --city milan --tile-grid 1 --buffer 200 \\
      --timing-json reports/milan_imn_build/poi_timing.json
    # Milan: try without --other-per-key first; add it only if Overpass fails/times out.

``--timing-json`` records OSM context retrieval + labelling wall times.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config.cities import city_bbox_lonlat, list_city_keys
from src.config.runtime_config import apply_runtime_config_file
from src.spatial.osm_context import add_poi_to_imns, configure_osmnx


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, _ = pre.parse_known_args()
    if known.config is not None:
        apply_runtime_config_file(known.config)
    parser = argparse.ArgumentParser(
        description=(
            "Add POI data to IMN files using ACTIVITY_TAGS "
            "(src/config/activity_taxonomy.py)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment YAML that registers cities.",
    )
    parser.add_argument("input_filename", type=str, help="Path to input IMN json.gz file")
    parser.add_argument("output_filename", type=str, help="Path to output POI json.gz file")
    parser.add_argument("--buffer", type=int, default=200, help="POI buffer distance in meters (default: 200)")
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        choices=list_city_keys(),
        help=(
            "Use CITY_CONFIGS[city] study bbox (lon/lat order "
            "min_lon,min_lat,max_lon,max_lat). Overridden by --bbox."
        ),
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        help=(
            "Fixed bbox as 'min_lon,min_lat,max_lon,max_lat'. "
            "Overrides --city. Preferred for paper runs over auto-bbox."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output POI file.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data",
        help=(
            "Directory for cached OSM Overpass pickles (default: data). "
            "Do not point this at data/spatial — that tree holds experiment graphs/population."
        ),
    )
    parser.add_argument(
        "--context-dir",
        type=str,
        default=None,
        help=(
            "Root directory for reusable classified OSM context "
            "(default: {cache-dir}/osm_context)."
        ),
    )
    parser.add_argument(
        "--area-name",
        type=str,
        default=None,
        help="Area name for the classified OSM context (default: output filename stem).",
    )
    parser.add_argument(
        "--force-context",
        action="store_true",
        help="Rebuild the classified OSM context even if it already exists.",
    )
    parser.add_argument(
        "--tile-grid",
        type=int,
        default=1,
        help=(
            "Split bbox into NxN tiles for OSM queries (default: 1 = single query). "
            "Use 2-4 for large cities like Shenzhen."
        ),
    )
    parser.add_argument(
        "--bbox-robust-quantile",
        type=float,
        default=0.01,
        help=(
            "Quantile trim for auto-bbox outlier suppression (default: 0.01 => 1%%..99%%). "
            "Used only when --bbox/--city are not provided."
        ),
    )
    parser.add_argument(
        "--bbox-robust-area-ratio-threshold",
        type=float,
        default=20.0,
        help=(
            "If raw auto-bbox area / robust-bbox area exceeds this threshold, "
            "use robust bbox automatically (default: 20)."
        ),
    )
    parser.add_argument(
        "--use-raw-autobbox",
        action="store_true",
        help="Force raw min/max auto-bbox even if outlier-robust bbox is safer.",
    )
    parser.add_argument(
        "--cache-key",
        type=str,
        default=None,
        help=(
            "Basename for OSM Overpass cache files (default: area-name / output stem). "
            "Use when writing to a new output path but reusing an existing OSM cache."
        ),
    )
    parser.add_argument(
        "--other-shards",
        type=int,
        default=1,
        help=(
            "Split 'other' tag query into shards per tile for heavy regions "
            "(default: 1, suggested: 3-5 for Shenzhen)."
        ),
    )
    parser.add_argument(
        "--other-per-key",
        action="store_true",
        help=(
            "Query each top-level OSM tag key separately per tile (more HTTP calls, "
            "much smaller Overpass payloads). Recommended for dense cities like Shenzhen "
            "when a combined query runs for hours."
        ),
    )
    parser.add_argument(
        "--requests-timeout",
        type=int,
        default=None,
        help="Set osmnx ox.settings.requests_timeout (seconds) before Overpass calls.",
    )
    parser.add_argument(
        "--verbose-osmnx",
        action="store_true",
        help="Print OSMnx logs (shows how many internal Overpass requests each download uses).",
    )
    parser.add_argument(
        "--no-overpass-rate-limit",
        action="store_true",
        help=(
            "Set osmnx ox.settings.overpass_rate_limit=False so OSMnx does not sleep for "
            "hours when the public Overpass /status endpoint returns a far-future slot "
            "(e.g. 'Pausing 14401 second(s)'). You may get 429/504; retry or use --overpass-url."
        ),
    )
    parser.add_argument(
        "--overpass-url",
        type=str,
        default=None,
        help="Override osmnx ox.settings.overpass_url (no trailing /interpreter).",
    )
    parser.add_argument(
        "--osmnx-cache-folder",
        type=str,
        default=None,
        help=(
            "Directory for OSMnx HTTP/response caches. Use an isolated path "
            "(not data/spatial) so downloads never overwrite experiment spatial data."
        ),
    )
    parser.add_argument(
        "--timing-json",
        type=str,
        default=None,
        help=(
            "Write per-stage wall-time JSON for the IMN labelling / POI stage "
            "(load / bbox / prepare_osm_context / label_imns / write). "
            "Preferred path: reports/<city>_imn_build/poi_timing.json."
        ),
    )
    parser.add_argument(
        "--osm-backend",
        type=str,
        choices=("overpass", "pbf"),
        default="pbf",
        help=(
            "Source OSM feature backend (default: pbf, official paper path: "
            "local Geofabrik PBF via osmium/pyosmium). "
            "Use --osm-backend overpass only for comparison/diagnostics. "
            "No silent fallback between backends."
        ),
    )
    parser.add_argument(
        "--pbf-cache-dir",
        type=str,
        default=None,
        help=(
            "Cache root for Geofabrik index + regional/bbox PBF extracts "
            "(default: {cache-dir}/pbf_cache). Only used with --osm-backend pbf."
        ),
    )
    parser.add_argument(
        "--pbf-feature-mode",
        type=str,
        choices=("full", "no_area", "nodes_only"),
        default="full",
        help=(
            "PBF parser feature set (default: full). "
            "no_area skips multipolygon area assembly; nodes_only keeps tagged "
            "nodes only."
        ),
    )
    parser.add_argument(
        "--pbf-no-download",
        action="store_true",
        help=(
            "With --osm-backend pbf, fail if the regional PBF is not already "
            "cached (do not download)."
        ),
    )
    parser.add_argument(
        "--pbf-region-id",
        type=str,
        default=None,
        help=(
            "Optional manual Geofabrik region id override (e.g. 'switzerland'). "
            "Not the default: auto-select still picks the smallest covering "
            "extract. Override contexts get a distinct context_id."
        ),
    )
    parser.add_argument(
        "--pbf-processing-mode",
        type=str,
        choices=("python_stream", "osmium_extract"),
        default="osmium_extract",
        help=(
            "PBF processing path (default: osmium_extract = official: osmium-tool "
            "bbox extract + tags-filter, then pyosmium). "
            "python_stream streams the regional PBF with pyosmium only."
        ),
    )
    parser.add_argument(
        "--osmium-bin",
        type=str,
        default=None,
        help=(
            "Path to osmium-tool binary for --pbf-processing-mode osmium_extract "
            "(e.g. ~/osmium-env/bin/osmium). If omitted, uses environment "
            "variable OSMIUM_BIN. No silent PATH search."
        ),
    )

    args = parser.parse_args()

    # Resolve paths before any delete/write so collisions are checked against
    # the real filesystem locations (even with --overwrite).
    in_path = Path(args.input_filename).expanduser().resolve()
    out_path = Path(args.output_filename).expanduser().resolve()
    timing_path = (
        Path(args.timing_json).expanduser().resolve()
        if args.timing_json
        else None
    )

    if out_path == in_path:
        print(
            f"ERROR: Refusing to use the same path for input and output "
            f"({in_path}). This is blocked even with --overwrite.",
            file=sys.stderr,
        )
        sys.exit(2)
    if timing_path is not None and timing_path in {in_path, out_path}:
        which = "input" if timing_path == in_path else "output"
        print(
            f"ERROR: Refusing --timing-json path that resolves to the same "
            f"location as the {which} file ({timing_path}). "
            f"This is blocked even with --overwrite.",
            file=sys.stderr,
        )
        sys.exit(2)

    if not in_path.is_file():
        print(
            f"ERROR: Input IMN file not found: {in_path}",
            file=sys.stderr,
        )
        sys.exit(2)

    if out_path.exists() and not args.overwrite:
        print(
            f"ERROR: Refusing to overwrite existing output: {out_path}\n"
            f"Pass --overwrite or choose a different output path.",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.osm_backend == "overpass":
        configure_osmnx(
            requests_timeout=args.requests_timeout,
            overpass_url=args.overpass_url,
            no_overpass_rate_limit=args.no_overpass_rate_limit,
            verbose_osmnx=args.verbose_osmnx,
            cache_folder=args.osmnx_cache_folder,
        )
    else:
        # PBF path must not depend on Overpass configuration.
        if args.overpass_url or args.no_overpass_rate_limit or args.osmnx_cache_folder:
            print(
                "NOTE: Overpass-only flags ignored for --osm-backend pbf "
                "(--overpass-url / --no-overpass-rate-limit / --osmnx-cache-folder).",
                file=sys.stderr,
            )

    bbox = None
    if args.bbox:
        try:
            parts = [float(v.strip()) for v in args.bbox.split(",")]
            if len(parts) != 4:
                raise ValueError
            min_lon, min_lat, max_lon, max_lat = parts
            if not (min_lon < max_lon and min_lat < max_lat):
                raise ValueError
            bbox = parts
        except Exception:
            print(
                "ERROR: --bbox must be 'min_lon,min_lat,max_lon,max_lat' with min<max.",
                file=sys.stderr,
            )
            sys.exit(2)
    elif args.city:
        min_lon, min_lat, max_lon, max_lat = city_bbox_lonlat(args.city)
        bbox = [min_lon, min_lat, max_lon, max_lat]
        print(
            f"Using CITY_CONFIGS[{args.city!r}] bbox lon/lat: "
            f"{min_lon},{min_lat},{max_lon},{max_lat}"
        )
    else:
        print(
            "WARNING: no --city/--bbox; auto-bbox from IMN locations will be used. "
            "For final paper runs prefer --city or an explicit --bbox.",
            file=sys.stderr,
        )

    context_root = args.context_dir
    if context_root is None:
        context_root = f"{args.cache_dir}/osm_context"

    # Only unlink after confirming the resolved input exists as a file.
    if args.overwrite and out_path.exists():
        out_path.unlink()

    add_poi_to_imns(
        input_filename=str(in_path),
        output_filename=str(out_path),
        buffer=args.buffer,
        bbox=bbox,
        output_dir=context_root,
        area_name=args.area_name,
        cache_dir=args.cache_dir,
        tile_grid=args.tile_grid,
        other_shards=args.other_shards,
        other_per_key=args.other_per_key,
        cache_key=args.cache_key,
        force_context=args.force_context,
        bbox_robust_quantile=args.bbox_robust_quantile,
        bbox_robust_area_ratio_threshold=args.bbox_robust_area_ratio_threshold,
        use_raw_autobbox=args.use_raw_autobbox,
        timing_json=str(timing_path) if timing_path is not None else None,
        osm_backend=args.osm_backend,
        pbf_cache_dir=args.pbf_cache_dir,
        pbf_feature_mode=args.pbf_feature_mode,
        pbf_allow_download=not bool(args.pbf_no_download),
        pbf_region_id=args.pbf_region_id,
        pbf_processing_mode=args.pbf_processing_mode,
        osmium_bin=args.osmium_bin,
    )
    print("\nDone!")


if __name__ == "__main__":
    main()
