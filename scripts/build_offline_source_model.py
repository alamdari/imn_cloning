#!/usr/bin/env python3
"""
Build source-side offline model artifacts (paper offline II + III).

Consumes final IMN + POI/activity-label files. Does not need target-city graphs.

Writes labeled IMNs, date-free timelines.json.gz, per-user duration/transition
distributions, and population-level duration/transition distributions (built
once from the prepared source-user pool).

Example:
  python3 scripts/build_offline_source_model.py \\
    --imn-file data/imn_generation/milan/imn.json.gz \\
    --poi-file data/imn_generation/milan/imn_poi.json.gz \\
    --output-dir data/offline_models \\
    --area-name milan
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.synthetic.offline_model import build_offline_source_model


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build source-side offline model (labeled IMNs, stays, distributions)."
    )
    p.add_argument("--imn-file", type=Path, required=True, help="Source IMN json.gz")
    p.add_argument(
        "--poi-file",
        type=Path,
        required=True,
        help="Source POI+activity_label json.gz from add_poi_to_imns.py",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory for offline models (area subfolder is created)",
    )
    p.add_argument("--area-name", type=str, required=True, help="Area name, e.g. milan")
    p.add_argument(
        "--timezone",
        type=str,
        default=None,
        help="Timezone name (default: CITY_CONFIGS[area-name].timezone)",
    )
    p.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="Optional cap on number of shared users (sampled with --seed)",
    )
    p.add_argument("--seed", type=int, default=42, help="Sampling seed for --max-users")
    args = p.parse_args()

    result = build_offline_source_model(
        imn_file=args.imn_file,
        poi_file=args.poi_file,
        output_dir=args.output_dir,
        area_name=args.area_name,
        timezone_name=args.timezone,
        max_users=args.max_users,
        seed=args.seed,
    )
    meta = result["metadata"]
    print()
    print(f"output: {result['output_dir']}")
    print(
        f"labeled={meta['n_labeled_imns']}, "
        f"timelines={meta['n_users_with_timelines']}, "
        f"labels={meta['activity_labels']}"
    )


if __name__ == "__main__":
    main()
