import os
import gzip
import json
import random
from typing import Any, Dict, Tuple

from src.io import imn_loading


def read_poi_data(filepath: str) -> Dict[Any, Dict]:
    poi_data = {}
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            poi_data[row['uid']] = row
    return poi_data


def load_datasets(paths) -> Tuple[Dict[Any, Dict], Dict[Any, Dict]]:
    # Load full IMNs
    print(f"Loading IMNs from {paths.imn_path}...")
    full_imns = imn_loading.read_imn(paths.imn_path)
    print(f"  ✓ Loaded {len(full_imns)} IMNs")

    # Load POI data (optional unless --poi points at an existing file)
    poi_data: Dict[Any, Dict] = {}
    poi_filter_active = False
    if paths.poi_path:
        if not os.path.isfile(paths.poi_path):
            print(
                f"  WARNING: --poi was provided but file does not exist: {paths.poi_path}\n"
                f"           POI enrichment will be skipped."
            )
        else:
            print(f"Loading POI data from {paths.poi_path}...")
            poi_data = read_poi_data(paths.poi_path)
            if not poi_data:
                raise ValueError(
                    f"POI file loaded zero users: {paths.poi_path}"
                )
            poi_filter_active = True
            print(f"  ✓ Loaded POI data for {len(poi_data)} users")
    else:
        print("  → No POI data provided (POI enrichment will be skipped)")

    if poi_filter_active:
        common_users = set(full_imns.keys()) & set(poi_data.keys())
        if not common_users:
            raise ValueError(
                "POI filtering left zero users: no overlap between IMN and POI user IDs "
                f"(IMN users: {len(full_imns)}, POI users: {len(poi_data)})"
            )
        print(f"  ✓ Found {len(common_users)} users with both IMN and POI data")
    else:
        common_users = set(full_imns.keys())
        print(f"  → Using all {len(common_users)} IMN users (no POI filtering)")

    only_user_id = getattr(paths, "only_user_id", None)
    if only_user_id is not None and str(only_user_id).strip() != "":
        want = str(only_user_id).strip()
        matched = [uid for uid in common_users if str(uid) == want]
        if not matched:
            # Helpful hint: show a few available ids
            sample_ids = sorted(str(u) for u in common_users)[:12]
            raise ValueError(
                f"--only-user-id {want!r} not found after IMN/POI intersection "
                f"({len(common_users)} eligible users). "
                f"Examples: {sample_ids}"
            )
        sampled_user_ids = matched
        print(
            f"  → --only-user-id={want}: processing exactly 1 user "
            f"(skipping --num-users sampling)"
        )
    elif paths.num_users is None:
        # Process all users
        sampled_user_ids = sorted(common_users)
        print(f"  → Processing ALL {len(sampled_user_ids)} users (no sampling)")
    elif len(common_users) > paths.num_users:
        # Sample requested number
        sampled_user_ids = random.sample(sorted(common_users), paths.num_users)
        print(f"  → Randomly sampled {paths.num_users} users for processing")
    else:
        # Use all available users (fewer than requested)
        sampled_user_ids = sorted(common_users)
        print(f"  → Using all {len(sampled_user_ids)} users (fewer than requested {paths.num_users})")

    # Filter to selected users
    imns = {uid: full_imns[uid] for uid in sampled_user_ids}
    poi_data_filtered = {uid: poi_data[uid] for uid in sampled_user_ids if uid in poi_data} if poi_data else {}

    print(f"✓ Ready to process {len(imns)} users\n")

    return imns, poi_data_filtered
