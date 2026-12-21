from typing import Any, Dict


class EnrichError(ValueError):
    """Malformed POI labelling / IMN enrichment input."""


def enrich_imn_with_poi(imn: Dict, poi_info: Dict) -> Dict:
    """Attach precomputed POI ``activity_label`` values onto IMN locations.

    Requires a final-format POI record with ``activity_label`` (no vector fallback).
    Home/work structural anchors must already be labelled ``home`` / ``work``.
    """
    uid = imn.get("uid", poi_info.get("uid") if poi_info else None)
    if not poi_info:
        raise EnrichError(f"Missing POI info for uid={uid!r}")
    if "activity_label" not in poi_info:
        raise EnrichError(
            f"POI record for uid={poi_info.get('uid', uid)!r} missing required "
            "field activity_label. Rebuild with add_poi_to_imns.py."
        )
    labels = poi_info["activity_label"]
    if not isinstance(labels, dict) or not labels:
        raise EnrichError(
            f"POI record for uid={poi_info.get('uid', uid)!r} has empty/invalid "
            "activity_label (expected non-empty {{loc_id: label}} map)"
        )

    home_id = str(imn.get("home", "0"))
    work_id = str(imn.get("work", "1"))
    locations = imn.get("locations")
    if not isinstance(locations, dict) or not locations:
        raise EnrichError(f"IMN uid={uid!r} has empty/invalid locations")

    enriched: Dict[Any, Dict] = {}
    for loc_id, loc in locations.items():
        loc_key = str(loc_id)
        if loc_key not in labels:
            raise EnrichError(
                f"uid={uid!r} location {loc_key!r} missing from POI activity_label"
            )
        label = str(labels[loc_key])
        if loc_key == home_id:
            if label != "home":
                raise EnrichError(
                    f"uid={uid!r} home location {loc_key!r} has "
                    f"activity_label={label!r}, expected 'home'"
                )
            label = "home"
        elif loc_key == work_id:
            if label != "work":
                raise EnrichError(
                    f"uid={uid!r} work location {loc_key!r} has "
                    f"activity_label={label!r}, expected 'work'"
                )
            label = "work"
        enriched[loc_id] = {**loc, "activity_label": label}

    imn["locations"] = enriched
    return imn
