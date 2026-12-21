"""
Shared OSM tag → activity taxonomy for POI enrichment and activity pools.

Used by ``src/spatial/osm_context.py`` / ``add_poi_to_imns.py`` (per-location POI
vectors) and ``src/spatial/activity_pools.py`` (target-city candidate node pools).

Iteration order in ``ACTIVITY_TAGS`` defines deterministic tag→activity priority
(first match wins). Home/work pools use separate landuse logic in activity_pools.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

# Keys are activity labels; values are lists of (osm_key, [values]) tuples.
ACTIVITY_TAGS: Dict[str, List[Tuple[str, List[str]]]] = {
    "transit": [
        (
            "amenity",
            [
                "parking",
                "taxi",
                "fuel",
                "parking_entrance",
                "parking_exit",
                "parking_access",
                "car_rental",
                "bicycle_rental",
                "bus_station",
                "bicycle_parking",
                "motorcycle_parking",
                "ferry_terminal",
                "kick-scooter_parking",
                "motorcycle_rental",
                "taxi_rank",
            ],
        ),
        ("public_transport", ["station", "stop_position", "platform"]),
        ("railway", ["station", "halt", "stop", "tram_stop"]),
        ("highway", ["bus_stop", "bus_station"]),
        ("aeroway", ["aerodrome", "terminal"]),
    ],
    "health": [
        (
            "amenity",
            [
                "pharmacy",
                "clinic",
                "hospital",
                "dentist",
                "doctors",
                "veterinary",
                "nursing_home",
                "health_post",
            ],
        ),
        ("healthcare", ["centre", "clinic", "hospital"]),
    ],
    "admin": [
        (
            "amenity",
            [
                "post_office",
                "police",
                "fire_station",
                "townhall",
                "courthouse",
                "waste_disposal",
                "social_facility",
                "shelter",
                "community_centre",
                "public_bookcase",
                "events_venue",
                "prison",
                "archive",
                "mortuary",
                "public_building",
                "crematorium",
                "payment_centre",
                "meeting_room",
                "reception_desk",
                "group_home",
                "dormitory",
            ],
        ),
        ("office", ["government", "administrative"]),
    ],
    "work": [
        # POI vector / activity-pool class only; stay label assigned via IMN anchor override.
        ("office", ["company"]),
    ],
    "finance": [
        ("amenity", ["bank", "atm", "bureau_de_change", "money_transfer"]),
    ],
    "eat": [
        (
            "amenity",
            [
                "restaurant",
                "cafe",
                "fast_food",
                "pub",
                "bar",
                "ice_cream",
                "biergarten",
                "food_court",
                "canteen",
            ],
        ),
    ],
    "utility": [
        (
            "amenity",
            [
                "telephone",
                "recycling",
                "drinking_water",
                "toilets",
                "vending_machine",
                "charging_station",
                "compressed_air",
                "sanitary_dump_station",
                "water_point",
                "bicycle_repair_station",
                "vacuum_cleaner",
                "parcel_locker",
            ],
        ),
        ("man_made", ["water_tower", "wastewater_plant", "works"]),
        ("power", ["substation", "plant"]),
    ],
    "school": [
        (
            "amenity",
            [
                "library",
                "school",
                "kindergarten",
                "college",
                "university",
                "music_school",
                "driving_school",
                "childcare",
                "research_institute",
                "language_school",
            ],
        ),
    ],
    "leisure": [
        (
            "amenity",
            [
                "cinema",
                "theatre",
                "nightclub",
                "studio",
                "events_venue",
                "gambling",
                "public_bath",
                "watering_place",
                "auditorium",
            ],
        ),
        (
            "leisure",
            [
                "park",
                "playground",
                "pitch",
                "sports_centre",
                "stadium",
                "swimming_pool",
                "garden",
                "picnic_table",
                "fitness_station",
                "nature_reserve",
            ],
        ),
        ("tourism", ["hotel", "hostel", "guest_house", "museum", "attraction", "viewpoint"]),
        ("amenity", ["place_of_worship"]),
    ],
    "shop": [
        ("amenity", ["marketplace", "mall"]),
        (
            "shop",
            [
                "supermarket",
                "convenience",
                "mall",
                "department_store",
                "bakery",
                "beverages",
                "alcohol",
                "butcher",
                "greengrocer",
                "kiosk",
                "clothes",
                "shoes",
                "electronics",
                "hardware",
                "doityourself",
                "furniture",
                "books",
                "sports",
                "outdoor",
                "variety_store",
                "stationery",
                "beauty",
                "chemist",
                "jewelry",
                "gift",
                "hairdresser",
                "optician",
                "pet",
                "tailor",
                "massage",
            ],
        ),
    ],
}

# When ``other`` wins the POI vector argmax, use 2nd-best known class if strong enough.
SECOND_BEST_OTHER_RATIO = 0.50

# Stay labels assigned only via IMN anchor override, never from POI argmax/second-best.
STRUCTURAL_ANCHOR_LABELS = ("home", "work")

ACTIVITY_LABELS: List[str] = [
    "home",
    "work",
    "eat",
    "school",
    "health",
    "shop",
    "leisure",
    "transit",
    "utility",
    "admin",
    "finance",
    "unknown",
]


def ordered_tag_rules(
    activity_tags: Dict[str, List[Tuple[str, List[str]]]] | None = None,
) -> List[Tuple[str, str, str]]:
    """(osm_key, osm_value, activity) in stable ACTIVITY_TAGS priority order."""
    tags = activity_tags if activity_tags is not None else ACTIVITY_TAGS
    rules: List[Tuple[str, str, str]] = []
    for activity, kv_list in tags.items():
        for key, values in kv_list:
            for value in values:
                rules.append((key, value, activity))
    return rules


def tags_combined(
    activity_tags: Dict[str, List[Tuple[str, List[str]]]] | None = None,
) -> Dict[str, List[str]]:
    """Union of OSM keys/values referenced by the taxonomy (for Overpass queries)."""
    tags = activity_tags if activity_tags is not None else ACTIVITY_TAGS
    tag_keys: set[str] = set()
    for kv_list in tags.values():
        for key, _values in kv_list:
            tag_keys.add(key)
    combined: Dict[str, List[str]] = {}
    for key in sorted(tag_keys):
        values: set[str] = set()
        for kv_list in tags.values():
            for k, vals in kv_list:
                if k == key:
                    values.update(vals)
        combined[key] = sorted(values)
    return combined


def tag_value_to_activity(
    activity_tags: Dict[str, List[Tuple[str, List[str]]]] | None = None,
) -> Dict[str, Dict[str, str]]:
    """Map osm_key -> {osm_value -> activity_label}."""
    tags = activity_tags if activity_tags is not None else ACTIVITY_TAGS
    out: Dict[str, Dict[str, str]] = defaultdict(dict)
    for activity, kv_list in tags.items():
        for key, values in kv_list:
            for v in values:
                out[key][v] = activity
    return dict(out)


def poi_class_schema(
    activity_tags: Dict[str, List[Tuple[str, List[str]]]] | None = None,
) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """
    POI vector layout used by ``add_poi_to_imns.py``.

    Returns (poi_classes, activity_to_class_id, class_id_to_activity).
    Class id 0 is always ``other``; known activities get ids 1..N sorted by name.
    """
    tags = activity_tags if activity_tags is not None else ACTIVITY_TAGS
    activity_labels_no_other = sorted(set(tags.keys()))
    activity_to_class_id = {activity: i + 1 for i, activity in enumerate(activity_labels_no_other)}
    activity_to_class_id["other"] = 0
    class_id_to_activity = {cid: act for act, cid in activity_to_class_id.items()}
    max_class_id = max(class_id_to_activity.keys()) if class_id_to_activity else 0
    poi_classes = [class_id_to_activity.get(i, "other") for i in range(max_class_id + 1)]
    return poi_classes, activity_to_class_id, class_id_to_activity


def classify_feature_row(
    row: Mapping[str, Any],
    tag_map: Optional[Dict[str, Dict[str, str]]] = None,
    *,
    activity_tags: Optional[Dict[str, List[Tuple[str, List[str]]]]] = None,
) -> str:
    """Map one OSM feature row to an activity class id label (``other`` if unmatched)."""
    mapping = tag_map if tag_map is not None else tag_value_to_activity(activity_tags)
    keys = row.keys() if hasattr(row, "keys") else ()
    for key in mapping.keys():
        if key not in keys:
            continue
        val = row.get(key) if hasattr(row, "get") else row[key]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        if isinstance(val, (list, tuple, set)):
            for v in val:
                if v in mapping[key]:
                    return mapping[key][v]
        elif val in mapping[key]:
            return mapping[key][val]
    return "other"


def _vector_for_poi_labeling(
    vec: np.ndarray | List[float],
    poi_classes: List[str],
    *,
    loc_id: Any = None,
    home_id: Any = None,
    work_id: Any = None,
    structural_anchors_only: bool = True,
) -> np.ndarray:
    """
    POI vector used for label assignment.

    ``home`` / ``work`` are IMN structural anchors only; mask those class counts
    unless this location is the corresponding anchor (override applies afterward).
    """
    arr = np.asarray(vec, dtype=float)
    if not structural_anchors_only:
        return arr
    out = arr.copy()
    if loc_id != home_id and "home" in poi_classes:
        out[poi_classes.index("home")] = 0.0
    if loc_id != work_id and "work" in poi_classes:
        out[poi_classes.index("work")] = 0.0
    return out


def poi_vector_stats(
    vec: np.ndarray | List[float],
    poi_classes: List[str],
) -> Dict[str, Any]:
    """Summarize a POI count vector for label assignment."""
    arr = np.asarray(vec, dtype=float)
    other_idx = poi_classes.index("other") if "other" in poi_classes else 0
    vec_sum = float(arr.sum())
    if vec_sum <= 0:
        return {
            "vec_sum": 0.0,
            "top_raw": None,
            "other_count": 0.0,
            "max_non_other": 0.0,
            "second_class": None,
            "second_count": 0.0,
        }
    top_idx = int(np.argmax(arr))
    top_raw = poi_classes[top_idx] if top_idx < len(poi_classes) else "other"
    other_count = float(arr[other_idx]) if 0 <= other_idx < len(arr) else 0.0
    non_other = arr.copy()
    if 0 <= other_idx < len(non_other):
        non_other[other_idx] = 0.0
    max_non_other = float(non_other.max())
    second_idx = int(np.argmax(non_other)) if max_non_other > 0 else -1
    second_class = poi_classes[second_idx] if second_idx >= 0 else None
    second_count = float(non_other[second_idx]) if second_idx >= 0 else 0.0
    return {
        "vec_sum": vec_sum,
        "top_raw": top_raw,
        "other_count": other_count,
        "max_non_other": max_non_other,
        "second_class": second_class,
        "second_count": second_count,
    }


def activity_label_from_poi_vector(
    vec: np.ndarray | List[float],
    poi_classes: List[str],
    *,
    home_id: Any = None,
    work_id: Any = None,
    loc_id: Any = None,
    second_other_ratio: float = SECOND_BEST_OTHER_RATIO,
    structural_anchors_only: bool = True,
) -> str:
    """
    Assign a stay activity label from a POI count vector.

    Home/work overrides apply after POI-based assignment (same order as legacy enrich).
    POI counts for ``home`` / ``work`` classes do not assign those labels unless the
    location is the IMN anchor (``office=company`` still counts in vectors / pools).
    """
    labeling_vec = _vector_for_poi_labeling(
        vec,
        poi_classes,
        loc_id=loc_id,
        home_id=home_id,
        work_id=work_id,
        structural_anchors_only=structural_anchors_only,
    )
    stats = poi_vector_stats(labeling_vec, poi_classes)
    if stats["vec_sum"] <= 0:
        label = "unknown"
    elif stats["top_raw"] == "other":
        other_count = stats["other_count"]
        if other_count > 0 and stats["max_non_other"] / other_count >= second_other_ratio:
            label = str(stats["second_class"])
        else:
            label = "unknown"
    else:
        label = str(stats["top_raw"])

    if loc_id is not None and loc_id == home_id:
        return "home"
    if loc_id is not None and loc_id == work_id:
        return "work"
    return label


def merge_activity_tags(
    base: Dict[str, List[Tuple[str, List[str]]]],
    extra: Dict[str, List[Tuple[str, List[str]]]],
) -> Dict[str, List[Tuple[str, List[str]]]]:
    """Return a copy of ``base`` with ``extra`` tag tuples appended per activity."""
    merged: Dict[str, List[Tuple[str, List[str]]]] = {
        act: [(k, list(vs)) for k, vs in kv_list] for act, kv_list in base.items()
    }
    for activity, kv_list in extra.items():
        if activity not in merged:
            merged[activity] = []
        for key, values in kv_list:
            existing = next((i for i, (k, _) in enumerate(merged[activity]) if k == key), None)
            if existing is not None:
                cur = set(merged[activity][existing][1])
                cur.update(values)
                merged[activity][existing] = (key, sorted(cur))
            else:
                merged[activity].append((key, list(values)))
    return merged
