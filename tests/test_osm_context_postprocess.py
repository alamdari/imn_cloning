"""Equivalence smoke tests for memory-efficient OSM context post-processing."""

from __future__ import annotations

import numpy as np
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from src.config.activity_taxonomy import (
    ACTIVITY_TAGS,
    classify_feature_row,
    poi_class_schema,
    tag_value_to_activity,
)
from src.spatial.osm_context import (
    RAW_FEATURE_STRUCTURAL_COLUMNS,
    TAGS_ALL_AMENITIES,
    TAGS_OTHER,
    _classify_features,
    _merge_duplicate_geometries,
    _merge_duplicate_osm_ids,
    _prune_raw_feature_columns,
    _relevant_raw_tag_keys,
)


def _legacy_merge_duplicate_geometries(gdf):
    """Pre-refactor implementation (for equivalence checks)."""
    if len(gdf) == 0 or "geometry" not in gdf.columns:
        return gdf

    tmp = gdf.copy()
    tmp["__geom_wkb"] = tmp["geometry"].apply(
        lambda geom: geom.wkb if geom is not None else None
    )
    tmp = tmp.copy()
    if tmp["__geom_wkb"].isna().all():
        return gdf

    merged_attrs = tmp.groupby("__geom_wkb", dropna=False, as_index=False).first()
    if "geometry" in merged_attrs.columns:
        merged_attrs = merged_attrs.drop(columns=["geometry"])
    merged_geom = tmp.drop_duplicates(subset=["__geom_wkb"], keep="first")[
        ["__geom_wkb", "geometry"]
    ]
    merged = merged_attrs.merge(merged_geom, on="__geom_wkb", how="left").drop(
        columns=["__geom_wkb"]
    )
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=getattr(gdf, "crs", None))


def _legacy_merge_duplicate_osm_ids(gdf):
    """Pre-refactor implementation (for equivalence checks)."""
    if len(gdf) == 0:
        return gdf
    if "element" not in gdf.columns or "id" not in gdf.columns:
        return gdf

    tmp = gdf.copy()
    tmp["element"] = tmp["element"].astype(str)
    tmp["id"] = tmp["id"].astype(str)
    tmp["__osm_uid"] = tmp["element"] + ":" + tmp["id"]
    tmp = tmp.copy()

    merged = tmp.groupby(
        ["__osm_uid", "element", "id"], dropna=False, as_index=False
    ).first()
    merged = merged.drop(columns=["__osm_uid"])
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=getattr(gdf, "crs", None))


def _legacy_classify_features(gdf: gpd.GeoDataFrame):
    """Pre-refactor classify (for equivalence checks)."""
    tag_map = tag_value_to_activity(ACTIVITY_TAGS)
    poi_classes, activity_to_class_id, _ = poi_class_schema(ACTIVITY_TAGS)
    out = gdf.copy()
    labels = []
    class_ids = []
    for _, feature in out.iterrows():
        label = classify_feature_row(feature, tag_map)
        labels.append(label)
        class_ids.append(int(activity_to_class_id.get(label, 0)))
    out["activity_label"] = labels
    out["class_id"] = class_ids
    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    return out, poi_classes


def _sorted_content_key(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Order-independent content fingerprint: WKB + sorted non-geometry cols."""
    out = gdf.copy()
    out["__wkb"] = out.geometry.apply(lambda g: g.wkb if g is not None else b"")
    cols = [c for c in out.columns if c not in {"geometry", "__wkb"}]
    # Normalize NA / types for stable compare
    for c in cols:
        if out[c].dtype == object:
            out[c] = out[c].astype(str)
    return out.sort_values(["__wkb"] + cols, kind="mergesort").reset_index(drop=True)


def _assert_gdf_content_equal(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame) -> None:
    assert len(a) == len(b)
    assert set(a.columns) == set(b.columns)
    sa = _sorted_content_key(a)
    sb = _sorted_content_key(b[a.columns])
    pd.testing.assert_frame_equal(
        sa.drop(columns=["geometry"]),
        sb.drop(columns=["geometry"]),
        check_dtype=False,
        check_like=False,
    )
    assert all(sa.geometry.geom_equals(sb.geometry))


def _fixture_osm_like() -> gpd.GeoDataFrame:
    """Small OSM-like frame with intentional osm-id and geometry duplicates."""
    rows = [
        # Duplicate OSM id; later row fills amenity missing on first (first() coalesces)
        {
            "element": "node",
            "id": 10,
            "amenity": np.nan,
            "shop": "bakery",
            "name": "A",
            "geometry": Point(8.54, 47.37),
        },
        {
            "element": "node",
            "id": 10,
            "amenity": "cafe",
            "shop": np.nan,
            "name": "A",
            "geometry": Point(8.54, 47.37),
        },
        # Same geometry as above but different OSM id → geometry merge later
        {
            "element": "node",
            "id": 11,
            "amenity": "bench",
            "shop": np.nan,
            "name": "B",
            "geometry": Point(8.54, 47.37),
        },
        # Distinct feature
        {
            "element": "way",
            "id": 20,
            "amenity": "school",
            "shop": np.nan,
            "name": "C",
            "geometry": Point(8.55, 47.38),
        },
        # Another duplicate osm id with int/str mix
        {
            "element": "way",
            "id": "20",
            "amenity": np.nan,
            "shop": np.nan,
            "name": "C2",
            "geometry": Point(8.55, 47.38),
        },
        # Unique leisure
        {
            "element": "node",
            "id": 30,
            "amenity": np.nan,
            "shop": np.nan,
            "name": "Park",
            "geometry": Point(8.56, 47.39),
            "leisure": "park",
        },
    ]
    # Ensure leisure column exists on all rows
    for r in rows:
        r.setdefault("leisure", np.nan)
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def test_merge_duplicate_osm_ids_matches_legacy():
    raw = _fixture_osm_like()
    legacy = _legacy_merge_duplicate_osm_ids(raw)
    modern = _merge_duplicate_osm_ids(raw)
    _assert_gdf_content_equal(legacy, modern)


def test_merge_duplicate_geometries_matches_legacy():
    raw = _fixture_osm_like()
    # Apply osm-id merge first like tiled pipeline
    mid = _legacy_merge_duplicate_osm_ids(raw)
    legacy = _legacy_merge_duplicate_geometries(mid)
    modern = _merge_duplicate_geometries(_merge_duplicate_osm_ids(raw))
    _assert_gdf_content_equal(legacy, modern)


def test_classify_matches_legacy_on_merged_fixture():
    raw = _fixture_osm_like()
    merged = _merge_duplicate_geometries(_merge_duplicate_osm_ids(raw))
    legacy, classes_l = _legacy_classify_features(merged)
    modern, classes_m = _classify_features(merged)
    assert classes_l == classes_m
    assert set(legacy.columns) == set(modern.columns)
    assert "activity_label" in modern.columns and "class_id" in modern.columns
    _assert_gdf_content_equal(legacy, modern)


def test_end_to_end_sorted_parquet_content_equivalent(tmp_path):
    """Same merged+classified content as legacy (order-independent)."""
    raw = _fixture_osm_like()
    legacy_merged = _legacy_merge_duplicate_geometries(
        _legacy_merge_duplicate_osm_ids(raw)
    )
    modern_merged = _merge_duplicate_geometries(_merge_duplicate_osm_ids(raw))
    legacy_cls, _ = _legacy_classify_features(legacy_merged)
    modern_cls, _ = _classify_features(modern_merged)

    leg_path = tmp_path / "legacy.parquet"
    mod_path = tmp_path / "modern.parquet"
    legacy_cls.to_parquet(leg_path, index=False)
    modern_cls.to_parquet(mod_path, index=False)

    leg = gpd.read_parquet(leg_path)
    mod = gpd.read_parquet(mod_path)
    _assert_gdf_content_equal(leg, mod)
    # Labels/class ids must match per geometry identity
    leg_s = _sorted_content_key(leg)
    mod_s = _sorted_content_key(mod)
    assert list(leg_s["activity_label"]) == list(mod_s["activity_label"])
    assert list(leg_s["class_id"]) == list(mod_s["class_id"])


# --- column pruning ---------------------------------------------------------

# OSMnx tag columns that carry no classification meaning (Overpass returns
# thousands of these for a city-sized bbox).
IRRELEVANT_OSM_COLUMNS = (
    "name",
    "addr:street",
    "addr:housenumber",
    "opening_hours",
    "wheelchair",
    "operator",
    "website",
    "phone",
    "source:date",
    "check_date:opening_hours",
    "nodes",
    "ways",
)


def _fixture_osm_like_wide() -> gpd.GeoDataFrame:
    """Fixture plus many irrelevant OSMnx tag columns, as Overpass returns them."""
    gdf = _fixture_osm_like()
    n = len(gdf)
    for i, col in enumerate(IRRELEVANT_OSM_COLUMNS):
        if col in gdf.columns:
            continue
        gdf[col] = [f"{col}-{j}" if (j + i) % 3 else np.nan for j in range(n)]
    return gdf


def _identity_records(gdf: gpd.GeoDataFrame) -> list:
    """(element, id, wkb, activity_label, class_id) tuples, sorted."""
    recs = [
        (
            str(row["element"]),
            str(row["id"]),
            row.geometry.wkb,
            str(row["activity_label"]),
            int(row["class_id"]),
        )
        for _, row in gdf.iterrows()
    ]
    return sorted(recs)


def test_prune_keeps_downstream_columns_and_drops_irrelevant():
    wide = _fixture_osm_like_wide()
    pruned = _prune_raw_feature_columns(wide, label="test")

    # Structural columns first, then relevant tag keys in deterministic sorted
    # order (so amenities/other frames share a column layout before concat).
    expected = [c for c in RAW_FEATURE_STRUCTURAL_COLUMNS if c in wide.columns]
    expected += [
        c
        for c in _relevant_raw_tag_keys()
        if c in wide.columns and c not in expected
    ]
    assert list(pruned.columns) == expected

    for col in IRRELEVANT_OSM_COLUMNS:
        assert col in wide.columns
        assert col not in pruned.columns

    # Taxonomy and queried tag keys present in the input survive pruning.
    for col in ("amenity", "shop", "leisure"):
        assert col in pruned.columns
    assert isinstance(pruned, gpd.GeoDataFrame)
    assert pruned.geometry.name == "geometry"
    assert pruned.crs == wide.crs


def test_relevant_tag_keys_cover_taxonomy_and_queried_tags():
    keys = set(_relevant_raw_tag_keys())
    assert set(tag_value_to_activity(ACTIVITY_TAGS).keys()) <= keys
    assert set(TAGS_ALL_AMENITIES.keys()) <= keys
    assert set(TAGS_OTHER.keys()) <= keys


def test_prune_does_not_change_classification_or_identity():
    """Smoke test: pruning before merge/classify leaves labels/geometry/id intact."""
    wide = _fixture_osm_like_wide()

    unpruned, classes_u = _classify_features(
        _merge_duplicate_geometries(_merge_duplicate_osm_ids(wide))
    )
    pruned_in = _prune_raw_feature_columns(wide, label="test")
    pruned, classes_p = _classify_features(
        _merge_duplicate_geometries(_merge_duplicate_osm_ids(pruned_in))
    )

    assert classes_u == classes_p
    assert len(unpruned) == len(pruned)
    assert _identity_records(unpruned) == _identity_records(pruned)
    # Kept tag values are unaffected by dropping unrelated columns.
    for col in ("amenity", "shop", "leisure"):
        assert list(pruned[col].astype(str)) == list(unpruned[col].astype(str))
    # Required downstream schema survives.
    for col in ("geometry", "activity_label", "class_id"):
        assert col in pruned.columns
    assert pruned.memory_usage(deep=True).sum() < unpruned.memory_usage(deep=True).sum()


def test_prune_parquet_roundtrip_matches_unpruned_labels(tmp_path):
    wide = _fixture_osm_like_wide()
    unpruned, _ = _classify_features(
        _merge_duplicate_geometries(_merge_duplicate_osm_ids(wide))
    )
    pruned, _ = _classify_features(
        _merge_duplicate_geometries(
            _merge_duplicate_osm_ids(_prune_raw_feature_columns(wide, label="test"))
        )
    )

    unpruned_path = tmp_path / "unpruned.parquet"
    pruned_path = tmp_path / "pruned.parquet"
    unpruned.to_parquet(unpruned_path, index=False)
    pruned.to_parquet(pruned_path, index=False)

    assert _identity_records(gpd.read_parquet(unpruned_path)) == _identity_records(
        gpd.read_parquet(pruned_path)
    )


def test_prune_missing_geometry_fails_loudly():
    df = pd.DataFrame({"element": ["node"], "id": [1], "amenity": ["cafe"]})
    with pytest.raises(ValueError, match="missing the required 'geometry' column"):
        _prune_raw_feature_columns(df, label="no_geometry")


def test_prune_empty_frame_is_noop():
    empty = gpd.GeoDataFrame()
    assert _prune_raw_feature_columns(empty, label="empty") is empty
