"""Offline unit tests for the PBF OSM backend (no network, no osmium CLI)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
from shapely.geometry import box

from src.spatial.osm_context import osm_context_id
from src.spatial import osm_pbf


def test_osm_context_id_pbf_differs_from_overpass():
    bbox = [9.0, 45.3, 9.3, 45.6]
    overpass = osm_context_id(bbox, tile_grid=1, other_shards=1, other_per_key=False)
    pbf = osm_context_id(bbox, osm_backend="pbf")
    assert overpass != pbf
    assert overpass == osm_context_id(bbox)


def test_tag_keys_match_overpass_retrieval():
    from src.spatial.osm_context import TAGS_ALL_AMENITIES, TAGS_OTHER

    assert set(TAGS_ALL_AMENITIES) | set(TAGS_OTHER) == set(osm_pbf.TAG_KEYS)
    assert "bus_stop" in osm_pbf.HIGHWAY_ALLOWED
    assert "bus_station" in osm_pbf.HIGHWAY_ALLOWED


def test_feature_tags_highway_filter():
    assert osm_pbf._feature_tags({"highway": "primary"}) is None
    assert osm_pbf._feature_tags({"highway": "bus_stop"}) == {"highway": "bus_stop"}
    assert osm_pbf._feature_tags({"amenity": "cafe", "highway": "residential"}) == {
        "amenity": "cafe"
    }
    assert osm_pbf._feature_tags({"shop": "bakery"}) == {"shop": "bakery"}
    assert osm_pbf._feature_tags({}) is None


def test_feature_tags_landuse_profile():
    assert osm_pbf._feature_tags({"landuse": "residential"}, tag_profile="landuse") == {
        "landuse": "residential"
    }
    assert osm_pbf._feature_tags({"landuse": "retail"}, tag_profile="landuse") == {
        "landuse": "retail"
    }
    assert osm_pbf._feature_tags({"landuse": "farmland"}, tag_profile="landuse") is None
    assert osm_pbf._feature_tags({"amenity": "cafe"}, tag_profile="landuse") is None
    assert "nwr/landuse=residential" in osm_pbf.OSMIUM_TAGS_FILTER_LANDUSE_EXPRS
    assert set(osm_pbf.LANDUSE_ALLOWED) == {
        "residential",
        "commercial",
        "industrial",
        "retail",
    }


def test_resolve_geofabrik_region_picks_smallest_cover(tmp_path: Path):
    bbox = [9.1, 45.4, 9.2, 45.5]
    index = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": "europe/italy",
                    "name": "Italy",
                    "parent": "europe",
                    "urls": {"pbf": "https://example.test/italy.osm.pbf"},
                },
                "geometry": box(6.0, 36.0, 19.0, 47.5).__geo_interface__,
            },
            {
                "type": "Feature",
                "properties": {
                    "id": "europe/italy/nord-ovest",
                    "name": "Nord-Ovest",
                    "parent": "europe/italy",
                    "urls": {"pbf": "https://example.test/nord-ovest.osm.pbf"},
                },
                "geometry": box(6.5, 44.0, 10.5, 46.5).__geo_interface__,
            },
            {
                "type": "Feature",
                "properties": {
                    "id": "europe/switzerland",
                    "name": "Switzerland",
                    "parent": "europe",
                    "urls": {"pbf": "https://example.test/ch.osm.pbf"},
                },
                "geometry": box(5.9, 45.8, 10.5, 47.8).__geo_interface__,
            },
        ],
    }
    idx_path = tmp_path / "geofabrik_index-v1.json"
    idx_path.write_text(json.dumps(index), encoding="utf-8")

    with mock.patch.object(
        osm_pbf,
        "cache_geofabrik_index",
        return_value=(idx_path, {"index_cache_hit": True, "index_download_s": 0.0, "index_load_s": 0.0}),
    ):
        region = osm_pbf.resolve_geofabrik_region(bbox, cache_dir=tmp_path)

    assert region["id"] == "europe/italy/nord-ovest"
    assert region["pbf_url"].endswith("nord-ovest.osm.pbf")


def test_require_pyosmium_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "osmium" or name.startswith("osmium."):
            raise ImportError("forced missing osmium")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pyosmium"):
        osm_pbf.require_pyosmium()


def test_download_skips_existing(tmp_path: Path):
    dest = tmp_path / "file.osm.pbf"
    dest.write_bytes(b"abc")
    meta = osm_pbf._download_file("https://example.test/x.osm.pbf", dest)
    assert meta["downloaded"] is False
    assert meta["bytes"] == 3


def test_no_cli_helpers_exported():
    assert not hasattr(osm_pbf, "require_osmium")
    assert not hasattr(osm_pbf, "extract_bbox_pbf")
    assert not hasattr(osm_pbf, "filter_poi_tags_pbf")
    assert not hasattr(osm_pbf, "DEFAULT_EXTRACT_STRATEGY")


def test_normalize_pbf_feature_mode():
    assert osm_pbf.normalize_pbf_feature_mode(None) == "full"
    assert osm_pbf.normalize_pbf_feature_mode("NO_AREA") == "no_area"
    with pytest.raises(ValueError):
        osm_pbf.normalize_pbf_feature_mode("ways_only")


def test_normalize_pbf_processing_mode():
    assert osm_pbf.normalize_pbf_processing_mode(None) == "osmium_extract"
    assert osm_pbf.normalize_pbf_processing_mode("OSMIUM_EXTRACT") == "osmium_extract"
    with pytest.raises(ValueError):
        osm_pbf.normalize_pbf_processing_mode("fast")


def test_resolve_osmium_bin_requires_explicit_path(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(osm_pbf.OSMIUM_BIN_ENV, raising=False)
    with pytest.raises(RuntimeError, match="OSMIUM_BIN"):
        osm_pbf.resolve_osmium_bin(None)
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError):
        osm_pbf.resolve_osmium_bin(missing)


def test_resolve_osmium_bin_from_env(tmp_path: Path, monkeypatch):
    fake = tmp_path / "osmium"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv(osm_pbf.OSMIUM_BIN_ENV, str(fake))
    assert osm_pbf.resolve_osmium_bin(None) == fake


def test_pbf_context_id_full_unchanged_vs_omitted_mode():
    from src.spatial.osm_context import osm_context_id

    bbox = [8.3, 47.1, 9.0, 47.7]
    a = osm_context_id(bbox, osm_backend="pbf")
    b = osm_context_id(bbox, osm_backend="pbf", pbf_feature_mode="full")
    c = osm_context_id(bbox, osm_backend="pbf", pbf_feature_mode="no_area")
    assert a == b
    assert a != c


def test_pbf_context_id_region_override_distinct():
    from src.spatial.osm_context import osm_context_id

    bbox = [8.3, 47.1, 9.0, 47.7]
    auto = osm_context_id(bbox, osm_backend="pbf")
    override = osm_context_id(
        bbox, osm_backend="pbf", pbf_region_id="switzerland"
    )
    assert auto != override


def test_aabb_and_margin_helpers():
    assert osm_pbf._aabb_intersects(0, 0, 1, 1, 0.5, 0.5, 2, 2)
    assert not osm_pbf._aabb_intersects(0, 0, 1, 1, 2, 2, 3, 3)
    assert osm_pbf._coords_aabb([(1.0, 2.0), (3.0, 0.0)]) == (1.0, 0.0, 3.0, 2.0)
    dlon, dlat = osm_pbf._margin_deg_for_buffer_m([8.0, 47.0, 9.0, 48.0], 200.0)
    assert dlon > 0 and dlat > 0


def test_lookup_geofabrik_region_by_id(tmp_path: Path):
    index = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": "switzerland",
                    "name": "Switzerland",
                    "parent": "europe",
                    "urls": {"pbf": "https://example.test/switzerland-latest.osm.pbf"},
                },
                "geometry": box(5.9, 45.8, 10.5, 47.8).__geo_interface__,
            }
        ],
    }
    idx_path = tmp_path / "geofabrik_index-v1.json"
    idx_path.write_text(json.dumps(index), encoding="utf-8")
    with mock.patch.object(
        osm_pbf,
        "cache_geofabrik_index",
        return_value=(idx_path, {"index_cache_hit": True, "index_download_s": 0.0, "index_load_s": 0.0}),
    ):
        region = osm_pbf.lookup_geofabrik_region_by_id(
            "switzerland",
            cache_dir=tmp_path,
            bbox=[8.3, 47.1, 9.0, 47.7],
        )
    assert region["id"] == "switzerland"
    assert region["selection"] == "manual_override"
    assert region["covers_bbox"] is True
