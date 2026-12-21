"""PBF cache readability guardrails (no osmnx/rtree required)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

# osm_pbf imports osm_context (osmnx/rtree). Stub heavy deps for unit tests.
for _name in ("osmnx", "rtree", "rtree.index"):
    sys.modules.setdefault(_name, mock.MagicMock())

from src.spatial import osm_pbf  # noqa: E402


def test_validate_osm_pbf_readable_rejects_missing_and_empty(tmp_path: Path):
    missing = tmp_path / "nope.osm.pbf"
    with pytest.raises(RuntimeError, match="missing"):
        osm_pbf.validate_osm_pbf_readable(missing, osmium_bin=None)

    empty = tmp_path / "empty.osm.pbf"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        osm_pbf.validate_osm_pbf_readable(empty, osmium_bin=None)

    ok = tmp_path / "ok.osm.pbf"
    ok.write_bytes(b"not-a-real-pbf-but-nonzero")
    meta = osm_pbf.validate_osm_pbf_readable(ok, osmium_bin=None)
    assert meta["bytes"] > 0
    assert meta["method"] == "size_nonzero"


def test_validate_osm_pbf_readable_surfaces_recovery_on_osmium_failure(tmp_path: Path):
    bad = tmp_path / "corrupt.osm.pbf"
    bad.write_bytes(b"corrupt-bytes")
    fake_bin = tmp_path / "osmium"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    def _boom(cmd, *, label):
        raise RuntimeError(
            "osmium command failed (rc=1, fileinfo:test, 0.0s): data error"
        )

    with mock.patch.object(osm_pbf, "_run_osmium", side_effect=_boom):
        with pytest.raises(RuntimeError, match="Safe recovery"):
            osm_pbf.validate_osm_pbf_readable(
                bad, osmium_bin=fake_bin, label="corrupt regional PBF"
            )


def test_corrupt_cache_recovery_message_is_explicit(tmp_path: Path):
    msg = osm_pbf.pbf_corrupt_cache_recovery_message(tmp_path / "bbox_pois.osm.pbf")
    assert "Safe recovery" in msg
    assert "bbox_pois.osm.pbf" in msg
    assert "Do not delete unrelated" in msg


def test_validate_osm_pbf_readable_doc_is_header_only():
    doc = osm_pbf.validate_osm_pbf_readable.__doc__ or ""
    assert "header only" in doc.lower() or "file header only" in doc.lower()
    assert "not a full-file" in doc.lower() or "full-file integrity" in doc.lower()


def test_landuse_tags_filter_cache_hit_and_fresh_call_validate(tmp_path: Path):
    """Landuse osmium_extract path must validate cache hits and fresh outputs."""
    import inspect

    src = inspect.getsource(osm_pbf.retrieve_landuse_features_pbf)
    assert "validate_osm_pbf_readable" in src
    assert src.count("validate_osm_pbf_readable") >= 2
    assert "bbox landuse tags-filter PBF" in src


def test_zero_poi_error_does_not_recommend_cache_deletion():
    import inspect

    src = inspect.getsource(osm_pbf.retrieve_raw_osm_features_pbf)
    zero_branch = src.split("if len(gdf) == 0:", 1)[1].split("note = (", 1)[0]
    assert "0 POI features" in zero_branch
    assert "not proof the PBF is" in zero_branch or "not by itself evidence" in zero_branch
    assert "pbf_corrupt_cache_recovery_message" not in zero_branch
    assert "Do not delete caches unless" in zero_branch
