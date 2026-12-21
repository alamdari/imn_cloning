"""PBF road-graph path: availability, cache-miss routing, no Overpass fallback."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import networkx as nx
import pytest
from shapely.geometry import LineString, Point

from src.spatial import resources


def _toy_drive_graph_with_outside_nodes() -> tuple[nx.MultiDiGraph, tuple[float, float, float, float]]:
    """Graph with inside + outside nodes; bbox is (min_lon, min_lat, max_lon, max_lat)."""
    bbox = (0.0, 0.0, 1.0, 1.0)  # left, bottom, right, top
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    coords = {
        "in1": (0.2, 0.2),
        "in2": (0.8, 0.2),
        "out_east": (1.5, 0.2),
        "out_west": (-0.5, 0.2),
        "out_north": (0.5, 1.5),
    }
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y, geometry=Point(x, y))

    def _edge(u: str, v: str) -> None:
        geom = LineString(
            [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        )
        G.add_edge(u, v, 0, geometry=geom, length=float(geom.length))

    _edge("in1", "in2")
    _edge("in2", "out_east")  # crossing boundary
    _edge("out_west", "in1")  # crossing boundary
    _edge("out_north", "out_east")  # fully outside
    return G, bbox


def test_osmnx_has_graph_from_pbf_true_when_callable():
    fake_fn = mock.Mock(name="graph_from_pbf")
    with mock.patch.object(
        resources.ox, "graph", mock.Mock(graph_from_pbf=fake_fn), create=True
    ):
        assert resources.osmnx_has_graph_from_pbf() is True


def test_osmnx_has_graph_from_pbf_false_when_missing():
    with mock.patch.object(resources.ox, "graph", mock.Mock(spec=[]), create=True):
        assert resources.osmnx_has_graph_from_pbf() is False
    with mock.patch.object(resources.ox, "graph", None, create=True):
        assert resources.osmnx_has_graph_from_pbf() is False


def test_require_osmnx_graph_from_pbf_raises_clear_error():
    with mock.patch.object(resources, "osmnx_has_graph_from_pbf", return_value=False):
        with mock.patch.object(resources.ox, "__version__", "2.0.6", create=True):
            with pytest.raises(RuntimeError, match="OSMnx >= 2.2.0"):
                resources.require_osmnx_graph_from_pbf()


def test_build_drive_graph_from_pbf_uses_bbox_extract_and_graph_from_pbf(tmp_path: Path):
    bbox = (8.5, 47.3, 8.6, 47.4)
    fake_pbf = tmp_path / "bbox.osm.pbf"
    fake_pbf.write_bytes(b"fake-pbf")
    fake_graph = object()
    clipped = object()
    graph_from_pbf = mock.Mock(return_value=fake_graph)

    extract = {
        "bbox_pbf": str(fake_pbf),
        "geofabrik_region": {"id": "switzerland"},
        "osmium_extract": {"cache_hit": True, "path": str(fake_pbf)},
        "regional_pbf": {"cache_hit": True},
        "derived_dir": str(tmp_path),
    }

    with mock.patch.object(
        resources, "require_osmnx_graph_from_pbf", return_value=graph_from_pbf
    ):
        with mock.patch(
            "src.spatial.osm_pbf.ensure_regional_and_bbox_pbf", return_value=extract
        ) as ensure:
            with mock.patch.object(
                resources,
                "finalize_pbf_graph_to_bbox",
                return_value=clipped,
            ) as finalize:
                G, meta = resources.build_drive_graph_from_pbf(
                    bbox_lonlat=bbox,
                    pbf_cache_dir=str(tmp_path / "pbf_cache"),
                    osmium_bin="/usr/bin/osmium",
                    allow_download=False,
                    region_id="switzerland",
                )

    ensure.assert_called_once()
    kwargs = ensure.call_args.kwargs
    assert kwargs["allow_download"] is False
    assert kwargs["region_id"] == "switzerland"
    assert kwargs["reuse_existing_extract"] is True
    assert list(ensure.call_args.args[0]) == list(bbox)

    graph_from_pbf.assert_called_once_with(
        str(fake_pbf), network_type="drive", simplify=False, retain_all=True
    )
    finalize.assert_called_once_with(fake_graph, bbox, truncate_by_edge=False)
    assert G is clipped
    assert meta["source"] == "pbf"
    assert meta["bbox_pbf"] == str(fake_pbf)
    assert meta["truncate_by_edge"] is False
    assert meta["retain_all"] is False
    assert meta["bbox_lonlat"] == [8.5, 47.3, 8.6, 47.4]
    timing = meta["timing"]
    assert "graph_from_pbf_s" in timing
    assert "ensure_bbox_pbf_s" in timing
    assert "finalize_bbox_wcc_s" in timing
    assert "build_total_s" in timing
    assert timing["bbox_extract_cache_hit"] is True


def test_build_drive_graph_from_pbf_does_not_call_overpass(tmp_path: Path):
    fake_pbf = tmp_path / "bbox.osm.pbf"
    fake_pbf.write_bytes(b"x")
    graph_from_pbf = mock.Mock(return_value=object())
    extract = {
        "bbox_pbf": str(fake_pbf),
        "geofabrik_region": {"id": "r"},
        "osmium_extract": {},
        "regional_pbf": {},
        "derived_dir": str(tmp_path),
    }
    with mock.patch.object(
        resources, "require_osmnx_graph_from_pbf", return_value=graph_from_pbf
    ):
        with mock.patch(
            "src.spatial.osm_pbf.ensure_regional_and_bbox_pbf", return_value=extract
        ):
            with mock.patch.object(
                resources,
                "finalize_pbf_graph_to_bbox",
                side_effect=lambda G, *a, **k: G,
            ):
                with mock.patch.object(
                    resources.ox,
                    "graph_from_bbox",
                    side_effect=AssertionError("overpass"),
                ):
                    resources.build_drive_graph_from_pbf(
                        bbox_lonlat=(1.0, 2.0, 3.0, 4.0),
                        pbf_cache_dir=str(tmp_path),
                    )


def test_pbf_graph_clips_outside_nodes_like_graph_from_bbox_default(tmp_path: Path):
    """osmium complete ways can leave nodes outside the bbox; clip like Overpass path."""
    raw_G, bbox = _toy_drive_graph_with_outside_nodes()
    assert set(raw_G.nodes) == {"in1", "in2", "out_east", "out_west", "out_north"}

    expected = resources.ox.truncate.truncate_graph_bbox(
        raw_G, bbox, truncate_by_edge=False
    )
    # Sanity: default truncation drops outside nodes and boundary-crossing edges.
    assert set(expected.nodes) == {"in1", "in2"}
    assert set(expected.edges(keys=True)) == {("in1", "in2", 0)}

    # Contrast: truncate_by_edge=True would keep outside neighbors — we must not.
    by_edge = resources.ox.truncate.truncate_graph_bbox(
        raw_G, bbox, truncate_by_edge=True
    )
    assert "out_east" in by_edge.nodes
    assert "out_west" in by_edge.nodes

    fake_pbf = tmp_path / "bbox.osm.pbf"
    fake_pbf.write_bytes(b"fake-pbf")
    extract = {
        "bbox_pbf": str(fake_pbf),
        "geofabrik_region": {"id": "toy"},
        "osmium_extract": {"cache_hit": True},
        "regional_pbf": {"cache_hit": True},
        "derived_dir": str(tmp_path),
    }
    graph_from_pbf = mock.Mock(return_value=raw_G.copy())

    with mock.patch.object(
        resources, "require_osmnx_graph_from_pbf", return_value=graph_from_pbf
    ):
        with mock.patch(
            "src.spatial.osm_pbf.ensure_regional_and_bbox_pbf", return_value=extract
        ):
            G, meta = resources.build_drive_graph_from_pbf(
                bbox_lonlat=bbox,
                pbf_cache_dir=str(tmp_path / "pbf_cache"),
            )

    outside = {"out_east", "out_west", "out_north"}
    assert outside.isdisjoint(set(G.nodes))
    assert set(G.nodes) == set(expected.nodes) == {"in1", "in2"}
    assert set(G.edges(keys=True)) == set(expected.edges(keys=True))
    assert meta["truncate_by_edge"] is False
    assert meta["bbox_lonlat"] == [0.0, 0.0, 1.0, 1.0]

    # Direct helper matches OSMnx default bbox truncation.
    direct = resources.truncate_graph_to_osmnx_bbox(
        raw_G.copy(), bbox, truncate_by_edge=False
    )
    assert set(direct.nodes) == set(expected.nodes)
    assert set(direct.edges(keys=True)) == set(expected.edges(keys=True))


def test_cache_miss_pbf_never_calls_graph_from_bbox():
    fake_graph = object()
    with mock.patch.object(
        resources,
        "build_drive_graph_from_pbf",
        return_value=(fake_graph, {"source": "pbf"}),
    ) as build:
        with mock.patch.object(
            resources.ox, "graph_from_bbox", side_effect=AssertionError("overpass")
        ) as overpass:
            with mock.patch.object(
                resources, "apply_osmnx_overpass_url_from_env"
            ) as apply_url:
                G, meta = resources.build_or_download_drive_graph_on_cache_miss(
                    osm_backend="pbf",
                    target_city="zurich",
                    display_name="Zurich",
                    study_bbox=(47.3, 8.5, 47.4, 8.6),
                    osmnx_bbox=(8.5, 47.3, 8.6, 47.4),
                    graphml_path="/tmp/missing.graphml",
                    pbf_cache_dir="/tmp/pbf_cache",
                    osmium_bin=None,
                    pbf_allow_download=True,
                    pbf_region_id=None,
                )

    assert G is fake_graph
    assert meta["source"] == "pbf"
    assert meta["graph_cache"] == "miss_built"
    build.assert_called_once()
    overpass.assert_not_called()
    apply_url.assert_not_called()


def test_cache_miss_overpass_uses_graph_from_bbox():
    fake_graph = object()
    with mock.patch.object(
        resources.ox, "graph_from_bbox", return_value=fake_graph
    ) as overpass:
        with mock.patch.object(
            resources, "apply_osmnx_overpass_url_from_env", return_value=None
        ):
            with mock.patch.object(
                resources,
                "build_drive_graph_from_pbf",
                side_effect=AssertionError("pbf"),
            ):
                G, meta = resources.build_or_download_drive_graph_on_cache_miss(
                    osm_backend="overpass",
                    target_city="zurich",
                    display_name="Zurich",
                    study_bbox=(47.3, 8.5, 47.4, 8.6),
                    osmnx_bbox=(8.5, 47.3, 8.6, 47.4),
                    graphml_path="/tmp/missing.graphml",
                    pbf_cache_dir="/tmp/pbf_cache",
                )

    assert G is fake_graph
    assert meta["source"] == "overpass"
    assert "graph_from_bbox_s" in meta["timing"]
    overpass.assert_called_once_with(
        (8.5, 47.3, 8.6, 47.4),
        network_type="drive",
        simplify=False,
    )


def test_cache_miss_pbf_missing_api_raises_without_overpass_fallback():
    with mock.patch.object(resources, "osmnx_has_graph_from_pbf", return_value=False):
        with mock.patch.object(
            resources.ox, "graph_from_bbox", side_effect=AssertionError("overpass")
        ) as overpass:
            with pytest.raises(RuntimeError, match="No Overpass fallback"):
                resources.build_or_download_drive_graph_on_cache_miss(
                    osm_backend="pbf",
                    target_city="zurich",
                    display_name="Zurich",
                    study_bbox=(47.3, 8.5, 47.4, 8.6),
                    osmnx_bbox=(8.5, 47.3, 8.6, 47.4),
                    graphml_path="/tmp/missing.graphml",
                    pbf_cache_dir="/tmp/pbf_cache",
                )
    overpass.assert_not_called()


def test_cache_miss_pbf_extract_failure_raises_without_overpass_fallback():
    with mock.patch.object(
        resources,
        "build_drive_graph_from_pbf",
        side_effect=FileNotFoundError("regional PBF cache miss"),
    ):
        with mock.patch.object(
            resources.ox, "graph_from_bbox", side_effect=AssertionError("overpass")
        ) as overpass:
            with pytest.raises(RuntimeError, match="No Overpass fallback"):
                resources.build_or_download_drive_graph_on_cache_miss(
                    osm_backend="pbf",
                    target_city="shenzhen20km",
                    display_name="Shenzhen",
                    study_bbox=(22.4, 113.9, 22.6, 114.1),
                    osmnx_bbox=(113.9, 22.4, 114.1, 22.6),
                    graphml_path="/tmp/missing.graphml",
                    pbf_cache_dir="/tmp/pbf_cache",
                    pbf_allow_download=False,
                )
    overpass.assert_not_called()


def test_default_osm_backend_is_pbf():
    assert resources.normalize_osm_backend(None) == "pbf"
    assert resources.normalize_osm_backend("") == "pbf"
    assert resources.normalize_osm_backend("PBF") == "pbf"


def test_validate_pbf_spatial_options_does_not_require_graph_from_pbf():
    """Amenity-only / GraphML-hit paths must not demand OSMnx ≥ 2.2."""
    with mock.patch.object(resources, "osmnx_has_graph_from_pbf", return_value=False):
        with mock.patch(
            "src.spatial.osm_pbf.resolve_osmium_bin", return_value="/usr/bin/osmium"
        ):
            assert (
                resources.validate_pbf_spatial_options(
                    osm_backend="pbf",
                    pbf_processing_mode="osmium_extract",
                    osmium_bin="/usr/bin/osmium",
                )
                == "pbf"
            )


def test_truncate_keeps_nodes_on_bbox_boundary():
    """Nodes exactly on the bbox edge are inside (intersect), matching OSMnx."""
    bbox = (0.0, 0.0, 1.0, 1.0)
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    for nid, (x, y) in {
        "corner": (0.0, 0.0),
        "edge": (1.0, 0.5),
        "inside": (0.5, 0.5),
        "outside": (1.0 + 1e-6, 0.5),
    }.items():
        G.add_node(nid, x=x, y=y, geometry=Point(x, y))
    G.add_edge("corner", "inside", 0, geometry=LineString([(0, 0), (0.5, 0.5)]))
    G.add_edge("inside", "edge", 0, geometry=LineString([(0.5, 0.5), (1.0, 0.5)]))
    G.add_edge("edge", "outside", 0, geometry=LineString([(1.0, 0.5), (1.0 + 1e-6, 0.5)]))

    clipped = resources.truncate_graph_to_osmnx_bbox(G, bbox, truncate_by_edge=False)
    assert set(clipped.nodes) == {"corner", "edge", "inside"}
    assert "outside" not in clipped.nodes
    assert ("edge", "outside", 0) not in set(clipped.edges(keys=True))


def test_truncate_raises_when_no_nodes_inside_bbox():
    bbox = (0.0, 0.0, 1.0, 1.0)
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    G.add_node("far", x=5.0, y=5.0, geometry=Point(5.0, 5.0))
    with pytest.raises(ValueError, match="no graph nodes within"):
        resources.truncate_graph_to_osmnx_bbox(G, bbox, truncate_by_edge=False)


def test_finalize_keeps_largest_wcc_when_clip_disconnects():
    """Removing an outside bridge node must leave only the largest in-bbox WCC."""
    bbox = (0.0, 0.0, 1.0, 1.0)
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    coords = {
        # large in-bbox component (3 nodes)
        "a": (0.2, 0.5),
        "b": (0.4, 0.5),
        "c": (0.6, 0.5),
        # small in-bbox component (2 nodes), bridged via outside node
        "d": (0.2, 0.2),
        "e": (0.4, 0.2),
        "out": (1.5, 0.35),
    }
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y, geometry=Point(x, y))

    def _edge(u: str, v: str) -> None:
        geom = LineString(
            [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        )
        G.add_edge(u, v, 0, geometry=geom, length=float(geom.length))
        G.add_edge(v, u, 0, geometry=geom, length=float(geom.length))

    _edge("a", "b")
    _edge("b", "c")
    _edge("d", "e")
    _edge("c", "out")
    _edge("out", "d")

    # One weak component before clip; clip removes the bridge.
    assert nx.number_weakly_connected_components(G) == 1
    clipped_only = resources.truncate_graph_to_osmnx_bbox(
        G.copy(), bbox, truncate_by_edge=False
    )
    assert "out" not in clipped_only.nodes
    assert nx.number_weakly_connected_components(clipped_only) == 2
    assert set(clipped_only.nodes) == {"a", "b", "c", "d", "e"}

    finalized = resources.finalize_pbf_graph_to_bbox(
        G.copy(), bbox, truncate_by_edge=False
    )
    assert set(finalized.nodes) == {"a", "b", "c"}
    assert nx.number_weakly_connected_components(finalized) == 1
    expected = resources.ox.truncate.largest_component(
        clipped_only, strongly=False
    )
    assert set(finalized.nodes) == set(expected.nodes)
    assert set(finalized.edges(keys=True)) == set(expected.edges(keys=True))


def test_ensure_spatial_resources_doc_mentions_pbf_road_graph():
    doc = resources.ensure_spatial_resources.__doc__ or ""
    assert "graph_from_pbf" in doc
    assert "never fall back to Overpass" in doc or "no silent" in doc.lower()
    assert "truncate_by_edge=False" in doc
    assert "largest weakly connected component" in doc
