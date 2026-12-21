"""Selection policy: equal-week-fixed / equal-week applies to all cells."""

from __future__ import annotations

from scripts.run_mobility_quality_batch import _effective_window_mode
from scripts.run_mobility_quality_graph_batch import _effective_imn_root

WEEK = ("milan",)
MONTH = ("zurich", "shenzhen20km")


def _traj(source: str, target: str, window_mode: str, **kwargs) -> str:
    return _effective_window_mode(
        source=source,
        target=target,
        window_mode=window_mode,
        graph_imn_mode=kwargs.get("graph_imn_mode", "raw"),
        week_cities=WEEK,
        month_cities=MONTH,
        force_equal_cells=kwargs.get("force_equal_cells"),
    )


def _graph(source: str, target: str, graph_imn_mode: str, **kwargs) -> str:
    return _effective_imn_root(
        source=source,
        target=target,
        graph_imn_mode=graph_imn_mode,
        week_cities=WEEK,
        month_cities=MONTH,
        full_imn_root="imn_from_trajectories",
        windowed_imn_root="imn_from_trajectories_windowed",
        force_equal_cells=kwargs.get("force_equal_cells"),
    )


def test_equal_week_fixed_all_exp2_cells_no_force():
    cells = [
        ("milan", "zurich"),
        ("zurich", "milan"),
        ("milan", "shenzhen20km"),
        ("shenzhen20km", "milan"),
        ("zurich", "shenzhen20km"),
        ("shenzhen20km", "zurich"),
    ]
    for source, target in cells:
        assert (
            _traj(source, target, "equal-week-fixed") == "equal-week-fixed"
        ), f"{source}->{target}"


def test_zh_sz_equal_week_fixed_without_force_equal_cells():
    assert _traj("zurich", "shenzhen20km", "equal-week-fixed") == "equal-week-fixed"
    assert _traj("shenzhen20km", "zurich", "equal-week-fixed") == "equal-week-fixed"


def test_exp1_equal_week_fixed_also_applies():
    for city in ("milan", "zurich", "shenzhen20km"):
        assert _traj(city, city, "equal-week-fixed") == "equal-week-fixed"


def test_raw_mode_unchanged():
    assert _traj("zurich", "shenzhen20km", "raw") == "raw"
    assert _traj("milan", "zurich", "raw") == "raw"
    assert _traj("milan", "milan", "raw") == "raw"


def test_legacy_equal_unchanged_without_force():
    assert _traj("zurich", "shenzhen20km", "equal") == "equal"
    assert _traj("milan", "zurich", "equal") == "equal"
    assert _traj("milan", "zurich", "auto-equal") == "auto-equal"


def test_force_equal_cells_optional_override():
    forced = [("zurich", "shenzhen20km")]
    assert (
        _traj("zurich", "shenzhen20km", "raw", force_equal_cells=forced)
        == "equal-week-fixed"
    )
    assert _traj("milan", "zurich", "raw", force_equal_cells=forced) == "raw"


def test_graph_equal_week_all_cells_including_zh_sz_and_exp1():
    for source, target in [
        ("zurich", "shenzhen20km"),
        ("shenzhen20km", "zurich"),
        ("milan", "zurich"),
        ("zurich", "milan"),
        ("milan", "milan"),
        ("zurich", "zurich"),
        ("shenzhen20km", "shenzhen20km"),
    ]:
        assert (
            _graph(source, target, "equal-week") == "imn_from_trajectories_windowed"
        ), f"{source}->{target}"


def test_graph_raw_unchanged():
    assert _graph("zurich", "shenzhen20km", "raw") == "imn_from_trajectories"
    assert _graph("milan", "zurich", "raw") == "imn_from_trajectories"
