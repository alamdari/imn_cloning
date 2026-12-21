"""Travel-time borrowing, fallback shifting, and midnight rejection."""

from __future__ import annotations

import src.synthetic.spatial_sim as spatial_sim
from src.synthetic.spatial_sim import route_synthetic_day, simulate_synthetic_trips


def _install_routes(monkeypatch, durations, *, fail_on=None, fail_reroute_on=None):
    calls = {}

    def fake_create_trajectory(G, origin, dest, start_time, use_cache=True, timing=None):
        key = (origin, dest)
        calls[key] = calls.get(key, 0) + 1
        if fail_on == key:
            return None, None, None
        if fail_reroute_on == key and calls[key] > 1:
            return None, None, None
        duration = float(durations[key])
        start = int(start_time)
        traj = [(0.0, 0.0, start), (1.0, 1.0, int(start + duration))]
        return traj, duration, []

    monkeypatch.setattr(spatial_sim, "create_trajectory", fake_create_trajectory)
    return calls


def _route(stays, nodes, **kwargs):
    return route_synthetic_day(stays, nodes, G=None, user_id="u", day_label="d", **kwargs)


def _assert_positive_ordered(stays):
    prev_end = None
    for _act, start, end in stays:
        assert end > start
        assert start >= 0
        assert end <= 86400
        if prev_end is not None:
            assert start >= prev_end
        prev_end = end


def _assert_trips_ordered(legs):
    prev_end = None
    for leg in legs:
        assert leg
        assert leg[-1][2] >= leg[0][2]
        assert 0 <= leg[0][2] <= leg[-1][2] <= 86400
        if prev_end is not None:
            assert leg[0][2] >= prev_end
        prev_end = leg[-1][2]


def test_normal_borrowing_matches_previous_adjustment(monkeypatch):
    stays = [("home", 0, 5000), ("work", 5000, 20000), ("home", 20000, 86400)]
    nodes = [1, 2, 1]
    _install_routes(monkeypatch, {(1, 2): 600, (2, 1): 400})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    assert routed["stays"][0] == ["home", 0, 4400]
    assert routed["stays"][1] == ["work", 5000, 19600]
    assert routed["stays"][2][1] == 20000
    assert routed["legs_coords"][0][0][2] == 4400
    assert routed["legs_coords"][0][-1][2] - routed["legs_coords"][0][0][2] == 600
    _assert_positive_ordered(routed["stays"])
    _assert_trips_ordered(routed["legs_coords"])


def test_fallback_preserves_twenty_minutes_and_shifts_suffix(monkeypatch):
    stays = [("home", 0, 1500), ("work", 1500, 8000), ("home", 8000, 20000)]
    nodes = [1, 2, 3]
    _install_routes(monkeypatch, {(1, 2): 2000, (2, 3): 300})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    # Floor is 1200, so 300 s are borrowed and the remaining 1700 s shift later stays.
    assert routed["stays"][0] == ["home", 0, 1200]
    assert routed["stays"][1] == ["work", 3200, 9400]
    assert routed["stays"][2] == ["home", 9700, 21700]
    assert routed["legs_coords"][0][0][2] == 1200
    assert routed["legs_coords"][0][-1][2] == 3200
    assert routed["legs_coords"][1][0][2] == 9400
    assert routed["legs_coords"][1][-1][2] - routed["legs_coords"][1][0][2] == 300
    _assert_positive_ordered(routed["stays"])
    _assert_trips_ordered(routed["legs_coords"])


def test_short_activity_keeps_original_duration(monkeypatch):
    stays = [("shop", 1000, 1800), ("home", 1800, 10000)]
    nodes = [4, 5]
    _install_routes(monkeypatch, {(4, 5): 900})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    assert routed["stays"][0] == ["shop", 1000, 1800]
    assert routed["stays"][1] == ["home", 2700, 10900]
    assert routed["legs_coords"][0][-1][2] - routed["legs_coords"][0][0][2] == 900
    _assert_positive_ordered(routed["stays"])


def test_consecutive_fallback_shifts_are_not_double_counted(monkeypatch):
    stays = [
        ("home", 0, 800),
        ("shop", 800, 1600),
        ("work", 1600, 2400),
        ("home", 2400, 20000),
    ]
    nodes = [1, 2, 3, 1]
    _install_routes(monkeypatch, {(1, 2): 900, (2, 3): 1000, (3, 1): 200})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    assert routed["stays"][0] == ["home", 0, 800]
    assert routed["stays"][1] == ["shop", 1700, 2500]
    assert routed["stays"][2] == ["work", 3500, 4100]
    assert routed["stays"][3] == ["home", 4300, 21900]
    assert [leg[0][2] for leg in routed["legs_coords"]] == [800, 2500, 4100]
    assert [leg[-1][2] - leg[0][2] for leg in routed["legs_coords"]] == [900, 1000, 200]
    _assert_positive_ordered(routed["stays"])
    _assert_trips_ordered(routed["legs_coords"])


def test_midnight_overflow_shortens_only_final_stay(monkeypatch):
    stays = [("home", 0, 800), ("work", 800, 86000)]
    nodes = [1, 2]
    _install_routes(monkeypatch, {(1, 2): 900})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    assert routed["stays"][0] == ["home", 0, 800]
    assert routed["stays"][1][1] == 1700
    assert routed["stays"][1][2] == 86400
    assert routed["legs_coords"][0][-1][2] - routed["legs_coords"][0][0][2] == 900
    _assert_positive_ordered(routed["stays"])


def test_trip_past_midnight_rejects_day(monkeypatch, capsys):
    stays = [("home", 85000, 85800), ("work", 85800, 86300)]
    nodes = [1, 2]
    _install_routes(monkeypatch, {(1, 2): 900})
    routed = _route(stays, nodes)
    assert routed["rejected"]
    assert routed["legs_coords"] == []
    assert routed["reject_reason"] == "trip exceeds midnight"
    assert "Rejected user u day d" in capsys.readouterr().out


def test_route_failure_rejects_without_partial_legs(monkeypatch, capsys):
    stays = [("home", 0, 5000), ("work", 5000, 20000), ("home", 20000, 86400)]
    nodes = [1, 2, 1]
    _install_routes(monkeypatch, {(1, 2): 100, (2, 1): 100}, fail_on=(2, 1))
    routed = _route(stays, nodes)
    assert routed["rejected"]
    assert routed["legs_coords"] == []
    assert routed["reject_reason"] == "route failed"
    packed = simulate_synthetic_trips(
        imn={},
        synthetic_stays=stays,
        G=None,
        precomputed_map_loc_rmse=({}, 0.0),
        preassigned_stay_nodes=nodes,
        user_id="u",
        day_label="d",
    )
    assert packed[0] is None
    assert packed[4] == []
    assert "route failed" in capsys.readouterr().out


def test_reroute_failure_rejects_day(monkeypatch):
    stays = [("home", 0, 5000), ("work", 5000, 20000)]
    nodes = [1, 2]
    _install_routes(monkeypatch, {(1, 2): 600}, fail_reroute_on=(1, 2))
    routed = _route(stays, nodes)
    assert routed["rejected"]
    assert routed["reject_reason"] == "reroute failed after travel-time borrowing"
    assert routed["legs_coords"] == []


def _assert_exported_positive_gaps(legs):
    for prev, nxt in zip(legs, legs[1:]):
        assert int(nxt[0][2]) > int(prev[-1][2])


def test_fractional_duration_is_rounded_up_not_down(monkeypatch):
    stays = [("home", 0, 5000), ("work", 5000, 20000), ("home", 20000, 86400)]
    nodes = [1, 2, 1]
    _install_routes(monkeypatch, {(1, 2): 600.4, (2, 1): 400})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    # 600.4 s needs 601 integer seconds, not a truncated 600.
    assert routed["stays"][0] == ["home", 0, 4399]
    assert routed["stays"][1][1] == 5000
    assert routed["legs_coords"][0][0][2] == 4399
    assert routed["legs_coords"][0][-1][2] == 4999
    assert routed["legs_coords"][0][-1][2] <= routed["stays"][1][1]
    _assert_positive_ordered(routed["stays"])
    _assert_exported_positive_gaps(routed["legs_coords"])


def test_subsecond_remaining_stay_stays_positive_after_export(monkeypatch):
    stays = [("home", 0, 1000), ("shop", 1000, 1001), ("home", 1001, 5000)]
    nodes = [1, 2, 1]
    _install_routes(monkeypatch, {(1, 2): 0.6, (2, 1): 10})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    shop_start, shop_end = routed["stays"][1][1], routed["stays"][1][2]
    assert shop_end - shop_start >= 1
    assert int(shop_start) == shop_start and int(shop_end) == shop_end
    assert routed["legs_coords"][1][0][2] > routed["legs_coords"][0][-1][2]
    _assert_positive_ordered(routed["stays"])
    _assert_exported_positive_gaps(routed["legs_coords"])


def test_consecutive_fractional_borrowing_keeps_integer_stays(monkeypatch):
    stays = [
        ("home", 0, 800),
        ("shop", 800, 1600),
        ("work", 1600, 2400),
        ("home", 2400, 20000),
    ]
    nodes = [1, 2, 3, 1]
    _install_routes(monkeypatch, {(1, 2): 900.2, (2, 3): 1000.7, (3, 1): 200.1})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    for _act, start, end in routed["stays"]:
        assert start == int(start) and end == int(end)
        assert end - start >= 1
    _assert_positive_ordered(routed["stays"])
    _assert_exported_positive_gaps(routed["legs_coords"])
    assert [leg[-1][2] - leg[0][2] for leg in routed["legs_coords"]] == [900, 1000, 200]


def test_fractional_trip_at_midnight_boundary(monkeypatch):
    stays = [("home", 86398, 86400), ("work", 86400, 86410)]
    nodes = [1, 2]
    _install_routes(monkeypatch, {(1, 2): 0.4})
    routed = _route(stays, nodes)
    # 0.4 s rounds up to 1 s. Borrowing that second moves arrival to 86400,
    # so the final stay would start at midnight and cannot remain positive.
    assert routed["rejected"]
    assert routed["legs_coords"] == []
    assert routed["reject_reason"] in {
        "final stay starts at or after midnight",
        "nonpositive stay duration",
        "trip exceeds midnight",
    }


def test_fractional_trip_finishing_before_midnight_is_kept(monkeypatch):
    stays = [("home", 0, 800), ("work", 800, 86000)]
    nodes = [1, 2]
    _install_routes(monkeypatch, {(1, 2): 900.3})
    routed = _route(stays, nodes)
    assert not routed["rejected"]
    assert routed["stays"][-1][2] == 86400
    assert routed["legs_coords"][0][-1][2] <= 86400
    assert routed["legs_coords"][0][-1][2] > routed["legs_coords"][0][0][2]
    _assert_positive_ordered(routed["stays"])


def test_activity_order_and_nodes_are_unchanged(monkeypatch):
    stays = [("home", 0, 1500), ("shop", 1500, 4000), ("home", 4000, 30000)]
    nodes = [11, 22, 11]
    _install_routes(monkeypatch, {(11, 22): 1800, (22, 11): 500})
    packed = simulate_synthetic_trips(
        imn={},
        synthetic_stays=stays,
        G=None,
        precomputed_map_loc_rmse=({}, 0.0),
        preassigned_stay_nodes=nodes,
        user_id="u",
        day_label="d",
    )
    routed = _route(stays, nodes)
    assert packed[0] == []
    assert packed[5] == nodes
    assert [stay[0] for stay in routed["stays"]] == ["home", "shop", "home"]
    assert len(routed["legs_coords"]) == 2
    _assert_positive_ordered(routed["stays"])
    _assert_trips_ordered(routed["legs_coords"])
