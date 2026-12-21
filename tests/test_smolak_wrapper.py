"""Focused tests for Smolak 3W IMN-Cloning adapter / runner (not a full experiment)."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SMOLAK = _REPO / "competitors" / "SmolakK-sCDR"
if str(_SMOLAK) not in sys.path:
    sys.path.insert(0, str(_SMOLAK))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import smolak_imn_adapter as adapter  # noqa: E402
from scripts.run_smolak_for_generation_run import (  # noqa: E402
    RunnerError,
    assert_output_paths_symlink_safe,
    city_output_paths,
    preflight_city,
)


def test_hourly_bin_and_calendar_tick_counts():
    milan = adapter.city_evaluation_spec("milan")
    zurich = adapter.city_evaluation_spec("zurich")
    shenzhen = adapter.city_evaluation_spec("shenzhen")
    assert milan["days"] == 7 and milan["expected_ticks"] == 168
    assert zurich["days"] == 28 and zurich["expected_ticks"] == 672
    assert shenzhen["days"] == 27 and shenzhen["expected_ticks"] == 648
    assert milan["time_res_min"] == 60

    ticks = adapter.build_intended_calendar_ticks("milan")
    assert len(ticks) == 168
    assert ticks[0] == datetime(2007, 4, 1, 0, 0, 0)
    assert ticks[-1] == datetime(2007, 4, 7, 23, 0, 0)
    dates = sorted({t.date().isoformat() for t in ticks})
    assert dates == milan["expected_dates"]
    adapter.validate_intended_calendar_ticks(ticks, "milan")


def test_public_shenzhen_paths_and_naming(tmp_path: Path):
    assert adapter.public_city_label("shenzhen20km") == "shenzhen"
    assert "shenzhen25km" not in adapter.PUBLIC_TARGET_CITIES
    paths = city_output_paths(tmp_path, "shenzhen", n_users=12)
    assert paths["out_dir"] == tmp_path / "competitors" / "smolak" / "shenzhen"
    assert paths["csv"].name == "synthetic_3w_shenzhen_12_60m.csv"
    assert "30m" not in paths["csv"].name
    assert "shenzhen20km" not in str(paths["out_dir"])
    assert "shenzhen25km" not in str(paths["csv"])


def test_temporal_reference_rejects_wrong_length():
    bad = [datetime(2007, 4, 1, h, 0, 0) for h in range(10)]
    with pytest.raises(ValueError, match="do not match intended"):
        adapter.validate_intended_calendar_ticks(bad, "milan")


def test_decode_zurich_utc_instant_to_local():
    assert adapter.timestamp_epoch_convention("zurich") == "utc_instant"
    z_epoch = adapter.utc_instant_epoch_seconds(2019, 11, 1, 7, 3, 24)
    z_local = adapter.decode_trajectory_epoch(z_epoch, "zurich")
    assert (z_local.year, z_local.month, z_local.day, z_local.hour, z_local.minute) == (
        2019,
        11,
        1,
        8,
        3,
    )
    assert adapter.decode_trajectory_epoch(1572591804.0, "zurich").hour == 8


def test_milan_shenzhen_utc_instant_decode_to_city_local():
    assert adapter.timestamp_epoch_convention("milan") == "utc_instant"
    assert adapter.timestamp_epoch_convention("shenzhen") == "utc_instant"

    m_epoch = adapter.utc_instant_epoch_seconds(2007, 4, 1, 10, 56, 2)
    m_local = adapter.decode_trajectory_epoch(m_epoch, "milan")
    assert m_local == datetime(2007, 4, 1, 12, 56, 2)

    s_epoch = adapter.utc_instant_epoch_seconds(2024, 5, 7, 4, 56, 0)
    s_local = adapter.decode_trajectory_epoch(s_epoch, "shenzhen")
    assert s_local == datetime(2024, 5, 7, 12, 56, 0)


def test_milan_utc_instant_decodes_to_rome_civil_time():
    epoch = adapter.utc_instant_epoch_seconds(2007, 4, 1, 10, 56, 2)
    decoded = adapter.decode_trajectory_epoch(epoch, "milan")
    assert decoded == datetime(2007, 4, 1, 12, 56, 2)


def test_preflight_refuses_existing_and_symlinked_out(tmp_path: Path):
    run_root = tmp_path / "run"
    traj = tmp_path / "traj"
    traj.mkdir()
    (traj / "user_a.json").write_text("{}", encoding="utf-8")
    paths = city_output_paths(run_root, "milan", n_users=3)
    paths["out_dir"].mkdir(parents=True)
    paths["csv"].write_text("x\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="Refusing to overwrite"):
        preflight_city(
            public_city="milan",
            run_root=run_root,
            traj_folder=traj,
            paths=paths,
            allow_existing=False,
        )

    run2 = tmp_path / "run2"
    real = tmp_path / "real_smolak_city"
    real.mkdir()
    marker = real / "marker.txt"
    marker.write_text("untouched\n", encoding="utf-8")
    (run2 / "competitors" / "smolak").mkdir(parents=True)
    paths2 = city_output_paths(run2, "milan", n_users=3)
    paths2["out_dir"].symlink_to(real)
    with pytest.raises(RunnerError, match="Refusing symlink"):
        assert_output_paths_symlink_safe(run2, paths2)
    assert marker.read_text(encoding="utf-8") == "untouched\n"


def _write_tiny_traj_folder(folder: Path, *, n_users: int = 4) -> None:
    """Minimal night/day occupancy so LOCF home/work inference succeeds."""
    folder.mkdir(parents=True, exist_ok=True)
    # Zurich stores UTC instants. Local 00:00 CET = 23:00 UTC prior day;
    # local 09:00 CET = 08:00 UTC.
    base_night = adapter.utc_instant_epoch_seconds(2019, 10, 31, 23, 0, 0)
    base_day = adapter.utc_instant_epoch_seconds(2019, 11, 1, 8, 0, 0)
    for i in range(n_users):
        uid = f"u{i}"
        home_lon, home_lat = 8.54 + 0.02 * i, 47.37 + 0.02 * i
        work_lon, work_lat = 8.56 + 0.02 * i, 47.39 + 0.02 * i
        objs = []
        night_hours = 3 + (i % 3)
        day_hours = 3 + ((i + 1) % 3)
        for h in range(night_hours):
            objs.append([home_lon, home_lat, base_night + h * 3600])
        for h in range(day_hours):
            objs.append([work_lon, work_lat, base_day + h * 3600])
        if i % 2 == 0:
            other_lon, other_lat = 8.53 + 0.02 * i, 47.36 + 0.02 * i
            objs.append([other_lon, other_lat, base_day + 5 * 3600])
        payload = {
            "uid": uid,
            "trajectories": {
                "0": {"object": objs},
                "1": {"object": list(reversed(objs))},
            },
        }
        (folder / f"user_{uid}_trajectories.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )


def test_same_seed_reproducible_different_seed_can_change(tmp_path: Path):
    pytest.importorskip("sklearn")
    pytest.importorskip("numpy")
    import threew_generator_v5 as smolak

    traj = tmp_path / "traj"
    _write_tiny_traj_folder(traj, n_users=4)
    ticks = adapter.build_intended_calendar_ticks("zurich")
    ref = tmp_path / "temporal_reference.csv"
    adapter.write_temporal_reference_csv(ref, ticks)

    def run_once(seed: int, out: Path) -> list[str]:
        smolak.run_smolak_pipeline(
            traj_folder=str(traj),
            target_city="zurich",
            home_work_csv=None,
            temporal_reference_csv=str(ref),
            time_res_min=60,
            cell_size_km=1.0,
            n_syn_users=2,
            seed=seed,
            output_csv=str(out),
            save_intermediate_dir=None,
            hwo_neighbor_cells=0,
            require_evaluation_calendar=True,
            progress_every=0,
        )
        return out.read_text(encoding="utf-8").splitlines()

    rows_a1 = run_once(57, tmp_path / "a1.csv")
    rows_a2 = run_once(57, tmp_path / "a2.csv")
    rows_b = run_once(99, tmp_path / "b.csv")
    assert rows_a1 == rows_a2
    assert len(rows_a1) == 1 + 2 * 672
    if rows_a1 == rows_b:
        pytest.skip("Different seed produced identical rows on this tiny draw")
    assert rows_a1 != rows_b


def test_output_stem_hourly_uses_n_users():
    assert adapter.output_stem("milan", 7) == "synthetic_3w_milan_7_60m"
    assert adapter.output_stem("milan", 1000) == "synthetic_3w_milan_1000_60m"
    with pytest.raises(ValueError, match="hourly"):
        adapter.build_intended_calendar_ticks("milan", time_res_min=30)
