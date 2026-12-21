"""Tests for synthetic trajectory filename → user-id discovery."""

from __future__ import annotations

from pathlib import Path

from src.metrics.stay_comparison import discover_imn_trajectory_files


def _touch(dir_path: Path, name: str) -> Path:
    path = dir_path / name
    path.write_text("trajectory_id,lat,lon,time,day_date\n", encoding="utf-8")
    return path


def test_discover_exp1_numeric_and_mobis_uids(tmp_path: Path) -> None:
    _touch(tmp_path, "user_12345_milan_trajectory.csv")
    _touch(tmp_path, "user_ERLCK_zurich_trajectory.csv")
    _touch(tmp_path, "user_AAINS_shenzhen20km_trajectory.csv")
    found = discover_imn_trajectory_files(tmp_path)
    assert found == [
        (12345, tmp_path / "user_12345_milan_trajectory.csv"),
        ("AAINS", tmp_path / "user_AAINS_shenzhen20km_trajectory.csv"),
        ("ERLCK", tmp_path / "user_ERLCK_zurich_trajectory.csv"),
    ]


def test_discover_exp3_compound_uids_are_unique(tmp_path: Path) -> None:
    names = [
        "user_shenzhen_zurich_to_milan__shenzhen20km__100712119_milan_trajectory.csv",
        "user_shenzhen_zurich_to_milan__zurich__ZVSNO_milan_trajectory.csv",
        "user_milan_shenzhen_to_zurich__milan__42_zurich_trajectory.csv",
    ]
    for name in names:
        _touch(tmp_path, name)
    found = discover_imn_trajectory_files(tmp_path)
    uids = [uid for uid, _ in found]
    assert len(found) == 3
    assert len(set(uids)) == 3
    assert uids == [
        "milan_shenzhen_to_zurich__milan__42",
        "shenzhen_zurich_to_milan__shenzhen20km__100712119",
        "shenzhen_zurich_to_milan__zurich__ZVSNO",
    ]
