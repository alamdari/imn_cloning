"""Per-user trajectory output mode for offline→online generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.metrics.stay_comparison import discover_imn_trajectory_files
from src.synthetic.online_generation import (
    COMBINED_TRAJECTORIES_FILENAME,
    PER_USER_TRAJECTORIES_DIRNAME,
    PER_USER_TRAJECTORY_COLUMNS,
    TRAJECTORY_OUTPUT_COMBINED,
    TRAJECTORY_OUTPUT_PER_USER,
    per_user_trajectory_filename,
    validate_offline_model_artifacts,
    write_trajectory_outputs,
)
from src.synthetic.offline_model import (
    TIMELINES_FILENAME,
    LABELED_IMNS_FILENAME,
    METADATA_FILENAME,
    POPULATION_DURATION_FILENAME,
    POPULATION_TRANSITION_FILENAME,
    USER_DURATION_FILENAME,
    USER_TRANSITION_FILENAME,
)


def _frame(uid, days=("2007-04-01", "2007-04-02")) -> pd.DataFrame:
    rows = []
    for i, day in enumerate(days):
        rows.append(
            {
                "user_id": uid,
                "trajectory_id": i,
                "lat": 45.0 + 0.01 * i,
                "lon": 9.0 + 0.01 * i,
                "time": 3600 * (i + 1),
                "day_date": day,
            }
        )
    return pd.DataFrame(rows)


def test_per_user_filenames_columns_counts_and_dates(tmp_path: Path) -> None:
    frames = [_frame(101), _frame("ERLCK", days=("2019-11-01",))]
    out = write_trajectory_outputs(
        frames,
        run_dir=tmp_path,
        target_city="zurich",
        trajectory_output_mode=TRAJECTORY_OUTPUT_PER_USER,
    )
    assert out["trajectory_output_mode"] == TRAJECTORY_OUTPUT_PER_USER
    assert out["n_users"] == 2
    assert out["n_gps_points"] == 3
    assert out["day_dates"] == ["2007-04-01", "2007-04-02", "2019-11-01"]
    assert out["combined_path"] is None
    traj_dir = tmp_path / PER_USER_TRAJECTORIES_DIRNAME
    assert traj_dir.is_dir()
    assert not (tmp_path / COMBINED_TRAJECTORIES_FILENAME).exists()

    expected_names = {
        per_user_trajectory_filename(101, "zurich"),
        per_user_trajectory_filename("ERLCK", "zurich"),
    }
    written = {p.name for p in traj_dir.glob("*.csv")}
    assert written == expected_names

    for path in out["per_user_paths"]:
        df = pd.read_csv(path)
        assert list(df.columns) == list(PER_USER_TRAJECTORY_COLUMNS)
        assert "user_id" not in df.columns

    discovered = discover_imn_trajectory_files(traj_dir)
    assert [uid for uid, _ in discovered] == [101, "ERLCK"]


def test_combined_mode_still_writes_single_csv(tmp_path: Path) -> None:
    out = write_trajectory_outputs(
        [_frame(1), _frame(2)],
        run_dir=tmp_path,
        target_city="milan",
        trajectory_output_mode=TRAJECTORY_OUTPUT_COMBINED,
    )
    assert out["combined_path"] == tmp_path / COMBINED_TRAJECTORIES_FILENAME
    assert out["per_user_paths"] == []
    df = pd.read_csv(out["combined_path"])
    assert "user_id" in df.columns
    assert set(df["user_id"].tolist()) == {1, 2}


def test_validate_offline_model_artifacts_counts(tmp_path: Path) -> None:
    model = tmp_path / "milan"
    model.mkdir()
    for name in (
        LABELED_IMNS_FILENAME,
        TIMELINES_FILENAME,
        USER_DURATION_FILENAME,
        USER_TRANSITION_FILENAME,
        POPULATION_TRANSITION_FILENAME,
        POPULATION_DURATION_FILENAME,
    ):
        (model / name).write_text("{}", encoding="utf-8")
    (model / METADATA_FILENAME).write_text(
        json.dumps(
            {
                "area_name": "milan",
                "n_labeled_imns": 10,
                "n_users_with_timelines": 10,
                "n_selected_users": 10,
            }
        ),
        encoding="utf-8",
    )
    info = validate_offline_model_artifacts(model, num_users=5)
    assert info["n_labeled_imns"] == 10
    with pytest.raises(ValueError, match="num_users=20"):
        validate_offline_model_artifacts(model, num_users=20)
