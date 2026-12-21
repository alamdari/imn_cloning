"""Graph/IMN cohort resolution from synthetic IMN fixtures."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.io.imn_loading import read_imn  # noqa: E402
from src.metrics.imn_cloning_cohort import resolve_graph_imn_real_reference  # noqa: E402


def _write_imn(path: Path, uids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for uid in uids:
            handle.write(
                json.dumps(
                    {
                        "uid": uid,
                        "location_prototype": {"0": [45.46, 9.19], "1": [45.47, 9.20]},
                        "location_features": {
                            "0": {"loc_support": 2},
                            "1": {"loc_support": 1},
                        },
                        "traj_location_from_to": {"0": ["0", "1"]},
                        "tid_se_times": {"0": [1, 2]},
                    }
                )
                + "\n"
            )


def _write_traj(path: Path, city: str, uids: list[str]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for uid in uids:
        (path / f"user_{uid}_{city}_trajectory.csv").write_text(
            "trajectory_id,lat,lon,time,day_date\n0,45.46,9.19,1,2007-04-01\n",
            encoding="utf-8",
        )


def test_same_city_graph_cohort_uses_generated_imn_users(tmp_path: Path):
    generated = tmp_path / "generated.json.gz"
    real = tmp_path / "real.json.gz"
    traj = tmp_path / "traj"
    _write_imn(generated, ["a", "b"])
    _write_imn(real, ["a", "b", "c"])
    _write_traj(traj, "milan", ["a", "b", "c"])
    cohort = resolve_graph_imn_real_reference(
        source_city="milan",
        target_city="milan",
        generated_imn_file=generated,
        real_imn_file=real,
        run_seed=42,
        generated_trajectories_dir=traj,
        real_imns=read_imn(real),
    )
    assert cohort.generated_trajectory_user_count == 3
    assert cohort.generated_imn_user_count == 2
    assert cohort.evaluation_mode == "same_city_same_user_cohort"
    assert cohort.generated_user_ids == cohort.real_cohort_user_ids
    assert set(cohort.generated_user_ids) == {"a", "b"}


def test_cross_city_graph_cohort_matches_generated_imn_size(tmp_path: Path):
    generated = tmp_path / "generated.json.gz"
    real = tmp_path / "real.json.gz"
    _write_imn(generated, ["g1", "g2"])
    _write_imn(real, ["r1", "r2", "r3", "r4"])
    cohort = resolve_graph_imn_real_reference(
        source_city="milan",
        target_city="zurich",
        generated_imn_file=generated,
        real_imn_file=real,
        run_seed=42,
        max_users=2,
        real_imns=read_imn(real),
    )
    assert cohort.evaluation_mode == "cross_city_target_matched_size_cohort"
    assert len(cohort.generated_user_ids) == 2
    assert len(cohort.real_cohort_user_ids) == 2
    assert set(cohort.generated_user_ids).isdisjoint(set(cohort.real_cohort_user_ids))
