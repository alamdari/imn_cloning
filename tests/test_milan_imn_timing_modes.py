"""Milan IMN builder: no implicit resume; paper timing flags."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts import build_imn_milan_no_border_hw as milan  # noqa: E402


def _write_jsonl_gz(path: Path, n: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"uid": i, "locations": {"0": [9.1, 45.4], "1": [9.2, 45.5]}}) + "\n")


def test_default_refuses_existing_full_imn(tmp_path: Path) -> None:
    full = tmp_path / "full.json.gz"
    _write_jsonl_gz(full)
    gps = tmp_path / "gps.csv"
    gps.write_text("id,longitude,latitude\n1,9.1,45.4\n", encoding="utf-8")
    argv = [
        "build_imn_milan_no_border_hw.py",
        "--gps-csv",
        str(gps),
        "--full-imn-out",
        str(full),
        "--final-imn-out",
        str(tmp_path / "final.json.gz"),
        "--traj-dir",
        str(tmp_path / "traj"),
        "--report-dir",
        str(tmp_path / "report"),
    ]
    with mock.patch.object(sys, "argv", argv):
        with pytest.raises(SystemExit) as exc:
            milan.main()
    assert "no implicit resume" in str(exc.value).lower() or "Refusing" in str(exc.value)


def test_clean_run_marks_timing_valid_for_paper(tmp_path: Path) -> None:
    gps = tmp_path / "gps.csv"
    gps.write_text("id,longitude,latitude\n1,9.1,45.4\n2,9.2,45.5\n", encoding="utf-8")
    full = tmp_path / "full.json.gz"
    final = tmp_path / "final.json.gz"
    traj = tmp_path / "traj"
    report = tmp_path / "report"

    def _fake_generate(**kwargs):
        _write_jsonl_gz(Path(kwargs["output_imns"]), n=2)
        Path(kwargs["trajectories_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(kwargs["trajectories_dir"]) / "u1.json").write_text("{}", encoding="utf-8")

    argv = [
        "build_imn_milan_no_border_hw.py",
        "--gps-csv",
        str(gps),
        "--full-imn-out",
        str(full),
        "--final-imn-out",
        str(final),
        "--traj-dir",
        str(traj),
        "--report-dir",
        str(report),
    ]
    with mock.patch.object(sys, "argv", argv), mock.patch.object(
        milan, "generate_imns_from_milan", side_effect=_fake_generate
    ), mock.patch.object(
        milan,
        "filter_imn_only",
        return_value=(
            [json.dumps({"uid": 0}), json.dumps({"uid": 1})],
            [],
            {
                "kept_users": 2,
                "removed_users": 0,
                "missing_loc0": 0,
                "missing_loc1": 0,
                "invalid_coordinates": 0,
                "duplicate_imn_uid_rows": 0,
            },
        ),
    ):
        assert milan.main() == 0

    timing = json.loads((report / "timing_summary.json").read_text(encoding="utf-8"))
    assert timing["imn_build_reused"] is False
    assert timing["timing_valid_for_paper"] is True
    assert timing["timing_s"]["imn_build"] is not None
    assert float(timing["timing_s"]["imn_build"]) >= 0.0
    assert timing["counts"]["final_imn_users"] == 2
    assert final.is_file()
    summary = json.loads((report / "build_summary.json").read_text(encoding="utf-8"))
    assert summary["n_final_users"] == 2
    assert "expected_final_users" not in summary


def test_skip_imn_marks_timing_not_paper_valid(tmp_path: Path) -> None:
    full = tmp_path / "full.json.gz"
    _write_jsonl_gz(full, n=2)
    gps = tmp_path / "gps.csv"
    gps.write_text("id,longitude,latitude\n1,9.1,45.4\n", encoding="utf-8")
    final = tmp_path / "final.json.gz"
    report = tmp_path / "report"
    argv = [
        "build_imn_milan_no_border_hw.py",
        "--gps-csv",
        str(gps),
        "--full-imn-out",
        str(full),
        "--final-imn-out",
        str(final),
        "--traj-dir",
        str(tmp_path / "traj"),
        "--report-dir",
        str(report),
        "--skip-imn",
    ]
    with mock.patch.object(sys, "argv", argv), mock.patch.object(
        milan,
        "filter_imn_only",
        return_value=(
            [json.dumps({"uid": 0}), json.dumps({"uid": 1})],
            [],
            {
                "kept_users": 2,
                "removed_users": 0,
                "missing_loc0": 0,
                "missing_loc1": 0,
                "invalid_coordinates": 0,
                "duplicate_imn_uid_rows": 0,
            },
        ),
    ):
        assert milan.main() == 0

    timing = json.loads((report / "timing_summary.json").read_text(encoding="utf-8"))
    assert timing["imn_build_reused"] is True
    assert timing["timing_valid_for_paper"] is False
    assert float(timing["timing_s"]["imn_build"]) == 0.0


def test_refuses_output_collision_with_gps_even_with_overwrite(tmp_path: Path) -> None:
    gps = tmp_path / "gps.csv"
    gps.write_text("id,longitude,latitude\n1,9.1,45.4\n", encoding="utf-8")
    argv = [
        "build_imn_milan_no_border_hw.py",
        "--gps-csv",
        str(gps),
        "--full-imn-out",
        str(gps),  # collision with input
        "--final-imn-out",
        str(tmp_path / "final.json.gz"),
        "--traj-dir",
        str(tmp_path / "traj"),
        "--report-dir",
        str(tmp_path / "report"),
        "--overwrite",
    ]
    with mock.patch.object(sys, "argv", argv):
        with pytest.raises(SystemExit) as exc:
            milan.main()
    assert "--gps-csv" in str(exc.value)
    assert "--overwrite" in str(exc.value).lower() or "even with" in str(exc.value).lower()


def test_refuses_colliding_outputs_even_with_overwrite(tmp_path: Path) -> None:
    gps = tmp_path / "gps.csv"
    gps.write_text("id,longitude,latitude\n1,9.1,45.4\n", encoding="utf-8")
    same = tmp_path / "same.json.gz"
    argv = [
        "build_imn_milan_no_border_hw.py",
        "--gps-csv",
        str(gps),
        "--full-imn-out",
        str(same),
        "--final-imn-out",
        str(same),
        "--traj-dir",
        str(tmp_path / "traj"),
        "--report-dir",
        str(tmp_path / "report"),
        "--overwrite",
    ]
    with mock.patch.object(sys, "argv", argv):
        with pytest.raises(SystemExit) as exc:
            milan.main()
    assert "colliding output paths" in str(exc.value)
