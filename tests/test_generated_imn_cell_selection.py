"""Explicit generated-cell selection for the two IMN builders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_windowed_imns_from_generation_run import WindowBuildStats
from scripts.generated_imn_cells import (
    PAPER_FULL_PERIOD_GENERATED_CELLS,
    PAPER_WINDOWED_GENERATED_CELLS,
    generated_cell_paths,
    normalize_generated_cell_id,
    parse_generated_cell_args,
    resolve_generated_imn_jobs,
    GeneratedCellSelectionError,
)
import scripts.build_imns_from_generation_run as full_builder
import scripts.build_windowed_imns_from_generation_run as windowed_builder

PAPER_CELLS = tuple(
    dict.fromkeys(PAPER_FULL_PERIOD_GENERATED_CELLS + PAPER_WINDOWED_GENERATED_CELLS)
)


def _make_traj_dir(run_root: Path, cell_id: str) -> Path:
    traj_dir, _out_dir = generated_cell_paths(run_root, cell_id, "imn_from_trajectories")
    traj_dir.mkdir(parents=True, exist_ok=True)
    return traj_dir


def _cell_out(run_root: Path, cell_id: str, output_root_name: str) -> Path:
    _traj, out_dir = generated_cell_paths(run_root, cell_id, output_root_name)
    return out_dir


def _populate_run_root(run_root: Path, cell_ids=PAPER_CELLS) -> None:
    for cell_id in cell_ids:
        _make_traj_dir(run_root, cell_id)


def _stub_full_build(traj_dir, output_gz, **_kwargs):
    output_gz.parent.mkdir(parents=True, exist_ok=True)
    output_gz.write_text("stub-full", encoding="utf-8")
    return {"stub": "ok"}


def _stub_windowed_build(_label, traj_dir, output_gz, **_kwargs):
    output_gz.parent.mkdir(parents=True, exist_ok=True)
    output_gz.write_text("stub-windowed", encoding="utf-8")
    return WindowBuildStats(n_users=1, n_imns_written=1)


def test_paper_ids_normalize_and_parse():
    assert parse_generated_cell_args(
        ["exp1/milan,exp1/zurich", "exp2/zurich__shenzhen"]
    ) == [
        "exp1/milan",
        "exp1/zurich",
        "exp2/zurich__shenzhen",
    ]
    for cell_id in PAPER_CELLS:
        assert normalize_generated_cell_id(cell_id) == cell_id


def test_resolve_rejects_invalid_and_missing_ids(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    _make_traj_dir(run_root, "exp1/milan")

    with pytest.raises(GeneratedCellSelectionError, match="requires --generated-cells"):
        resolve_generated_imn_jobs(
            run_root,
            None,
            output_root_name="imn_from_trajectories",
            building_generated=True,
            discover_jobs=lambda: [],
        )

    with pytest.raises(GeneratedCellSelectionError, match="invalid generated cell id"):
        resolve_generated_imn_jobs(
            run_root,
            ["not-a-cell"],
            output_root_name="imn_from_trajectories",
            building_generated=True,
            discover_jobs=lambda: [],
        )

    with pytest.raises(GeneratedCellSelectionError, match="exp1/zurich"):
        resolve_generated_imn_jobs(
            run_root,
            ["exp1/milan", "exp1/zurich"],
            output_root_name="imn_from_trajectories",
            building_generated=True,
            discover_jobs=lambda: [],
        )


def test_full_builder_requires_generated_cells(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    _make_traj_dir(run_root, "exp1/milan")
    with pytest.raises(SystemExit, match="requires --generated-cells"):
        full_builder.main(
            ["--run-root", str(run_root), "--only", "imn_cloning", "--dry-run"]
        )


def test_windowed_builder_requires_generated_cells(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    _make_traj_dir(run_root, "exp2/milan__zurich")
    with pytest.raises(SystemExit, match="requires --generated-cells"):
        windowed_builder.main(
            ["--run-root", str(run_root), "--only", "imn_cloning", "--dry-run"]
        )


def test_invalid_and_missing_cells_fail_clearly(tmp_path: Path, monkeypatch):
    run_root = tmp_path / "run"
    run_root.mkdir()
    _make_traj_dir(run_root, "exp1/milan")
    monkeypatch.setattr(full_builder, "build_imns_from_user_dir", _stub_full_build)
    monkeypatch.setattr(
        windowed_builder, "build_windowed_imns_from_user_dir", _stub_windowed_build
    )

    with pytest.raises(SystemExit, match="invalid generated cell id"):
        full_builder.main(
            [
                "--run-root",
                str(run_root),
                "--only",
                "imn_cloning",
                "--generated-cells",
                "exp9/nowhere",
            ]
        )
    with pytest.raises(SystemExit, match="exp1/zurich"):
        full_builder.main(
            [
                "--run-root",
                str(run_root),
                "--only",
                "imn_cloning",
                "--generated-cells",
                "exp1/milan,exp1/zurich",
            ]
        )
    with pytest.raises(SystemExit, match="missing trajectory directory"):
        windowed_builder.main(
            [
                "--run-root",
                str(run_root),
                "--only",
                "imn_cloning",
                "--generated-cells",
                "exp2/milan__zurich",
            ]
        )
    assert not (run_root / "imn_from_trajectories").exists()
    assert not (run_root / "imn_from_trajectories_windowed").exists()


def test_full_builder_selects_only_requested_cells(tmp_path: Path, monkeypatch):
    run_root = tmp_path / "run"
    _populate_run_root(run_root)
    unselected = "exp1/zurich"
    unselected_out = _cell_out(run_root, unselected, "imn_from_trajectories")
    unselected_out.mkdir(parents=True)
    marker = unselected_out / "keep_me.txt"
    marker.write_text("untouched", encoding="utf-8")
    prior = unselected_out / "imns.json.gz"
    prior.write_text("prior", encoding="utf-8")

    monkeypatch.setattr(full_builder, "build_imns_from_user_dir", _stub_full_build)
    full_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp1/milan",
            "--generated-cells",
            "exp2/zurich__shenzhen",
        ]
    )

    summary = json.loads(
        (run_root / "imn_from_trajectories" / "build_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["generated_cells_requested"] == [
        "exp1/milan",
        "exp2/zurich__shenzhen",
    ]
    assert summary["generated_cells_selected"] == [
        "exp1/milan",
        "exp2/zurich__shenzhen",
    ]
    milan_gz = _cell_out(run_root, "exp1/milan", "imn_from_trajectories") / "imns.json.gz"
    zh_sz_gz = (
        _cell_out(run_root, "exp2/zurich__shenzhen", "imn_from_trajectories")
        / "imns.json.gz"
    )
    assert milan_gz.is_file()
    assert zh_sz_gz.is_file()
    assert marker.read_text(encoding="utf-8") == "untouched"
    assert prior.read_text(encoding="utf-8") == "prior"
    assert not (
        _cell_out(run_root, "exp2/milan__zurich", "imn_from_trajectories")
    ).exists()
    assert "exp1/zurich" not in summary["jobs"]
    assert "exp2/milan__zurich" not in summary["jobs"]


def test_windowed_builder_selects_only_requested_cells(tmp_path: Path, monkeypatch):
    run_root = tmp_path / "run"
    _populate_run_root(run_root)
    unselected = "exp2/milan__shenzhen"
    unselected_out = _cell_out(run_root, unselected, "imn_from_trajectories_windowed")
    unselected_out.mkdir(parents=True)
    marker = unselected_out / "keep_me.txt"
    marker.write_text("untouched", encoding="utf-8")
    prior = unselected_out / "imns.json.gz"
    prior.write_text("prior", encoding="utf-8")

    monkeypatch.setattr(
        windowed_builder, "build_windowed_imns_from_user_dir", _stub_windowed_build
    )
    windowed_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            ",".join(
                [
                    "exp2/milan__zurich",
                    "exp3/relcal_milan_shenzhen_to_zurich",
                ]
            ),
        ]
    )

    summary = json.loads(
        (
            run_root / "imn_from_trajectories_windowed" / "build_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["generated_cells_requested"] == [
        "exp2/milan__zurich",
        "exp3/relcal_milan_shenzhen_to_zurich",
    ]
    assert summary["generated_cells_selected"] == summary["generated_cells_requested"]
    assert (
        _cell_out(run_root, "exp2/milan__zurich", "imn_from_trajectories_windowed")
        / "imns.json.gz"
    ).is_file()
    assert (
        _cell_out(
            run_root,
            "exp3/relcal_milan_shenzhen_to_zurich",
            "imn_from_trajectories_windowed",
        )
        / "imns.json.gz"
    ).is_file()
    assert marker.read_text(encoding="utf-8") == "untouched"
    assert prior.read_text(encoding="utf-8") == "prior"
    assert not (
        _cell_out(run_root, "exp1/milan", "imn_from_trajectories_windowed")
    ).exists()
    assert "exp2/milan__shenzhen" not in summary["jobs"]
    assert "exp1/milan" not in summary["jobs"]


def test_dry_run_does_not_create_selected_or_unselected_outputs(
    tmp_path: Path, monkeypatch, capsys
):
    run_root = tmp_path / "run"
    _populate_run_root(run_root)
    monkeypatch.setattr(
        full_builder,
        "build_imns_from_user_dir",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build must not run")),
    )
    monkeypatch.setattr(
        windowed_builder,
        "build_windowed_imns_from_user_dir",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build must not run")),
    )

    full_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            ",".join(PAPER_FULL_PERIOD_GENERATED_CELLS),
            "--dry-run",
        ]
    )
    windowed_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            ",".join(PAPER_WINDOWED_GENERATED_CELLS),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr().out
    assert "generated_cells_requested=" in captured
    assert "generated_cells_selected=" in captured
    for cell_id in PAPER_FULL_PERIOD_GENERATED_CELLS:
        assert cell_id in captured
    for cell_id in PAPER_WINDOWED_GENERATED_CELLS:
        assert cell_id in captured
    assert not (run_root / "imn_from_trajectories").exists()
    assert not (run_root / "imn_from_trajectories_windowed").exists()


def test_competitors_only_does_not_require_generated_cells(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    _make_traj_dir(run_root, "exp1/milan")
    full_builder.main(
        ["--run-root", str(run_root), "--only", "competitors", "--dry-run"]
    )
    windowed_builder.main(
        ["--run-root", str(run_root), "--only", "competitors", "--dry-run"]
    )
    assert not (run_root / "imn_from_trajectories").exists()
    assert not (run_root / "imn_from_trajectories_windowed").exists()
    assert not _cell_out(run_root, "exp1/milan", "imn_from_trajectories").exists()
