"""Failure reporting / nonzero exit for full + windowed IMN builders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.build_imns_from_generation_run as full_builder
import scripts.build_windowed_imns_from_generation_run as windowed_builder
from scripts.build_windowed_imns_from_generation_run import WindowBuildStats
from scripts.generated_imn_cells import (
    PAPER_FULL_PERIOD_GENERATED_CELLS,
    PAPER_WINDOWED_GENERATED_CELLS,
    generated_cell_paths,
)


def _make_traj_dir(run_root: Path, cell_id: str) -> Path:
    traj_dir, _out = generated_cell_paths(run_root, cell_id, "imn_from_trajectories")
    traj_dir.mkdir(parents=True, exist_ok=True)
    return traj_dir


def _cell_out(run_root: Path, cell_id: str, output_root_name: str) -> Path:
    _traj, out_dir = generated_cell_paths(run_root, cell_id, output_root_name)
    return out_dir


def _stub_full_ok(traj_dir, output_gz, **_kwargs):
    output_gz.parent.mkdir(parents=True, exist_ok=True)
    output_gz.write_bytes(b"ok-imn-line\n")
    return {"u1": "ok (3 trajectories)"}


def _stub_windowed_ok(_label, traj_dir, output_gz, **_kwargs):
    output_gz.parent.mkdir(parents=True, exist_ok=True)
    output_gz.write_bytes(b"ok-imn-line\n")
    return WindowBuildStats(n_users=1, n_imns_written=1, n_windows=1)


def test_paper_cell_counts_unchanged():
    assert len(PAPER_FULL_PERIOD_GENERATED_CELLS) == 5
    assert len(PAPER_WINDOWED_GENERATED_CELLS) == 9


def test_full_builder_continues_then_exits_nonzero_on_job_error(
    tmp_path: Path, monkeypatch
):
    run_root = tmp_path / "run"
    for cell in ("exp1/milan", "exp1/zurich"):
        _make_traj_dir(run_root, cell)

    def _build(traj_dir, output_gz, **kwargs):
        if "milan" in str(traj_dir):
            raise RuntimeError("boom-milan")
        return _stub_full_ok(traj_dir, output_gz, **kwargs)

    monkeypatch.setattr(full_builder, "build_imns_from_user_dir", _build)
    rc = full_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp1/milan,exp1/zurich",
        ]
    )
    assert rc == 1
    summary = json.loads(
        (run_root / "imn_from_trajectories" / "build_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["ok"] is False
    assert any("exp1/milan" in f for f in summary["failures"])
    assert "error" in summary["jobs"]["exp1/milan"]
    # Second job still attempted/built; partial outputs kept.
    zurich_gz = _cell_out(run_root, "exp1/zurich", "imn_from_trajectories") / "imns.json.gz"
    assert zurich_gz.is_file()
    assert zurich_gz.stat().st_size > 0
    assert "exp1/zurich" in summary["jobs"]
    assert "error" not in summary["jobs"]["exp1/zurich"]


def test_full_builder_fails_on_missing_or_empty_output(tmp_path: Path, monkeypatch):
    run_root = tmp_path / "run"
    _make_traj_dir(run_root, "exp1/milan")

    def _build_no_write(traj_dir, output_gz, **_kwargs):
        output_gz.parent.mkdir(parents=True, exist_ok=True)
        # Deliberately leave missing/empty output.
        return {"u1": "ok (3 trajectories)"}

    monkeypatch.setattr(full_builder, "build_imns_from_user_dir", _build_no_write)
    rc = full_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp1/milan",
        ]
    )
    assert rc == 1
    summary = json.loads(
        (run_root / "imn_from_trajectories" / "build_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["ok"] is False
    assert any("missing or empty output" in f for f in summary["failures"])


def test_full_builder_success_exit_zero(tmp_path: Path, monkeypatch):
    run_root = tmp_path / "run"
    _make_traj_dir(run_root, "exp1/milan")
    monkeypatch.setattr(full_builder, "build_imns_from_user_dir", _stub_full_ok)
    rc = full_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp1/milan",
        ]
    )
    assert rc == 0
    summary = json.loads(
        (run_root / "imn_from_trajectories" / "build_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["ok"] is True
    assert summary["failures"] == []


def test_windowed_builder_continues_then_exits_nonzero_on_job_error(
    tmp_path: Path, monkeypatch
):
    run_root = tmp_path / "run"
    for cell in ("exp2/milan__zurich", "exp2/milan__shenzhen"):
        _make_traj_dir(run_root, cell)

    def _build(label, traj_dir, output_gz, **kwargs):
        if "milan__zurich" in label:
            raise RuntimeError("boom-windowed")
        return _stub_windowed_ok(label, traj_dir, output_gz, **kwargs)

    monkeypatch.setattr(
        windowed_builder, "build_windowed_imns_from_user_dir", _build
    )
    rc = windowed_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp2/milan__zurich,exp2/milan__shenzhen",
        ]
    )
    assert rc == 1
    summary = json.loads(
        (
            run_root / "imn_from_trajectories_windowed" / "build_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["ok"] is False
    assert any("exp2/milan__zurich" in f for f in summary["failures"])
    other = (
        _cell_out(run_root, "exp2/milan__shenzhen", "imn_from_trajectories_windowed")
        / "imns.json.gz"
    )
    assert other.is_file() and other.stat().st_size > 0


def test_windowed_builder_exits_nonzero_on_sanity_failure(
    tmp_path: Path, monkeypatch
):
    run_root = tmp_path / "run"
    _make_traj_dir(run_root, "exp2/milan__zurich")
    monkeypatch.setattr(
        windowed_builder, "build_windowed_imns_from_user_dir", _stub_windowed_ok
    )
    monkeypatch.setattr(
        windowed_builder,
        "run_emitted_window_sanity_check",
        lambda *_a, **_k: ["exp2/milan__zurich user=u span=3"],
    )
    rc = windowed_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp2/milan__zurich",
        ]
    )
    assert rc == 1
    summary = json.loads(
        (
            run_root / "imn_from_trajectories_windowed" / "build_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["ok"] is False
    assert summary["sanity_check"]["emitted_window_span_ok"] is False
    assert any("sanity" in f for f in summary["failures"])
    # Output from the successful stub is retained.
    out = (
        _cell_out(run_root, "exp2/milan__zurich", "imn_from_trajectories_windowed")
        / "imns.json.gz"
    )
    assert out.is_file()


def test_windowed_only_imn_cloning_ignores_stale_merged_real_jobs(
    tmp_path: Path, monkeypatch
):
    """Prior real/* summary rows must not fail a scoped --only imn_cloning run."""
    run_root = tmp_path / "run"
    _make_traj_dir(run_root, "exp2/zurich__shenzhen")
    win_root = run_root / "imn_from_trajectories_windowed"
    win_root.mkdir(parents=True, exist_ok=True)
    prior = {
        "jobs": {
            "real/zurich": {
                "input": "/missing/real/zurich",
                "output": str(win_root / "real" / "zurich" / "imns.json.gz"),
                "n_users": 1,
                "n_windows": 1,
                "n_imns_written": 10,
            },
            "real/shenzhen": {
                "input": "/missing/real/shenzhen",
                "output": str(win_root / "real" / "shenzhen" / "imns.json.gz"),
                "n_users": 1,
                "n_windows": 1,
                "n_imns_written": 10,
            },
        }
    }
    (win_root / "build_summary.json").write_text(
        json.dumps(prior), encoding="utf-8"
    )
    monkeypatch.setattr(
        windowed_builder, "build_windowed_imns_from_user_dir", _stub_windowed_ok
    )
    rc = windowed_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp2/zurich__shenzhen",
        ]
    )
    assert rc == 0
    summary = json.loads(
        (win_root / "build_summary.json").read_text(encoding="utf-8")
    )
    assert summary["ok"] is True
    assert summary["failures"] == []
    assert "exp2/zurich__shenzhen" in summary["jobs"]
    # Prior real entries remain merged for inventory continuity.
    assert "real/zurich" in summary["jobs"]


def test_windowed_builder_fails_on_zero_imns_written(tmp_path: Path, monkeypatch):
    run_root = tmp_path / "run"
    _make_traj_dir(run_root, "exp2/milan__zurich")

    def _build(_label, traj_dir, output_gz, **_kwargs):
        output_gz.parent.mkdir(parents=True, exist_ok=True)
        output_gz.write_bytes(b"")  # empty
        return WindowBuildStats(n_users=1, n_imns_written=0, n_windows=1)

    monkeypatch.setattr(
        windowed_builder, "build_windowed_imns_from_user_dir", _build
    )
    rc = windowed_builder.main(
        [
            "--run-root",
            str(run_root),
            "--only",
            "imn_cloning",
            "--generated-cells",
            "exp2/milan__zurich",
        ]
    )
    assert rc == 1
    summary = json.loads(
        (
            run_root / "imn_from_trajectories_windowed" / "build_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert any(
        "missing or empty output" in f or "no IMNs written" in f
        for f in summary["failures"]
    )


def test_paper_imn_protocol_lists_five_full_period_and_nine_windowed_jobs():
    assert PAPER_FULL_PERIOD_GENERATED_CELLS == (
        "exp1/milan",
        "exp1/zurich",
        "exp1/shenzhen",
        "exp2/zurich__shenzhen",
        "exp2/shenzhen__zurich",
    )
    assert PAPER_WINDOWED_GENERATED_CELLS == (
        "exp2/milan__zurich",
        "exp2/milan__shenzhen",
        "exp2/zurich__milan",
        "exp2/shenzhen__milan",
        "exp2/zurich__shenzhen",
        "exp2/shenzhen__zurich",
        "exp3/relcal_milan_shenzhen_to_zurich",
        "exp3/relcal_milan_zurich_to_shenzhen",
        "exp3/relcal_zurich_shenzhen_to_milan",
    )
    assert len(PAPER_FULL_PERIOD_GENERATED_CELLS) == 5
    assert len(PAPER_WINDOWED_GENERATED_CELLS) == 9
