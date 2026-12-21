"""Exp1/Exp2/Exp3 experiment runner: offline→online; Exp3 is relative-calendar."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import scripts.run_generation_experiments as rge
from scripts.run_generation_experiments import (
    _ONLINE,
    _build_online_command,
    _remote_dataset_entry,
    main as run_experiments_main,
    resolve_generation_start_date,
    resolve_offline_model_dir,
)
from src.synthetic.exp3_relative_calendar import (
    GENERATION_PATH as EXP3_GENERATION_PATH,
    MIX_POLICIES,
)
from src.synthetic.offline_model import (
    TIMELINES_FILENAME,
    TIMELINES_SCHEMA_VERSION,
    LABELED_IMNS_FILENAME,
    METADATA_FILENAME,
    POPULATION_DURATION_FILENAME,
    POPULATION_TRANSITION_FILENAME,
    USER_DURATION_FILENAME,
    USER_TRANSITION_FILENAME,
)
from src.synthetic.online_generation import TRAJECTORY_OUTPUT_PER_USER


def _stub_offline_model(root: Path, city: str, n_users: int = 50) -> Path:
    model = root / city
    model.mkdir(parents=True, exist_ok=True)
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
                "area_name": city,
                "timezone": "Europe/Rome" if city == "milan" else "Europe/Zurich",
                "timelines_schema_version": TIMELINES_SCHEMA_VERSION,
                "n_labeled_imns": n_users,
                "n_users_with_timelines": n_users,
                "n_selected_users": n_users,
            }
        ),
        encoding="utf-8",
    )
    return model


def _relcal_mixes() -> list[dict]:
    return [
        {
            "id": "relcal_milan_shenzhen_to_zurich",
            "enabled": True,
            "target_city": "zurich",
            "sources": [
                {"dataset_key": "milan", "max_users": 2},
                {"dataset_key": "shenzhen", "max_users": 2},
            ],
        },
        {
            "id": "relcal_milan_zurich_to_shenzhen",
            "enabled": True,
            "target_city": "shenzhen",
            "sources": [
                {"dataset_key": "milan", "max_users": 2},
                {"dataset_key": "zurich", "max_users": 2},
            ],
        },
        {
            "id": "relcal_zurich_shenzhen_to_milan",
            "enabled": True,
            "target_city": "milan",
            "sources": [
                {"dataset_key": "zurich", "max_users": 2},
                {"dataset_key": "shenzhen", "max_users": 2},
            ],
        },
    ]


def _write_plan(
    tmp_path: Path,
    *,
    exp3_enabled: bool = False,
    seed: int = 47,
    include_shenzhen: bool = False,
    mixes: list[dict] | None = None,
) -> Path:
    offline_root = tmp_path / "offline_models"
    for city in ("milan", "zurich"):
        _stub_offline_model(offline_root, city, n_users=20)
        (tmp_path / f"{city}_imn.json.gz").write_bytes(b"\x1f\x8b")
        (tmp_path / f"{city}_poi.json.gz").write_bytes(b"\x1f\x8b")

    plan = {
        "version": 1,
        "output_root": str(tmp_path / "online_generation"),
        "run_id": "dryrun_test",
        "defaults": {
            "require_poi": False,
            "offline_models_root": str(offline_root),
            "num_users": 5,
            "seed": seed,
            "spatial_randomness": 0.0,
            "population_mix": 0.5,
            "generate_visual_artifacts": False,
            "mapping_strategy": "samp_all_k90",
            "osm_backend": "pbf",
            "pbf_processing_mode": "osmium_extract",
            "pbf_feature_mode": "full",
            "pbf_cache_dir": str(tmp_path / "pbf_cache"),
            "pbf_allow_download": False,
        },
        "cohort": {
            "dataset_keys": ["milan", "zurich"]
            + (["shenzhen"] if include_shenzhen else [])
        },
        "datasets": {
            "milan": {
                "enabled": True,
                "imn": str(tmp_path / "milan_imn.json.gz"),
                "poi": str(tmp_path / "milan_poi.json.gz"),
                "data_dir": str(tmp_path / "spatial"),
                "start_date": "2007-04-01",
            },
            "zurich": {
                "enabled": True,
                "imn": str(tmp_path / "zurich_imn.json.gz"),
                "poi": str(tmp_path / "zurich_poi.json.gz"),
                "data_dir": str(tmp_path / "spatial"),
                "start_date": "2019-11-01",
            },
        },
        "experiment_1_local": {"enabled": True, "overrides": {}},
        "experiment_2_remote": {"enabled": True, "overrides": {}},
        "experiment_3_multi_source": {
            "enabled": exp3_enabled,
            "mixes": mixes if mixes is not None else _relcal_mixes(),
        },
    }
    if include_shenzhen:
        _stub_offline_model(offline_root, "shenzhen", n_users=20)
        (tmp_path / "shenzhen_imn.json.gz").write_bytes(b"\x1f\x8b")
        (tmp_path / "shenzhen_poi.json.gz").write_bytes(b"\x1f\x8b")
        plan["datasets"]["shenzhen"] = {
            "enabled": True,
            "imn": str(tmp_path / "shenzhen_imn.json.gz"),
            "poi": str(tmp_path / "shenzhen_poi.json.gz"),
            "data_dir": str(tmp_path / "spatial"),
            "start_date": "2024-05-01",
        }
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    return path


def test_build_online_command_targets_offline_online_script(tmp_path: Path) -> None:
    """Milan→Zurich command must pass the Zurich target start, not Milan's."""
    model = _stub_offline_model(tmp_path, "milan")
    cmd = _build_online_command(
        offline_model_dir=model,
        source_city="milan",
        target_city="zurich",
        results_dir=tmp_path / "job",
        data_dir=str(tmp_path / "spatial"),
        start_date="2019-11-01",
        run_defaults={
            "num_users": 10,
            "seed": 47,
            "spatial_randomness": 0.0,
            "population_mix": 0.5,
            "mapping_strategy": "samp_all_k90",
            "osm_backend": "pbf",
            "pbf_processing_mode": "osmium_extract",
            "pbf_feature_mode": "full",
            "pbf_cache_dir": str(tmp_path / "pbf"),
            "pbf_allow_download": False,
        },
    )
    assert Path(cmd[1]).resolve() == _ONLINE.resolve()
    assert "--trajectory-output-mode" in cmd
    assert TRAJECTORY_OUTPUT_PER_USER in cmd
    assert "--offline-model-dir" in cmd
    assert "--source-city" in cmd
    assert cmd[cmd.index("--source-city") + 1] == "milan"
    assert "--target-city" in cmd
    assert cmd[cmd.index("--target-city") + 1] == "zurich"
    assert "--start-date" in cmd
    assert cmd[cmd.index("--start-date") + 1] == "2019-11-01"
    assert "2007-04-01" not in cmd
    assert "--target-bbox" in cmd
    assert "--results-dir" in cmd
    assert "--seed" in cmd and "47" in cmd


def test_resolve_generation_start_date_uses_target_not_source() -> None:
    datasets = {
        "milan": {"start_date": "2007-04-01"},
        "zurich": {"start_date": "2019-11-01"},
        "shenzhen": {"start_date": "2024-05-01"},
    }
    assert resolve_generation_start_date(target_city="zurich", datasets=datasets) == (
        "2019-11-01"
    )
    assert resolve_generation_start_date(target_city="milan", datasets=datasets) == (
        "2007-04-01"
    )
    with pytest.raises(ValueError, match="target/output city='zurich'"):
        resolve_generation_start_date(
            target_city="zurich",
            datasets={"zurich": {"data_dir": "/tmp"}, "milan": {"start_date": "2007-04-01"}},
        )


def test_exp2_all_six_pairs_use_target_start_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every directed Exp2 pair passes datasets[target].start_date."""
    plan = _write_plan(tmp_path, exp3_enabled=False, include_shenzhen=True)
    rc = run_experiments_main(["--config", str(plan), "--only", "2", "--dry-run"])
    assert rc == 0
    expected = {
        ("milan", "zurich"): "2019-11-01",
        ("milan", "shenzhen"): "2024-05-01",
        ("zurich", "milan"): "2007-04-01",
        ("zurich", "shenzhen"): "2024-05-01",
        ("shenzhen", "milan"): "2007-04-01",
        ("shenzhen", "zurich"): "2019-11-01",
    }
    assert len(expected) == 6
    run_root = tmp_path / "online_generation" / "dryrun_test"
    for (src, tgt), start in expected.items():
        meta_path = (
            run_root / "exp2_remote_mobility" / f"{src}__{tgt}" / "job_meta.json"
        )
        assert meta_path.is_file(), f"missing job_meta for {src}→{tgt}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["source_dataset_key"] == src
        assert meta["target_city"] == tgt
        assert meta["start_date"] == start
        cmd = meta["online_command"]
        assert cmd[cmd.index("--start-date") + 1] == start
        assert cmd[cmd.index("--source-city") + 1] == src
        assert cmd[cmd.index("--target-city") + 1] == tgt
        remote = _remote_dataset_entry(
            {
                "milan": {"start_date": "2007-04-01", "data_dir": "d", "imn": "i", "poi": "p"},
                "zurich": {"start_date": "2019-11-01", "data_dir": "d", "imn": "i", "poi": "p"},
                "shenzhen": {"start_date": "2024-05-01", "data_dir": "d", "imn": "i", "poi": "p"},
            },
            src,
            tgt,
        )
        assert remote["start_date"] == start
    captured = capsys.readouterr()
    assert (captured.out + captured.err).count("[dry-run]") == 6


def test_dry_run_exp1_exp2_invokes_only_online_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _write_plan(tmp_path, exp3_enabled=False)
    rc = run_experiments_main(["--config", str(plan), "--only", "1,2", "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "generate_from_offline_model.py" in out
    assert out.count("[dry-run]") == 2 + 2  # 2 Exp1 + 2 Exp2
    assert "--trajectory-output-mode per_user" in out
    job_meta = (
        tmp_path
        / "online_generation"
        / "dryrun_test"
        / "exp1_local_mobility"
        / "milan"
        / "job_meta.json"
    )
    assert job_meta.is_file()
    meta = json.loads(job_meta.read_text(encoding="utf-8"))
    assert meta["generation_path"] == "offline_to_online"
    assert Path(meta["online_command"][1]).resolve() == _ONLINE.resolve()
    assert meta["trajectory_output_mode"] == TRAJECTORY_OUTPUT_PER_USER
    assert meta["offline_model_preflight"]["n_labeled_imns"] == 20
    assert meta["start_date"] == "2007-04-01"
    assert meta["online_command"][meta["online_command"].index("--start-date") + 1] == (
        "2007-04-01"
    )
    exp2_meta = json.loads(
        (
            tmp_path
            / "online_generation"
            / "dryrun_test"
            / "exp2_remote_mobility"
            / "milan__zurich"
            / "job_meta.json"
        ).read_text(encoding="utf-8")
    )
    assert exp2_meta["start_date"] == "2019-11-01"
    assert exp2_meta["source_dataset_key"] == "milan"
    assert exp2_meta["target_city"] == "zurich"


def test_missing_target_start_date_writes_durable_failure(tmp_path: Path) -> None:
    plan_path = _write_plan(tmp_path, exp3_enabled=False)
    raw = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    del raw["datasets"]["zurich"]["start_date"]
    # Poison defaults so a silent fallback cannot succeed.
    raw["defaults"]["start_date"] = "2007-04-01"
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    rc = run_experiments_main(
        ["--config", str(plan_path), "--only", "2", "--dry-run"]
    )
    assert rc != 0
    meta = json.loads(
        (
            tmp_path
            / "online_generation"
            / "dryrun_test"
            / "exp2_remote_mobility"
            / "milan__zurich"
            / "job_meta.json"
        ).read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert meta["exit_code"] == 3
    assert "target/output city" in meta["error"]
    assert "zurich" in meta["error"]


def test_runner_wrong_shaped_online_metadata_is_durable_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Successful online exit + metadata.json=[] must not look completed."""
    plan = _write_plan(tmp_path, exp3_enabled=False)

    def fake_run(cmd, cwd=None):  # noqa: ANN001
        # generate_from_offline_model writes metadata.json under --results-dir.
        results_dir = Path(cmd[cmd.index("--results-dir") + 1])
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "metadata.json").write_text("[]", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = run_experiments_main(["--config", str(plan), "--only", "1"])
    assert rc != 0

    meta = json.loads(
        (
            tmp_path
            / "online_generation"
            / "dryrun_test"
            / "exp1_local_mobility"
            / "milan"
            / "job_meta.json"
        ).read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert meta["exit_code"] != 0
    assert meta["online_metadata_present"] is False
    assert "error" in meta
    err = meta["error"]
    assert "wrong top-level" in err or "wrong shape" in err.lower()
    assert "list" in err.lower() or "[]" in err or "completion" in err.lower()


def test_runner_does_not_import_or_call_legacy_exp3() -> None:
    assert not hasattr(rge, "build_exp3_mixed_offline_model")
    assert not hasattr(rge, "generate_from_exp3_offline")
    src = inspect.getsource(rge._run_exp3_mix)
    assert "build_exp3_mixed_offline_model(" not in src
    assert "generate_from_exp3_offline(" not in src
    assert "prepare_relative_mix(" in src
    assert "get_relcal_mix_policy" in src


def test_dry_run_schedules_exp1_exp2_and_relative_calendar_exp3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _write_plan(
        tmp_path, exp3_enabled=True, seed=51, include_shenzhen=True
    )
    rc = run_experiments_main(["--config", str(plan), "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err
    # 3 Exp1 + 6 Exp2 + 3 Exp3
    assert out.count("[dry-run]") == 3 + 6 + 3
    assert "generate_from_offline_model.py" in out
    assert "relative-calendar" in out
    assert "calendar-align" not in out

    run_root = tmp_path / "online_generation" / "dryrun_test"
    resolved = yaml.safe_load((run_root / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert resolved["defaults"]["seed"] == 51
    assert resolved["exp3_generation_path"] == EXP3_GENERATION_PATH
    assert resolved["exp3_legacy_calendar_not_used"] is True

    mix_ids = list(MIX_POLICIES)
    for mix_id in mix_ids:
        plan_path = run_root / "exp3_multi_source" / mix_id / "dry_run_plan.json"
        assert plan_path.is_file(), mix_id
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        assert payload["generation_path"] == EXP3_GENERATION_PATH
        assert payload["seed"] == 51
        assert payload["users_per_source"] == 2
        assert payload["legacy_exp3_calendar_not_used"] is True
        assert payload["legacy_builder_not_called"] == "build_exp3_mixed_offline_model"
        assert payload["online_start_date"] == {
            "relcal_milan_shenzhen_to_zurich": "2019-11-01",
            "relcal_milan_zurich_to_shenzhen": "2024-05-01",
            "relcal_zurich_shenzhen_to_milan": "2007-04-01",
        }[mix_id]
        assert payload["timeline_day_zero"] == payload["online_start_date"]
        assert payload["start_date"] == payload["online_start_date"]
        assert payload["output_horizon"][0] == payload["online_start_date"]
        assert payload["remap_horizon"] == payload["output_horizon"]
        assert "synthetic_horizon" not in payload

    exp1_dirs = list((run_root / "exp1_local_mobility").iterdir())
    exp2_dirs = list((run_root / "exp2_remote_mobility").iterdir())
    assert len(exp1_dirs) == 3
    assert len(exp2_dirs) == 6


def test_legacy_exp3_mix_id_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _write_plan(
        tmp_path,
        exp3_enabled=True,
        include_shenzhen=True,
        mixes=[
            {
                "id": "shenzhen_zurich_to_milan",
                "enabled": True,
                "target_city": "milan",
                "sources": [
                    {"dataset_key": "shenzhen", "max_users": 2},
                    {"dataset_key": "zurich", "max_users": 2},
                ],
            }
        ],
    )
    rc = run_experiments_main(["--config", str(plan), "--only", "3", "--dry-run"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "relative-calendar mix" in err
    assert "build_exp3_mixed_offline_model" in err


def test_exp3_uses_yaml_seed_and_relative_prepare_not_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _write_plan(
        tmp_path, exp3_enabled=True, seed=53, include_shenzhen=True
    )
    calls: dict[str, list] = {"prepare": [], "generate": [], "validate": []}

    def fake_prepare(**kwargs):
        calls["prepare"].append(kwargs)
        mix_dir = Path(kwargs["output_mix_dir"])
        mix_dir.mkdir(parents=True, exist_ok=True)
        offline = mix_dir / "offline_models" / kwargs["mix_id"]
        offline.mkdir(parents=True, exist_ok=True)
        (mix_dir / "mix_manifest.json").write_text(
            json.dumps({"mix_id": kwargs["mix_id"], "seed": kwargs["seed"]}),
            encoding="utf-8",
        )
        return {
            "mix_dir": mix_dir,
            "offline_model_dir": offline,
            "n_merged_users": 4,
            "manifest": {"mix_id": kwargs["mix_id"], "seed": kwargs["seed"]},
        }

    def fake_generate(**kwargs):
        calls["generate"].append(kwargs)
        results_dir = Path(kwargs["results_dir"])
        traj = results_dir / "synthetic_trajectories"
        traj.mkdir(parents=True, exist_ok=True)
        return {
            "metadata": {
                "n_selected_users": 4,
                "n_users_generated": 4,
                "n_failed_users": 0,
            }
        }

    def fake_validate(mix_id, traj_dir, **kwargs):
        calls["validate"].append({"mix_id": mix_id, "traj_dir": traj_dir, **kwargs})
        return {"ok": True, "n_planned_generated_weeks": 1}

    monkeypatch.setattr(rge, "_read_jsonl_gz", lambda _path: [])
    monkeypatch.setattr(rge, "_index_by_uid", lambda _rows: {})
    monkeypatch.setattr(rge, "prepare_relative_mix", fake_prepare)
    monkeypatch.setattr(rge, "generate_from_offline_model", fake_generate)
    monkeypatch.setattr(rge, "validate_generated_trajectory_calendars", fake_validate)

    rc = run_experiments_main(["--config", str(plan), "--only", "3"])
    assert rc == 0
    assert {c["mix_id"] for c in calls["prepare"]} == set(MIX_POLICIES)
    assert all(c["seed"] == 53 for c in calls["prepare"])
    assert all(c["users_per_source"] == 2 for c in calls["prepare"])
    assert all(c["build_offline"] is True for c in calls["prepare"])
    assert all(c["seed"] == 53 for c in calls["generate"])
    assert all(c["spatial_randomness"] == 0.0 for c in calls["generate"])
    assert all(c["num_users"] is None for c in calls["generate"])
    expected_starts = {
        "relcal_milan_shenzhen_to_zurich": "2019-11-01",
        "relcal_milan_zurich_to_shenzhen": "2024-05-01",
        "relcal_zurich_shenzhen_to_milan": "2007-04-01",
    }
    # generate kwargs do not include mix_id; pair by target_city
    by_target = {c["target_city"]: c["start_date"] for c in calls["generate"]}
    assert by_target["zurich"] == "2019-11-01"
    assert by_target["shenzhen"] == "2024-05-01"
    assert by_target["milan"] == "2007-04-01"
    assert set(by_target.values()) == set(expected_starts.values())
    assert len(calls["validate"]) == 3

    run_root = tmp_path / "online_generation" / "dryrun_test"
    meta = json.loads(
        (
            run_root
            / "exp3_multi_source"
            / "relcal_milan_shenzhen_to_zurich"
            / "generation"
            / "job_meta.json"
        ).read_text(encoding="utf-8")
    )
    assert meta["generation_path"] == EXP3_GENERATION_PATH
    assert meta["seed"] == 53
    assert meta["legacy_exp3_calendar_not_used"] is True


def test_resolve_offline_model_dir_prefers_dataset_override(tmp_path: Path) -> None:
    custom = tmp_path / "custom_milan"
    custom.mkdir()
    path = resolve_offline_model_dir(
        source_key="milan",
        dataset_entry={"offline_model_dir": str(custom)},
        run_defaults={"offline_models_root": str(tmp_path / "unused")},
    )
    assert path == custom.resolve()
