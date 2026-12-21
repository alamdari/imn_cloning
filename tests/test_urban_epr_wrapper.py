"""Focused tests for the UrbanEPR IMN-Cloning adapter (not the authors' core)."""

from __future__ import annotations

import random
import sys
from datetime import date
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_URBAN_CODE = _REPO / "competitors" / "UrbanEPR" / "code"
if str(_URBAN_CODE) not in sys.path:
    sys.path.insert(0, str(_URBAN_CODE))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import urban_epr_imn_adapter as adapter  # noqa: E402
from scripts.run_urban_epr_for_generation_run import (  # noqa: E402
    RunnerError,
    absolutize_without_follow,
    assert_no_symlink_path_components,
    assert_output_paths_symlink_safe,
    city_output_paths,
    main as urban_epr_runner_main,
    preflight_city,
    resolve_seed_from_run_root,
)
from src.config.cities import (  # noqa: E402
    CITY_CONFIGS,
    study_bbox_city_key,
    study_city_bbox_lonlat,
)


def test_city_evaluation_spec_matches_intended_calendars():
    milan = adapter.city_evaluation_spec("milan")
    zurich = adapter.city_evaluation_spec("zurich")
    shenzhen = adapter.city_evaluation_spec("shenzhen")

    assert milan["days"] == 7 and milan["expected_steps_per_user"] == 168
    assert zurich["days"] == 28 and zurich["expected_steps_per_user"] == 672
    assert shenzhen["days"] == 27 and shenzhen["expected_steps_per_user"] == 648
    assert milan["time_step_minutes"] == 60
    assert shenzhen["start_date"] == date(2024, 5, 1)
    assert shenzhen["end_date"] == date(2024, 5, 27)


def test_shenzhen_public_key_matches_online_generation_study_bbox():
    assert adapter.public_city_label("shenzhen") == "shenzhen"
    assert adapter.public_city_label("shenzhen20km") == "shenzhen"
    assert adapter.bbox_city_key("shenzhen") == "shenzhen"
    assert adapter.bbox_city_key("shenzhen20km") == "shenzhen"
    assert study_bbox_city_key("shenzhen") == "shenzhen"
    assert study_bbox_city_key("shenzhen20km") == "shenzhen"
    assert "shenzhen25km" not in CITY_CONFIGS

    expected = list(adapter.SHENZHEN_STUDY_BBOX_LONLAT)
    assert list(study_city_bbox_lonlat("shenzhen")) == expected
    assert list(adapter.city_study_bbox_lonlat_for_urban_epr("shenzhen")) == expected
    # Online-generation validator accepts the same study bbox under public label.
    from src.synthetic.online_generation import validate_target_bbox

    assert validate_target_bbox("shenzhen", expected) == expected
    assert validate_target_bbox("shenzhen20km", expected) == expected


def test_seed_rngs_sets_numpy_and_python_random(monkeypatch):
    pytest.importorskip("numpy")
    import numpy as np

    calls = {"random": None, "numpy": None}
    monkeypatch.setattr(random, "seed", lambda value: calls.__setitem__("random", int(value)))
    monkeypatch.setattr(np.random, "seed", lambda value: calls.__setitem__("numpy", int(value)))
    adapter.seed_rngs(57)
    assert calls == {"random": 57, "numpy": 57}


def test_validate_model_trajectory_rejects_short_output():
    with pytest.raises(RuntimeError, match="fewer hourly steps"):
        adapter.validate_model_trajectory(
            list(range(10)),
            days=7,
            user_id=3,
            time_step_minutes=60,
        )


def test_validate_model_trajectory_trims_to_exact_horizon():
    expected = 2 * 24
    out = adapter.validate_model_trajectory(
        list(range(expected + 5)), days=2, user_id=0, time_step_minutes=60
    )
    assert out == list(range(expected))


def test_validate_trajectory_rows_rejects_misdated_and_short():
    rows = [(0, 0.0, 0.0, float(h * 3600), "2007-04-02", 0) for h in range(24)]
    with pytest.raises(RuntimeError, match="observed_dates"):
        adapter.validate_trajectory_rows(
            rows, n_users=1, start_date=date(2007, 4, 1), days=1, time_step_minutes=60
        )
    with pytest.raises(RuntimeError, match="observed_rows=1"):
        adapter.validate_trajectory_rows(
            [(0, 0.0, 0.0, 0.0, "2007-04-01", 0)],
            n_users=1,
            start_date=date(2007, 4, 1),
            days=1,
            time_step_minutes=60,
        )


def test_hourly_only_rejects_half_hour_expansion():
    with pytest.raises(ValueError, match="hourly"):
        adapter.expected_steps_per_user(7, time_step_minutes=30)


def test_output_stem_uses_actual_n_users():
    assert adapter.output_stem("milan", 7) == "urban_epr_milan_7_60m"
    assert adapter.output_stem("shenzhen", 1000) == "urban_epr_shenzhen_1000_60m"
    paths = city_output_paths(Path("/tmp/run"), "zurich", n_users=3)
    assert paths["csv"].name == "urban_epr_zurich_3_60m.csv"
    assert "1000" not in paths["csv"].name


def test_resolve_seed_from_resolved_config(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "resolved_config.yaml").write_text(
        "defaults:\n  seed: 57\n", encoding="utf-8"
    )
    assert resolve_seed_from_run_root(run_root) == 57
    assert resolve_seed_from_run_root(run_root, explicit_seed=99) == 99


def test_resolve_seed_ambiguous_requires_explicit(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "resolved_config.yaml").write_text(
        "defaults:\n  seed: 53\n", encoding="utf-8"
    )
    job = run_root / "exp1_local_mobility" / "milan"
    job.mkdir(parents=True)
    (job / "job_meta.json").write_text('{"seed": 57}\n', encoding="utf-8")
    with pytest.raises(RunnerError, match="Ambiguous"):
        resolve_seed_from_run_root(run_root)


def test_city_output_paths_use_public_shenzhen_label(tmp_path: Path):
    paths = city_output_paths(tmp_path, "shenzhen", n_users=12)
    assert paths["out_dir"] == tmp_path / "competitors" / "urban_epr" / "shenzhen"
    assert paths["csv"].name == "urban_epr_shenzhen_12_60m.csv"
    assert "shenzhen20km" not in str(paths["out_dir"])
    assert "shenzhen25km" not in str(paths["csv"])


def _make_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data_spatial"
    data_dir.mkdir()
    return data_dir


def test_preflight_refuses_existing_outputs_without_allow_existing(tmp_path: Path):
    run_root = tmp_path / "run"
    paths = city_output_paths(run_root, "milan", n_users=3)
    paths["out_dir"].mkdir(parents=True)
    paths["csv"].write_text("existing\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="Refusing to overwrite"):
        preflight_city(
            public_city="milan",
            run_root=run_root,
            data_dir=_make_data_dir(tmp_path),
            paths=paths,
            allow_existing=False,
            require_gpw=False,
        )


def test_symlink_safe_rejects_dangling_output_file_symlink(tmp_path: Path):
    run_root = tmp_path / "run"
    outside = tmp_path / "outside_target.csv"
    assert not outside.exists()
    paths = city_output_paths(run_root, "milan", n_users=3)
    paths["out_dir"].mkdir(parents=True)
    paths["csv"].symlink_to(outside)
    assert paths["csv"].is_symlink()
    assert not paths["csv"].exists()

    with pytest.raises(RunnerError, match="Refusing symlink"):
        assert_output_paths_symlink_safe(run_root, paths)
    with pytest.raises(RunnerError, match="Refusing symlink"):
        preflight_city(
            public_city="milan",
            run_root=run_root,
            data_dir=_make_data_dir(tmp_path),
            paths=paths,
            allow_existing=True,
            require_gpw=False,
        )
    assert not outside.exists()
    assert paths["csv"].is_symlink()


def test_symlink_safe_rejects_symlinked_city_output_directory(tmp_path: Path):
    run_root = tmp_path / "run"
    real_city = tmp_path / "real_city_dir"
    real_city.mkdir()
    marker = real_city / "marker.txt"
    marker.write_text("untouched\n", encoding="utf-8")
    before = list(real_city.iterdir())

    (run_root / "competitors" / "urban_epr").mkdir(parents=True)
    paths = city_output_paths(run_root, "milan", n_users=3)
    paths["out_dir"].symlink_to(real_city)

    with pytest.raises(RunnerError, match="Refusing symlink"):
        assert_output_paths_symlink_safe(run_root, paths)
    with pytest.raises(RunnerError, match="Refusing symlink"):
        preflight_city(
            public_city="milan",
            run_root=run_root,
            data_dir=_make_data_dir(tmp_path),
            paths=paths,
            allow_existing=True,
            require_gpw=False,
        )

    assert marker.read_text(encoding="utf-8") == "untouched\n"
    assert list(real_city.iterdir()) == before
    assert not any(p.name.startswith("urban_epr_") for p in real_city.iterdir())


def test_symlink_safe_rejects_symlinked_parent_output_directory(tmp_path: Path):
    run_root = tmp_path / "run"
    real_parent = tmp_path / "real_urban_epr_parent"
    real_parent.mkdir()
    marker = real_parent / "marker.txt"
    marker.write_text("parent-untouched\n", encoding="utf-8")
    before = sorted(p.name for p in real_parent.iterdir())

    (run_root / "competitors").mkdir(parents=True)
    urban_epr_link = run_root / "competitors" / "urban_epr"
    urban_epr_link.symlink_to(real_parent)
    paths = city_output_paths(run_root, "zurich", n_users=5)

    with pytest.raises(RunnerError, match="Refusing symlink"):
        assert_output_paths_symlink_safe(run_root, paths)
    with pytest.raises(RunnerError, match="Refusing symlink"):
        preflight_city(
            public_city="zurich",
            run_root=run_root,
            data_dir=_make_data_dir(tmp_path),
            paths=paths,
            allow_existing=True,
            require_gpw=False,
        )

    assert marker.read_text(encoding="utf-8") == "parent-untouched\n"
    assert sorted(p.name for p in real_parent.iterdir()) == before
    assert not (real_parent / "zurich").exists()


def test_symlink_safe_rejects_symlinked_run_root_itself(tmp_path: Path):
    real_run = tmp_path / "real_run"
    real_run.mkdir()
    (real_run / "resolved_config.yaml").write_text(
        "defaults:\n  seed: 57\n", encoding="utf-8"
    )
    marker = real_run / "marker.txt"
    marker.write_text("run-root-untouched\n", encoding="utf-8")
    before = sorted(p.name for p in real_run.iterdir())

    run_link = tmp_path / "run_link"
    run_link.symlink_to(real_run)
    assert run_link.is_symlink()
    # resolve() would hide the symlink; absolutize must preserve it.
    abs_link = absolutize_without_follow(run_link, base=_REPO)
    assert abs_link.is_symlink()
    assert abs_link.resolve() == real_run.resolve()

    with pytest.raises(RunnerError, match="Refusing symlink"):
        assert_no_symlink_path_components(abs_link, what="--run-root")
    with pytest.raises(RunnerError, match="Refusing symlink"):
        assert_output_paths_symlink_safe(
            abs_link, city_output_paths(abs_link, "milan", n_users=1)
        )

    data_dir = _make_data_dir(tmp_path)
    rc = urban_epr_runner_main(
        [
            "--run-root",
            str(run_link),
            "--data-dir",
            str(data_dir),
            "--cities",
            "milan",
            "--n-users",
            "1",
            "--dry-run-preflight",
            "--allow-existing",
        ]
    )
    assert rc == 2

    assert marker.read_text(encoding="utf-8") == "run-root-untouched\n"
    assert sorted(p.name for p in real_run.iterdir()) == before
    assert not (real_run / "competitors").exists()


def test_smoke_simulate_with_mocked_core(monkeypatch, tmp_path: Path):
    pytest.importorskip("geopandas")
    pytest.importorskip("numpy")
    import numpy as np
    import run_urban_epr_milan as urban_epr

    fake_tess = {
        0: {"lat": 45.0, "lng": 9.0, "relevance": 10.0, "grid_ix": 0, "grid_iy": 0},
        1: {"lat": 45.1, "lng": 9.1, "relevance": 20.0, "grid_ix": 1, "grid_iy": 0},
    }

    def fake_build_grid(data_dir, target_city="milan", cell_size_km=1.0, **kwargs):
        return fake_tess, {
            "population_source": "gpw_v4_rev11_2020_30_sec",
            "population_tiff_path": str(tmp_path / "fake.tif"),
            "public_city": target_city,
            "bbox_city_key": adapter.bbox_city_key(target_city),
        }

    class FakeModel:
        def __init__(self, s, loc, scale):
            pass

        def move(self, spatial_tessellation=None, od_matrix=None, days=30):
            return [0] * (int(days) * 24)

    seeded = {"n": 0}

    def tracking_seed_rngs(seed):
        seeded["n"] += 1
        random.seed(seed)
        np.random.seed(seed)

    monkeypatch.setattr(urban_epr, "build_city_population_grid", fake_build_grid)
    monkeypatch.setattr(
        urban_epr,
        "build_od_matrix_from_population",
        lambda tess, alpha, beta: np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float),
    )
    monkeypatch.setattr(urban_epr, "Urban_EPR", FakeModel)
    monkeypatch.setattr(urban_epr, "seed_rngs", tracking_seed_rngs)

    rows, tess, cell_km, meta = urban_epr.simulate_urban_epr_city(
        n_users=2,
        days=1,
        start_date=date(2007, 4, 1),
        data_dir=str(tmp_path),
        target_city="milan",
        cell_size_km=1.0,
        s=1.2,
        loc=0.0,
        scale=6.82,
        alpha=0.0,
        beta=0.12,
        seed=41,
        time_step_minutes=60,
        allow_population_download=False,
    )
    assert seeded["n"] == 1
    assert len(rows) == 48
    assert meta["parameters"]["uo_beta"] == 0.12
