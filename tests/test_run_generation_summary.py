"""Run-summary classification: hard failures vs soft user drops."""

from __future__ import annotations

import json
from pathlib import Path

from src.synthetic.generation_run_summary import (
    classify_job_outcome,
    parse_online_completion_counts,
    write_run_summary,
)


def test_classify_job_outcome_separates_drops_from_hard_failure():
    ok = {
        "exit_code": 0,
        "n_selected_users": 1000,
        "n_users_generated": 1000,
        "n_failed_users": 0,
        "online_metadata_present": True,
    }
    drops = {
        "exit_code": 0,
        "n_selected_users": 1000,
        "n_users_generated": 999,
        "n_failed_users": 1,
        "online_metadata_present": True,
    }
    assert classify_job_outcome(ok) == "completed"
    assert classify_job_outcome(drops) == "completed_with_user_drops"
    assert classify_job_outcome({"exit_code": 1, "n_failed_users": 0}) == "failed"
    # Missing/unknown exit_code must never look completed.
    assert classify_job_outcome({"exit_code": None, "n_failed_users": None}) == "failed"
    assert classify_job_outcome({"n_users_generated": 10}) == "failed"


def test_empty_readable_metadata_json_is_incomplete(tmp_path: Path):
    """Regression: path to readable {} must not establish completion."""
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text("{}", encoding="utf-8")
    job = {
        "exit_code": 0,
        "online_metadata_present": True,
        "online_metadata_path": str(meta_path),
    }
    assert parse_online_completion_counts(job) is None
    assert classify_job_outcome(job) == "failed"


def test_wrong_top_level_json_shapes_are_incomplete_not_attribute_error(tmp_path: Path):
    """Valid JSON that is not an object must return None / failed, not raise."""
    for raw in ("[]", "null", "123", '"not-an-object"', "true"):
        assert parse_online_completion_counts(json.loads(raw)) is None

    for raw in ("[]", "null", "123", '"not-an-object"'):
        path = tmp_path / f"meta_{abs(hash(raw))}.json"
        path.write_text(raw, encoding="utf-8")
        job = {
            "exit_code": 0,
            "online_metadata_present": True,
            "online_metadata_path": str(path),
        }
        assert parse_online_completion_counts(job) is None
        assert classify_job_outcome(job) == "failed"


def test_explicit_online_metadata_present_false_never_completed():
    """Even with count fields present, present=false must be failed."""
    job = {
        "exit_code": 0,
        "online_metadata_present": False,
        "n_selected_users": 1000,
        "n_users_generated": 1000,
        "n_failed_users": 0,
    }
    assert classify_job_outcome(job) == "failed"


def test_missing_malformed_or_invalid_counts_are_incomplete(tmp_path: Path):
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(
        json.dumps({"n_selected_users": 10}),  # missing generated/failed
        encoding="utf-8",
    )
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": True,
                "online_metadata_path": str(meta_path),
            }
        )
        == "failed"
    )
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": True,
                "n_selected_users": 10,
                "n_users_generated": "nope",
                "n_failed_users": 0,
            }
        )
        == "failed"
    )
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": True,
                "n_selected_users": 10,
                "n_users_generated": -1,
                "n_failed_users": 0,
            }
        )
        == "failed"
    )
    # Inconsistent: generated + failed != selected
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": True,
                "n_selected_users": 1000,
                "n_users_generated": 999,
                "n_failed_users": 0,
            }
        )
        == "failed"
    )
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": True,
                "online_metadata_path": str(bad_json),
            }
        )
        == "failed"
    )


def test_valid_completion_counts_including_zero_are_completed(tmp_path: Path):
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "n_selected_users": 0,
                "n_users_generated": 0,
                "n_failed_users": 0,
                "online_metadata_present": True,
            }
        )
        == "completed"
    )
    online = tmp_path / "metadata.json"
    online.write_text(
        json.dumps(
            {
                "n_selected_users": 5,
                "n_users_generated": 5,
                "n_failed_users": 0,
            }
        ),
        encoding="utf-8",
    )
    # Counts only on disk; job_meta has path but no copied counts.
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": True,
                "online_metadata_path": str(online),
            }
        )
        == "completed"
    )


def test_999_of_1000_with_one_drop_is_completed_with_user_drops():
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "n_selected_users": 1000,
                "n_users_generated": 999,
                "n_failed_users": 1,
                "online_metadata_present": True,
            }
        )
        == "completed_with_user_drops"
    )


def test_classify_interrupted_job_without_online_metadata_is_failed():
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "online_metadata_present": False,
                "n_users_generated": None,
            }
        )
        == "failed"
    )
    assert (
        classify_job_outcome(
            {
                "exit_code": 0,
                "status": "failed",
                "error": "incomplete",
            }
        )
        == "failed"
    )


def test_write_run_summary_lists_failed_and_drop_leaves(tmp_path: Path):
    run_root = tmp_path / "run"
    ok_dir = run_root / "exp1_local_mobility" / "milan"
    drop_dir = run_root / "exp1_local_mobility" / "shenzhen"
    fail_mix = run_root / "exp3_multi_source" / "relcal_milan_shenzhen_to_zurich"
    ok_dir.mkdir(parents=True)
    drop_dir.mkdir(parents=True)
    fail_mix.mkdir(parents=True)
    (ok_dir / "job_meta.json").write_text(
        json.dumps(
            {
                "job_id": "exp1_milan__milan",
                "experiment": "experiment_1_local",
                "exit_code": 0,
                "n_selected_users": 1000,
                "n_users_generated": 1000,
                "n_failed_users": 0,
                "online_metadata_present": True,
            }
        ),
        encoding="utf-8",
    )
    (drop_dir / "job_meta.json").write_text(
        json.dumps(
            {
                "job_id": "exp1_shenzhen__shenzhen",
                "experiment": "experiment_1_local",
                "exit_code": 0,
                "n_selected_users": 1000,
                "n_users_generated": 999,
                "n_failed_users": 1,
                "online_metadata_present": True,
            }
        ),
        encoding="utf-8",
    )
    (fail_mix / "mix_failure.json").write_text(
        json.dumps(
            {
                "phase": "exp3",
                "mix_id": "relcal_milan_shenzhen_to_zurich",
                "status": "failed",
                "error": "ValueError: timeline_day_zero=...",
            }
        ),
        encoding="utf-8",
    )

    out = write_run_summary(run_root, exit_code=1)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["exit_code"] == 1
    assert payload["n_completed"] == 1
    assert payload["n_completed_with_user_drops"] == 1
    assert payload["n_failed_jobs_or_mixes"] == 1
    statuses = {j["job_id"]: j["status"] for j in payload["jobs"]}
    assert statuses["exp1_milan__milan"] == "completed"
    assert statuses["exp1_shenzhen__shenzhen"] == "completed_with_user_drops"


def test_write_run_summary_empty_metadata_leaf_counts_as_failed(tmp_path: Path):
    run_root = tmp_path / "run"
    job_dir = run_root / "exp1_local_mobility" / "milan"
    job_dir.mkdir(parents=True)
    online = job_dir / "metadata.json"
    online.write_text("{}", encoding="utf-8")
    (job_dir / "job_meta.json").write_text(
        json.dumps(
            {
                "job_id": "exp1_milan__milan",
                "exit_code": 0,
                "online_metadata_present": True,
                "online_metadata_path": str(online),
            }
        ),
        encoding="utf-8",
    )
    payload = json.loads(write_run_summary(run_root, exit_code=1).read_text(encoding="utf-8"))
    assert payload["n_completed"] == 0
    assert payload["n_failed_jobs_or_mixes"] == 1
    assert payload["jobs"][0]["status"] == "failed"


def test_write_run_summary_dedupes_exp3_skip_and_mix_failure(tmp_path: Path):
    run_root = tmp_path / "run"
    mix_id = "relcal_milan_zurich_to_shenzhen"
    mix_dir = run_root / "exp3_multi_source" / mix_id
    mix_dir.mkdir(parents=True)
    fail_rec = {
        "phase": "exp3",
        "mix_id": mix_id,
        "status": "failed",
        "error": "ValueError: missing target start",
    }
    (run_root / "skipped_jobs.jsonl").write_text(
        json.dumps(fail_rec) + "\n", encoding="utf-8"
    )
    (mix_dir / "mix_failure.json").write_text(
        json.dumps(fail_rec), encoding="utf-8"
    )
    out = write_run_summary(run_root, exit_code=1)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n_failed_jobs_or_mixes"] == 1
    assert payload["failed_job_or_mix_ids"] == [mix_id]
    assert len(payload["skipped_or_failed_records"]) == 1
    assert len(payload["exp3_mix_failure_markers"]) == 1


def test_write_run_summary_preflight_and_incomplete_are_failed(tmp_path: Path):
    run_root = tmp_path / "run"
    pre = run_root / "exp1_local_mobility" / "milan"
    incomplete = run_root / "exp2_remote_mobility" / "milan__zurich"
    pre.mkdir(parents=True)
    incomplete.mkdir(parents=True)
    (pre / "job_meta.json").write_text(
        json.dumps(
            {
                "job_id": "exp1_milan__milan",
                "experiment": "experiment_1_local",
                "target_city": "milan",
                "status": "failed",
                "exit_code": 3,
                "error": "FileNotFoundError: offline model missing",
            }
        ),
        encoding="utf-8",
    )
    (incomplete / "job_meta.json").write_text(
        json.dumps(
            {
                "job_id": "exp2_milan__zurich",
                "experiment": "experiment_2_remote",
                "target_city": "zurich",
                "exit_code": 0,
                "online_metadata_present": False,
                "n_users_generated": None,
            }
        ),
        encoding="utf-8",
    )
    out = write_run_summary(run_root, exit_code=1)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n_completed"] == 0
    assert payload["n_completed_with_user_drops"] == 0
    assert payload["n_failed_jobs_or_mixes"] == 2
    statuses = {j["job_id"]: j["status"] for j in payload["jobs"]}
    assert statuses["exp1_milan__milan"] == "failed"
    assert statuses["exp2_milan__zurich"] == "failed"
