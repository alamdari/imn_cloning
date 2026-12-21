# Structured outputs

## Generation run

Under `results/online_generation/<run_id>/` or the configured `output_root`:

- `source_config.yaml` — the YAML that was submitted
- `resolved_config.yaml` — YAML after CLI overrides, plus the effective run id and runnable cohort
- `provenance.json` — seed, input checksums, resolved configuration, runtime
- `cohort_report.json`, `run_summary.json`, `job_timings.jsonl`
- `exp1_local_mobility/<city>/`, `exp2_remote_mobility/<source>__<target>/`, `exp3_multi_source/<mix_id>/`
- per job: `synthetic_trajectories/`, `generation_metadata.json`, `user_stage_timings.jsonl`, `user_stage_timings_summary.json`

## Competitors

- `competitors/urban_epr/<city>/urban_epr_<city>_<n>_60m.csv`
- `competitors/smolak/<city>/synthetic_3w_<city>_<n>_60m.csv`

## IMNs

- `imn_from_trajectories/` — full-period IMNs
- `imn_from_trajectories_windowed/` — windowed IMNs

## Measures

Each scored cell writes `summary.json` and cohort audit files under the measure output roots named by the paper protocol, for example `mobility_quality_exp1_raw_traj_only/` and `mobility_quality_exp2_equal_week_imn_only/`. Batch timing is written beside the run as `mobility_quality_timing_summary.json` or `mobility_quality_graph_timing_summary.json`.

## Road-load

Under `<run-root>/road_load_td/<city>/<method>/`:

- `edge_counts.csv`
- `edge_counts_hourly.csv`
- `metadata.json`

City summaries: `td_summary.json` and `td_comparison.csv`.

## Pipeline

`scripts/run_pipeline.py` also writes `pipeline_resolved_config.yaml`, `pipeline_runtime.json`, and `pipeline_provenance.json` under the run root.
