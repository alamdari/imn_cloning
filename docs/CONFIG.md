# Configuration and stage commands

`config/example_paper.yaml` is the paper example. Generation reads `defaults`, `cohort`, `datasets`, and the three experiment blocks. Evaluation reads `evaluation`. Road-load reads `road_load`.

## Independent stages

```bash
python scripts/build_imn_milan_no_border_hw.py \
  --gps-csv data/Milano2007_ORIGINAL_combined.csv \
  --final-imn-out data/imn_generation/milan/imn.json.gz \
  --traj-dir data/imn_generation/milan/trajectories

python scripts/build_imn_mobis_city_trips.py --city zurich \
  --legs-path data/data_MOBIS/tracking/legs.csv \
  --participants-path data/data_MOBIS/tracking/participants.csv \
  --output data/imn_generation/zurich/imn.json.gz \
  --trajectories-dir data/imn_generation/zurich/trajectories

python scripts/build_imn_shenzhen.py \
  --raw-csv data/Attachment1-szdata_202405.csv \
  --imn-out data/imn_generation/shenzhen/imn.json.gz \
  --traj-dir data/imn_generation/shenzhen/trajectories

python add_poi_to_imns.py data/imn_generation/milan/imn.json.gz data/imn_generation/milan/imn_poi.json.gz \
  --city milan --config config/example_paper.yaml

python scripts/build_offline_source_model.py \
  --imn-file data/imn_generation/milan/imn.json.gz \
  --poi-file data/imn_generation/milan/imn_poi.json.gz \
  --output-dir data/offline_models \
  --area-name milan

python scripts/run_generation_experiments.py --config config/example_paper.yaml

python scripts/run_competitors_for_generation_run.py \
  --run-root results/online_generation/<run_id> \
  --seed 42 \
  --imn-run-dir <imn_generation_run>

python scripts/build_imns_from_generation_run.py \
  --run-root results/online_generation/<run_id> \
  --only imn_cloning \
  --generated-cells exp1/milan,exp1/zurich,exp1/shenzhen,exp2/zurich__shenzhen,exp2/shenzhen__zurich

python scripts/build_windowed_imns_from_generation_run.py \
  --run-root results/online_generation/<run_id> \
  --only imn_cloning \
  --window-days 7 --window-stride-days 7 \
  --generated-cells exp2/milan__zurich,exp2/milan__shenzhen,exp2/zurich__milan,exp2/shenzhen__milan,exp2/zurich__shenzhen,exp2/shenzhen__zurich,exp3/relcal_milan_shenzhen_to_zurich,exp3/relcal_milan_zurich_to_shenzhen,exp3/relcal_zurich_shenzhen_to_milan

python scripts/run_mobility_quality_batch.py --run-root results/online_generation/<run_id> ...
python scripts/run_mobility_quality_graph_batch.py --run-root results/online_generation/<run_id> ...
python scripts/compute_road_load_td_for_run.py --run-root results/online_generation/<run_id>
```

`scripts/run_pipeline.py --stage <name>` calls the same programs.

## Paper evaluation protocol

Full-period IMN jobs:

- `exp1/milan`, `exp1/zurich`, `exp1/shenzhen`
- `exp2/zurich__shenzhen`, `exp2/shenzhen__zurich`

Windowed IMN jobs, 7-day windows and stride 7:

- `exp2/milan__zurich`, `exp2/milan__shenzhen`, `exp2/zurich__milan`, `exp2/shenzhen__milan`
- `exp2/zurich__shenzhen`, `exp2/shenzhen__zurich`
- `exp3/relcal_milan_shenzhen_to_zurich`, `exp3/relcal_milan_zurich_to_shenzhen`, `exp3/relcal_zurich_shenzhen_to_milan`

Reported measures:

- raw / full-period on `milan__milan`, `zurich__zurich`, `shenzhen__shenzhen`, `zurich__shenzhen`, `shenzhen__zurich`
- equal-week-fixed on the Milan transfers, both Zurich–Shenzhen directions, and the three Exp3 mixes

Trajectory measures: JL, TL, SD, RG, VL, FL, HP, OD, PE, RE.  
Graph measures: FA, NI_*, TM, DM, ST2, ST5, ST10, ST15, SA_HWO, ETR.  
Paper defaults: `epr_step_minutes=60`, `grid_cell_km=1.0`.

The measure launcher used for the paper also equal-week scored Zurich↔Shenzhen. Those cells stay in `equal_week_measure_cells` so the same numerical outputs can be recomputed. The published collapsed comparison used the raw Zurich↔Shenzhen scores.

## Adding a city

Add the city under `cities` with `bbox` (`min_lat, min_lon, max_lat, max_lon`) and `timezone`, and add `evaluation_calendars.<city>` with `start` and `end`. Competitor runs also need `timestamp_epoch_conventions.<city>` set to `utc_instant` or `naive_wall_as_epoch`.

A new Exp3 mix id must declare `horizon_days`, `n_generated_weeks`, `n_real_weeks`, `one_week_sources`, and `retain_partial_final_generated_week`. The three paper mix ids keep their validated policies.

Exp3 generation stays at randomness 0, which is the validated relative-calendar mix path.

## Randomness sweep

Randomness is `defaults.spatial_randomness`. Copy `config/example_paper.yaml`, set one value, and run generation plus the evaluation stages you need:

```bash
python scripts/run_pipeline.py --config sweep_r0.5.yaml --stage generate
python scripts/run_pipeline.py --config sweep_r0.5.yaml --stage imn_full --run-root results/online_generation/<run_id>
python scripts/run_pipeline.py --config sweep_r0.5.yaml --stage measures --run-root results/online_generation/<run_id>
```

Repeat for each randomness level. Exp3 stays at randomness 0. Offline models do not depend on the target city or on randomness, so build them once and reuse them. Numerical scores are written under the run root; this repository does not include a sweep plotting script.

## Fixed reference

`--fixed-real-user-ids` on either measure batch, or `evaluation.fixed_reference` in the run config, replaces cross-city seed sampling with the supplied real user ids. Same-city cells still use the generated user ids. `--competitor-run-root` reads competitor trajectories or IMNs from another run.
