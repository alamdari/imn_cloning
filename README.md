# IMN-Cloning

IMN-Cloning generates synthetic mobility trajectories by transferring Individual Mobility Networks from one or more source cities to a target city, then scores those trajectories with the numerical measures used in the accompanying study.

This repository is a generation and evaluation tool. It writes trajectories, IMNs, measure tables, road-load edge counts, runtime statistics, and provenance records. It does not include publication plotting scripts or the study datasets.

Paper auxiliary material: [paper_auxiliary/measure_distributions](paper_auxiliary/measure_distributions/README.md).

## Install

Python 3.11 or newer is recommended. The validation environment for this release is recorded in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

System tools:

- GDAL, PROJ, and SpatialIndex, required by the geospatial Python packages
- `osmium-tool`, required by the default PBF amenity backend

Set `OSMIUM_BIN` if `osmium` is not on `PATH`.

## Data

Datasets are not redistributed here. See `docs/DATA.md` for sources and expected local paths. Spatial caches, generated runs, and downloaded extracts stay under `data/`, `cache/`, and `results/`.

## Configure

`config/example_paper.yaml` records the paper settings: three cities, 1000 users, seed 42, randomness 0, `samp_all_k90`, and the paper evaluation protocol. Those settings are an example. Copy the file and change cities, calendars, seeds, user counts, randomness, or evaluation cells as needed.

Built-in Milan, Zurich, and Shenzhen definitions remain the defaults. A YAML `cities` and `evaluation_calendars` section can add a city or override those defaults before a stage runs.

## Run

Each stage can run alone:

```bash
python scripts/run_pipeline.py --config config/example_paper.yaml --list-stages
python scripts/run_pipeline.py --config my_run.yaml --stage generate
python scripts/run_pipeline.py --config my_run.yaml --stage measures --run-root results/online_generation/<run_id>
```

IMN construction, POI labeling, offline model construction, and online generation are separate stages. Build an offline model once, then reuse it for other target cities, seeds, and randomness levels. `--stage all` is optional.

The paper protocol stages are:

1. `build_imn`
2. `poi`
3. `offline`
4. `generate`
5. `competitors`
6. `imn_full` — five full-period IMN jobs
7. `imn_windowed` — nine windowed IMN jobs
8. `measures` — raw scores on the five full-period cells, equal-week scores on the transfer cells and Exp3 mixes
9. `road_load` — numerical OD-assigned edge counts
10. `audit`

`python scripts/run_pipeline.py --config config/example_paper.yaml --stage all` runs that sequence. Competitors need `inputs.imn_run_dir` pointing at the IMN-generation run that contains `<city>/trajectories/`.

Equivalent single-purpose commands are listed in `docs/CONFIG.md`.

## Evaluation

Default cross-city scoring samples a matched-size real cohort from the run seed. Same-city scoring uses the generated user ids. To reuse one real reference for every generated set, set:

```yaml
evaluation:
  fixed_reference:
    enabled: true
    real_user_ids_file: data/fixed_real_user_ids.json
    competitor_donor_run: results/online_generation/<donor_run>
```

The JSON file maps each target city to the real user ids to keep fixed. Competitor scores can be read from a donor run so they are not regenerated.

## Outputs

A generation run writes `resolved_config.yaml`, `source_config.yaml`, `provenance.json`, and per-job trajectories plus `user_stage_timings.jsonl`. Measure stages write `summary.json` files and timing summaries. Road-load writes `edge_counts.csv`, `edge_counts_hourly.csv`, `td_summary.json`, and `td_comparison.csv`. See `docs/OUTPUTS.md`.

Spatial caches pickled by a newer pandas may not load under the pinned pandas. Rebuild the population cache with this environment if loading fails.

## Citation

The accompanying research paper describing IMN-Cloning is currently
under review. This repository will be updated with the full citation
details once the paper is published.

If you use this software in your research, please cite this repository
and, once available, the accompanying paper.

## Disclaimer

This software is provided for research purposes, without warranty of
any kind. Users are responsible for its appropriate use, the interpretation
of its results, and compliance with applicable data protection, privacy,
and licensing requirements.

## License

The IMN-Cloning project code in this repository is released under the MIT License. See `LICENSE`.

Bundled third-party components are not covered by that grant. Their copyright notices are preserved, and their licensing has not yet been confirmed. See `docs/LICENSING.md` and `NOTICE`.
