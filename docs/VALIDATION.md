# Validation of this release

Environment: Python 3.13.6, packages pinned in `requirements.txt`, `osmium` on `PATH`.

## Tests

```bash
python -m pytest -q
```

Result: 358 passed, 1 skipped.

The skipped test needs the optional randomness capture `reports/randomness_semantics_fix/before_r0_toy_day.json`, which is not part of this release.

## Representative generation comparison

A Milan-only generation used existing local IMN, POI, offline-model, graph, activity-pool, and population inputs. Those inputs are not included in the repository.

- seed 42, randomness 0, `samp_all_k90`, 2 users
- public and original implementations wrote identical trajectory files for users `304231` and `76918`
- SHA-256 prefixes: `5c9575a8252f9623` and `3228d7a267f81b18`
- public generation wrote `provenance.json` with seed, input checksums, resolved configuration, and runtime

Core generation and measure modules listed below were byte-identical to the original implementation at packaging time: `src/synthetic/online_generation.py`, `src/synthetic/spatial_sim.py`, `src/synthetic/timelines.py`, `src/synthetic/pipeline.py`, `src/synthetic/offline_model.py`, `src/synthetic/stays.py`, `src/metrics/pattern_measures.py`, `src/metrics/imn_graph.py`, `src/metrics/equal_window.py`, `libs/individual_mobility_network.py`, the city and evaluation-calendar configs, the three IMN builders, and `scripts/compute_mobility_quality_measures.py`.

## What this release does not re-run

Large-scale paper experiments were not rerun. A full multi-stage check of competitors, windowed IMNs, measures, numerical road-load, and audit is left for a later local test with the acquired datasets.
