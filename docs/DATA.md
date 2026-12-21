# Data acquisition

This repository does not include mobility datasets, OSM extracts, or population rasters. Place acquired files under `data/` using the paths in `config/example_paper.yaml`, or point the YAML at other locations.

## Mobility datasets

| City | Source | Files used by the builders |
| --- | --- | --- |
| Milan | SoBigData catalogue, `https://sobigdata.d4science.org/catalogue-sobigdata` | `data/Milano2007_ORIGINAL_combined.csv` |
| Zurich | MOBIS, `http://hdl.handle.net/20.500.11850/737926` | `legs.csv` and `participants.csv` |
| Shenzhen | `https://github.com/HunanUniversityZhuXiao/PrivateCarTrajectoryData` | `data/Attachment1-szdata_202405.csv` |

Each dataset has its own access terms. Download it from the provider and keep the provider's citation and license with the local copy.

Paper builders:

- Milan: `scripts/build_imn_milan_no_border_hw.py`
- Zurich: `scripts/build_imn_mobis_city_trips.py --city zurich`
- Shenzhen: `scripts/build_imn_shenzhen.py`

`scripts/run_pipeline.py --stage build_imn` writes the IMN and trajectory paths from the YAML. The builder defaults remain the original CLI paths; pass the example-config paths when running a builder directly.

The example config expects the IMN-generation layout:

```text
data/imn_generation/<city>/imn.json.gz
data/imn_generation/<city>/imn_poi.json.gz
data/imn_generation/<city>/trajectories/
```

Set `inputs.imn_run_dir` to `data/imn_generation`. Windowed real IMNs are written under `data/imn_generation/imn_from_trajectories_windowed/<city>/`.

After an IMN is built, enrich it with `add_poi_to_imns.py`, then build the offline model with `scripts/build_offline_source_model.py`. Offline models are source-only and can be reused for other target cities, seeds, and randomness levels.

## OpenStreetMap

Road graphs are built with OSMnx and cached as GraphML under the spatial data directory. Amenity and land-use features use a Geofabrik regional PBF and the `osmium` CLI. The first PBF run may download the regional extract when `pbf_allow_download` is true.

## Population

UrbanEPR uses the GPW v4 population-density GeoTIFF:

`gpw_v4_population_density_rev11_2020_30_sec_2020.tif`

The code looks for that file under `data/spatial/shared/` or `data/spatial/`. The download URL used by the spatial helpers is:

`https://data.ghg.center/sedac-popdensity-yeargrid5yr-v4.11/gpw_v4_population_density_rev11_2020_30_sec_2020.tif`

SEDAC / GPW terms apply to that raster. It is not included here.

## Competitors

UrbanEPR and Smolak read the target-city real trajectories from the IMN-generation run:

`<imn_run_dir>/<city>/trajectories/`

Set `inputs.imn_run_dir` before the competitors stage.
