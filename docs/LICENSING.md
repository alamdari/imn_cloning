# Licensing

The IMN-Cloning project code is licensed under the MIT License in the repository root `LICENSE` file.

Copyright (c) 2026 Omid Isfahani Alamdari and Mirco Nanni

That MIT grant covers the original IMN-Cloning project code. It does not relicense bundled third-party components, and it does not cover datasets or external data services.

## Bundled third-party code

These components are included because the validated competitor and IMN-build paths call them. Their copyright notices are preserved. Their licensing has not yet been confirmed, so they are not offered under the project MIT License.

| Path | Copyright notice preserved | License status |
| --- | --- | --- |
| `libs/` | Riccardo Guidotti (`__author__` in the modules) | No license file was present with these modules |
| `competitors/UrbanEPR/` | Urban-EPR authors; upstream README and source files retained | No license file was present in the copied tree |
| `competitors/SmolakK-sCDR/` | Kamil Smolak, Witold Rohm, and Katarzyna Sila-Nowicka (`metadata.txt`) | No license file was present with the copied files |

Until those upstream licenses are confirmed and recorded, redistribution or reuse of the third-party files remains subject to the rights holders' terms.

## Data and external services

Mobility datasets, Geofabrik extracts, and the GPW population raster are not included. Each remains under the provider's terms. See `docs/DATA.md`.

## What this means for reuse

The project code may be used under the MIT License. Confirm the third-party licenses before redistributing or incorporating `libs/`, `competitors/UrbanEPR/`, or `competitors/SmolakK-sCDR/` into another product. See `NOTICE`.
