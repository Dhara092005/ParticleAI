# Dataset provenance and schema

ATLAS collaboration (2014), *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*.
DOI: https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8
Record: https://opendata.cern.ch/record/328
Documentation: https://opendata.cern.ch/record/329 (DOI 10.7483/OPENDATA.ATLAS.MQ5J.GHXA).

Verified against the official metadata API on 2026-12-05:

- 818,238 simulated collision events, 30 numerical physics features and five metadata columns.
- Official gzip: https://opendata.cern.ch/record/328/files/atlas-higgs-challenge-2014-v2.csv.gz
- Compressed size: 65,630,848 bytes; Adler-32: `e4717bbe`.
- Uncompressed release size is approximately 186.5 MiB. Gzip is streamed and decompressed to one fixed file; no archive paths are trusted.
- Licence: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- The simulation includes a 125 GeV Higgs signal and selected Z, top-pair and W backgrounds, with detector effects.

The saved `assets/cern-record-328.json` preserves the API evidence. `assets/feature_descriptions.csv` transcribes the official dictionary, including metadata descriptions. The downloader also records live metadata alongside the raw data. It refuses bytes that do not match the pinned release checksum and size. If CERN updates the release, review the new provenance before changing the pins.

## Variables

`DER_*` variables are derived quantities; `PRI_*` are reconstructed measurements. Momentum and mass quantities use GeV (with conventional natural units). Angles use radians; pseudorapidity and geometric ratios are dimensionless. Refer to the official dictionary for each definition.

Important examples: `DER_mass_vis` is the visible invariant mass of the hadronic tau and lepton; `DER_mass_MMC` is a probabilistic mass estimate; `PRI_tau_pt` is the tau momentum perpendicular to the beam. These are reconstructed candidate properties, not direct observations of a Higgs particle.

`-999` means unavailable or undefined, often because a required jet does not exist. Keep that information with missing indicators rather than treating it as a physical measurement. The explorer counts both sentinel and explicit missing values.

`EventId` is an identifier. `Label` is `s` (signal) or `b` (background). `Weight` represents expected physical event yield for the release's luminosity. `KaggleSet` identifies historical competition partitions; `KaggleWeight` has a different within-partition normalization. All five are excluded from model inputs. Do not infer labels from weights.

## Validation and sampling

Validate all required columns, finite numerical values, label vocabulary, jet counts, nonnegative finite weights, allowed historical partition codes, and duplicate identifiers. Identical feature rows are counted separately for inspection because equal rounded measurements need not identify the same event. They are not silently discarded. Sampling uses reproducible label-stratified random selection from the full release rather than taking the first rows. Downloads and raw data are ignored by Git.

CERN and ATLAS do not endorse this project. The project is educational and independent.
