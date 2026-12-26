# AIFS training recipes (T1-TEND2Z-C1536)

Configs and helper scripts that trained the 37-level O96 AIFS models used by `backends/aifs`. They were trained with
anemoi-training on one ursa MI300X node (8 GPUs).

| run | what | steps | train / val years | status |
|---|---|---|---|---|
| `t1-tend2z-c1536/` | T1-TEND2Z with 1536 latent channels (518 M parameters) | 100000 | 1979-2021 / 2022 | trained 2026-12-22 |
| `t1-tend2z-c1536-260k/` | the same model with the AIFS-single v1.1 schedule: 1000-step warmup to 5e-4, cosine to 3e-7, effective batch 16 | 260000 | 1979-2024 / 2025 | training (2026-12) |

The header of each `training.yaml` says what changed from the run before it.

## Code

- **anemoi-core:** [NOAA-PSL/anemoi-core](https://github.com/NOAA-PSL/anemoi-core), branch `feature/aifs37-recipe`,
  commit `fbaae98`. It adds the 37-level recipe's config schemas, the flex-attention processor backend
  (`attention_implementation: flex_attention`) and the `GlobalDryMassFixer` output layer to ECMWF's anemoi-core.
  anemoi-graphs, -models and -training are editable installs of it.
- **Environment:** `requirements-anemoi-rocm.txt` is `pip freeze` of the `anemoi-rocm` conda env (Python 3.12,
  torch 2.10.0+rocm7.0, anemoi-datasets 0.5.45). Its `-e` lines are the ursa checkouts of the commit above.
- **`detach_launch.py`:** the launcher (`python detach_launch.py train --config-name=training`). With
  `ANEMOI_DETACH_ROLLOUT=0`, as in both runs, it is stock anemoi-training.
- **`ace2_like_scaler.py`:** the loss scaler of `training.scalers` (`_target_: ace2_like_scaler.Ace2LikeScaler`),
  which gives ACE2-like loss weights: each prognostic's error is measured in units of the standard deviation of its
  6-h change, times ACE2's per-level and per-variable weights. It replaces T1's pressure-level and general-variable
  scalers, and must be on `PYTHONPATH`. anemoi's own `VarTendencyScaler` computes the same (stdev / 6-h change
  stdev)² factor, but it can't be used here, for three reasons:
  - **Some variables have to keep plain stdev scaling.** The built-in scaler applies the factor to every
    prognostic variable. Snow depth, soil moisture and sea ice barely change in 6 h, so the factor would be 2.7e7
    for `sd`, 765 for `swvl1` and 1070 for `siconc`, and they would dominate the loss. `tendency_exclude` leaves
    these three at their full-field weight, as in T1.
  - **The factor has to match the normalizer.** The built-in scaler always takes the dataset stdev. This one uses
    1 for variables the normalizer leaves unscaled (`siconc`), and the normalizer's `stdev_min` floor for `q`.
  - **The zarrs have no tendency statistics.** The built-in scaler reads them from the dataset, and none of the
    three training zarrs has them, so they come from a file made from T1's own join/select
    (`compute_tendency_stats_t1.py`).

  The same scaler also applies ACE2's per-level and per-variable weights, and rescales all weights to T1's total.
- **`tendency_stats_6h_t1_37lev.yaml`:** the 6-h change statistics the scaler reads (`path:` in `training.yaml`),
  made by `compute_tendency_stats_t1.py` (`run_tendency_stats_t1.slurm`).

## Inputs on ursa (not in this repo)

- ERA5 O96 zarrs, 1979-2023: `/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/aifs-single-mse-2.0-1deg/data/training/era5-o96-1979-2023-6h-v8.zarr`
  (surface, forcings), and `/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr`
  and `era5-o96-stl1-1979-01-01T00-2023-12-31T18.zarr` (37 levels, stl1). The 260k run adds those zarrs' 2024-2026
  extensions in the same directory. Normalization statistics come from the 1979-2023 zarrs in both runs.
- Graph: `/scratch4/BMC/gsienkf/Sergey.Frolov/eagle/latent/EAGLE/run/aifs-r2-t1/training/outputs/graph.pt`
  (o48 hidden grid), loaded rather than rebuilt (`graph/encoder_decoder_only.yaml`: `overwrite: False`).

## Running

Each run directory holds only the files that differ from anemoi-training's default config tree at `fbaae98`:

- `training.yaml`: the run's config, which builds on the default config groups (its `defaults:` list).
- `model/transformer.yaml`: `qk_norm: True` (default False).
- `graph/encoder_decoder_only.yaml`: `overwrite: False`.
- `diagnostics/evaluation.yaml` (260k only): `num_models_saved: 5`.

To rerun, generate the default tree into the run's `training/` directory (`anemoi-training config generate`),
copy these files over it, and submit `run.sh`. `run.sh` expects `detach_launch.py` and `ace2_like_scaler.py` in its
`B` directory, and the config's absolute paths (data, graph, statistics, `hardware.paths.output`) to exist.

`run.sh` resumes from the newest `last.ckpt`, so the same script is resubmitted until `runscript.training.done`
exists (QOS gpuwf: 24 h per job). Both runs use base seed 28102595 (`ANEMOI_BASE_SEED`), T1-TEND2Z's, so they start
from the same initial weights and sample order.

`t1-tend2z-c1536/resolved_config.yaml` is the trained model's full config, read from its checkpoint metadata: what
actually ran, with every default filled in.
