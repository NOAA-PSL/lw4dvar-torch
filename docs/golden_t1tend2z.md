# The T1-TEND2Z golden test

A regression test and a score baseline for the full solver with a real
model on a GPU. The model is T1-TEND2Z, a 37-level O96 AIFS checkpoint at
step 100000, and the solver runs exactly as a user runs it
(`src/long_window_4dvar.py` on a config). It complements the CPU goldens in
`tests/README.md` (the toy model and mini ACE2). Those cover the solver's math;
this test covers a real backend, bf16 on the GPU, the real observation
readers and QC, and the hydrostatic reset.

Files:

| File | What |
|---|---|
| `tests/gpu/aifs_t1tend2z_golden.py` | configs, run, summary, tolerance; CLI `check` / `regen` / `ref` |
| `tests/gpu/test_golden_aifs_t1tend2z.py` | the pytest wrapper (marker `gpu`); its CPU config test is in `make check` |
| `tests/data/golden/aifs_t1tend2z_{ps,all,wc,wc_ps}.json` | the golden summaries from H100 (GH200 reproduces them) |
| `tests/data/golden/aifs_t1tend2z_{ps,all,wc,wc_ps}_mi300x.json` | the golden summaries from MI300X |
| `configs/config_golden_aifs_t1tend2z_{ps,all,wc,wc_ps}.yml` | the reference run's configs, the starting point for experiments (written by the harness) |
| `slurm/run_golden_aifs_t1tend2z.sh` | runs the CLI on one Ursa GPU (H100 by default) |
| `diagnostics/score_cycling.py` | scores a cycled run against ERA5 and the obs |
| `diagnostics/compare_scores.py` | an experiment's scores vs its baseline (tables, intervals, figures); two golden summaries side by side |

## The variants

All variants run two 6-h cycles from 2025-12-01T00, with the settings of
our Jan-Jun 2015 T1-TEND2Z cycling:

- a 5-day window, 50 iterations;
- obs-density Jo weights (10 deg);
- `jc_ps_weight` 25;
- the hydrostatic reset of z and sp after each analysis.

- **`ps`**: surface pressure only (about 12,000 obs per 6-h slot).
- **`all`**: every observation type the solver assimilates, currently
  surface pressure plus radiosonde t, u, v and q. A PR that adds an
  observation type adds it to `all` (in `config()`), regenerates
  `aifs_t1tend2z_all.json` and reports the change.
- **`wc`**: `all` with weak-constraint 4D-Var (`exp.weak_constraint`,
  `docs/weak_constraint.md`): a model-error correction every 24 h of the
  window (learn_rate_factor 0.75, weight_decay 1e-3, as in our 2015 T1
  cycling). The weak constraint is its only difference from `all`, so the
  two compare directly. With 6-h cycling the corrections are carried to the
  next cycle, but none falls between the analysis and the next start, so
  this run does not exercise the hand-off; the toy cycling test in
  `tests/math/test_weak_constraint.py` does. Its summary adds the saved
  corrections. A PR that adds an observation type to `all` regenerates this
  file too.
- **`wc_ps`**: `ps` with the same weak constraint, its only difference from
  `ps`.

The summary holds:

- the cost at every epoch, and Jo per obs slot at the first and last epoch;
- the obs counts, QC-flag counts, and mean and rms O-B and O-A per slot
  (raobs per variable and level);
- area-weighted mean and std of z500, t850, u250, q850 and sp in the
  analysis forecast at every output time;
- the z500 errors against ERA5 that the driver prints (NH, tropics, SH,
  global) and the hydrostatic reset's rms changes;
- the input config without machine paths, and the checkpoint's sha256.

## Running it

Run `check` and `regen` on an Ursa H100, GH200 or MI300X. There are two sets
of golden files, and both modes use the set of the GPU they run on: the H100
files (GH200 reproduces them) or the `_mi300x` files.

```
sbatch slurm/run_golden_aifs_t1tend2z.sh check          # all variants, ~55 min
sbatch slurm/run_golden_aifs_t1tend2z.sh check ps       # one variant
sbatch slurm/run_golden_aifs_t1tend2z.sh regen [ps|all|wc|wc_ps] # an intended change: rewrite the golden file(s)
# on an MI300X, any mode:
sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf slurm/run_golden_aifs_t1tend2z.sh check
```

It runs in the `aifs3-r2t1` venv, because T1-family checkpoints pickle
classes from Sergey's anemoi-core fork. A failure lists every value that
moved, with its golden and new values.

**When to run it.** Run `check` on any PR that can change the numbers: the
solver, the obs readers or QC, the AIFS backend, or the hydrostatic reset.
If the change is intended, run `regen` and say in the PR what moved and
why. The `ref` run below shows whether the change helps. An intended change
moves both sets: `regen` once on H100 or GH200 and once on MI300X. If a PR
rewrites only one set, say so in the PR; the other is stale until it is
rewritten.

## Other GPUs: MI300X and GH200

GH200 reproduces the H100 golden files bit for bit (`check all`, job
29171990). MI300X does not, but it reproduces itself, so it has its own files,
`aifs_t1tend2z_<variant>_mi300x.json`, compared to the same rtol 1e-6. Each
carries a `generated_on` stamp (GPU, commit, Slurm job) that is not compared.
They were made with main at 8c6e62e.

`check --any-gpu` compares with the H100 files on any GPU, to measure the
difference. On MI300X, 2127 values of `all` differ (job 29171968): area means
by ~1e-4 relative, and the analysis z500 rms error by at most 0.08 m in a
region and 0.03 m globally.

The reference run and experiments can run on any of Ursa's GPU
partitions. Override the launcher's `#SBATCH` lines, and
`slurm/aifs3_env.sh` picks that partition's env:

```
sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf -t 24:00:00 \
    slurm/run_golden_aifs_t1tend2z.sh ref all --workdir DIR
sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf slurm/run_aifs3.sh CONFIG
sbatch -p u1-gh --gres=gpu:gh200:1 --mem=180g -A gpu-ai4wp -q gpuwf slurm/run_aifs3.sh CONFIG
```

| Partition | Env | Attention |
|---|---|---|
| `u1-h100` | `aifs3-r2t1` venv | the checkpoint's flash attention |
| `u1-mi300x` | `anemoi-rocm` (S. Frolov's EAGLE conda) | `flex_sliding_window`: the default on ROCm when `aifs_attention` is unset |
| `u1-gh` | `anemoi-gh200` venv + `gh200-lwatms-extra` (zarr 2, xarray) | as configured |

These are the envs our 37-level cycling has run in on each partition. They
run the same anemoi-models code as `aifs3-r2t1`: the only difference
between their anemoi-core checkout and the T1 snapshot is an added class
(`PrescribedOceanSurface`) that T1 doesn't use.

Results on MI300X differ from those on H100 and GH200 at the level above,
so compare an MI300X experiment with a baseline run on MI300X. The December
2025 baseline in this document comes from `u1-h100`; a GH200 run is
directly comparable with it. Two cycles take about 13 min on both GH200
and MI300X.

## The 2015 cases and radiances

`--case jan2015` and `--case may2015` run the same variants from
2015-01-01T00 and 2015-05-01T00 (the 2015 prepbufr archive; ICs, verification and forcings straight from the training zarrs) and
adds **`rad`**: `all` with ATMS and IASI radiances in the cost and AMSU-A held
out (the sensor blocks of `configs/config_test_aifs_t1tend2z_radiances.yml`,
`docs/radiances.md`). They also add **`rad_varbc`**: `rad` on raw brightness
temperatures, whose bias lw4dvar corrects online
(`configs/config_test_aifs_t1tend2z_radiances_varbc.yml`). Radiance obs files exist for 2015 but not for December
2025, so radiances are not in `all` or `wc` and have no golden file.

## Aircraft

Every case (`dec2025`, `jan2015`, `may2015`) has two aircraft variants:

- **`acft`**: `all` plus aircraft t, u, v and q (AIRCAR/AIRCFT from the
  acft_profiles parquet archive) with every aircraft setting at its default:
  GDASApp QC and errors, the below-surface check on, `density_control` and
  VarBC off. The block comes from
  `configs/config_test_aifs_t1tend2z_aircraft.yml`, which is also a runnable
  December 2025 experiment config (the `all` reference config plus that
  block; a CPU test keeps the two in step).
- **`acft_varbc`**: `acft` with `bias_correction.enabled: True`, everything
  else at its defaults (`hessian_factor` from the overlap: 0.05 for 120 h /
  6 h).

They have no golden files: `check` and `regen` run `ps`, `all`, `wc` and
`wc_ps`. Test a change to aircraft with `run` and `compare` (below). Their
summaries add the aircraft Jo per slot, the aircraft O-B and O-A per variable
and slot (for t with VarBC also bias-corrected), and the VarBC tails carried
and updated with their coefficients' mean and rms. `ref acft_varbc --case
jan2015` gives a month's record of the VarBC (per-tail coefficients in
`<date>_aircraft_bias_*.json`).

To test a branch, run its code and main's on the same GPU type, then compare:

```
sbatch ... slurm/run_golden_aifs_t1tend2z.sh run [VARIANT] --case jan2015 --workdir DIR
python tests/gpu/aifs_t1tend2z_golden.py compare ps all wc wc_ps --workdir DIR --base DIR_MAIN
sbatch ... slurm/run_golden_aifs_t1tend2z.sh ref [all|rad|rad_varbc|acft|acft_varbc] --case jan2015 --workdir DIR   # January 2015, 124 cycles (may2015: May)
```

`run` works on any GPU. `compare` uses the golden tolerance, so it means
something only if the GPU type reproduces itself: run main twice to check.

## Tolerance

On Ursa's H100 NVL, repeat runs give bitwise-identical summaries for `ps`
and `all`. This held on the same GPU and on three different nodes, in 2015
trials and for the 2025 dates. So `tolerance()` is rtol 1e-6, with the
config and the checkpoint sha compared exactly.

Planted changes are caught by a wide margin. `bg_check` 4 -> 3.5, or the
learning rate +1%:

- move the least sensitive values (the area means of z500 and sp in the
  analysis forecast) by about 2e-5 relative;
- move the cost by 2e-2 to 2e-1;
- fail with 750-920 mismatched values.

A software-stack change (torch, CUDA, cuDNN, the driver) may break bitwise
reproducibility. If it does, regenerate the files and say so in the PR. Do
not loosen the tolerance.

## Inputs

These paths are machine-specific, and each can be overridden by an
environment variable:

- **Checkpoint** (`LW4DVAR_T1TEND2Z_CKPT`):
  `/scratch4/BMC/gsienkf/whitaker/golden/t1-tend2z-step100000-inference.ckpt`,
  a frozen copy pinned by sha256 in `CHECKPOINT`.
- **Observations** (`LW4DVAR_PREPBUFR_PARQUET`): Bo Huang's 2025-26
  normalized PREPBUFR parquet archive,
  `/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/lw4dvar-torch-dev/parquet_data/observations/prepbufr_parquet`.
- **Aircraft** (`LW4DVAR_ACFT_PARQUET`, `acft` and `acft_varbc` only): the
  acft_profiles parquet archive (January-October 2015 and December 2025 on),
  `/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/lw4dvar-torch-dev/parquet_data/observations/prepbufr_acft_profiles_parquet`.
  `load_config` requires it and rejects the psobs archive there.
- **ICs, verification and forcings** (`LW4DVAR_T1TEND2Z_ZARRS`): these are
  read as from the checkpoint's training zarrs (`aifs_ic_source:
  training_zarr`). Those zarrs end in 2023, so `exp.aifs_zarr_paths` swaps in
  Sergey's extensions for 2024-01-01T00..2026-12-05T18, in
  `/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks`. They are built
  from ARCO-ERA5 with the training zarrs' own recipes, and his
  `HANDOFF_extended_zarrs_for_Jeff.md` one directory up describes them:
  - `era5-o96-37lev-2024-...-s4.zarr` and `era5-o96-stl1-2024-...zarr`: the
    same recipes as the 1979-2023 files;
  - `era5-o96-v8ext-2024-...zarr`: stands in for Bo's v8, which came from
    MARS. It rebuilds the 23 v8 variables T1-TEND2Z selects. sp is moved
    hydrostatically to v8's orography, the statics are copied from v8, and
    the forcings are recomputed. On 2023 its rms difference from v8 is 2-5%
    of each field's 6-h change (9-11% for 2d, tp, cp).
  - Dates from 2026-09 on are ERA5T (preliminary).

  The golden files were first made from equivalent stand-ins built for this test. The
  37-level and stl1 fields were bitwise identical, but sp differed by 0.004
  Pa rms from rounding. That alone changed the bf16 runs at the 0.1-1.7%
  level in the cost, the same as the H100-vs-MI300x difference. So the
  files were regenerated when the test switched to Sergey's zarrs: any
  change to an input, however small, requires a regeneration.

## The reference run (score baseline)

```
sbatch -t 15:00:00 slurm/run_golden_aifs_t1tend2z.sh ref [ps|all|wc|wc_ps|acft|acft_varbc] --workdir DIR
```

This cycles the variant through December 2025 (124 cycles; about 3.5 min per cycle for `ps` and 4.8 min for `all` on an H100, so 7 and 10 h) and scores it
with `diagnostics/score_cycling.py` into `DIR/<variant>/scores.json`:

- the analysis minus ERA5 (the 37-level extension, and v8ext for sp), as bias and rmse by region (NH, TR, SH, GL) for z500, t850,
  t250, t50, q850, u250, v250 and sp;
- the fit to the obs at +6 h: ps, and raobs per variable and level.

A science PR runs the same month with its change and reports both sets of
scores (next section). Its last window needs obs through 2026-01-05.

For `all` and `wc`, add `--mem=256g`. The raob reader leaks about 1.5 GB per cycle
(issue #43), so the month runs out of memory at the script's 96 GB.

### Baseline: December 2025 (124 cycles, 2025-12-01T00..12-31T18)

Analysis minus ERA5, bias / rmse (z500 m, t K, q850 g/kg, wind m/s, sp hPa):

| | `ps` NH | `ps` TR | `ps` SH | `ps` GL | `all` NH | `all` TR | `all` SH | `all` GL |
|---|---|---|---|---|---|---|---|---|
| z500 | -4.21 / 12.03 | 2.43 / 6.53 | 0.27 / 13.41 | -0.49 / 11.05 | -0.75 / 6.68 | -0.09 / 4.14 | -0.95 / 9.40 | -0.59 / 7.06 |
| t850 | -0.18 / 1.21 | 0.39 / 1.24 | 0.00 / 1.25 | 0.08 / 1.24 | -0.07 / 0.96 | 0.31 / 1.07 | -0.04 / 1.11 | 0.07 / 1.05 |
| t250 | 0.15 / 1.39 | 0.26 / 0.84 | 0.17 / 1.35 | 0.19 / 1.22 | 0.01 / 0.70 | 0.04 / 0.53 | 0.03 / 0.93 | 0.03 / 0.74 |
| t50 | -0.26 / 2.63 | -0.40 / 1.65 | -0.25 / 1.10 | -0.31 / 1.90 | 0.01 / 0.96 | -0.36 / 1.31 | -0.12 / 0.84 | -0.16 / 1.05 |
| q850 | -0.01 / 1.12 | 0.13 / 2.27 | 0.07 / 1.35 | 0.07 / 1.67 | 0.02 / 0.93 | 0.19 / 1.97 | 0.05 / 1.26 | 0.09 / 1.47 |
| u250 | 0.52 / 4.86 | -0.65 / 5.22 | 0.08 / 4.66 | -0.02 / 4.92 | 0.04 / 2.51 | -0.26 / 3.29 | -0.01 / 3.07 | -0.08 / 2.98 |
| v250 | -0.01 / 4.69 | -0.07 / 5.23 | -0.02 / 4.70 | -0.03 / 4.88 | 0.01 / 2.54 | 0.01 / 3.21 | -0.01 / 3.09 | 0.00 / 2.96 |
| sp | -0.13 / 0.69 | -0.38 / 0.76 | -0.06 / 0.97 | -0.19 / 0.82 | -0.14 / 0.64 | -0.37 / 0.68 | -0.03 / 0.81 | -0.18 / 0.71 |

Fit to the obs at +6 h, rms of O-B / O-A:

- ps (about 1.55 M obs): `ps` 1.003 / 0.989 hPa, `all` 1.022 / 1.011 hPa.
- `all`, raobs (about 31-34 k obs per level):

| | 850 hPa | 500 hPa | 250 hPa | 100 hPa |
|---|---|---|---|---|
| t (K) | 1.06 / 1.00 | 0.71 / 0.68 | 0.85 / 0.82 | 1.07 / 1.00 |
| u (m/s) | 2.10 / 1.95 | 2.15 / 1.98 | 2.50 / 2.31 | 2.57 / 2.30 |
| v (m/s) | 2.07 / 1.92 | 2.14 / 1.97 | 2.53 / 2.34 | 2.65 / 2.38 |
| q (g/kg) | 0.75 / 0.70 | 0.27 / 0.24 | | |

The full numbers, by cycle and raob level, are in the runs' `scores.json`:
`/scratch4/BMC/gsienkf/whitaker/golden/ref2025/{ps,all}/scores.json`.

## Check of the `wc` variant over 70 daily cycles (2026-12-16)

`all` and `wc`, both with `dt_init: 24` (the `wc` golden run itself now
cycles every 6 h), cycled 2025-12-01 .. 2026-02-08 on
GH200 (record: lw4dvar-torch-experiments `frolovsa/wc-golden-t1tend2z`).

- The feature works mechanically: corrections are nonzero, carried and
  handed off, and their size stays flat over 70 cycles. WC costs +14% per
  cycle.
- Skill is mixed. Against SC24, analysis minus ERA5 rmse:
  - NH z500 -17.5% and t250 -10%, and the NH z500 low bias is removed
    (-3.2 -> +0.2 m);
  - tropics t850 +28%, sp +35%, z500 +20%, and global q850 +10%;
  - fit to the obs at +6 h is 25-35% better.
- With these settings (weight decay 1e-3, i.e. almost no prior on the
  corrections) WC is not a default skill improvement. A sized Q is the next
  test.
- SC24 vs the 6-h SC reference (December): global z500 +5%, NH z500 +17%,
  t850 -4%, q850 -6%.

## Running an experiment against the baseline

`configs/config_golden_aifs_t1tend2z_ps.yml` and `..._all.yml` are the
reference run's configs as standalone configs: December 2025, outputs under
`./output/<exp_name>/`. The harness writes them, so they can't drift from
what the test and the `ref` run use. A CPU test in `make check` fails if
they differ. After changing the harness, rewrite them (no GPU needed):

```
python tests/gpu/aifs_t1tend2z_golden.py configs
```

Never edit them by hand. For an experiment (a new observing system, an
algorithm change):

1. Copy the variant that fits: `ps` for a change judged on surface pressure
   alone, `all` otherwise.
2. Give the copy its own `exp_name`. `rpath` is read only to restart a run;
   point it at the copy's own output directory.
3. Change what the experiment changes, and nothing else.
4. Run it on an H100 and score it:

   ```
   AIFS3_PYTHON=/scratch4/BMC/gsienkf/whitaker/conda/envs/aifs3-r2t1/bin/python \
       sbatch -t 15:00:00 slurm/run_aifs3.sh configs/<copy>.yml
   python diagnostics/score_cycling.py output/<exp_name> scores.json \
       --era5 /scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/era5-o96-37lev-2024-01-01T00-2026-12-05T18-s4.zarr \
       --era5-sfc /scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/era5-o96-v8ext-2024-01-01T00-2026-12-05T18.zarr
   ```

5. Compare `scores.json` with the baseline's:

   ```
   python diagnostics/compare_scores.py scores BASE/scores.json scores.json \
       --labels BASE EXP --out report/exp_vs_base [--wc-rundir output/<exp_name>]
   ```

   It writes rmse changes with 95% intervals (circular block bootstrap over
   cycles, paired), biases, obs fits, and figures. Compare like with like:
   same cycles, same `dt_init`, same GPU type.

Run experiment configs from untracked copies, as with any one-off config.
If the change becomes the new default, it goes into the harness's
`config()`. Then regenerate the golden files and these configs.
