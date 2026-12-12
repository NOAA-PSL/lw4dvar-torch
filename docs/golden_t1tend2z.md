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
| `tests/data/golden/aifs_t1tend2z_{ps,all}.json` | the golden summaries |
| `configs/config_golden_aifs_t1tend2z_{ps,all}.yml` | the reference run's configs, the starting point for experiments (written by the harness) |
| `slurm/run_golden_aifs_t1tend2z.sh` | runs the CLI on one Ursa H100 |
| `diagnostics/score_cycling.py` | scores a cycled run against ERA5 and the obs |

## The two variants

Both variants run two 6-h cycles from 2025-12-01T00, with the settings of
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

Run it on an Ursa H100 only. The golden files come from `u1-h100`; an
MI300x is not expected to match.

```
sbatch slurm/run_golden_aifs_t1tend2z.sh check          # both variants, ~25 min
sbatch slurm/run_golden_aifs_t1tend2z.sh check ps       # one variant
sbatch slurm/run_golden_aifs_t1tend2z.sh regen [ps|all] # an intended change: rewrite the golden file(s)
```

It runs in the `aifs3-r2t1` venv, because T1-family checkpoints pickle
classes from Sergey's anemoi-core fork. A failure lists every value that
moved, with its golden and new values.

**When to run it.** Run `check` on any PR that can change the numbers: the
solver, the obs readers or QC, the AIFS backend, or the hydrostatic reset.
If the change is intended, run `regen` and say in the PR what moved and
why. The `ref` run below shows whether the change helps.

## Tolerance

On Ursa's H100 NVL, repeat runs give bitwise-identical summaries for both
variants. This held on the same GPU and on three different nodes, in 2015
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
sbatch -t 15:00:00 slurm/run_golden_aifs_t1tend2z.sh ref [ps|all] --workdir DIR
```

This cycles the variant through December 2025 (124 cycles; about 3.5 min per cycle for `ps` and 4.8 min for `all` on an H100, so 7 and 10 h) and scores it
with `diagnostics/score_cycling.py` into `DIR/<variant>/scores.json`:

- the analysis minus ERA5 (the 37-level extension, and v8ext for sp), as bias and rmse by region (NH, TR, SH, GL) for z500, t850,
  t250, t50, q850, u250, v250 and sp;
- the fit to the obs at +6 h: ps, and raobs per variable and level.

A science PR runs the same month with its change and reports both sets of
scores (next section). Its last window needs obs through 2026-01-05.

The baseline numbers are not here yet. The parquet archive did not yet reach
that date when this test was added, so the `ref` runs are still to be made.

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

5. Compare `scores.json` with the baseline's.

Run experiment configs from untracked copies, as with any one-off config.
If the change becomes the new default, it goes into the harness's
`config()`. Then regenerate the golden files and these configs.
