# JAX backends: the torch/JAX bridge and the ngcm, neuralgcm, graphcast and jcm backends

Read this when working on `backends/jax_bridge.py`, `backends/hybrid_levels.py`,
`backends/ngcm/` (`model_backend: ngcm`), `backends/neuralgcm/`
(`neuralgcm`) or `backends/graphcast/` (`graphcast`), or when adding another
JAX model.

## Why a bridge (2026-11-04)

The solver core only needs `LatentForecastModel.advance()` and
`decode_state()` to be differentiable in torch (`loss.backward()` in
`compute_optimal`). A JAX model meets that through
`jax_bridge.torch_function(fn)`, a `torch.autograd.Function`:

- forward: torch inputs -> JAX via DLPack, `fn` jitted, outputs -> torch
  (zero-copy);
- backward: recomputes `fn` under `jax.vjp` with the torch cotangents (the
  JAX analogue of `torch.utils.checkpoint`; only each call's inputs are
  saved);
- `fn(constants, *arrays)`: `constants` is a JAX pytree (forcings, the
  valid time) passed as a traced, non-differentiated argument, so per-call
  values do not recompile (closing over them would).

This keeps one solver (obs operators, Jo/Jb/Jc, QC, cycling) for torch and
JAX models, instead of the separate `lw4dvar-jax` codebase.

Pitfalls found on the H100:

- torch -> JAX must COPY into a JAX-owned buffer. Zero-copy inputs work in
  small functions but a full model step fails in XLA's CUDA-graph command
  buffers ("Failed to set memcpy d2d node params: CUDA_ERROR_INVALID_VALUE").
  `jax.dlpack.from_dlpack(x, copy=True)` is UNIMPLEMENTED through the GPU
  PJRT C API, so `to_jax` imports zero-copy, `jnp.copy`s and blocks (the
  torch source must stay alive until the copy has read it). JAX -> torch
  stays zero-copy.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (run_ngcm.sh does): otherwise JAX
  reserves 75 % of the GPU and starves torch's caching allocator.
- torch and JAX run on different CUDA streams: the bridge synchronizes
  torch's stream before JAX reads and blocks on JAX results before torch
  reads (one sync per call).

`backends/test_jax_bridge.py`: gradcheck (float64) through a scanned toy
rollout with an increment on step 0, an unused output, a constant input,
torch ops around the call; constants do not retrace. Passes on CPU and H100.

## Environment: `ngcm-torch`

A venv layered on the `ngcm-sl` conda env (JAX 0.11.1 + ngcm-train's
dependencies, untouched) adding torch 2.7.1+cu128 (`pip install --no-deps`
plus filelock, jinja2, networkx, sympy, curand/cusparselt/cufile/nvtx).
torch runs on the base env's newer CUDA 12.9 / cuDNN 9.27 libraries (minor-
version compatible). torch resolves its CUDA libraries relative to its own
site-packages, so the base env's `nvidia/*` directories are symlinked into
the venv's `site-packages/nvidia/` (without that, `import torch` after
`import jax` fails with "libcudnn.so.9: cannot open shared object file").
`/scratch4/BMC/gsienkf/whitaker/conda/envs/ngcm-torch`; launcher
`run_ngcm.sh` (`sbatch run_ngcm.sh CONFIG.yml`, or any `.py` as first
argument). Note `run_ngcm.sh` (like run_ace2.sh) sets `#SBATCH -e`, so pass
`-e` too when overriding `-o`.

## The NGCM backend (`backends/ngcm/ngcm_model.py`)

ngcm-train's NeuralGCM-style TL63 semi-Lagrangian model on 32 ACE2 hybrid
layers (repo `jswhit/ngcm-train`), built and restored with
`ngcm_train.inference.load_model` from the run's checkpoint metadata
(`exp.ngcm_exp`, `ngcm_step`, `ngcm_data`, `ngcm_train_path`), run through
terrax's `InferenceModel` (assimilate / advance / observe).

- Packed state, channels-first `(1, 161, 128, 65)`: modal vorticity,
  divergence, temperature (32 each), ln ps (1), NODAL q and condensate (32
  each, zero-padded 64 -> 65 latitudes). The time is rebuilt from
  `ModelState.date` each call; forcings (SST, sea ice) are read per step as
  a 2-entry [t, t + 6 h] window from the store's surface.zarr (fixed
  structure, no retracing). ICs and the z500 truth come straight from the
  local zarr store -- no prefetch.
- Latent control: the packed state itself, `latent_increment / factor`
  added before the first step. `ngcm_state_scales` ({family: factor},
  lw4dvar-jax's `state_scales` convention: the optimizer works on factor *
  state). Default = the original NeuralGCM ps-obs runs translated:
  NeuralGCM nondimensionalizes with dinosaur's `DEFAULT_SCALE` (length =
  Earth radius, time = 1/(2 Omega) ~ 6857 s, 1 kg, 1 K); ngcm-train uses
  terrax's `SI_UNITS`, so vorticity and divergence (s^-1 here) get
  1/(2 Omega), temperature and ln ps 1, tracers 1e5. Background rms
  (l >= 1): vorticity 1.1e-6, divergence 3.1e-7, T 0.44, ln ps 3e-3,
  q 3.9e-3, condensate 3.4e-5.
- Families for `control_variables`: vorticity, divergence,
  air_temperature, log_surface_pressure, hybrid_specific_humidity,
  specific_total_condensate. Native names differ from the canonical
  pressure-level aliases on purpose.
- decode_state: `observe` gives nodal hybrid T, q, condensate, u, v and ps;
  'z'/'t'/'q'/'u'/'v' on 13 pressure levels come from
  `backends/hybrid_levels.py` (ACE2's hydrostatic scheme, backend-neutral;
  ACE2 still has its own copy); 'z500'; 't_lowest'/'q_lowest'/'p_lowest'
  for `ps_operator: ps_native` (the default, as for ACE2). Orography: the
  store's surface geopotential, T63-truncated (what the dycore sees, without
  the learned correction).

## Validation (`backends/ngcm/smoke_test_ngcm.py`, r72_top150 step 51660, 2021-01-01)

- Bridged per-step rollout vs plain JAX with the full forcing window: max
  |diff| 0.
- 32-layer hybrid -> pressure at t0 vs ERA5 pressure.zarr: z500 rms 18 m,
  bias +0.9 m (ACE2's 8 layers: -19 m bias); t850 0.62 K. +24 h: 36 m,
  1.21 K.
- H100: 0.066 s/step forward; forward+backward 0.96 s for 4 steps (backward
  compile 37 s once). CPU: 2.4 s/step forward.
- Gradient vs finite differences, per family, smooth directions at physical
  amplitudes, loss linear in the ps change: vorticity 5 %, T 11 %, ln ps
  10 %, q 1.5 %, divergence ~20 % (small signal); smaller perturbations hit
  the float32 rounding floor of a 4-step forecast. Condensate is ~2.7x off
  (non-smooth near zero) -- leave it out of `control_variables`, as the
  original runs did. A loss like mean((ps - 1e5)/100)^2 is useless for this
  check: float32 rounding of ~0.1-1 Pa moves it by O(1).

## Configs

- `config_test_ngcm.yml`: one 5-day window (ACE2 test analogue).
- `config_ngcm_4d_2015.yml`: the original NeuralGCM ps-obs runs
  (long-window-4dvar-psobs/config.yml): 4-day window, 3-hourly obs
  (dt_verif 6, dt_obs 3: the model step is 6 h), lr 1e-4 constant, weight
  decay 1e-3, 50 epochs, 100 cycles from 2015-01-01. Its `lam: 20`
  geopotential-tendency penalty is `jc_z_weight` (off in this config; see
  below).

## The official NeuralGCM backend (`backends/neuralgcm/`, `model_backend: neuralgcm`, 2026-11-05)

`neuralgcm.PressureLevelModel` checkpoints (e.g. `deterministic_2_8_deg.pkl`)
through the same bridge, to reproduce the original JAX ps-obs experiments
(long-window-4dvar-psobs) with this solver. Keys: `neuralgcm_checkpoint`,
`neuralgcm_input_dir` (the original runs' per-time ERA5 netCDFs,
YYYY-MM-DDTHH.nc, 6-hourly, which also give ICs, forcings and the z500 /
orography verification), `neuralgcm_state_scales`, `ngcm_train_path` (for
`ngcm_train.precision.use_highest_precision()`: dinosaur's default GPU
float32 dot is miscompiled with jax <= 0.11.1).

- 1 h step, so 3-hourly obs fall on model steps (dt_verif 3).
- Packed state (1, 390, 128, 65): every float leaf of the ModelState --
  `state` (193 channels: vorticity, divergence, temperature_variation,
  ln ps, cloud ice, cloud liquid, humidity; modal (127, 65)), `memory` (the
  previous state, same structure), diagnostics, and the two sim_time
  scalars in a last channel. The control (latent) is the 193 `state`
  channels; everything else is a `diagnostic_column`, so the control mask
  never resets the memory.
- `decode` and `advance` take SINGLE-TIME forcings (`data_from_xarray`;
  advance prepends its own time axis): passing a time series fails inside
  `jnp.interp`. The backend uses the 6-hourly file nearest each step, as
  `unroll` does (round half to even).
- No surface pressure from `decode`: `ps_operator: logpinterp` (the
  original's); `decode_state` adds 'sp' from the state's ln ps
  (`model_coords.horizontal.to_nodal`) for `jc_ps_weight`.
- `state_scales` default {tracer_specific_humidity: 1e5} (the original's,
  in its own units). Tracers not named there are FROZEN (increment scale
  0), like the original's `mask_gradient`.

Pitfalls found getting the original setup to descend:

- **`control_variables` does not freeze excluded variables.** It resets
  them to the background only AFTER the first model step, so their
  increments still get gradients through that step and AdamW moves them by
  ~lr per element. With cloud ice / liquid (rms ~2e-7) excluded that way,
  the 1e-5 first step was ~50x the cloud field and the cost ROSE (529k ->
  935k at epoch 2, non-finite gradient at epoch 3). Freezing them in the
  backend (as the original did) fixed it. Any backend whose latent is the
  state itself should freeze, not mask, variables it must not change.
- The original's optimizer is `optax.adamw` with
  `warmup_constant_schedule(lr/10 -> lr over 10 epochs)`: in this solver
  `warmup_steps: 10, start_factor: 0.1, end_factor: 1.0`.

Result (`config_neuralgcm_4d_2015.yml` with `n_init: 4`): first background
z500 rms 9.75 / 3.18 / 7.95 / 7.49 m (NH / tropics / SH / global) against the
original's 9.75 / 3.16 / 7.95 / 7.48; first-cycle cost 528716 -> 205575
(original 534874 -> 199026); ~5 min per cycle on an H100 (as the original).
Analyses are 3-7 m worse than the original's (global 16.9, 13.1, 12.5, 11.9
vs ~10.2, 9.0, 9.1, 9.1 m), narrowing each cycle. Known differences at
the time: the original's `lam: 20` penalty on the first-step (1 h)
geopotential tendency at all levels (normalized per level by its spatial
std, times N_obs) had no counterpart in this solver until `jc_z_weight`
(below), and this run has it off; and this solver reported the
analysis at window start + dt_verif (+3 h), the original at the window
start. Since the window-start increments (`increment_at_start`, 2026-11-06)
the analysis is valid at window start here too.

Geopotential-tendency penalty (`jc_z_weight`, 2026-11-14). The original's
`lam`, ported:

    Jz = lam * N_obs * grid mean of level mean of (dz_k / zstd_k)^2

dz_k is the analysis z change on pressure level k over the first model step
after the increment (steps 0 -> 1 with `increment_at_start`, 1 h for
neuralgcm), zstd_k the spatial std of the analysis z on level k (same
weights), N_obs the obs available in the window. Unlike `jc_ps_weight` it
penalizes the analysis' whole tendency, not the change of the increment.
The grid mean and zstd_k are weighted by the backend's `model.area_weights`
(cell areas, not cos(lat), which is wrong on reduced grids such as AIFS's;
on neuralgcm's Gaussian grid the two agree closely), the original's August
2026 (cos lat) form. Its July 2026 form, used for the GRL paper runs
(`test_realpsobs_3hrly_4d_2015`), used a uniform grid mean and the ERA5 z
std at window start; a `jc_z_mean: uniform` option reproducing it was
dropped (2026-11-16) after the area form cycled well with neuralgcm.
Needs decoded 'z' on pressure levels. Check: the original August code's first cycle printed epoch-1
Jt = 325.95 before the factor lam (Jt = 4983.65 including lam = 20 in the
July form).

`jc_ps_weight` sweep (2026-11-05, 4 cycles, `logs/neuralgcm_jc{30,300,3000}_*.out`).
Global z500 analysis rms, cycles 1-4:

- kappa 30: 9.43, 8.61, 8.28, 8.77 m. The first cycle's cost fell
  529k -> 216k, but cycles 3-4 ended above their epoch-1 cost, and
  cycle 3 kept the background.
- kappa 300 and 3000: the cost ROSE (to 1.9-2.6M at kappa 3000), and
  most cycles kept the zero increment (analysis = background).
  Backgrounds degraded each cycle (10.6 m by cycle 4 at kappa 3000).

The first-step sp change stayed at 0.03-0.05 hPa rms at every kappa.
The first AdamW step (about lr per element) creates that imbalance, and
at a constant lr the optimizer cannot remove it, so a stiffer penalty
only adds cost. Kappa 30 roughly reaches the original's `lam: 20`
analyses (~10.2, 9.0, 9.1, 9.1, verified at t0). Its optimization is
still poor, though.

Static-ensemble Jb and learning-rate sweep (2026-11-06..08; 120 cycles,
2015-01-01..01-30, `config_neuralgcm_4d_2015_t0inc_jb36m12_*_120.yml`,
untracked; logs `logs/neuralgcm_t0inc_jb36m12_*`). All runs use a t0
increment, Jc off, and an NMC Jb from 36 h − 12 h forecast differences
(`jb_samples: .../neuralgcm_2p8_nmc36m12_dec2020may2021_6h.pt`,
`jb_loc_km: 1500`). Z500 rms (m) within the 4-day window, averaged over
the 120 cycles (`diagnostics/z500err_window.py`), analysis at 0 h / 96 h:

| run | NH | Tropics | SH | Global |
|---|---|---|---|---|
| lr 1e-3 | 12.7 / 19.5 | 9.7 / 11.2 | 19.8 / 29.5 | 14.7 / 21.5 |
| lr 5e-3 | 12.0 / 17.4 | 9.2 / 10.5 | 17.0 / 25.3 | 13.1 / 18.8 |
| `jb_inflation: 4`, lr 2.5e-3 | 12.0 / 17.4 | 9.2 / 10.5 | 17.0 / 25.2 | 13.2 / 18.7 |
| lr 1e-2, `obs_density_box_deg: 10` | 12.2 / 16.7 | 8.2 / 9.5 | 15.7 / 19.6 | 12.5 / 15.9 |

- Inflating B 4x at half the lr gives the same result as lr 5e-3.
- lr 1e-2 with obs-density weighting is best, mostly in the SH and tropics
  (sparse or clustered obs), while the NH barely changes. The background
  also improves (global 96 h 20.4 → 17.2 m), so the gain carries from cycle
  to cycle. This run changed both lr and the weighting, so their separate
  effects are not known.
- Running: lr 5e-2 with the same settings (job 25823479).

Open: the `ngcm` backend still excludes condensate via `control_variables`
(its default 1e5 factor keeps condensate steps tiny, but it is not frozen).

## The GraphCast backend (`backends/graphcast/`, `model_backend: graphcast`, 2026-11-06)

GraphCast_small (DeepMind's `graphcast` package: 1 degree, 13 pressure
levels, 6 h step) through the same bridge. It is the model of lw4dvar-jax's
`graphcast` backend, run here with this solver.

Keys:

- `graphcast_checkpoint`: `graphcast_small.npz`.
- `graphcast_stats_dir`: `{mean,stddev,diffs_stddev}_by_level.nc`.
- `graphcast_input_dir`: lw4dvar-jax's per-time ERA5 netCDFs,
  YYYY-MM-DDTHH.nc, 6-hourly. These also give the ICs, the z500 truth
  and the orography.
- `graphcast_frozen`: variables held at the background. Default
  `[specific_humidity]`.

All three paths currently live under
`/scratch4/BMC/gsienkf/Jeffrey.Whitaker/long-window-4dvar-jswhit2/`
(`models/`, `stats/`, `input/2015-gc`, which covers 2014-12-29T18 to
2015-04-30T18).

### Environment: `graphcast-torch`

A venv on the `ngcm-sl` conda env (JAX 0.11.1), built with
`--system-site-packages`. `zz_ngcm_torch.pth` adds `ngcm-torch`'s
site-packages, so torch 2.7.1+cu128 (and its nvidia symlinks) is not
reinstalled. It adds, with `pip install --no-deps`:

- graphcast 0.2, from `/scratch4/BMC/gsienkf/Jeffrey.Whitaker/python/weathernext`;
- jraph, trimesh, rtree and dm-tree.

Path: `/scratch4/BMC/gsienkf/whitaker/conda/envs/graphcast-torch`.
Launcher: `run_graphcast.sh`, a copy of `run_ngcm.sh`. It runs
`sbatch run_graphcast.sh CONFIG.yml`, or any `.py` given as the first
argument.

### State and control

- **Packed state.** Channels-first `(1, 166, 181, 360)`.
  - The model takes two input times, t - 6 h and t. The 83 target
    channels at t come first, then the same 83 at t - 6 h.
  - The 83 channels are 5 surface variables plus 6 variables on 13
    levels. They are in task order, with levels running 50 -> 1000 hPa.
  - Latitudes run south to north and include the pole rows. The FCN3
    bilinear interpolator handles this grid.
- **Forcings and static fields.** The 5 forcings (TOA solar, year/day
  progress) are computed from the date with `graphcast.data_utils`, not
  read from files. They are passed as the bridge's non-differentiated
  `constants`, together with the static fields and the parameters.
  Closing over the parameters instead would embed them as compile-time
  constants.
- **Latent control.**
  - The latent is the t slice, and the analysis is valid at window start
    (`increment_at_start`).
  - Increment = latent x `stddev_by_level`. This is lw4dvar-jax's
    normalization, so learning rates carry over.
  - The t - 6 h slice stays at the background. It is not in the latent;
    it is a `diagnostic_column`.
  - Frozen variables get an increment scale of 0.
  - One difference from lw4dvar-jax: AdamW's weight decay pulls toward
    the background. lw4dvar-jax's offset normalization pulled toward the
    climatological mean.
- **decode_state.** It is pure torch, with no model call.
  - Level families are returned surface first, the order
    `get_surface_pressure` assumes.
  - It adds `z500`. Both the short names (z, t, q, u, v, w, t2m, msl,
    u10, v10, tp6) and the long names are accepted.
  - There is no surface pressure. Ps obs need `ps_operator: logpinterp`
    (validation enforces this), and `jc_ps_weight` uses `msl`.
- **Not supported:** `jb_samples`.

### Validation

`backends/graphcast/smoke_test_graphcast.py`, 2015-01-02T00, H100.

**Against lw4dvar-jax's own adapter.** Same input files, 2 steps.

- Max |diff| after step 1: z 27 m^2/s^2 (field rms 9.8e4), T 0.27 K,
  u 0.7 m/s, msl 29 Pa.
- This is bf16 noise: the differences are the same size under XLA's
  deterministic ops.

**Skill.** z500 rms vs ERA5: 1.9, 3.1, 3.6 and 4.4 m at +6, +12, +18 and
+24 h.

**Speed.** A 16-step (4-day) rollout takes 0.6 s forward and 1.7 s forward
plus backward. Peak torch memory is 0.3 GB.

**Run-to-run noise.** GraphCast's forward pass is not exactly repeatable on
the GPU. The model runs in bf16, and its GNN sums are scatter-adds whose
order varies.

- The same 24 h cost repeated 4 times spreads by 0.14 on a cost of about
  19.
- The same config's first cost differed by 0.15% between two runs (12713
  vs 12733).
- `XLA_FLAGS=--xla_gpu_deterministic_ops=true` removes the spread but is
  about 25x slower (1.7 s -> 45 s for 16 steps). Don't use it for runs.

**Gradient vs central finite differences.** The cost is the 24 h z500 error
against ERA5. Each test perturbs one family with a smooth bump of
amplitude 0.003-0.3 latent units (stddevs).

| family | relative difference |
|---|---|
| u | 0.4-3 % at 0.03-0.1, 3-6 % at 0.3 |
| msl | 1-13 % at 0.1-0.3 |
| T | 14-25 % at 0.03-0.1, ~40 % at 0.3 |
| z | 27-86 % at every amplitude |

- **Small perturbations.** Below about 0.03 stddevs the finite
  differences are meaningless, even with deterministic ops. GraphCast
  normalizes its inputs and then casts them to bf16, which resolves only
  about 0.004 normalized units, so the cost is a staircase at that scale.
- **z is strongly nonlinear.** Its finite difference grows about 9x when
  the amplitude triples from 0.1 to 0.3. The model reacts nonlinearly to
  geopotential increments that are not in balance with T.
- **The bridge is not at fault.** A layout or transpose error would break
  every family. Since u and msl agree, the mismatches come from bf16 and
  nonlinearity.
- **Open issue: the geopotential increment** (2026-11-07, see below).

### Solver test (`config_test_graphcast.yml`)

The setup of lw4dvar-jax's test: 2 cycles of a 12 h window from
2015-01-11T00, `nhrs_back: 0`, 3 epochs, lr 1e-3, weight decay 1e-4.

**Learning-rate schedule.** Use `start_factor: 1.0`. lw4dvar-jax's
warmup is `int(0.2 * max_epoch)` steps, which is 0 at 3 epochs, so its
first step runs at the full lr. With `warmup_steps: 1, start_factor: 0.1`
this solver's first step was 10x smaller.

Results:

| | this solver | lw4dvar-jax |
|---|---|---|
| obs used per slot | identical (9755 / 9783 / 10110) | |
| cycle 1 epoch-1 cost | 12713-12733 | 12694.5 |
| cycle 1 Jo at t+0 (no model step) | 4032.8 | 4028.6 |
| cycle 1 cost after 3 epochs | 11368 | 11807 |
| cycle 2 z500 rms after analysis (NH / tropics / SH / global) | 2.73 / 2.29 / 2.21 / 2.41 m | 2.74 / 2.31 / 2.11 / 2.40 m |

- The Jo difference at t+0 involves no model step, so part of the gap in
  the first cost comes from the ps operator and its interpolation.
- The cost falls faster here because the later steps are larger. This
  solver decays the lr with a cosine to `end_factor`; lw4dvar-jax decays
  from 1e-3 to about 3e-4 and then 1e-5.

### Open issue: the geopotential increment (2026-11-07, not yet tested)

**The problem.** GraphCast takes z as an input independent of T. The
control therefore lets z move freely on all 13 levels. Physically, z
follows hydrostatically from T and surface pressure. An increment that
moves z without a matching change in T is an input combination the model
never saw in training. The gradient check shows the model reacting to it
very nonlinearly, which likely makes the minimization harder.

**Option 1: freeze z.** Set `graphcast_frozen: [specific_humidity,
geopotential]`. The analysis then changes T, u, v, w, msl and the other
surface fields, and z changes only through the model from +6 h on. The
drawback is that `logpinterp` computes model surface pressure from the z
profile alone (`get_surface_pressure`). With z frozen, Jo at window start
no longer depends on the control. The window-start obs are then wasted,
and the other obs times are fitted only through GraphCast's response to
the T, wind and msl increments.

**Option 2 (preferred): derive z from T and msl.** Drop z from the
independent control and compute its increment hydrostatically inside
`apply_increment`:

- start with a surface term from the msl increment;
- integrate the T increment upward over the 13 pressure levels;
- optionally account for the humidity (virtual temperature) contribution,
  although q is frozen by default.

This keeps the input consistent with what the model expects and keeps the
window-start obs informative.

**How to test it.** Run `config_test_graphcast.yml` and a longer cycling
run with the current control and with option 2. Compare the cost descent,
the gradient check for z and T, and the z500 analysis and background
errors.

## The jax-gcm backend (`backends/jcm/`, `model_backend: jcm`, prototype, 2026-12-30)

jax-gcm (`jcm`): dinosaur dynamics with ECHAM physics at T63L47 (192 x 96),
12-min step, configuration `t63-echam-emulated-2m` (2-moment microphysics,
neural-network radiation). A physics-based model behind the same bridge and
the same contract as `ngcm`.

Keys: `jcm_era5_levels`, `jcm_era5_surface` (ERA5 on O96: ICs, SST, sea ice,
z500 truth; read locally, no prefetch), optional `jcm_ic_dir` (ICs already on
the model layers), `jcm_state_scales`, `jcm_step_hours` (solver step, 1, 2,
3 or 6; default 6), `jcm_radiation_h2o_hold`, `jcm_time_step_minutes`,
`jcm_checkpoint_model_steps`, `jcm_sponge_levels`, `jcm_sponge_timescale_h`,
`jcm_top_relaxation`, `jcm_increment_fade_hpa`, `jcm_truncation`,
`jcm_tendency_filter` and `jcm_overrides` (below). Launcher `slurm/run_jcm.sh`, env
`jcm-torch`; test config `configs/config_test_jcm.yml`.

### Version

The backend needs jax-gcm's `dev` branch (pinned at f67b2c16), not release
3.1.0: the reverse-mode gradient of 3.1.0 with full physics has no usable
value after 6 h. `run_jcm.sh` puts a checkout of that commit, and the
jax-rrtmgp 0.9.0 it needs, ahead of the env's own packages.

### The gradient ignores clouds

Even on `dev`, the 6 h gradient fails through the cloud variables (a few
cells in cloud ice). The backend sets the adjoint with respect to cloud
water, cloud ice and their number concentrations to zero at every 12-min
step; the forward model is unchanged. Gradient of an energy-like cost
(wind, T, q, ps change from the start) against central differences, IC
2025-11-29T00:

| direction | 6 h: difference | gradient | 24 h: difference (eps 0.1 / 0.03) | gradient |
|---|---|---|---|---|
| the forecast's own 6 h change | -22.0 to -22.2 | -21.7 | +3.77 / +3.79 | +4.06 |
| random signs 1 | -7.4 | -7.4 | -0.19 / -0.07 | -0.13 |
| random signs 2 | -4.2 | -4.0 | +1.44 / +1.88 | +1.71 |
| random signs 3 | -6.1 to -6.2 | -6.3 | -0.25 / +0.03 | -0.35 |
| humidity only | +0.11 to +0.18 | +0.15 | +0.51 / +0.62 | +0.49 |

Where the two differences disagree, the test says little. Taking the physics
out of the adjoint altogether is worse: 8-48 % off at 6 h, and +23.2 against
+3.8 at 24 h.

Consequences: clouds are not a control variable (they follow the forecast),
and the gradient lacks the part that acts through them. The 24 h column was
measured with this cut only, the table below adds the next one.

### The gradient ignores radiation's response to humidity

With the cloud cut alone, the gradient grows without bound in longer windows:
the 5-day values reach -532 to +2691 where differences are of order 1 to 27.
The humidity part grows in bursts at the steps that solve radiation (every
2 h), and replaying those steps shows the radiation emulator alone does it.
The backend therefore also stops the gradient of `nn_emulator_radiation` with
respect to specific humidity (`_ignore_radiation_humidity`); its response to
temperature is kept and the forward model is unchanged. Only the emulator
has the large derivative: with RRTMGP in its place the growth is gone
(climate-analytics-lab/jax-gcm#1300).

| direction | 24 h: gradient | 48 h: difference (eps 0.1 / 0.03) | without this cut | with it |
|---|---|---|---|---|
| the forecast's own 6 h change | +3.84 | +5.51 / +6.37 | +5.19 | +5.16 |
| random signs 1 | -0.11 | +2.13 / +1.29 | +1.07 | +1.52 |
| random signs 2 | +1.71 | +3.22 / +4.27 | +3.33 | +3.05 |
| random signs 3 | -0.37 | -0.65 / -0.29 | -0.003 | -0.52 |
| humidity only | +0.41 | +1.01 / +1.80 | +0.08 | +0.42 |

At 48 h the humidity gradient is still 2 to 4 times too small. At 5 days the
gradient now stays bounded all the way back (vorticity norm 3.5e6 after 600
steps, no jumps; directional values between -0.8 and +3.4), but its accuracy
is unknown: finite differences do not converge there. Taking radiation out of
the adjoint altogether also stops the growth but ruins the accuracy (+13.2
against +3.8 at 24 h).

**Alternative, `jcm_radiation_h2o_hold: 1.0e-8`.** The large derivative comes
from the emulator's `h2o ** 0.25` input in nearly dry cells, whose slope jcm
holds only below `GAS_HOLD` = 1e-12 kg/kg. This key raises that constant and
keeps the humidity response instead of cutting it. 5-day directional values
(cloud cut on in all three):

| direction | hold 1e-12 | hold 1e-8 | humidity response cut |
|---|---|---|---|
| the forecast's own 6 h change | -532 | +3.46 | +3.40 |
| random signs 1 | +577 | -0.07 | -0.35 |
| random signs 2 | -2691 | +0.32 | +0.86 |
| random signs 3 | +900 | -0.08 | -0.76 |
| humidity only | +534 | +1.11 | +0.93 |

`smoke_test_jcm.py gradient` over 24 h with it: +3.75 against +3.70. The cut
is still the default.

### Time step and speed

`jcm_time_step_minutes` (default: the configuration's 12, the step jcm
validates). `jcm_checkpoint_model_steps: False` drops the checkpoint around each
model step and keeps about 17 GiB of residuals per model step of a solver step.
It gave no measurable speedup, so it can stay at the default (True). At 12 min
with a 1 h solver step it is an 85 GiB allocation and does not fit on a GH200.

Global rms against ERA5 of forecasts from 2025-11-29T00 and 2026-06-15T00
(mean of the two), 24 h gradient against differences (eps 0.1 / 0.03) along the
forecast's own 6 h change, and time on a GH200:

| step | z500 day 1 / 3 / 5 (m) | gradient | difference | 24 h forward / backward |
|---|---|---|---|---|
| 20 min | 11.1 / 28.2 / 51.5 | +5.83 | +5.80 / +5.97 | 1.7 / 18.3 s |
| 30 min | 12.5 / 31.8 / 56.0 | +7.39 | +7.79 / +7.81 | 1.2 / 12.5 s |

At 12 min a 4-day iteration takes 132 s. 30 min is for prototyping and tuning.

**`jcm_checkpoint_levels` (default True).** Without it the backward pass takes
about 13 times as long as the forward one, and most of that is bookkeeping:
jcm's convection and microphysics loop over the levels with `lax.scan`, whose
derivative writes a few hundred intermediates per level, each with its own GPU
kernel (82 % of the 244,000 launches of a backward pass over one hour). jcm's
own checkpoints wrap whole schemes and do not change that. The key checkpoints
the body of those loops instead (`checkpoint_level_loops`, a wrapper around
`lax.scan`, since jcm has no option for it). The wrapper stays in place for the
whole process: jax traces the derivative rule of jcm's convection only when it
differentiates, after the step function has returned. One hour of two 30-min
steps on a GH200:

| | without | with |
|---|---|---|
| forward | 35 ms | 35 ms |
| backward | 447 ms | 204 ms |
| temporary memory, backward | 17.5 GiB | 9.1 GiB |
| 4-day 4D-Var iteration | 51.6 s | 30.0 s |

The gradients with and without it, in one process, differ by 0.1 to 0.5 %
depending on the variable; a relative change of 1e-7 in the input changes the
gradient by 0.1 to 3 %. The 24 h check passes (+3.76 against +3.64). All other
timings and memory figures in this section are without it.

### State and control

- **Packed state**, channels-first `(1, C, 192, 96)`: modal vorticity,
  divergence, temperature, ln ps; nodal specific humidity; the four cloud
  tracers; then the part of the physics carry that a later step reads
  (`CARRY_KEYS`). Most of the 0.6 GiB carry is diagnostics that nothing reads
  back and is not kept. The list is derived from the step's jaxpr by
  `smoke_test_jcm.py carry`: rerun it after any change of jcm version or
  configuration.
- **Control**: the first 189 channels (vorticity, divergence,
  air_temperature, log_surface_pressure, hybrid_specific_humidity), added at
  window start (`increment_at_start`). The state is in SI units, so the
  default scaling is ngcm's: vorticity and divergence 6857, humidity 1e5, the
  rest 1. (With vorticity and divergence unscaled, one Adam step at lr 1e-4
  changes the wind by ~500 m/s and the forecast blows up.)
- **Boundary conditions**: SST and sea ice from ERA5 at 00, 06, 12 and
  18 UTC; the rest are the configuration's climatologies.
- **Initial condition**: ERA5's 37 pressure levels, ps moved to the model's
  orography, all 3-D fields interpolated to the layer pressures of the
  adjusted ps; no clouds, cold-start physics carry.

### Model top: sponge, increment fade, relaxation and drag (2027-01-02)

6-h cycling with the 30-min step stopped after nine days: forecasts from its
analyses went non-finite, starting at 0.04 to 0.11 hPa. The solver does not say
so: observations whose model equivalent is not finite fail QC, so the late slots
show 0 obs used and the cost stays finite, and the first error is a non-finite
gradient. Each cycle had changed the wind at 0.04 hPa by 4 to 6 m/s rms, as much
as at 3 hPa, although nothing is observed there, and the strongest wind of the
top three layers had grown from 154 to 265 m/s.

- `jcm_sponge_levels`, `jcm_sponge_timescale_h`: jcm's upper sponge (ECHAM's
  `uspnge`: damps the zonal anomalies of u, v and T, never the zonal mean) over
  that many levels from the top. Default: the configuration's, the top level
  (0.01 hPa) only, at 3 h.
- `jcm_increment_fade_hpa: [full, zero]`: weight of the increment on every
  layer variable, 1 at and below `full`, 0 at and above `zero`, linear in
  log(pressure) between. Surface pressure is not faded. Default: no fade.

Hours until a forecast is non-finite (experimental dinosaur; "20 d", "10 d":
finite to the end of the run). "Clean": from the background of 2015-01-02T00;
the others from the last analyses of that cycling:

| sponge | clean, 12 min | clean, 30 min | 01-11T12 / T06, 12 min | 01-11T12 / T06, 30 min |
|---|---|---|---|---|
| 1 level, 3 h (default) | 330 | 20 d | 21 / 36 | 99 / 150 |
| 3 levels, 3 h | 20 d | - | 10 d / 126 | 198 / 10 d |
| 5 levels, 3 h | 20 d | 20 d | 132 / 210 | 204 / 192 |
| 5 levels, 1 h, 1.5 x weaker per level | 20 d | - | 114 / 144 | 174 / 10 d |
| 8 levels, 1 h, 2 x weaker per level | 20 d | - | 150 / 144 | 10 d / 10 d |

A stronger sponge does not repair an analysis that already has the drift (the
10-day survivors reach 320 to 900 m/s). With 5 levels at 3 h the z500 error
against ERA5 over days 2 to 5 changes by at most 0.4 m (2 %).

Cycling at T63 with 5 levels at 3 h and a fade of [10, 1] stopped at
2015-01-16T06, 18 cycles after its start on 01-11T18: the increments above 1 hPa
were zero, but the background's wind reached 750 to 830 m/s in the top layers by
the end of the window. The wind that runs away is mostly the zonal mean (614 of
636 m/s in one case), which the sponge never damps.

- `jcm_top_relaxation: {temperature_h, wind_h, levels}`: jcm's
  `UpperTemperatureRelaxation`. Temperature relaxes to the US Standard
  Atmosphere, in `temperature_h` hours at the top level and 2.5 times longer
  per level down, over `levels` (default 8) levels; the full wind, zonal mean
  included, relaxes to rest in `wind_h` hours at the top, half as strongly at
  the 4th level and fading below it. Default: off.

From the analysis of 2015-01-16T00 (T63, 30 min, with the 5-level sponge): without
it the forecast is non-finite on day 6; with the temperature part alone (6 h) the
wind still reaches 1200 m/s by day 15; with 24 h for the wind as well it stays below
70 m/s after day 5. At TL95 (below) with `jcm_sponge_levels: 0`, 60-day
forecasts from ERA5 on 2015-01-01 and 2015-07-10 stay finite with both timescales
at 6, 12, 24 or 48 h; the strongest wind of the top 5 levels from day 10 on
(5-day snapshots) is at most 49, 72, 92 and 114 m/s. Without the relaxation,
every July forecast we ran, T63 or TL95, failed between days 43 and 53.

### TL95 on the T63 grid, and the gradient filter (2027-01-02)

- `jcm_truncation: 95`: a linear grid, the dynamics at T95 on the configuration's
  192 x 96 points. Physics, its resolution-dependent parameters, terrain and
  forcing stay those of T63, and the hyperdiffusion follows jcm's rule for the new
  truncation. Same cost per step.
- `jcm_overrides: {key: value}`: further jcm configuration keys, e.g.
  `{sl_off_centering: 0.05}` (the configuration has 0.2).
- `jcm_tendency_filter: [n0, power]`: in the backward pass only, the derivative of
  the physics' wind, temperature and ln(ps) tendencies is multiplied by
  exp(-(n / n0)^power), n the total wavenumber. The forecast is unchanged.

Without the filter the 4-day gradient at TL95 is useless on some dates, although the
forecast is stable: physics tendencies at scales finer than T63 feed back on the
state, and the linearization of that feedback grows. Gradient norm at window start
(off-centering 0.05), and the change of the cost for a small step along the
gradient's sign, actual / predicted:

| start | no filter | filter [65, 16] | step with the filter |
|---|---|---|---|
| 2015-01-01 | 2e8 | 77 | -9.4 / -11.2 % |
| 2015-04-11 | 9e3 | 71 | -9.6 / -10.7 % |
| 2015-07-10 | 6e14 | 86 | -10.2 / -12.2 % |

It also holds on 06-15, 08-01 and 08-20. Lowering jcm's own
`CloudParameters.state_derivative_scale` from its default 0.5 to 0.25 or 0 is no
substitute: all three dates above still fail. At T63 one of the five summer dates
tested (07-10) fails without a filter, and [55, 16] passes on all five.

### Validation (`backends/jcm/smoke_test_jcm.py`)

`carry`, `rollout` (against a plain jcm loop), `forecast` (ERA5 scores) and
`gradient`; each is its own job.

IC 2025-11-29T00, 48 CPU cores:

- `carry`: 29 of 276 leaves (45 MiB of 602) are read back.
- `rollout`: a step from the packed-and-unpacked state is bit-identical to
  the plain step at all 60 steps. Over 12 h `advance` still differs from the
  plain loop (separate compilations round differently) by 0.7 % of the 12 h
  change in T, 5 % in q, 27-51 % in the cloud tracers. Plain jcm started from
  a temperature changed by float32 rounding drifts by the same amounts, so
  the test compares against that and not a fixed tolerance.
- `forecast`: z500 rms 5.8 / 10.1 / 17.8 m and t850 rms 0.57 / 1.28 / 1.58 K
  at 0 / 24 / 48 h.
- `gradient`, 6 h, along the forecast's own 6 h change:

| family | gradient | difference (eps 0.1 / 0.03) |
|---|---|---|
| all | -21.72 | -22.01 / -22.23 |
| vorticity | +5.54 | +5.30 / +5.28 |
| divergence | +0.438 | +0.438 / +0.472 |
| air_temperature | -27.70 | -27.70 / -27.81 |
| log_surface_pressure | -0.135 | -0.171 / -0.127 |
| hybrid_specific_humidity | +0.143 | +0.127 / +0.120 |

H100, same test (before the radiation cut): passes in every family; 183 s for
the first call including compilation, then 8.9 s per 6 h forward and backward;
peak 17.3 GiB. A 5-day 4D-Var iteration takes about 3 minutes.

### First 5-day 4D-Var

IC 2025-12-01T00 (background: a 48 h forecast from ERA5), surface pressure
obs only, 20 epochs at learn_rate 1e-3, `log_surface_pressure` scale 30, no
balance penalty; 66 min on an H100. The cost fell from 611,756 to 384,415
(epoch 18, the one kept). Global rms against ERA5, background -> analysis:

| | 0 h | 24 h | 48 h | 72 h | 120 h |
|---|---|---|---|---|---|
| z500 (m) | 17.7 -> 21.6 | 26.4 -> 24.3 | 35.8 -> 27.8 | 44.8 -> 30.9 | 64.3 -> 42.2 |
| t850 (K) | 1.82 -> 1.81 | 2.15 -> 2.00 | 2.37 -> 2.12 | 2.79 -> 2.35 | 3.40 -> 2.59 |
| u250 (m/s) | 4.5 -> 4.9 | 6.4 -> 6.4 | 8.2 -> 7.3 | 9.8 -> 7.5 | 13.0 -> 9.9 |

One case. The first 12 h are worse than the background: the increment is
unbalanced (z changes by ~15 m rms at every level, nearly half of its
variance beyond zonal wavenumber 20, while T changes by ~0.1 K).

`jc_z_weight` is meant to control that, as in the NeuralGCM runs. It penalizes
the change over the first solver step, so `config_test_jcm.yml` sets
`jcm_step_hours: 1` (default 6). z is on the 13 pressure levels that
`decode_state` derives from the layers: on the terrain-following layers z
hardly responds to ps near the ground.

Same case and settings with the 1 h step and `jc_z_weight: 20` (20 epochs, 59
min on a GH200), global z500 rms, background -> analysis: 17.8 -> 17.7 m at
0 h, 21.9 -> 21.5 at 12 h, 26.5 -> 24.2 at 24 h, 35.9 -> 27.8 at 48 h and
64.7 -> 42.2 at 120 h, so the early damage is gone. u250 at 0 h is still worse
(4.55 -> 4.83 m/s). The state scales are not settled: `log_surface_pressure` 30
was a first guess to stop the cost from diverging at learn_rate 1e-3 with
`jc_ps_weight: 32`.

### 4-day window with radiosondes: learning rate (2026-12-31, prototype)

Settings of `configs/config_test_jcm_4d_raobs.yml`: surface pressure and
radiosondes, 30-min model step, `jc_z_weight: 20` over the first hour, 50
iterations, state scales ps 30 and temperature 0.2, `jcm_radiation_h2o_hold:
1.0e-8`. Run on a GH200 (about 47 min) with an experimental dinosaur
(branch `jcm-experimental` of github.com/jswhit/dinosaur at 72c9e20: the open
neuralgcm/dinosaur PRs 161, 163, 164, 166, 167 and 168 and one further commit;
point `DINOSAUR_ROOT` in `run_jcm.sh` at a checkout), not the released one. One case, window start 2015-01-01T00,
background a 48 h forecast from ERA5.

Global rms against ERA5. The learning rate is constant after the 10-iteration
warmup, or falls to a tenth by iteration 50 ("falling", `end_factor: 0.1`):

| | background | 1e-4 | 5e-4 | 1e-3 | 2e-3 | falling 1e-3 | falling 2e-3 |
|---|---|---|---|---|---|---|---|
| z500, 0 h (m) | 22.9 | 22.4 | 20.9 | 20.5 | 20.5 | 20.9 | 20.6 |
| z500, 48 h | 38.0 | 27.1 | 21.7 | 20.2 | 18.3 | 21.5 | 19.6 |
| z500, 96 h | 60.5 | 36.1 | 27.0 | 24.7 | 22.7 | 27.1 | 24.3 |
| u250, 0 h (m/s) | 4.94 | 5.02 | 4.98 | 5.08 | 5.43 | 5.03 | 5.29 |
| u250, 96 h | 11.9 | 8.3 | 6.8 | 6.5 | 6.2 | 6.8 | 6.4 |

Forecasts continued past the window (z500 in m, mean of 4 repeats; the last
column starts from ERA5 at day 4):

| day | background | 1e-3 | 2e-3 | falling 1e-3 | falling 2e-3 | ERA5 at day 4 |
|---|---|---|---|---|---|---|
| 5 | 79.1 | 33.0 | 29.9 | 34.2 | 32.0 | 12.3 |
| 7 | 86.6 | 54.7 | 52.0 | 55.8 | 55.5 | 30.4 |
| 10 | 95.3 | 79.5 | 79.7 | 85.7 | 79.1 | 58.3 |

- The config uses the falling 2e-3: its cost decreases steadily, where the
  constant rates from 1e-3 up jump between iterations. Constant 2e-3 scores
  2-3 m better on days 5 to 7.
- u250 at 0 h is worse than the background's in every run shown, and
  the surface pressure of the analysis still changes by 1.7 hPa rms in the
  second hour (background 0.4). The start of the window is not balanced yet.
- Runs do not repeat exactly on a GPU: backgrounds of identical runs differ by
  about 4 m rms in z500 at 96 h. Repeated forecasts from one analysis score
  within 0.5 m of each other to day 7, and within 1-2 m at days 9 and 10.
- SST and sea ice are ERA5's through the window and the forecast.
