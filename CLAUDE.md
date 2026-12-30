# CLAUDE.md

Guidance for Claude Code in this repository. This file is loaded every
session, so it holds only what every task needs plus an index of task
documents; detailed history and findings live in those documents -- read the
relevant one before working on that area.

## What this repository is

`lw4dvar-torch`: a long-window 4D-Var data-assimilation solver for surface
pressure observations, with a latent-space control variable, running on
interchangeable ML forecast-model backends selected by `exp.model_backend`
in the config: `aifs` (AIFS-single 2.0 / 1.1), `fcn3` (FourCastNet3),
`aurora` (Aurora v1.5), `ace2` (ACE2-ERA5), `sfno` (SFNO-73ch-small),
`ngcm` (ngcm-train's JAX NeuralGCM-style model), `neuralgcm` (official
NeuralGCM checkpoints) and `graphcast` (GraphCast_small), all via the
torch/JAX bridge `backends/jax_bridge.py`. Shared driver/solver:
`src/long_window_4dvar.py`, `src/long_window_4dvar_utils.py`; backend interface:
`src/forecast_model.py`; backends: `backends/<name>/`; all config keys are
documented in `configs/config.yml.template`. Env/checkpoint requirement
files and spec dumps live under `envs/`; task documents under `docs/`;
SLURM/PBS job scripts under `slurm/`. `src/` modules are run with the repo
root as cwd (`python src/long_window_4dvar.py config.yml`) -- Python puts
`src/` on `sys.path[0]`, so they import each other flatly
(`import long_window_4dvar_utils`); `backends/<name>/` is NOT under `src/`
-- `_ensure_backend_on_path` (`src/long_window_4dvar_utils.py`) adds it to
`sys.path` separately, one backend at a time, so a process never needs
another backend's dependencies.

## Rules that apply to every task

- **One conda env per backend, never merged** -- run each backend in its
  own env with its own launcher: `aifs2`/`aifs1` (`slurm/run_aifs.sh`), `aifs3`
  (`slurm/run_aifs3.sh`; AIFS checkpoints on the multi-dataset anemoi API, e.g.
  the 1-degree `aifs2-1deg-ic1` -> `AIFS3Model`), `fcstnet3`
  (`slurm/run_fcn3.sh`; also runs `sfno` via `slurm/run_sfno.sh`), `aurora` (`slurm/run_aurora.sh`),
  `ace2` (`slurm/run_ace2.sh`), `ngcm-torch` (`slurm/run_ngcm.sh`; a venv on the
  ngcm-sl env adding torch), `graphcast-torch` (`slurm/run_graphcast.sh`; the
  same plus graphcast), all
  under `/scratch4/BMC/gsienkf/whitaker/conda/envs/`; `ace2-rocm` is the
  `ace2` env with ROCm torch, for ACE2 training on Ursa's AMD `u1-mi300x`
  nodes (`slurm/run_ace2_train_mi300x.sh`; see `docs/ace2-training.md`); `ace2ic` is a
  login-node-only env for ACE2 IC/verification fetching. Backend modules are
  imported lazily so a process never needs another backend's dependencies.
  Exception: `aifs2-1.0deg-v1.0` (a user-trained checkpoint, still
  `model_backend: aifs`) needs its own env (`lwaifs2`, `slurm/run_aifs2-1.0deg-
  v1.0.sh`) because of a dependency pin gap in the shared `aifs2` env that
  this account can't fix in place (not group-writable) -- see
  `integrate_aifs2-1deg-v1.0_backend.md`. The conda env is really keyed by
  *checkpoint*, not strictly by *backend*, whenever two checkpoints of the
  same backend need genuinely different pins.
- **Compute (GPU) nodes have no internet.** Every IC, verification file,
  checkpoint and forcing file must be prefetched from a login node first
  (`backends/<name>/*_prefetch_*.py`, `backends/ace2/ace2_ic.py`).
- **Clone/checkout recipe is in README.md ("Getting the code")**: clone with
  `GIT_LFS_SKIP_SMUDGE=1 git clone --recursive`, then `git lfs pull` in the
  AIFS/FCN3 submodules and `backends/ace2/ace2_prefetch_checkpoint.py YEAR ...`
  for ACE2 -- the ACE2-ERA5 submodule is kept pointer-only (its HF repo is
  ~75 GB of LFS content).
- **Give every concurrent run its own `exp_name`** -- runs sharing one write
  identically named files into the same output directory and overwrite each
  other's trajectories (this happened; see the backends doc).
- **Area-weight grid statistics with `model.area_weights`**
  (`forecast_model.area_weights_from_lats`), not cos(lat) -- cos(lat) is
  wrong on AIFS's reduced grid.
- One-off diagnostic/probe scripts and configs are left untracked by
  convention; commit only maintained code and tools.

## How we merge code

CI checks the math; people judge the science. Background: issue #20.

1. **One gate.** `make check` must pass before a PR (CPU only, a few seconds;
   CI runs the same target). Setup and scope are in `tests/README.md`. Never
   skip or loosen a test to get it green.
2. **Small PRs off `main`.** One idea per PR; about 400 lines is a target, not
   a limit. Carve a big branch into a sequence of PRs, never merge it whole.
3. **Agents open, people merge.** An agent never pushes to `main`, and never
   approves or merges a PR.
4. **No hidden science.** A default that changes results is explicit. Defaults
   live in `src/resolved_config.py`: add every new key's there. A PR that
   changes one regenerates `tests/data/golden/resolved_defaults.yml`, shows the
   output of `make config-diff CONFIG=<config>` and says why.
5. **Planted bugs.** A change to an operator, a hand-written backward or a
   model shows that its test catches a deliberately broken version
   (`tests/math/`; see `tests/README.md`).
6. **Provenance.** A PR that claims a result shows the headline number with its
   commit, config, run and baseline. Intermediate results stay in the private
   experiments repo.
7. **Predict first.** Before submitting a job of more than 3 GPU-hours, write
   the expected numbers and the cost in the experiment's README.
8. **No side-feature bloat.** `main` holds what the candidate config or an
   active experiment uses, or what the team chose to keep. The candidate is
   `configs/candidate.yml` (`docs/candidate.md`); the list is
   `CAPABILITIES.md`. A PR that adds a feature adds its row there. Ask before
   removing anything on this ground.

## Task documents

| Document | Read it when working on |
|---|---|
| `docs/running_at_alcf.md` | running on ALCF Polaris (PBS): building envs there, `slurm/run_ace2_polaris.sh`, A100 memory limits, Eagle data paths |
| `docs/ace2-training.md` | training our own ACE2 checkpoint: building the training dataset from public ARCO-ERA5 (`backends/ace2/ace2_dataset.py`, `slurm/run_ace2_dataset_polaris.sh`), CO2, normalization stats, training configs and `slurm/run_ace2_train_polaris.sh` (fme, the checkpointing workaround `fme_train.py`), adding vertical layers for radiances |
| `docs/integrate_multiple_backends.md` | anything backend-specific: adding or modifying a backend, backend dispatch, conda envs, checkpoints/submodules, IC/verification fetching, known backend bugs and pitfalls, validation and tuning results (learning rates, window lengths, checkpointing, `torch.compile`), the balance penalty (`jc_ps_weight`), obs-density weighted Jo (`obs_density_box_deg`), area weights, the z500 diagnostics, the AIFS dry-air mass fixer (`dry_mass_fixer`), the 37-level T1-TEND2Z checkpoint and the hydrostatic analysis reset (`hydrostatic_rebuild_z`, `reset_sp_from_z`)|
| `docs/integrate_multiple_parquetobs.md` | the ps-obs parquet reader (`src/psobs_parquet.py`), the radiosonde (raobs) parquet reader (`src/raobs_parquet.py`), the aircraft reader for the separate acft_profiles archive (`src/aircraft_parquet.py`; GDASApp aircraft.yaml.j2 QC/errors as config keys `error_std`/`error_inflation`/`bg_check`/`wind_gross_check`) and its per-tail temperature VarBC switch (`src/aircraft_bias.py`, `observations.aircraft.bias_correction`, JEDI UFO/GDASApp style), their shared `src/prepbufr_parquet_common.py`, `get_psobs`/`get_raobs`/`get_aircraft`, the `exp.observations.psobs.*`/`.raobs.*`/`.aircraft.*` config schema (or adding a new observation type under `exp.observations`), the mini-ACE2 CI fixture's synthetic obs, or the `pyarrow` dependency -- a current-state summary (obs error, QC, drift time/position, vertical interpolation, raobs/aircraft Jo density weighting), not a changelog; also the aircraft validation status and remaining work (cross-type Jo balance, VarBC validation, error inflations, deferred thinning) |
| `docs/integrate_multiple_parquetobs_history.md` | the "why" behind the doc above -- every Copilot/maintainer review response, every GSI-matching mechanism tried and later superseded by a JEDI-consistent one, and the investigations that confirmed or disproved a specific review concern. Read the short doc above first; come here only when you need the history behind a specific design choice |
| `docs/radiances.md` | satellite radiances (ATMS, AMSU-A, IASI) through radianced's two-head decoders: `src/radiance_obs.py` (reader, QC, error model, cost term, diagnostics), the copied operator `src/obs_radiance_operator.py` / `src/scene_bc.py` (change them in radianced, never here), the `exp.observations.atms|amsua|iasi` keys, the emissivity control, the radianced release the decoders come from, and the experiments behind the recommended settings |
| `docs/structure_reorg.md` | where a file should live in this repo (`src/`/`configs/`/`envs/`/`docs/`/`slurm/` vs `backends/`/`diagnostics/`/`tests/`), why `_ensure_backend_on_path`/`diagnostics/*.py`/backend probe scripts compute two different "root" paths, or anything that looks like a stale reference to a file that used to live at the repo root |
| `docs/candidate.md` | the candidate config (`configs/candidate.yml`): what it is and why, its baseline scores, running an experiment against it, changing it |
| `docs/golden_t1tend2z.md` | the GPU golden test on T1-TEND2Z (`tests/gpu/`, `slurm/run_golden_aifs_t1tend2z.sh`): running `check`/`regen` on an H100, GH200 or MI300X (which has its own golden files), its tolerance, the 2025 stand-in zarrs and obs archive, and the December 2025 reference run (`diagnostics/score_cycling.py`) that science PRs report against |
| `docs/integrate_jax_backend.md` | the torch/JAX bridge (`backends/jax_bridge.py`), the `ngcm`, `neuralgcm` and `graphcast` backends, the `ngcm-torch` and `graphcast-torch` envs, `backends/hybrid_levels.py` |

Add new task documents (e.g. `adding_new_observations.md`) to this table,
with one line saying when to read them.
