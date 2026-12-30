# Capabilities

What `main` keeps (rule 8 in `CLAUDE.md`). `configs/candidate.yml` is the
configuration we stand behind (`docs/candidate.md`); this file lists that and
everything else the team chose to keep. What is not here and not used by an
active experiment can be pruned. Review it every quarter.

- **candidate**: the candidate uses it.
- **kept**: not in the candidate; the team keeps it and its tests pass.
- **review**: decide at the next review whether to keep it.

Owner: who answers questions and fixes it when it breaks. The names are a
first guess from the commit history, to be confirmed.

## Forecast models (`model_backend`)

| Backend | Status | Tests beyond config checks | Owner |
|---|---|---|---|
| `aifs`, 37-level T1 family (`aifs3` env) | candidate | GPU golden | Jeff Whitaker, Sergey Frolov |
| `aifs`, AIFS-single 2.0 / 1.1 and 1-degree checkpoints | kept | none | Jeff Whitaker |
| `ace2` | kept | CI end-to-end run (`ace2-mini`) with golden | Jeff Whitaker |
| `ngcm`, `neuralgcm` | kept | the JAX bridge's gradient | Jeff Whitaker |
| `graphcast` | review | the JAX bridge's gradient | Jeff Whitaker |
| `aurora` | review | none | Jeff Whitaker |
| `fcn3` | review | none | Jeff Whitaker |
| `sfno` | review | none | Jeff Whitaker |

## Observations (`exp.observations`)

| Type | Status | Backends | Owner |
|---|---|---|---|
| `psobs` (parquet) | candidate | all | Bo Huang |
| `raobs` | candidate | all but `fcn3`, `sfno` | Bo Huang |
| `atms`, `iasi` radiances | candidate | `aifs` | Sergey Frolov |
| `amsua` radiances | candidate (held out, scored only) | `aifs` | Sergey Frolov |
| radiance bias correction, `varbc` | candidate | `aifs` | Sergey Frolov |
| radiance bias tables, `scene_bc` and `extra_bc` | review: `varbc` replaces them | `aifs` | Sergey Frolov |
| `aircraft` | kept: a month's scores are the next step | as `raobs` | Bo Huang |
| aircraft temperature bias correction | kept | as `raobs` | Bo Huang |

## Solver options

| Option | Status | Owner |
|---|---|---|
| observation-density weights, `obs_density_box_deg` | candidate | Jeff Whitaker |
| surface-pressure tendency penalty, `jc_ps_weight` | candidate | Jeff Whitaker |
| hydrostatic reset, `hydrostatic_rebuild_z` and `reset_sp_from_z` | candidate | Jeff Whitaker |
| weak constraint, `weak_constraint` | kept: mixed skill so far | Sergey Frolov |
| first-step geopotential penalty, `jc_z_weight` | kept: NeuralGCM needs it | Jeff Whitaker |
| static-ensemble background term, `jb_samples` | review: `ace2` only | Jeff Whitaker |
| dry-mass fixer, `dry_mass_fixer` | review: `aifs` only | Jeff Whitaker |

## Tools

| Tool | Status | Owner |
|---|---|---|
| ACE2 training (`backends/ace2/`, `slurm/run_ace2_train_*`) | kept | Jeff Whitaker |
| scoring and comparison (`diagnostics/score_cycling.py`, `compare_scores.py`) | candidate | Jeff Whitaker, Sergey Frolov |
| running on ALCF Polaris (`docs/running_at_alcf.md`) | review | Jeff Whitaker |
