# Weak-constraint 4D-Var: model-error corrections, cycled

With `weak_constraint` set, the long window is no longer one forecast from a
corrected initial state. Every `every_hours` the solver also controls a
**model-error correction** `η_k`: a latent increment added on one model step,
the same way the window-start increment `δx0` is added on the first step. The
corrections let the analysis follow the observations late in the window, where
a strong-constraint trajectory has drifted away because of model error.

Each correction is applied once, on one model step. It is not a model-error
forcing in the ECMWF sense (a tendency added at every step of a sub-window).
It is closer to the sub-window formulation of weak-constraint 4D-Var, where
each sub-window starts from a corrected state.

When cycling, the corrections are part of the state passed from one cycle to
the next. They are **handed off** (the next background already contains the
first correction) and **carried** (the next cycle's corrections start from
this cycle's corrections at the same valid times).

![Model-error corrections in cycling](figures/weak_constraint_cycling.png)

*Top: three cycles of a 96 h window, cycled every 24 h, with a correction
every 24 h. Bottom: one variable along cycle 0's window (schematic). Drawn by
`docs/figures/plot_weak_constraint.py`.*

## Config

```yaml
weak_constraint:
  every_hours: 24          # one correction every 24 h: at 24, 48 and 72 h of a 96 h window
  learn_rate_factor: 0.75  # corrections' learning rate = learn_rate x this (default 1)
  weight_decay: 1.0e-3     # the corrections' AdamW weight decay (default: weight_decay)
```

Leave `weak_constraint` out for strong constraint. Nothing else changes when
it is unset.

## Where the corrections sit

Read this with the top panel of the figure. Each bar is one 96 h window and
its ticks are the 6 h model steps. The blue arrow on the first step is the
window-start increment `δx0`; the orange arrows are the corrections `η1`,
`η2`, `η3`.

- **When.** With `every_hours: 24` the corrections are at 24, 48 and 72 h.
  There is none at 96 h: no observation in the window comes after it.
- **On which step.** Each correction is added on the step that ends at its
  hour: `η1` on the 18–24 h step. That is why the orange arrows end on the 24,
  48 and 72 h ticks, and why the state at 24 h already includes `η1`.
- **What it is.** A latent increment with the same shape as `δx0`, optimized
  together with it. The corrections have their own learning rate and weight
  decay; the weight decay is their only penalty, as it is for `δx0` without
  `jb_samples`. With `control_variables`, a correction changes only the
  controlled columns, as `δx0` does.

Allowed settings: `every_hours` must be a multiple of the model step and at
least two steps, so that no correction lands on the first step with `δx0`.
Backends with `increment_at_start` (the latent is the state) are not
supported.

## Cycling: hand-off and carry

**Hand-off.** The next cycle's background is this cycle's analysis advanced
to `+dt_init` **with** the corrections on the way. With
`every_hours == dt_init`, the correction at `dt_init` lands
on the step arriving at the new window start. The new background therefore
contains `η1`, so it is not lost between cycles (green in the figure).

**Carry.** The new cycle's corrections start from the previous cycle's
corrections at the same valid time. Correction `k` takes the previous cycle's
value at window hour `hours[k] + dt_init`, linearly interpolated between the
previous corrections, with zero at hour 0 and zero one spacing past the last
correction. For `every_hours == dt_init` this is a plain shift: `η2 → η1`,
`η3 → η2`, and the new last correction starts at zero (orange). The optimizer
then refines them like any other first guess. They are not held to their
first guess (there is no `Jq` prior term).

The first cycle of a run starts with all corrections at zero.

**Background.** The background trajectory is the one the minimization starts
from: the new background state advanced through the window with the carried
corrections and no `δx0`. The saved `control_forecast`, the saved O-B and
background `used` flags, and the `frozen_qc` decisions all come from it.

## Outputs

Per cycle, next to the usual files:

| file | contents |
|---|---|
| `<date>_wc_correction_<window>h<suffix>_<N>it.pt` | `hours`, `steps`, `corrections` (latent_scale'd, as optimized), `latent_scale` |
| `<date>_wcend_inputs_<window>h<suffix>_<N>it.pkl` | the analysis at the window end, advanced through the window **with** the corrections |

`optimal_inputs` is still the analysis at `+dt_verif`. Forecasts meant to
start from the end of the window must start from `wcend_inputs`: advancing
`optimal_inputs` without the corrections drops them.
The driver's own long forecast (`dt_forecast`, `n_forecast`) starts from the
analysis at `+dt_verif` and takes the corrections on their steps, then runs
free after the last one.
`save_trajectory_diagnostics` advances the analysis with the corrections, so
the saved analysis H(x) is the one the cost function saw.

## Restarts

On `restart`, the driver reads the restart cycle's `wc_correction` file and
advances the saved analysis to the next cycle with the corrections, as
in-process cycling does. The next cycle then carries those corrections, so a
run restarted from cycle `k` matches one that ran through it. A restart with
`weak_constraint` set and no `wc_correction` file for that cycle is an error.
