"""
Originator: Greg Hakim
            University of Washington
            January 2025
            rev. December 2025
            4dvar test code: April 2026

Jeff Whitaker modified to assimilate real surface pressure obs June-August 2026

Merged (September 2026) from two independent single-backend ports of this
same long-window 4D-Var solver: `long-window-4dvar-aifsv2` (NeuralGCM/JAX ->
AIFS-single-2.0/PyTorch, August 2026) and `long-window-4dvar-fcstnetv3`
(AIFS-single-2.0/PyTorch -> FourCastNet3/PyTorch, September 2026), then
extended with a third backend, Microsoft Aurora (AuroraV1p5, also September
2026). A single top-level `exp['model_backend']` config key ('aifs', 'fcn3',
or 'aurora') now selects the forecast model at runtime;
`backends/aifs/`/`backends/fcn3/`/`backends/aurora/` hold each backend's
model/grid/IC-fetching modules, imported LAZILY (inside the function that
needs them, never at this module's top level) so that a process running
with only one backend's conda env active (`aifs2` vs `fcstnet3` vs `aurora`
-- see integrate_multiple_backends.md; the three envs are not co-installed) never needs the
other backends' dependencies importable at all.

All three backends implement `forecast_model.LatentForecastModel` with no
interface violations (see forecast_model.py) and share almost all of this
file unchanged -- `get_psobs`, `get_surface_pressure`, `preduce`,
`_interp_decoded`, `save_trajectory_diagnostics`, `save_xr_trajectory`,
`save_inputs_pkl`/`_nc`, `make_forecasts` are all backend-agnostic, built
entirely on `model.advance`/`model.decode_state`/`model.n_points`/
`model.lats`/`model.lons`/`model._levels_by_base`/`model._single_by_base`/
`model.wrap_state`, which all three backends implement with the same
names/shapes. The control variable in all three is a one-time LATENT-space
increment injected as a forcing at the first rollout step (see
`compute_loss_4dvar`'s docstring) -- never a physical-space perturbation --
so `compute_optimal` always returns a state dated `window_start +
dt_verif`, never `window_start` itself, for any backend.

Where the three backends genuinely differ, and how this file handles it:

  - **Packed-state tensor layout.** AIFS and Aurora both pack
    `(1, multi_step, n_points, n_vars)` (`n_vars` trailing --
    `model.state_layout == 'channels_last'`; Aurora's `multi_step` is 2
    lagged time levels, same convention as AIFS, just a different
    `n_points`/`n_vars` count). FCN3 packs `(1, n_vars, H, W)` (`n_vars` at
    dim 1 -- `model.state_layout == 'channels_first'`, since FCN3 has no
    history to pack, `n_history == 0` is hard-enforced by the checkpoint).
    Anywhere this file needs to broadcast a per-variable-column mask
    against the packed state directly (`control_variables`, via
    `_resolve_control_mask` / `_apply_control_mask`), it branches on
    `model.state_layout` rather than assuming any one packing.
  - **Grid regularity.** AIFS's grid is the N320 reduced Gaussian grid
    (640 rows of 18..1280 points), interpolated by default via row-wise
    bilinear (`aifs_grid.ReducedGaussianBilinearInterpolator`), or the
    k-d-tree/inverse-distance scheme (`aifs_grid.GridInterpolator`,
    `grid_interp: 'kdtree'`). FCN3's and Aurora's
    grids are both regular 0.25 deg equiangular lat/lon grids (FCN3:
    721x1440, including both poles; Aurora: 720x1440, `Batch.crop()` drops
    the South Pole row), so both additionally support an exact,
    ~50x-faster closed-form bilinear interpolator
    (`fcn3_grid.BilinearGridInterpolator`, the default for either, selected
    via the `grid_interp` config key -- Aurora deliberately reuses FCN3's
    grid module rather than duplicating it, see `get_grid_interpolator`).
  - **`ps_operator`.** `'logpinterp'` (pressure-level geopotential search,
    needing only 'z') works identically for all three and is the default.
    `'ps'` (native surface-pressure + t700/q700 station-pressure reduction)
    is currently AIFS-only in practice: FCN3 has no native surface-pressure
    ('sp') decode_state field at all, so `load_config` raises up front if
    `ps_operator: 'ps'` is set under `model_backend: 'fcn3'`. Aurora DOES
    have a native 'sp' field (unlike FCN3) and this path may work for it in
    principle, but it has only ever been exercised for AIFS -- `load_config`
    raises for `model_backend: 'aurora'` too, until it's actually been
    tested, rather than silently claim support that hasn't been verified.
    `'ps_native'` (ACE2 only) is `'ps'` with the lowest NATIVE model
    level's t/q/pressure in place of t/q interpolated to 700 hPa --
    `load_config` raises for any other backend.
  - **`reset_skt_ocean`.** Supported for AIFS and Aurora (both have
    `skt`/`lsm` decode_state fields -- Aurora's `lsm` was added to its
    packed state specifically to support this). FCN3 has no equivalent at
    all (no sea-surface-temperature-like prognostic channel, and its
    land-sea mask is a static preprocessor input, not something
    `resolve_columns` can find); `load_config` raises if this is set at all
    under `model_backend: 'fcn3'`.
  - **FCN3's stochastic noise.** FCN3 is a stochastic/ensemble model run
    deterministically by design: a fixed noise realization must be
    RE-PRIMED (reset) before every independent rollout a later comparison
    depends on being evaluated consistently -- most importantly, once per
    epoch inside `compute_optimal`'s AdamW loop (confirmed necessary, not
    just tidy, by the FCN3 model-backend smoke test: without it, every
    epoch sees a different, uncorrelated noise draw and AdamW chases a
    moving target instead of optimizing a well-defined loss surface).
    Neither AIFS nor Aurora has any stochastic input; both models'
    `_prime_noise()` is a no-op, so every `model._prime_noise()` call site
    in this file (three: before `ref_state1`, the top of each AdamW epoch,
    before the final analysis materialization) needs no backend
    conditional at all. **Not every forward-pass call site re-primes** --
    only ones that directly affect optimization well-definedness or the
    reported "best" state. Diagnostic/forecast call sites
    (`compute_ps_observation_hx`, `make_forecasts`, the driver's z500
    before/after check) do not, and (for FCN3) their exact run-to-run
    noise reproducibility has not been separately audited.
  - **Aurora's fp16-vs-bf16 autocast.** Aurora's `AuroraV1p5` runs its
    encoder/backbone/decoder under `torch.autocast`; its own default dtype
    (`float16`) was confirmed (2026-09-18) to produce a NaN gradient w.r.t.
    `latent_increment` when backpropagating through a 16+ step chained
    rollout, deterministically, from the all-zero initial increment --
    `backends/aurora/aurora_model.py` now defaults to `bfloat16` instead
    (see integrate_multiple_backends.md "Aurora 16-step divergence: root cause and fix"). Purely
    an internal Aurora backend concern, invisible to this file, EXCEPT that
    this file's own `torch.isfinite(loss)` check (before `.backward()`) is
    not sufficient to catch this failure mode by itself -- a finite loss
    does not guarantee a finite gradient, since a corrupted increment's
    downstream obs terms get correctly QC-rejected as non-finite rather
    than producing a NaN loss. `compute_optimal` also checks
    `torch.isfinite(increment.grad)` right after `.backward()`, for any
    backend, as a defense-in-depth backstop.

Observations may be sampled finer than the model's 6h rollout step via a
per-window `dt_obs` config key (hours, default `dt_verif`; must divide both
`dt_verif` and the fixed 6h timestep) -- entirely backend-agnostic (works
purely through `model.advance`/`model.decode_state`).
"""

import copy
import importlib
import json
import logging
import math
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from functools import partial

import numpy as np
import torch
import xarray
import yaml

import radiance_bias
import radiance_obs

GRAV = 9.80665  # m/s^2
RD = 287.05  # J/(kg K), dry air gas constant
RV = 461.5  # J/(kg K), water vapor gas constant
FV = RV / RD - 1.0

# This module lives in src/ (a sibling of backends/, not backends/'s parent)
# -- one dirname more than its own directory to reach the repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_backend_on_path(backend):
    """Add `backends/<backend>/` to sys.path so that module's flat
    `import forecast_model` / `import {aifs,fcn3,aurora}_grid` / etc.
    resolve -- idempotent, and never touches any OTHER backend's
    directory, so a process that only ever calls one backend's branch
    never needs the other backends' dependencies importable. Also keeps
    the repo root itself on sys.path: running as
    `python src/long_window_4dvar.py` only puts `src/` on sys.path[0],
    but ngcm/neuralgcm/graphcast do `from backends import jax_bridge`
    (repo-root-relative -- `backends` has no `__init__.py`, so it's
    imported as a namespace package)."""
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    d = os.path.join(_REPO_ROOT, 'backends', backend)
    if d not in sys.path:
        sys.path.insert(0, d)


# decode_state produces both a base-name key and a NeuralGCM/AIFS-style alias
# for a few families (see {AIFS,FCN3,Aurora}Model.decode_state).
# `loss_variables` is given in base names; the forward operator reads the
# aliases -- so a time-interpolated field must be stored under both. 'sp' is
# AIFS/Aurora-only (FCN3 has no native surface-pressure channel) but
# harmless to list unconditionally here -- it's simply never populated in
# FCN3's decode_state output.
_DECODE_ALIASES = {
    "z": ["geopotential"],
    "t": ["temperature"],
    "q": ["specific_humidity"],
    "sp": ["surface_pressure"],
}

# decode_state keys each `ps_operator`'s H(x) reads. 'z' (geopotential) is
# ALWAYS added on top of these (see _resolve_loss_interp_specs) because the
# shared QC/setup in _compute_ps_observation_diagnostics_at_time reads it
# unconditionally (`.device`, and the `interpolation_failed` finiteness
# check on the obs-space geopotential) -- so 'ps', whose operator only needs
# t/q/sp, is not listed with 'z' here. 'ps' is only exercised for AIFS in
# practice -- FCN3 has no native surface-pressure channel at all, so
# load_config() rejects `model_backend: 'fcn3'` + `ps_operator: 'ps'` up
# front; Aurora DOES have a native 'sp' field but this path hasn't been
# tested for it yet, so load_config() rejects
# `model_backend: 'aurora'` + `ps_operator: 'ps'` too, for now.
# 'ps_native' (ACE2 only) reads the lowest NATIVE model level's t/q/pressure
# ('t_lowest'/'q_lowest'/'p_lowest', which only ACE2Model.decode_state
# supplies) instead of t/q on the 700 hPa pressure level.
# autocast_dtype config values (canonical names) and which each backend
# accepts; backends not listed run in fp32 only.
_AUTOCAST_NAMES = {'bfloat16': 'bfloat16', 'bf16': 'bfloat16', 'float16': 'float16', 'fp16': 'float16',
                   'float32': 'float32', 'fp32': 'float32'}
_AUTOCAST_ALLOWED = {'aifs': {'bfloat16', 'float16'}, 'aurora': {'bfloat16', 'float16'},
                     'sfno': {'bfloat16', 'float32'}}
_AUTOCAST_DEFAULT = {'aifs': 'bfloat16', 'aurora': 'bfloat16', 'sfno': 'float32'}


def _autocast_torch_dtype(exp, backend):
    """The configured (or backend-default) autocast dtype as a torch.dtype;
    None means no autocast (fp32)."""
    name = exp.get('autocast_dtype') or _AUTOCAST_DEFAULT[backend]
    return None if name == 'float32' else getattr(torch, name)


_PS_OPERATOR_REQUIRES = {
    "logpinterp": {"z"},
    "ps": {"t", "q", "sp"},
    "ps_native": {"t_lowest", "q_lowest", "p_lowest", "sp"},
}

PSOBS_QC_FLAG_MASKS = np.array([1, 2, 4, 8], dtype=np.int16)
PSOBS_QC_FLAG_MEANINGS = (
    'invalid_or_padded model_interpolation_failed '
    'orography_difference background_gross_check'
)


# ---------------------------------------------------------------------------
# logging / dates / config
# ---------------------------------------------------------------------------

def get_logger():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.addFilter(lambda record: True)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def add_hours(date_str, nhours):
    from datetime import timedelta
    date_format = '%Y-%m-%dT%H'
    date_obj = datetime.strptime(date_str, date_format)
    new_date_obj = date_obj + timedelta(hours=nhours)
    return new_date_obj.strftime(date_format)


def get_YYYYMMDDHH(date_str, date_format_in='%Y-%m-%dT%H', date_format_out='%Y%m%d%H'):
    date_obj = datetime.strptime(date_str, date_format_in)
    return date_obj.strftime(date_format_out)


def _to_utc_datetime(date_str, backend, date_format='%Y-%m-%dT%H'):
    """Parse a config date string to a `datetime`. FCN3 REQUIRES a tz-aware
    UTC datetime (its zenith-angle forcing subtracts a tz-aware epoch
    internally -- see fcn3_model.py) -- a naive datetime only fails much
    later, inside the model's forward pass. AIFS/anemoi has never been
    shown to need (or to break on) tz-awareness either way; rather than
    assume a tz-aware datetime is a safe superset for AIFS's code path too
    (unverified -- anemoi's dynamic-forcings computation is real,
    non-trivial date arithmetic this wasn't audited against), this stays
    backend-conditional: naive for 'aifs' (matches its own, validated,
    original behavior exactly), tz-aware UTC for 'fcn3' (required)."""
    dt = datetime.strptime(date_str, date_format)
    if backend in ('fcn3', 'sfno'):  # makani's zenith-angle input needs tz-aware UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# Nested `exp.observations.psobs.<key>` -> flat internal `exp[<value>]` key
# it's resolved into (see `_resolve_observations_config` and
# configs/config.yml.template). Grouping each observation type's path/QC/error
# settings under its own name -- rather than threading per-type prefixes
# across flat top-level `exp` keys -- is meant to scale to future
# observation types (radiosondes, aircraft, AMV, GPSRO, ...) without
# renaming anything already here: a new type gets its own
# `_<TYPE>_CONFIG_KEYS` table and `observations.<type>` block, following
# this same pattern, added to `_resolve_observations_config` below (see
# that function's docstring) -- `get_psobs` and everything downstream of it
# keep reading the same flat keys either way, so adding a type never
# touches the solver's obs-reading code itself.
_PSOBS_CONFIG_KEYS = {
    'path': 'obspath',
    'nobs_max': 'nobs_max',
    'prepbufr_classes': 'psobs_prepbufr_classes',
    'report_types': 'psobs_report_types',
    'quality_mark_max': 'psobs_quality_mark_max',
    'time_tolerance_hours': 'psobs_time_tolerance_hours',
    'use_source_error': 'psobs_use_source_error',
    'error_std_hpa': 'surface_pressure_error_std_hpa',
    'frozen_qc': 'psobs_frozen_qc',
}

# raobs (radiosonde profile) obs-variable name -> model packed-state base
# name. All of RAOBS_SUPPORTED_BACKENDS below share this 't'/'u'/'v'/'q'
# base-name convention (see get_model/decode_state for each backend).
RAOBS_VARIABLE_MODEL_BASE = {
    'temperature': 't',
    'u_component_of_wind': 'u',
    'v_component_of_wind': 'v',
    'specific_humidity': 'q',
}
# aifs/aurora/ace2 were validated with real runs against the parquet
# archive (see docs/integrate_multiple_parquetobs.md); ngcm/neuralgcm/
# graphcast were added on top of that -- all three expose the same
# 't'/'u'/'v'/'q' decode_state/pressure_levels base names (confirmed by
# inspecting ngcm_model.py's DERIVED, neuralgcm_model.py's DECODED, and
# graphcast_model.py's SHORT tables) and already get a generic k-NN/
# bilinear grid interpolator from get_grid_interpolator, same as every
# other backend here. fcn3/sfno are excluded -- never checked.
RAOBS_SUPPORTED_BACKENDS = ('aifs', 'aurora', 'ace2', 'ngcm', 'neuralgcm', 'graphcast')


def _interp_level_table(table, levels_hpa_base):
    """A `{pressure_hPa: value}` table interpolated in ln(p) between
    entries, held constant (nearest entry) beyond the table's own range --
    the convention every raobs per-level table uses (each `error_std`
    entry; q's own RH-percent table uses the same formula but at each
    observation's own real pressure, in raobs_parquet.py's
    `_interp_rh_percent_table`, since it needs per-archive-row data this
    function doesn't have access to). Returns a numpy array, one entry
    per `levels_hpa_base`."""
    tp = np.array(sorted(float(k) for k in table))
    tv = np.array([float(table[k]) for k in sorted(table, key=float)])
    lev = np.asarray(levels_hpa_base, dtype=float)
    return np.interp(np.log(lev), np.log(tp), tv)


# Default per-level raob t/u/v error_std (K, m/s) and q RH-error (percent):
# GSI's own real prepobs_errtable.global table, posted directly by jswhit
# (PR #29 review discussion, comment #6992427303) -- not a UFO test-
# fixture's own numbers (sonde_gfs_qc.yaml's table was checked against
# this and doesn't match exactly at every level, e.g. 900/100 hPa for T --
# this table is the authoritative source). u and v share one column --
# GSI's wind error is one vector quantity, not separate per component.
# The table's own columns, by pressure (hPa): T (K), RH/10
# (-> RAOBS_Q_ERROR_RH_PERCENT below, x10 for percent), ps (hPa, not used
# here -- that's for ADPSFC-type surface obs, not raobs t/u/v/q), uv (m/s).
# See docs/integrate_multiple_parquetobs.md.
_RAOBS_ERRTABLE_PRESSURES = (
    1000, 950, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350,
    300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 5,
)
_RAOBS_ERRTABLE_T = (
    1.2, 1.1, 1.0, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8,
    0.9, 1.2, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 1.5, 1.5,
)
_RAOBS_ERRTABLE_UV = (
    1.4, 1.5, 1.5, 1.5, 1.6, 1.6, 1.6, 1.7, 1.8, 1.9, 2.1, 2.3, 2.6, 2.8,
    3.0, 3.2, 3.2, 2.8, 2.5, 2.2, 2.0, 2.1, 2.2, 2.5, 3.0,
)
_RAOBS_ERRTABLE_RH_TENTHS_PERCENT = (
    1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.20, 1.30, 1.50,
    1.70, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
)
RAOBS_TUV_ERROR_STD = {
    't': dict(zip(_RAOBS_ERRTABLE_PRESSURES, _RAOBS_ERRTABLE_T)),
    'u': dict(zip(_RAOBS_ERRTABLE_PRESSURES, _RAOBS_ERRTABLE_UV)),
    'v': dict(zip(_RAOBS_ERRTABLE_PRESSURES, _RAOBS_ERRTABLE_UV)),
}
# GSI's real q-error mechanism, per jswhit's own comment: "specific
# humidity error computed using rh error * qsat (where qsat is saturation
# specific humidity computed from background)" -- RH_fraction * qsat, NOT
# a flat per-level kg/kg guess (the previous Desroziers-based
# RAOBS_Q_ERROR_G_KG) and NOT a fraction of the observed value (JEDI's
# sonde_gfs_qc.yaml's own ObsErrorModelStepwiseLinear+scale_factor_var
# scheme -- confirmed, by reading UFO's actual source, to multiply by
# ObsValue/specificHumidity, not qsat; the genuinely RH-based UFO function,
# ObsErrorModelHumidity, isn't wired into that reference config at all).
# Applied in raobs_parquet.py (not here), since it needs the archive's own
# per-level background_temperature_c (qsat at the level's pressure) -- see
# get_raobs/_profile_records's own docstrings.
RAOBS_Q_ERROR_RH_PERCENT = dict(zip(
    _RAOBS_ERRTABLE_PRESSURES, [v * 10. for v in _RAOBS_ERRTABLE_RH_TENTHS_PERCENT]
))
# Background check: reject (or, for t/u/v, inflate -- see
# _raobs_gross_check_threshold) |O-B| > threshold * qc_error, OR
# (if given) |O-B| > absolute, regardless of qc_error. The only default
# -- `observations.raobs.bg_check` is the only way to configure this,
# there is no separate scalar knob (an earlier version had
# tuv_bg_check/q_bg_check scalars, GSI's own flat 8.0 convinfo gross
# value for kx 120/220/221, as a fallback for variables bg_check didn't
# list; removed as redundant complexity once bg_check became the only
# mechanism anyone actually used). These are UFO's real sonde QC config
# values (sonde_gfs_qc.yaml, PR #29's review), not GSI's: GSI's gross
# check applies the SAME live, every-outer-loop re-evaluation to raobs
# as to ps (see compute_optimal's own frozen_qc comment), so there's no
# more a GSI precedent for THIS module's default to lean on GSI's
# numbers over UFO's richer per-variable-plus-absolute-limit form.
# q has no absolute limit in UFO's own config, so none is given here
# either. A variable not listed in a configured `bg_check` override
# keeps its DEFAULT dict below (not a per-field merge -- same convention
# as error_std/physical_bounds); a variable set to `null` disables the
# check entirely for it.
RAOBS_BG_CHECK = {
    't': {'threshold': 7.0, 'absolute': 9.0},
    'u': {'threshold': 6.0, 'absolute': 19.0},
    'v': {'threshold': 6.0, 'absolute': 19.0},
    'q': {'threshold': 8.0},
}

_RAOBS_CONFIG_KEYS = {
    'path': 'raobs_path',
    'variables': 'raobs_variables',
    'prepbufr_classes': 'raobs_prepbufr_classes',
    'time_tolerance_hours': 'raobs_time_tolerance_hours',
    'quality_mark_max': 'raobs_quality_mark_max',
    'pressure_match_tolerance_hpa': 'raobs_pressure_match_tolerance_hpa',
    'vertical_interpolation': 'raobs_vertical_interpolation',
    'height_min_m': 'raobs_height_min_m',
    'height_max_m': 'raobs_height_max_m',
    'below_station_tolerance_m': 'raobs_below_station_tolerance_m',
    'error_std': 'raobs_error_std',
    'use_drift_time': 'raobs_use_drift_time',
    'use_drift_position': 'raobs_use_drift_position',
    'bg_check': 'raobs_bg_check',
    'q_error_rh_percent': 'raobs_q_error_rh_percent',
    'humidity_min_pressure_hpa': 'raobs_humidity_min_pressure_hpa',
    'station_capacity': 'raobs_station_capacity',
    'physical_bounds': 'raobs_physical_bounds',
    'frozen_qc': 'raobs_frozen_qc',
    'obs_density_box_deg': 'raobs_obs_density_box_deg',
}

_RAOBS_BASE_LONG_NAME = {v: k for k, v in RAOBS_VARIABLE_MODEL_BASE.items()}
_RAOBS_BASE_UNITS = {'t': 'K', 'u': 'm s-1', 'v': 'm s-1', 'q': 'kg kg-1'}

# aircraft (AIRCAR/AIRCFT, the separate `acft_profiles` parquet archive --
# see src/aircraft_parquet.py). Same variable names, model base names and
# supported backends as raobs. QC and observation errors follow the
# operational GDASApp aircraft.yaml.j2 (read-time parts in
# aircraft_parquet.py; the background-dependent parts below, in the forward
# operator).
AIRCRAFT_SUPPORTED_BACKENDS = RAOBS_SUPPORTED_BACKENDS
# Background Checks (observations.aircraft.bg_check; defaults GDASApp's):
# reject |O-B| > min(absolute, threshold * f * error) (UFO
# BackgroundCheck.cc), f = quality_mark_factor where the PREPBUFR quality
# mark is in quality_marks, else 1. GDASApp: t 7 on the bias-corrected
# H(x), x0.7 (4.9) for QM 3; q 8, x0.7 (5.6) for QM 3/7; no absolute limit;
# winds use the WindsSPDBCheck gross check below instead. A configured
# variable replaces its whole default entry; null disables it.
AIRCRAFT_BG_CHECK = {
    't': {'threshold': 7.0, 'quality_marks': [3], 'quality_mark_factor': 0.7},
    'u': None,
    'v': None,
    'q': {'threshold': 8.0, 'quality_marks': [3, 7], 'quality_mark_factor': 0.7},
}
_AIRCRAFT_BG_CHECK_KEYS = {'threshold', 'absolute', 'quality_marks', 'quality_mark_factor'}
# GDASApp's wind gross check (observations.aircraft.wind_gross_check; null
# disables), Background Check with `function absolute threshold:
# ObsFunction/WindsSPDBCheck` (UFO WindsSPDBCheck.cc): for a wind ObsType
# listed in `cgross`, reject u where |u_o - u_b| > c * clamp(error,
# error_min, error_max) * |u_o - u_b| / |V_o - V_b| -- i.e. where the
# vector O-B exceeds c * clamp(error) and u's own O-B is not 0 -- and
# likewise v; c = cgross[type], x quality_mark_factor where the quality
# mark is in quality_marks (GDASApp: 4.2-5.25 for QM 3). Types not listed
# are not checked. Configured keys replace the default's (cgross as a whole).
AIRCRAFT_WIND_GROSS_CHECK = {
    'cgross': {230: 6.0, 231: 6.5, 232: 7.0, 233: 7.5, 234: 7.5, 235: 7.5},
    'error_min': 1.4,
    'error_max': 6.1,
    'quality_marks': [3],
    'quality_mark_factor': 0.7,
}
AIRCRAFT_DEFAULT_QUALITY_MARK_MAX = 3
# observations.aircraft.pressure_match_tolerance_hpa default ('exact' mode
# only) -- the same as raobs's own default.
AIRCRAFT_DEFAULT_PRESSURE_MATCH_TOLERANCE_HPA = 0.05
# observations.aircraft.below_surface (ON by default -- absent, true or {} =
# these values; false/null = off; default off for a backend without surface
# pressure, _BACKENDS_WITHOUT_SURFACE_PRESSURE): GDASApp's
# ObsErrorFactorPressureCheck (UFO ObsErrorFactorPressureCheck.cc, obs
# without a reported height) for points below the BACKGROUND surface
# pressure sp_b. UFO adds `inflation factor` x rlow to the error, rlow = how
# many model levels the point lies below the model surface, both positions
# taken in ln p on the model's full levels (grdcrd1, extrapolated from the
# lowest two levels below level 1). A pressure-level model has no
# terrain-following levels, so rlow is counted on GFS L127's: its lowest
# levels are pure sigma, 0.002553 apart in ln p (global_hyblev.l128.txt), so
#   rlow = max(ln(p_obs / sp_b), 0) / level_dlnp
# exactly as UFO gets it for any point below level 1. inflation_per_level is
# GDASApp's (t 8 K, u/v 4 m/s, q 8 kg/kg -- UFO adds q's factor in kg/kg to
# an absolute error, so any q below the surface is effectively dropped).
# max_depth_hpa (not in GDASApp; null = inflation only): additionally reject
# points with p_obs - sp_b > max_depth_hpa (qc_flag bit QC_BELOW_SURFACE).
# Resolved once per window from the background, like UFO's once-per-outer-
# loop filters; configured keys replace the default's (inflation_per_level
# per variable).
AIRCRAFT_BELOW_SURFACE = {
    'level_dlnp': 0.002553,
    'inflation_per_level': {'t': 8.0, 'u': 4.0, 'v': 4.0, 'q': 8.0},
    'max_depth_hpa': 10.0,
}

# observations.aircraft.density_control (default null = off): GSI-style
# density down-weighting (operational GSI global applies it to aircraft winds
# 230/231/233 only: read_prepbufr.f90's Hilbert-curve `denest`, convinfo
# ithin=20 / rmesh 100 km / pmesh 800 m / ptime 1 h, weight
# min(1, 2 / density) applied in setupw.f90). Here the density is a plain
# count: used obs of one variable are binned per (box_deg x box_deg lat-lon
# box, the model level each is compared at, obs slot -- or time_hours
# sub-bin of it), and an ob in a cell of n gets Jo weight min(1, cap / n):
# a crowded cell counts as at most `cap` obs, a sparse one is unchanged, and
# total aircraft weight DROPS (unlike obs_density_box_deg, which only
# redistributes it). Every ob keeps its own error, QC and VarBC tail.
# Applied to `variables` (each counted on its own used obs; t too, unlike
# GSI -- aircraft t is as crowded as the winds). Not in GDASApp or RDASApp.
AIRCRAFT_DENSITY_CONTROL = {
    'box_deg': 1.0,
    'cap': 2.0,
    'variables': ['t', 'u', 'v', 'q'],
    'time_hours': None,
}

_AIRCRAFT_CONFIG_KEYS = {
    'path': 'aircraft_path',
    'variables': 'aircraft_variables',
    'prepbufr_classes': 'aircraft_prepbufr_classes',
    'report_types': 'aircraft_report_types',
    'time_tolerance_hours': 'aircraft_time_tolerance_hours',
    'quality_mark_max': 'aircraft_quality_mark_max',
    'error_std': 'aircraft_error_std',
    'error_inflation': 'aircraft_error_inflation',
    'bg_check': 'aircraft_bg_check',
    'wind_gross_check': 'aircraft_wind_gross_check',
    'capacity': 'aircraft_capacity',
    'frozen_qc': 'aircraft_frozen_qc',
    'vertical_interpolation': 'aircraft_vertical_interpolation',
    'pressure_match_tolerance_hpa': 'aircraft_pressure_match_tolerance_hpa',
    'obs_density_box_deg': 'aircraft_obs_density_box_deg',
    'bias_correction': 'aircraft_bias_correction',
    'below_surface': 'aircraft_below_surface',
    'density_control': 'aircraft_density_control',
}


def _is_nonempty_path(value):
    """An archive path from the config: a non-blank string. A missing key,
    an explicit null (or a bare `path:`) and an empty string are not."""
    return isinstance(value, str) and value.strip() != ''


def _resolve_observations_config(exp):
    """Parse `exp['observations']` (the `psobs:`/`raobs:` blocks) into the
    flat `obspath`/`nobs_max`/`psobs_*`/`raobs_*`/`surface_pressure_error_std_hpa`
    keys `get_psobs`/`get_raobs` read -- see `_PSOBS_CONFIG_KEYS`/
    `_RAOBS_CONFIG_KEYS` above and configs/config.yml.template.

    `observations.psobs.path` is required (there is no top-level `obspath`
    fallback -- every observation type names its own archive path).
    `observations.raobs.path` is optional and defaults to psobs's resolved
    path, since both normally read the same parquet archive (just a
    different PREPBUFR class) -- set it explicitly only if raobs ever needs
    to diverge from psobs. An absent/empty `raobs` block (or
    `enabled: False`) leaves `raobs_enabled` False, i.e. surface pressure
    only, unchanged from before this block existed.

    A future observation type follows the same shape: its own
    `_<TYPE>_CONFIG_KEYS` table, an `observations.<type>` block (typically
    with its own `enabled` flag, since unlike psobs most added types would
    be optional), and a block here that validates its keys and assigns the
    flat `exp[...]` keys that type's own reader function expects.
    """
    observations = exp.get('observations', {}) or {}
    unknown = set(observations) - {'psobs', 'raobs', 'aircraft', 'gpsro'} - set(radiance_obs.SENSORS)
    if unknown:
        raise ValueError(
            f"exp.observations has unknown keys {sorted(unknown)} (expected 'psobs', 'raobs', "
            f"'aircraft', 'gpsro' or one of the radiance sensors {list(radiance_obs.SENSORS)})"
        )

    psobs = observations.get('psobs', {}) or {}
    unknown_psobs = set(psobs) - set(_PSOBS_CONFIG_KEYS)
    if unknown_psobs:
        raise ValueError(f"exp.observations.psobs has unknown keys {sorted(unknown_psobs)}")
    if not _is_nonempty_path(psobs.get('path')):
        raise ValueError("exp.observations.psobs.path is required (the parquet archive root), "
                         f"got {psobs.get('path')!r}")
    for src_key, dst_key in _PSOBS_CONFIG_KEYS.items():
        if src_key in psobs:
            exp[dst_key] = psobs[src_key]

    raobs = observations.get('raobs', {}) or {}
    unknown_raobs = set(raobs) - set(_RAOBS_CONFIG_KEYS) - {'enabled'}
    if unknown_raobs:
        raise ValueError(f"exp.observations.raobs has unknown keys {sorted(unknown_raobs)}")
    exp['raobs_enabled'] = bool(raobs.get('enabled', False))
    if exp['raobs_enabled']:
        for src_key, dst_key in _RAOBS_CONFIG_KEYS.items():
            if src_key in raobs:
                exp[dst_key] = raobs[src_key]
        exp.setdefault(
            'raobs_variables',
            ['temperature', 'u_component_of_wind', 'v_component_of_wind', 'specific_humidity'],
        )
        exp.setdefault('raobs_path', exp['obspath'])

    # aircraft: optional like raobs, but `path` has NO fallback to psobs's
    # archive -- aircraft reads the separate acft_profiles archive, and the
    # main archive's own AIRCAR/AIRCFT classes hold the same observations
    # in a different (mass/wind split) layout.
    aircraft = observations.get('aircraft', {}) or {}
    unknown_aircraft = set(aircraft) - set(_AIRCRAFT_CONFIG_KEYS) - {'enabled'}
    if unknown_aircraft:
        raise ValueError(f"exp.observations.aircraft has unknown keys {sorted(unknown_aircraft)}")
    exp['aircraft_enabled'] = bool(aircraft.get('enabled', False))
    if exp['aircraft_enabled']:
        if not _is_nonempty_path(aircraft.get('path')):
            raise ValueError(
                "exp.observations.aircraft.path is required (the acft_profiles parquet archive root -- "
                f"not the psobs/raobs archive), got {aircraft.get('path')!r}")
        for src_key, dst_key in _AIRCRAFT_CONFIG_KEYS.items():
            if src_key in aircraft:
                exp[dst_key] = aircraft[src_key]
        exp.setdefault(
            'aircraft_variables',
            ['temperature', 'u_component_of_wind', 'v_component_of_wind', 'specific_humidity'],
        )
    # satellite radiances: one `observations.<sensor>` block per sensor
    # (radiance_obs.CONFIG_KEYS), flattened to `<sensor>_<key>`
    radiance_obs.resolve_config(exp, observations)

    # gpsro: optional; its own archive (`path` required, no fallback)
    gpsro = observations.get('gpsro', {}) or {}
    unknown_gpsro = set(gpsro) - set(_GPSRO_CONFIG_KEYS) - {'enabled'}
    if unknown_gpsro:
        raise ValueError(f"exp.observations.gpsro has unknown keys {sorted(unknown_gpsro)}")
    exp['gpsro_enabled'] = bool(gpsro.get('enabled', False))
    if exp['gpsro_enabled']:
        if 'path' not in gpsro:
            raise ValueError("exp.observations.gpsro.path is required (the gpsro_parquet archive root)")
        for src_key, dst_key in _GPSRO_CONFIG_KEYS.items():
            if src_key in gpsro:
                exp[dst_key] = gpsro[src_key]


def _check_obs_density_box_deg(value, name):
    """`observations.raobs.obs_density_box_deg`/`.aircraft.obs_density_box_deg`:
    null or 0 (off) or a positive box size in degrees. Returns a float."""
    if value is None:
        return 0.0
    if isinstance(value, bool) or not (np.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be >= 0 (degrees; 0 or null = off), got {value!r}")
    if value > 180:
        raise ValueError(f"{name} must be at most 180 degrees, got {value!r}")
    return float(value)


# Backends whose decode_state has no 'surface_pressure' (the below-surface
# check needs the background's).
_BACKENDS_WITHOUT_SURFACE_PRESSURE = ('graphcast',)


def _resolve_aircraft_below_surface_config(value, backend, explicit=True):
    """`observations.aircraft.below_surface`: true or a dict over
    AIRCRAFT_BELOW_SURFACE's keys ({} and true = every default), or
    false/null (off). ON by default: load_config passes true when the key is
    absent (`explicit=False`), except for a backend without surface pressure,
    where the default is off (set explicitly there, it is an error). Returns
    the resolved dict or None."""
    if value is None or value is False:
        return None
    name = 'observations.aircraft.below_surface'
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be true, false, null or a dict, got {value!r}")
    extra = set(value) - set(AIRCRAFT_BELOW_SURFACE)
    if extra:
        raise ValueError(f"{name} has unknown keys {sorted(extra)}")
    if backend in _BACKENDS_WITHOUT_SURFACE_PRESSURE:
        if not explicit:
            return None
        raise ValueError(f"{name} needs the model's surface pressure, which model_backend {backend!r} "
                         "does not provide; set it to false")

    def _number(x):
        return (not isinstance(x, bool) and isinstance(x, (int, float, np.number)) and np.isfinite(x))

    dlnp = value.get('level_dlnp', AIRCRAFT_BELOW_SURFACE['level_dlnp'])
    if not (_number(dlnp) and dlnp > 0):
        raise ValueError(f"{name}.level_dlnp must be positive and finite, got {dlnp!r}")
    inflation = dict(AIRCRAFT_BELOW_SURFACE['inflation_per_level'])
    configured = value.get('inflation_per_level', {})
    if configured is None:
        configured = {b: 0.0 for b in inflation}
    if not isinstance(configured, dict):
        raise ValueError(f"{name}.inflation_per_level must be a {{variable: value}} dict, got {configured!r}")
    bad = set(configured) - set(inflation)
    if bad:
        raise ValueError(f"{name}.inflation_per_level keys must be a subset of {tuple(inflation)}, got {sorted(bad)}")
    for base, c in configured.items():
        c = 0.0 if c is None else c
        if not (_number(c) and c >= 0):
            raise ValueError(f"{name}.inflation_per_level[{base!r}] must be >= 0 and finite (or null), got {c!r}")
        inflation[base] = float(c)
    max_depth = value.get('max_depth_hpa', AIRCRAFT_BELOW_SURFACE['max_depth_hpa'])
    if max_depth is not None and not (_number(max_depth) and max_depth >= 0):
        raise ValueError(f"{name}.max_depth_hpa must be >= 0 and finite (or null: no rejection), got {max_depth!r}")
    return {
        'level_dlnp': float(dlnp),
        'inflation_per_level': inflation,
        'max_depth_hpa': None if max_depth is None else float(max_depth),
    }


def _resolve_aircraft_density_control_config(value):
    """`observations.aircraft.density_control`: null/false (off, the default),
    true or a dict over AIRCRAFT_DENSITY_CONTROL's keys ({} and true = every
    default). Returns the resolved dict or None. `time_hours` is checked
    against dt_obs later, in get_aircraft (dt_obs is per window)."""
    if value is None or value is False:
        return None
    name = 'observations.aircraft.density_control'
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be true, false, null or a dict, got {value!r}")
    extra = set(value) - set(AIRCRAFT_DENSITY_CONTROL)
    if extra:
        raise ValueError(f"{name} has unknown keys {sorted(extra)}")

    def _number(x):
        return (not isinstance(x, bool) and isinstance(x, (int, float, np.number)) and np.isfinite(x))

    box = value.get('box_deg', AIRCRAFT_DENSITY_CONTROL['box_deg'])
    if not (_number(box) and 0 < box <= 180):
        raise ValueError(f"{name}.box_deg must be in (0, 180] degrees, got {box!r}")
    cap = value.get('cap', AIRCRAFT_DENSITY_CONTROL['cap'])
    if not (_number(cap) and cap > 0):
        raise ValueError(f"{name}.cap must be positive and finite, got {cap!r}")
    variables = value.get('variables', AIRCRAFT_DENSITY_CONTROL['variables'])
    if (not isinstance(variables, (list, tuple)) or not variables
            or not set(variables) <= set(AIRCRAFT_DENSITY_CONTROL['variables'])
            or len(set(variables)) != len(variables)):
        raise ValueError(f"{name}.variables must be a non-empty list of distinct names from "
                         f"{AIRCRAFT_DENSITY_CONTROL['variables']}, got {variables!r}")
    time_hours = value.get('time_hours', AIRCRAFT_DENSITY_CONTROL['time_hours'])
    if time_hours is not None and not (_number(time_hours) and time_hours > 0):
        raise ValueError(f"{name}.time_hours must be positive (or null: one bin per obs slot), got {time_hours!r}")
    return {
        'box_deg': float(box),
        'cap': float(cap),
        'variables': list(variables),
        'time_hours': None if time_hours is None else float(time_hours),
    }


def _validate_aircraft_config(exp, backend):
    """load_config's checks for `observations.aircraft` (only called when it
    is enabled). Normalizes `aircraft_quality_mark_max` to a per-base dict."""
    if backend not in AIRCRAFT_SUPPORTED_BACKENDS:
        raise ValueError(
            f"observations.aircraft.enabled is only supported for model_backend in "
            f"{AIRCRAFT_SUPPORTED_BACKENDS}, got {backend!r} (the same backends as raobs)")
    if os.path.realpath(os.path.expanduser(str(exp['aircraft_path']))) == \
            os.path.realpath(os.path.expanduser(str(exp['obspath']))):
        raise ValueError(
            "observations.aircraft.path must be the acft_profiles parquet archive, not the psobs "
            "archive: that archive's own AIRCAR/AIRCFT classes split each observation into mass and "
            "wind rows, and hold the same observations (see src/aircraft_parquet.py)")
    variables = exp['aircraft_variables']
    unsupported = set(variables) - set(RAOBS_VARIABLE_MODEL_BASE)
    if unsupported:
        raise ValueError(
            f"observations.aircraft.variables entries must be a subset of "
            f"{sorted(RAOBS_VARIABLE_MODEL_BASE)}, got unsupported entries {sorted(unsupported)}")
    if not variables:
        raise ValueError("observations.aircraft.variables must be non-empty when observations.aircraft.enabled is True")
    if len(set(variables)) != len(variables):
        raise ValueError(f"observations.aircraft.variables must not contain duplicates, got {list(variables)}")
    exp['aircraft_variables'] = list(variables)
    bases = ('t', 'u', 'v', 'q')

    def _check_qm(value, name):
        if value is not None and not (isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0):
            raise ValueError(f"observations.aircraft.{name} must be a non-negative integer or null, got {value!r}")

    qm = exp.get('aircraft_quality_mark_max', AIRCRAFT_DEFAULT_QUALITY_MARK_MAX)
    if isinstance(qm, dict):
        bad_keys = set(qm) - set(bases)
        if bad_keys:
            raise ValueError(
                f"observations.aircraft.quality_mark_max keys must be a subset of {bases}, got {sorted(bad_keys)}")
        for k, v in qm.items():
            _check_qm(v, f'quality_mark_max[{k!r}]')
        qm = {b: qm.get(b, AIRCRAFT_DEFAULT_QUALITY_MARK_MAX) for b in bases}
    else:
        _check_qm(qm, 'quality_mark_max')
        qm = {b: qm for b in bases}
    exp['aircraft_quality_mark_max'] = qm

    def _check_marks(value, name):
        if not (isinstance(value, (list, tuple))
                and all(isinstance(m, (int, np.integer)) and not isinstance(m, bool) for m in value)):
            raise ValueError(f"observations.aircraft.{name} must be a list of integer quality marks, got {value!r}")

    def _check_positive(value, name):
        if isinstance(value, bool) or not (isinstance(value, (int, float, np.number)) and np.isfinite(value)
                                           and value > 0):
            raise ValueError(f"observations.aircraft.{name} must be positive and finite, got {value!r}")

    bg_check = exp.get('aircraft_bg_check')
    if bg_check is not None:
        bad_keys = set(bg_check) - set(bases)
        if bad_keys:
            raise ValueError(f"observations.aircraft.bg_check keys must be a subset of {bases}, got {sorted(bad_keys)}")
        for k, cfg in bg_check.items():
            if cfg is None:
                continue
            if not isinstance(cfg, dict) or 'threshold' not in cfg:
                raise ValueError(
                    f"observations.aircraft.bg_check[{k!r}] must be null or a dict with a 'threshold' key, got {cfg!r}")
            extra = set(cfg) - _AIRCRAFT_BG_CHECK_KEYS
            if extra:
                raise ValueError(f"observations.aircraft.bg_check[{k!r}] has unknown keys {sorted(extra)}")
            for field in ('threshold', 'absolute', 'quality_mark_factor'):
                if field == 'threshold' or cfg.get(field) is not None:
                    _check_positive(cfg.get(field), f'bg_check[{k!r}].{field}')
            if cfg.get('quality_marks') is not None:
                _check_marks(cfg['quality_marks'], f'bg_check[{k!r}].quality_marks')

    gross = exp.get('aircraft_wind_gross_check', AIRCRAFT_WIND_GROSS_CHECK)
    if gross is not None:
        if not isinstance(gross, dict):
            raise ValueError(f"observations.aircraft.wind_gross_check must be null or a dict, got {gross!r}")
        extra = set(gross) - set(AIRCRAFT_WIND_GROSS_CHECK)
        if extra:
            raise ValueError(f"observations.aircraft.wind_gross_check has unknown keys {sorted(extra)}")
        gross = {**AIRCRAFT_WIND_GROSS_CHECK, **gross}
        cgross = gross['cgross']
        if not isinstance(cgross, dict) or not cgross:
            raise ValueError(f"observations.aircraft.wind_gross_check.cgross must be a non-empty "
                             f"{{ObsType: value}} dict, got {cgross!r}")
        for wind_type, value in cgross.items():
            if isinstance(wind_type, bool) or not isinstance(wind_type, (int, np.integer)) or not 200 <= wind_type <= 299:
                raise ValueError(f"observations.aircraft.wind_gross_check.cgross keys must be wind ObsTypes "
                                 f"(200-299), got {wind_type!r}")
            _check_positive(value, f'wind_gross_check.cgross[{wind_type}]')
        for field in ('error_min', 'error_max', 'quality_mark_factor'):
            _check_positive(gross[field], f'wind_gross_check.{field}')
        if gross['error_min'] > gross['error_max']:
            raise ValueError("observations.aircraft.wind_gross_check.error_min must not exceed error_max")
        _check_marks(gross['quality_marks'], 'wind_gross_check.quality_marks')
    exp['aircraft_wind_gross_check'] = gross

    import aircraft_parquet
    exp['aircraft_error_std'] = aircraft_parquet.resolve_error_std(exp.get('aircraft_error_std'))
    exp['aircraft_error_inflation'] = aircraft_parquet.resolve_error_inflation(exp.get('aircraft_error_inflation'))

    value = exp.get('aircraft_time_tolerance_hours')
    if value is not None and not (np.isfinite(value) and value > 0):
        raise ValueError(f"observations.aircraft.time_tolerance_hours must be positive and finite (or null), got {value!r}")

    vertical_interpolation = exp.get('aircraft_vertical_interpolation') or 'log-linear'
    if vertical_interpolation not in ('exact', 'nearest', 'log-linear'):
        raise ValueError(
            "observations.aircraft.vertical_interpolation must be 'exact', 'nearest', or "
            f"'log-linear', got {vertical_interpolation!r}")
    exp['aircraft_vertical_interpolation'] = vertical_interpolation
    tolerance = exp.get('aircraft_pressure_match_tolerance_hpa')
    if tolerance is None:
        tolerance = AIRCRAFT_DEFAULT_PRESSURE_MATCH_TOLERANCE_HPA
    if isinstance(tolerance, bool) or not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError(
            f"observations.aircraft.pressure_match_tolerance_hpa must be positive and finite, got {tolerance!r}")
    exp['aircraft_pressure_match_tolerance_hpa'] = float(tolerance)
    exp['aircraft_obs_density_box_deg'] = _check_obs_density_box_deg(
        exp.get('aircraft_obs_density_box_deg'), 'observations.aircraft.obs_density_box_deg')
    exp['aircraft_below_surface'] = _resolve_aircraft_below_surface_config(
        exp.get('aircraft_below_surface', True), backend, explicit='aircraft_below_surface' in exp)
    exp['aircraft_density_control'] = _resolve_aircraft_density_control_config(exp.get('aircraft_density_control'))
    if exp['aircraft_density_control'] is not None and exp['aircraft_obs_density_box_deg'] > 0:
        raise ValueError("observations.aircraft.density_control and observations.aircraft.obs_density_box_deg "
                         "are alternative Jo weightings; set only one")
    import aircraft_bias
    bias_correction = aircraft_bias.validate_config(exp.get('aircraft_bias_correction'))
    if bias_correction['enabled'] and 'temperature' not in exp['aircraft_variables']:
        raise ValueError("observations.aircraft.bias_correction.enabled needs 'temperature' in "
                         "observations.aircraft.variables (only temperature is bias-corrected)")
    exp['aircraft_bias_correction'] = bias_correction


# GPSRO bending angles (the gpsro_parquet archive -- see src/gpsro_parquet.py,
# src/gpsro_operator.py and docs/integrate_multiple_parquetobs.md). Read-time QC and
# errors as GDASApp gnssro*.yaml.j2 (in gpsro_parquet.py); the operator's
# background-dependent QC as JEDI UFO GnssroBndNBAM and the GDASApp filters
# Background Check RONBAM / RONBAMErrInflate (in the forward operator). The
# forward operator needs t, q, z on pressure levels and surface pressure.
GPSRO_SUPPORTED_BACKENDS = tuple(b for b in RAOBS_SUPPORTED_BACKENDS if b not in _BACKENDS_WITHOUT_SURFACE_PRESSURE)
_GPSRO_CONFIG_KEYS = {
    'path': 'gpsro_path',
    'satellites': 'gpsro_satellites',
    'monitor_satellites': 'gpsro_monitor_satellites',
    'time_tolerance_hours': 'gpsro_time_tolerance_hours',
    'impact_height_range_km': 'gpsro_impact_height_range_km',
    'satellite_height_limits_km': 'gpsro_satellite_height_limits_km',
    'pccf_satellites': 'gpsro_pccf_satellites',
    'qfro_satellites': 'gpsro_qfro_satellites',
    'qfro_reject_mask': 'gpsro_qfro_reject_mask',
    'thinning_km': 'gpsro_thinning_km',
    'refractivity_constants': 'gpsro_refractivity_constants',
    'top_extrapolation_m': 'gpsro_top_extrapolation_m',
    'min_model_level': 'gpsro_min_model_level',
    'super_refraction': 'gpsro_super_refraction',
    'sr_steps': 'gpsro_sr_steps',
    'bg_check': 'gpsro_bg_check',
    'error_inflation': 'gpsro_error_inflation',
    'error_scale': 'gpsro_error_scale',
    'frozen_qc': 'gpsro_frozen_qc',
    'checkpoint': 'gpsro_checkpoint',
    'capacity': 'gpsro_capacity',
}


def _validate_gpsro_config(exp, backend):
    """load_config's checks for `observations.gpsro` (only when enabled);
    fills every default so later code reads plain values."""
    import gpsro_operator
    import gpsro_parquet
    name = 'observations.gpsro'
    if backend not in GPSRO_SUPPORTED_BACKENDS:
        raise ValueError(f"{name}.enabled is only supported for model_backend in {GPSRO_SUPPORTED_BACKENDS} "
                         f"(the operator needs t, q, z on pressure levels and surface pressure), got {backend!r}")

    def _ids(value, key, default):
        value = default if value is None else value
        if not isinstance(value, (list, tuple)) or not all(
                isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in value):
            raise ValueError(f"{name}.{key} must be a list of integer satellite identifiers, got {value!r}")
        return tuple(int(v) for v in value)

    def _number(x):
        return not isinstance(x, bool) and isinstance(x, (int, float, np.number)) and np.isfinite(x)

    exp['gpsro_satellites'] = _ids(exp.get('gpsro_satellites'), 'satellites', gpsro_parquet.DEFAULT_SATELLITES)
    # monitor_satellites: null = none (an explicit opt-out); the other lists' null = the defaults
    monitor = exp.get('gpsro_monitor_satellites', gpsro_parquet.DEFAULT_MONITOR_SATELLITES)
    exp['gpsro_monitor_satellites'] = _ids(() if monitor is None else monitor, 'monitor_satellites', ())
    both = set(exp['gpsro_satellites']) & set(exp['gpsro_monitor_satellites'])
    if both:
        raise ValueError(f"{name}: satellites {sorted(both)} are in both satellites and monitor_satellites")
    if not exp['gpsro_satellites'] and not exp['gpsro_monitor_satellites']:
        raise ValueError(f"{name}.satellites and monitor_satellites are both empty")
    exp['gpsro_pccf_satellites'] = _ids(exp.get('gpsro_pccf_satellites'), 'pccf_satellites',
                                        gpsro_parquet.DEFAULT_PCCF_SATELLITES)
    exp['gpsro_qfro_satellites'] = _ids(exp.get('gpsro_qfro_satellites'), 'qfro_satellites',
                                        gpsro_parquet.DEFAULT_QFRO_SATELLITES)
    mask = exp.get('gpsro_qfro_reject_mask', gpsro_parquet.DEFAULT_QFRO_REJECT_MASK)
    if isinstance(mask, bool) or not isinstance(mask, (int, np.integer)) or mask < 0:
        raise ValueError(f"{name}.qfro_reject_mask must be a non-negative integer bit mask, got {mask!r}")
    exp['gpsro_qfro_reject_mask'] = int(mask)

    rng = exp.get('gpsro_impact_height_range_km', gpsro_parquet.DEFAULT_IMPACT_HEIGHT_RANGE_KM)
    if (not isinstance(rng, (list, tuple)) or len(rng) != 2 or not all(_number(v) for v in rng)
            or not rng[0] < rng[1]):
        raise ValueError(f"{name}.impact_height_range_km must be [min, max] km with min < max, got {rng!r}")
    exp['gpsro_impact_height_range_km'] = (float(rng[0]), float(rng[1]))
    limits = exp.get('gpsro_satellite_height_limits_km')
    if limits is None:
        limits = gpsro_parquet.DEFAULT_SATELLITE_HEIGHT_LIMITS_KM   # {} = no limits
    if not isinstance(limits, dict):
        raise ValueError(f"{name}.satellite_height_limits_km must be a {{satellite: [min_km, max_km]}} dict, "
                         f"got {limits!r}")
    resolved = {}
    for sat, bounds in limits.items():
        if (isinstance(sat, bool) or not isinstance(sat, (int, np.integer)) or not isinstance(bounds, (list, tuple))
                or len(bounds) != 2 or not all(b is None or _number(b) for b in bounds)):
            raise ValueError(f"{name}.satellite_height_limits_km[{sat!r}] must be [min_km or null, max_km or null], "
                             f"got {bounds!r}")
        resolved[int(sat)] = (None if bounds[0] is None else float(bounds[0]),
                              None if bounds[1] is None else float(bounds[1]))
    exp['gpsro_satellite_height_limits_km'] = resolved

    thinning = exp.get('gpsro_thinning_km') or 0.
    if not (_number(thinning) and thinning >= 0):
        raise ValueError(f"{name}.thinning_km must be >= 0 (0 or null = off), got {thinning!r}")
    exp['gpsro_thinning_km'] = float(thinning)
    constants = exp.get('gpsro_refractivity_constants') or gpsro_operator.DEFAULT_REFRACTIVITY_CONSTANTS
    gpsro_operator.refractivity_constants(constants)
    exp['gpsro_refractivity_constants'] = constants
    top = exp.get('gpsro_top_extrapolation_m', gpsro_operator.DEFAULT_TOP_EXTRAPOLATION_M)
    if not (_number(top) and top >= 0):
        raise ValueError(f"{name}.top_extrapolation_m must be >= 0, got {top!r}")
    exp['gpsro_top_extrapolation_m'] = float(top)
    level = exp.get('gpsro_min_model_level', gpsro_operator.DEFAULT_MIN_MODEL_LEVEL)
    if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or level < 1:
        raise ValueError(f"{name}.min_model_level must be an integer >= 1, got {level!r}")
    exp['gpsro_min_model_level'] = int(level)
    steps = exp.get('gpsro_sr_steps', 2)
    if steps not in (1, 2):
        raise ValueError(f"{name}.sr_steps must be 1 or 2, got {steps!r}")
    exp['gpsro_sr_steps'] = int(steps)
    scale = exp.get('gpsro_error_scale', 1.)
    if not (_number(scale) and scale > 0):
        raise ValueError(f"{name}.error_scale must be a positive number, got {scale!r}")
    exp['gpsro_error_scale'] = float(scale)
    for key, default in (('super_refraction', True), ('bg_check', True), ('error_inflation', True),
                         ('frozen_qc', False), ('checkpoint', True)):
        value = exp.get('gpsro_'+key, default)
        if not isinstance(value, bool):
            raise ValueError(f"{name}.{key} must be true or false, got {value!r}")
        exp['gpsro_'+key] = value
    tolerance = exp.get('gpsro_time_tolerance_hours')
    if tolerance is not None and not (_number(tolerance) and tolerance > 0):
        raise ValueError(f"{name}.time_tolerance_hours must be positive (or null: dt_obs / 2), got {tolerance!r}")
    capacity = exp.get('gpsro_capacity')
    if capacity is not None and (isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer))
                                 or capacity < 1):
        raise ValueError(f"{name}.capacity must be a positive integer (or null), got {capacity!r}")


def load_config(config_path='config.yml'):
    """Loads configuration from a YAML file and returns exp and windows dictionaries."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        return None, None
    except Exception as e:
        print(f"Error loading YAML file: {e}")
        return None, None

    exp = config.get('exp', {})
    windows = config.get('windows', {})
    exp['path_output'] = exp['path_output'] + exp['exp_name'] + '/'
    _resolve_observations_config(exp)

    backend = exp.get('model_backend')
    if backend not in ('aifs', 'fcn3', 'aurora', 'ace2', 'sfno', 'ngcm', 'neuralgcm', 'graphcast'):
        raise ValueError(
            f"exp.model_backend must be 'aifs', 'fcn3', 'aurora', 'ace2', 'sfno', 'ngcm', 'neuralgcm', or 'graphcast', got {backend!r} -- "
            "this key is required (see configs/config.yml.template)"
        )
    ic_source = exp.get('aifs_ic_source', 'grib')
    if ic_source not in ('grib', 'training_zarr'):
        raise ValueError(f"exp.aifs_ic_source must be 'grib' or 'training_zarr', got {ic_source!r}")
    if backend != 'aifs' and ('aifs_ic_source' in exp or 'aifs_zarr_paths' in exp):
        raise ValueError("exp.aifs_ic_source / exp.aifs_zarr_paths apply to model_backend: aifs only")
    if (exp.get('reset_all_vars') or exp.get('reset_ocean_vars')) and backend not in ('aifs', 'aurora'):
        raise ValueError("exp.reset_all_vars / exp.reset_ocean_vars are supported for model_backend aifs and aurora only")
    if exp.get('reset_ocean_vars') and not exp.get('reset_skt_ocean', False):
        raise ValueError("exp.reset_ocean_vars extends reset_skt_ocean: set reset_skt_ocean: True as well")
    if (exp.get('hydrostatic_rebuild_z') or exp.get('reset_sp_from_z')) and backend != 'aifs':
        raise ValueError("exp.hydrostatic_rebuild_z / exp.reset_sp_from_z are supported for model_backend: aifs only")
    if not isinstance(exp.get('hydrostatic_p_top', 100.0), (int, float)) or exp.get('hydrostatic_p_top', 100.0) <= 0:
        raise ValueError(f"exp.hydrostatic_p_top must be a positive pressure in hPa, got {exp.get('hydrostatic_p_top')!r}")
    if 'aifs_zarr_paths' in exp and ic_source != 'training_zarr':
        raise ValueError("exp.aifs_zarr_paths is only read with exp.aifs_ic_source: training_zarr")
    # reset_skt_ocean: AIFS and Aurora both have 'skt'/'lsm' packed-state
    # columns (Aurora's 'lsm' added specifically to support this -- see
    # aurora_model.py), so reset_skt_over_ocean works unmodified for either.
    # FCN3 has no equivalent at all -- fail loudly here rather than
    # silently ignore a config key that looks like it should do something.
    if backend in ('fcn3', 'sfno') and exp.get('reset_skt_ocean', False):
        raise ValueError(
            "reset_skt_ocean is not supported for the FCN3 backend -- FCN3 has no "
            "'skt'/'lsm' decode_state field to reset (see integrate_multiple_backends.md)."
        )
    if backend == 'fcn3' and exp.get('ps_operator', 'logpinterp') == 'ps':
        raise ValueError(
            "ps_operator='ps' is not supported for the FCN3 backend -- FCN3 has no "
            "native surface-pressure ('sp') decode_state field; use the default "
            "'logpinterp' instead (see integrate_multiple_backends.md)."
        )
    # Aurora DOES have a native 'sp' field (unlike FCN3), so 'ps' might work
    # here in principle -- but _compute_ps_observation_diagnostics_at_time's
    # 'ps' branch has only ever been exercised for AIFS. Block it for Aurora
    # too until it's actually been tested, rather than silently claim
    # support that hasn't been verified.
    if backend == 'aurora' and exp.get('ps_operator', 'logpinterp') == 'ps':
        raise ValueError(
            "ps_operator='ps' is not yet supported for the Aurora backend -- Aurora "
            "has a native 'sp' field so this may work in principle, but the 'ps' "
            "forward-operator path has only been tested for AIFS so far. Use the "
            "default 'logpinterp' instead (see integrate_multiple_backends.md)."
        )
    # ACE2: 'ps_native' is the default operator. Its layers are hybrid
    # sigma-pressure, so 'logpinterp' would have to search a hydrostatically
    # DERIVED geopotential that is ~19 m low vs ERA5 (~2 hPa of ps) -- still
    # allowed if set explicitly, for comparison.
    if backend == 'ace2':
        exp.setdefault('ps_operator', 'ps_native')
        if exp.get('reset_skt_ocean', False):
            raise ValueError(
                "reset_skt_ocean is not supported for the ACE2 backend -- ACE2's own ocean "
                "scheme already prescribes surface_temperature over ocean from the forcing "
                "file's SST at every step."
            )
        if exp['ps_operator'] == 'ps':
            raise ValueError("ps_operator='ps' is not supported for ACE2 -- use 'ps_native' (the default)")
    # NGCM (JAX, via backends/jax_bridge.py): 32 hybrid layers, so the same
    # 'ps_native' default as ACE2.
    if backend == 'ngcm':
        exp.setdefault('ps_operator', 'ps_native')
        if exp['ps_operator'] == 'ps':
            raise ValueError("ps_operator='ps' is not supported for NGCM -- use 'ps_native' (the default)")
        for key in ('ngcm_exp', 'ngcm_step', 'ngcm_data'):
            if key not in exp:
                raise ValueError(f"model_backend 'ngcm' needs exp.{key} (see config.yml.template)")
    # official NeuralGCM (JAX, via the bridge): pressure-level outputs only,
    # no surface pressure -- 'logpinterp', as in the original experiments.
    if backend == 'neuralgcm':
        if exp.get('ps_operator', 'logpinterp') != 'logpinterp':
            raise ValueError("model_backend 'neuralgcm' has no surface-pressure output -- use ps_operator 'logpinterp'")
        for key in ('neuralgcm_checkpoint', 'neuralgcm_input_dir'):
            if key not in exp:
                raise ValueError(f"model_backend 'neuralgcm' needs exp.{key} (see config.yml.template)")
    # GraphCast (JAX, via the bridge): pressure-level outputs and MSLP, no
    # surface pressure -- 'logpinterp', as in lw4dvar-jax.
    if backend == 'graphcast':
        if exp.get('ps_operator', 'logpinterp') != 'logpinterp':
            raise ValueError("model_backend 'graphcast' has no surface-pressure output -- use ps_operator 'logpinterp'")
        for key in ('graphcast_checkpoint', 'graphcast_stats_dir', 'graphcast_input_dir'):
            if key not in exp:
                raise ValueError(f"model_backend 'graphcast' needs exp.{key} (see config.yml.template)")
    # jc_ps_sigma (the original, un-normalized penalty) was removed -- fail
    # loudly rather than silently run without the penalty.
    if 'jc_ps_sigma' in exp:
        raise ValueError(
            "jc_ps_sigma has been removed -- use jc_ps_weight (kappa, hPa^-2): "
            "Jc = kappa * N_obs * area-weighted mean of Delta^2. The equivalent of "
            "jc_ps_sigma = s is kappa = n_points / (s^2 * N_obs) -- e.g. s = 0.1 on "
            "ACE2 (64800 points) with a 5-day window (~2.1e5 obs) is kappa ~ 30."
        )
    if exp.get('jc_ps_weight') and float(exp['jc_ps_weight']) <= 0:
        raise ValueError(f"jc_ps_weight must be > 0 (hPa^-2), got {exp['jc_ps_weight']!r}")
    if exp.get('jc_z_weight') and float(exp['jc_z_weight']) <= 0:
        raise ValueError(f"jc_z_weight must be > 0 (dimensionless), got {exp['jc_z_weight']!r}")
    if exp.get('jb_samples'):
        if backend not in ('ace2', 'ngcm', 'neuralgcm'):
            raise ValueError("jb_samples (static-ensemble latent B) is only implemented for the ace2, ngcm and "
                             f"neuralgcm backends, got {backend!r}")
        if float(exp.get('jb_loc_km', 1500.0)) <= 0:
            raise ValueError(f"jb_loc_km must be > 0 (km), got {exp['jb_loc_km']!r}")
        if float(exp.get('jb_weight', 1.0)) <= 0:
            raise ValueError(f"jb_weight must be > 0, got {exp['jb_weight']!r}")
        if float(exp.get('jb_inflation', 1.0)) <= 0:
            raise ValueError(f"jb_inflation must be > 0, got {exp['jb_inflation']!r}")
        if float(exp.get('latent_scale', 1.0)) != 1.0:
            raise ValueError("latent_scale has no effect with jb_samples (the control is B^-1/2-preconditioned) "
                             "-- leave it unset or 1.0")
    elif any(exp.get(k) is not None for k in ('jb_loc_km', 'jb_weight', 'jb_inflation')):
        raise ValueError("jb_loc_km / jb_weight / jb_inflation are set but jb_samples is not -- no Jb term would be used")
    wc = exp.get('weak_constraint')
    if wc is not None:
        if not isinstance(wc, dict) or 'every_hours' not in wc:
            raise ValueError("weak_constraint must be a mapping with every_hours (see config.yml.template)")
        retired = sorted(set(wc) & {'warm_start', 'warm_handoff'})
        if retired:
            raise ValueError(f"weak_constraint.{retired[0]} is gone: when cycling, the model-error corrections are "
                             "always handed off and carried (docs/weak_constraint.md) -- remove it")
        unknown = sorted(set(wc) - set(WEAK_CONSTRAINT_KEYS))
        if unknown:
            raise ValueError(f"weak_constraint has unknown keys {unknown}; known: {list(WEAK_CONSTRAINT_KEYS)}")
        if int(wc['every_hours']) <= 0:
            raise ValueError(f"weak_constraint.every_hours must be > 0, got {wc['every_hours']!r}")
        if float(wc.get('learn_rate_factor', 1.0)) <= 0:
            raise ValueError(f"weak_constraint.learn_rate_factor must be > 0, got {wc['learn_rate_factor']!r}")
        if float(wc.get('weight_decay', 0.0)) < 0:
            raise ValueError(f"weak_constraint.weight_decay must be >= 0, got {wc['weight_decay']!r}")
    if float(exp.get('obs_density_box_deg', 0.0)) < 0:
        raise ValueError(f"obs_density_box_deg must be >= 0 (degrees; 0 = off), got {exp['obs_density_box_deg']!r}")
    if _dry_mass_fixer_hpa(exp) is not None and backend != 'aifs':
        raise ValueError(f"dry_mass_fixer is only implemented for model_backend 'aifs', got {backend!r}")
    # More than one DA cycle requires cycle: True. With cycle: False the driver
    # never advances the previous analysis (valid at window_start + dt_verif)
    # to the next cycle time -- it falls through to the next-window-in-the-
    # same-cycle branch and reuses it as is. That is only accidentally right
    # when dt_init == dt_verif; for dt_init = 12 every cycle fell a further 6 h
    # behind its label (found 2026-10-01: a 240-cycle SFNO run verified Jan 25
    # cycles against a Jan 13 state). Fail loudly instead.
    if int(exp.get('n_init', 1)) > 1 and not exp.get('cycle', False):
        raise ValueError(
            f"n_init={exp.get('n_init')} needs cycle: True -- with cycle: False the previous "
            "analysis is not advanced to the next cycle time (only correct by accident when "
            "dt_init == dt_verif). Set cycle: True for cycling DA, or n_init: 1."
        )
    # autocast_dtype: one key for every backend that supports mixed precision.
    # aifs_autocast_dtype is a deprecated alias (existing aifs1 configs use it).
    if 'aifs_autocast_dtype' in exp:
        old = exp.pop('aifs_autocast_dtype')
        if exp.get('autocast_dtype', old) != old:
            raise ValueError(f"aifs_autocast_dtype={old!r} conflicts with autocast_dtype={exp['autocast_dtype']!r}")
        exp['autocast_dtype'] = old
        print("NOTE: 'aifs_autocast_dtype' is deprecated -- use 'autocast_dtype' (same values)")
    if exp.get('autocast_dtype') is not None:
        name = _AUTOCAST_NAMES.get(str(exp['autocast_dtype']).lower())
        allowed = _AUTOCAST_ALLOWED.get(backend)
        if allowed is None:
            raise ValueError(f"autocast_dtype is not implemented for model_backend {backend!r} (it runs in fp32)")
        if name not in allowed:
            raise ValueError(f"autocast_dtype for {backend!r} must be one of {sorted(allowed)}, got {exp['autocast_dtype']!r}")
        exp['autocast_dtype'] = name
    # ps_native needs decode_state's lowest-native-level keys
    # (t_lowest/q_lowest/p_lowest), which only the hybrid-layer backends
    # (ACE2, NGCM) provide.
    if exp.get('ps_operator', 'logpinterp') == 'ps_native' and backend not in ('ace2', 'ngcm'):
        raise ValueError(
            f"ps_operator='ps_native' is only supported for model_backends 'ace2' and 'ngcm', got {backend!r} "
            "(it needs decode_state's lowest-native-level t_lowest/q_lowest/p_lowest fields)."
        )
    # raobs (radiosonde profiles): off by default -- surface-pressure-only
    # configs are untouched by any of this. `_resolve_observations_config`
    # (above) already applied the `raobs_variables` default and the
    # `raobs_path` fallback to `obspath`; this just enforces the
    # backend/variable support guard.
    sensors = radiance_obs.enabled_sensors(exp)
    if sensors and backend not in radiance_obs.SUPPORTED_BACKENDS:
        raise ValueError(
            f"observations.{sensors[0]} (radiances) is only supported for model_backend in "
            f"{radiance_obs.SUPPORTED_BACKENDS}, got {backend!r} -- the decoders read AIFS variables"
        )
    if exp.get('raobs_enabled', False):
        if backend not in RAOBS_SUPPORTED_BACKENDS:
            raise ValueError(
                f"observations.raobs.enabled is only supported for model_backend in "
                f"{RAOBS_SUPPORTED_BACKENDS}, got {backend!r} -- the 't'/'u'/'v'/'q' base-name "
                "forward operator has not been checked for this backend (see RAOBS_VARIABLE_MODEL_BASE)."
            )
        variables = exp['raobs_variables']
        unsupported = set(variables) - set(RAOBS_VARIABLE_MODEL_BASE)
        if unsupported:
            raise ValueError(
                f"observations.raobs.variables entries must be a subset of "
                f"{sorted(RAOBS_VARIABLE_MODEL_BASE)}, got unsupported entries {sorted(unsupported)}"
            )
        if not variables:
            raise ValueError("observations.raobs.variables must be non-empty when observations.raobs.enabled is True")
        if len(set(variables)) != len(variables):
            # Not just redundant: raobs_traj['variables'] (== bases, see
            # get_raobs) is iterated by several NON-idempotent per-base
            # steps downstream (most notably save_trajectory_diagnostics's
            # _pad_leading, which prepends leading rows every time it's
            # called) -- a repeated entry silently pads/processes that base
            # twice, corrupting its row count.
            raise ValueError(f"observations.raobs.variables must not contain duplicates, got {list(variables)}")
        exp['raobs_variables'] = list(variables)

        vertical_interpolation = exp.get('raobs_vertical_interpolation', 'exact')
        if vertical_interpolation not in ('exact', 'nearest', 'log-linear'):
            raise ValueError(
                "observations.raobs.vertical_interpolation must be 'exact', 'nearest', or "
                f"'log-linear', got {vertical_interpolation!r}"
            )
        exp['raobs_vertical_interpolation'] = vertical_interpolation
        exp['raobs_obs_density_box_deg'] = _check_obs_density_box_deg(
            exp.get('raobs_obs_density_box_deg'), 'observations.raobs.obs_density_box_deg')

        def _check_level_table(table, name):
            if not table:
                # An empty table (e.g. `error_std: {t: {}}`) would otherwise
                # pass validation and silently replace the default table
                # with no sample points, failing later in np.interp with an
                # opaque error -- reject it here instead, at config load
                # time.
                raise ValueError(f"observations.raobs.{name} must not be empty")
            for p, v in table.items():
                if not (np.isfinite(p) and p > 0):
                    raise ValueError(f"observations.raobs.{name} has a non-positive/non-finite pressure key {p!r} (hPa)")
                if not (np.isfinite(v) and v > 0):
                    raise ValueError(f"observations.raobs.{name}[{p!r}] must be positive and finite, got {v!r}")

        error_std = exp.get('raobs_error_std')
        if error_std is not None:
            bad_keys = set(error_std) - {'t', 'u', 'v'}
            if bad_keys:
                raise ValueError(
                    f"observations.raobs.error_std keys must be a subset of ('t', 'u', 'v') "
                    f"(the short base names, not e.g. 'temperature'), got {sorted(bad_keys)}"
                )
            for k, v in error_std.items():
                if isinstance(v, dict):
                    # {hPa: value} table (same ln(p)-interpolation convention
                    # as q_error_rh_percent), e.g. a UFO/GSI sonde error table --
                    # see docs/integrate_multiple_parquetobs.md.
                    _check_level_table(v, f'error_std[{k!r}]')
                elif not (np.isfinite(v) and v > 0):
                    raise ValueError(f"observations.raobs.error_std[{k!r}] must be positive and finite, got {v!r}")
        q_error_rh_percent = exp.get('raobs_q_error_rh_percent')
        if q_error_rh_percent is not None:
            _check_level_table(q_error_rh_percent, 'q_error_rh_percent')

        bg_check = exp.get('raobs_bg_check')
        if bg_check is not None:
            # Per-variable {threshold, absolute} override of RAOBS_BG_CHECK
            # (the only mechanism -- see its own comment) -- unlisted
            # variables keep using the default dict; a variable set to
            # `null` disables the check entirely for it.
            bad_keys = set(bg_check) - {'t', 'u', 'v', 'q'}
            if bad_keys:
                raise ValueError(
                    f"observations.raobs.bg_check keys must be a subset of ('t', 'u', 'v', 'q'), "
                    f"got {sorted(bad_keys)}"
                )
            for k, cfg in bg_check.items():
                if cfg is None:
                    continue
                if not isinstance(cfg, dict) or 'threshold' not in cfg:
                    raise ValueError(
                        f"observations.raobs.bg_check[{k!r}] must be null or a dict with a "
                        f"'threshold' key, got {cfg!r}")
                extra = set(cfg) - {'threshold', 'absolute'}
                if extra:
                    raise ValueError(f"observations.raobs.bg_check[{k!r}] has unknown keys {sorted(extra)}")
                threshold = cfg['threshold']
                if not (np.isfinite(threshold) and threshold > 0):
                    raise ValueError(
                        f"observations.raobs.bg_check[{k!r}].threshold must be positive and finite, got {threshold!r}")
                absolute = cfg.get('absolute')
                if absolute is not None and not (np.isfinite(absolute) and absolute > 0):
                    raise ValueError(
                        f"observations.raobs.bg_check[{k!r}].absolute must be positive and finite, got {absolute!r}")

        physical_bounds = exp.get('raobs_physical_bounds')
        if physical_bounds is not None:
            # Per-variable [min, max] override of _RAOBS_PHYSICAL_BOUNDS
            # (raobs_parquet.py) -- same numbers as UFO's sonde `Bounds
            # Check` filters by default; unlisted variables keep using the
            # default bound.
            bad_keys = set(physical_bounds) - {'t', 'u', 'v', 'q'}
            if bad_keys:
                raise ValueError(
                    f"observations.raobs.physical_bounds keys must be a subset of ('t', 'u', 'v', 'q'), "
                    f"got {sorted(bad_keys)}"
                )
            for k, bounds in physical_bounds.items():
                if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
                    raise ValueError(
                        f"observations.raobs.physical_bounds[{k!r}] must be a 2-element [min, max], got {bounds!r}")
                lo, hi = bounds
                if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                    raise ValueError(
                        f"observations.raobs.physical_bounds[{k!r}] must be finite with min < max, got {bounds!r}")
    if exp.get('aircraft_enabled', False):
        _validate_aircraft_config(exp, backend)
        _resolve_aircraft_bias_hessian_factor(exp, windows)
    if exp.get('gpsro_enabled', False):
        _validate_gpsro_config(exp, backend)
    return exp, windows


def _resolve_aircraft_bias_hessian_factor(exp, windows):
    """VarBC's `hessian_factor` (src/aircraft_bias.py): unset -> the overlap
    correction 1 / (windows each ob is in), from every window's length
    (n_verif * dt_verif) and dt_init; a configured number is kept as is
    (1 = plain UFO). Stores the value and where it came from."""
    bc = exp.get('aircraft_bias_correction')
    if not bc or not bc['enabled']:
        return
    if bc['hessian_factor'] is not None:
        bc['hessian_factor_source'] = 'configured'
        return
    import aircraft_bias
    hours = [float(w['n_verif']) * float(w['dt_verif']) for w in windows.values()]
    cycling = bool(exp.get('cycle', False)) and int(exp.get('n_init', 1)) > 1
    dt_init = exp.get('dt_init')
    bc['hessian_factor'] = aircraft_bias.overlap_hessian_factor(hours, dt_init, cycling)
    window_text = '+'.join(f'{h:g}' for h in hours)
    bc['hessian_factor_source'] = (f'overlap: {dt_init:g} h cycle / {window_text} h window' if cycling
                                   else f'overlap: no cycling, {len(hours)} window(s)')


def get_window(exp, window, windows):
    dt_verif = windows[window]['dt_verif']
    exp['dt_verif'] = dt_verif
    exp['window'] = window
    if 'bg_check' in windows[window]: exp['bg_check'] = windows[window]['bg_check']
    if 'zthresh' in windows[window]: exp['zthresh'] = windows[window]['zthresh']
    if 'zconst' in windows[window]: exp['zconst'] = windows[window]['zconst']
    exp['n_verif'] = windows[window]['n_verif']
    # dt_obs: observation sampling interval in hours. Defaults to dt_verif
    # (one obs time per 6h model step). Must divide both dt_verif and the
    # model's 6h timestep (all three backends' checkpoints use the same 6h
    # step) so an obs is always bracketed by two adjacent 6h model states.
    dt_obs = windows[window].get('dt_obs', dt_verif)
    if dt_verif % dt_obs != 0 or 6 % dt_obs != 0:
        raise ValueError(
            f"dt_obs ({dt_obs}) must divide both dt_verif ({dt_verif}) and 6"
        )
    exp['dt_obs'] = dt_obs
    exp['learn_rate'] = windows[window]['learn_rate']
    exp['weight_decay'] = windows[window]['weight_decay']
    exp['max_epoch'] = windows[window]['max_epoch']
    exp['warmup_steps'] = windows[window]['warmup_steps']
    exp['start_factor'] = windows[window]['start_factor']
    exp['end_factor'] = windows[window]['end_factor']
    if 'beta1' in windows[window]: exp['beta1'] = windows[window]['beta1']
    if 'beta2' in windows[window]: exp['beta2'] = windows[window]['beta2']
    exp['window_name'] = str(exp['n_verif'] * dt_verif)
    exp['suffix'] = windows[window]['suffix']
    return exp


def log_window(exp, logger):
    logger.info('   model_backend: ' + str(exp['model_backend']))
    logger.info('   window: ' + str(exp['window']))
    logger.info('   n_verif: ' + str(exp['n_verif']))
    logger.info('   dt_verif: ' + str(exp['dt_verif']))
    logger.info('   dt_obs: ' + str(exp['dt_obs']))
    logger.info('   loss_variables: ' + str(exp.get('loss_variables', '(default from ps_operator)')))
    logger.info('   control_variables: ' + str(exp.get('control_variables', '(all -- increment unrestricted)')))
    logger.info('   latent_scale: ' + str(exp.get('latent_scale', 1.0)))
    logger.info('   checkpoint_stride: ' + str(exp.get('checkpoint_stride', 1)) + ' (1 = checkpoint every step)')
    logger.info('   jc_ps_weight: ' + (str(exp['jc_ps_weight']) + ' hPa^-2 (x N_obs)'
                                        if exp.get('jc_ps_weight') else '(off)'))
    logger.info('   jc_z_weight: ' + (str(exp['jc_z_weight']) + f" (x N_obs, first-step geopotential tendency, "
                                       f"area grid mean)"
                                       if exp.get('jc_z_weight') else '(off)'))
    if exp.get('jb_samples'):
        logger.info(f"   jb_samples: {exp['jb_samples']} (static-ensemble latent B), jb_loc_km: "
                    f"{float(exp.get('jb_loc_km', 1500.0))}, jb_weight: {float(exp.get('jb_weight', 1.0))}, "
                    f"jb_inflation: {float(exp.get('jb_inflation', 1.0))}")
    else:
        logger.info('   jb_samples: (off -- latent increment is the control, regularized by weight_decay)')
    logger.info('   obs_density_box_deg: ' + (str(exp['obs_density_box_deg']) + ' (area-weighted Jo)'
                                               if exp.get('obs_density_box_deg') else '(off)'))
    logger.info('   raobs_enabled: ' + (str(exp['raobs_variables']) if exp.get('raobs_enabled', False) else '(off, psobs only)'))
    if exp.get('raobs_enabled', False):
        logger.info('   raobs vertical_interpolation: ' + str(exp.get('raobs_vertical_interpolation', 'exact')))
        logger.info('   raobs obs_density_box_deg: ' + (str(exp['raobs_obs_density_box_deg']) + ' (per box and level)'
                                                         if exp.get('raobs_obs_density_box_deg') else '(off)'))
    logger.info('   aircraft_enabled: ' + (str(exp['aircraft_variables']) if exp.get('aircraft_enabled', False) else '(off)'))
    if exp.get('aircraft_enabled', False):
        vint = exp.get('aircraft_vertical_interpolation') or 'log-linear'
        if vint == 'exact':
            vint += (f" (pressure_match_tolerance_hpa "
                     f"{exp.get('aircraft_pressure_match_tolerance_hpa') or AIRCRAFT_DEFAULT_PRESSURE_MATCH_TOLERANCE_HPA})")
        logger.info('   aircraft vertical_interpolation: ' + vint)
        logger.info('   aircraft obs_density_box_deg: ' + (str(exp['aircraft_obs_density_box_deg']) + ' (per box and level)'
                                                            if exp.get('aircraft_obs_density_box_deg') else '(off)'))
        below = exp.get('aircraft_below_surface')
        logger.info('   aircraft below_surface: ' + (
            f"error + c x ln(p/sp_b)/{below['level_dlnp']:g} (GFS levels below the background surface), "
            f"c {below['inflation_per_level']}; reject below {below['max_depth_hpa']} hPa"
            if below else '(off)'))
        density = exp.get('aircraft_density_control')
        logger.info('   aircraft density_control: ' + (
            f"Jo weight min(1, {density['cap']:g}/n) per ({density['box_deg']:g} deg box, model level, "
            + (f"{density['time_hours']:g} h bin" if density['time_hours'] else 'obs slot')
            + f") for {density['variables']}" if density else '(off)'))
    logger.info('   gpsro_enabled: ' + ('bending angle' if exp.get('gpsro_enabled', False) else '(off)'))
    if exp.get('gpsro_enabled', False):
        logger.info(f"   gpsro satellites: {list(exp['gpsro_satellites'])}, monitored only: "
                    f"{list(exp['gpsro_monitor_satellites'])}")
        logger.info(f"   gpsro impact_height_range_km: {list(exp['gpsro_impact_height_range_km'])}, per satellite "
                    f"{exp['gpsro_satellite_height_limits_km']}, thinning_km: "
                    + (str(exp['gpsro_thinning_km']) if exp['gpsro_thinning_km'] else '(off)'))
        logger.info(f"   gpsro operator: refractivity {exp['gpsro_refractivity_constants']}, top_extrapolation_m "
                    f"{exp['gpsro_top_extrapolation_m']:g}, min_model_level {exp['gpsro_min_model_level']}, "
                    f"super_refraction " + (f"NBAM (sr_steps {exp['gpsro_sr_steps']})"
                                            if exp['gpsro_super_refraction'] else '(off)'))
        logger.info(f"   gpsro bg_check (RONBAM): {exp['gpsro_bg_check']}, error_inflation (RONBAMErrInflate): "
                    f"{exp['gpsro_error_inflation']}, error_scale: {exp['gpsro_error_scale']:g}, frozen_qc: "
                    f"{exp['gpsro_frozen_qc']}, checkpoint: "
                    f"{exp['gpsro_checkpoint']}")
    logger.info('   radiances: ' + (', '.join(
        f"{s} (bundle {exp[s + '_bundle']}{', monitor only' if exp.get(s + '_monitor_only') else ''})"
        for s in radiance_obs.enabled_sensors(exp)) or '(off)'))
    if exp['model_backend'] == 'aifs':
        pdry = _dry_mass_fixer_hpa(exp)
        logger.info('   dry_mass_fixer: ' + (f'{pdry} hPa (global-mean sp - g*tcw)' if pdry is not None else '(off)'))
    logger.info('   grid_interp: ' + str(exp.get('grid_interp', 'bilinear')))
    if exp['model_backend'] == 'fcn3':
        logger.info('   atmo_chunk_size: ' + str(exp.get('atmo_chunk_size', 2)))
    if 'bg_check' in exp: logger.info('   bg_check: ' + str(exp['bg_check']))
    if 'zthresh' in exp: logger.info('   zthresh: ' + str(exp['zthresh']))
    if 'zconst' in exp: logger.info('   zconst: ' + str(exp['zconst']))
    logger.info('   learn_rate: ' + str(exp['learn_rate']))
    logger.info('   weight_decay: ' + str(exp['weight_decay']))
    if 'beta1' in exp: logger.info('   beta1: ' + str(exp['beta1']))
    if 'beta2' in exp: logger.info('   beta2: ' + str(exp['beta2']))
    logger.info('   max_epoch: ' + str(exp['max_epoch']))
    logger.info('   start_factor: ' + str(exp['start_factor']))
    logger.info('   end_factor: ' + str(exp['end_factor']))
    logger.info('   warmup_steps: ' + str(exp['warmup_steps']))
    logger.info('   window_name: ' + str(exp['window_name']))
    logger.info('   suffix: ' + str(exp['suffix']))
    return


# ---------------------------------------------------------------------------
# model / grid
# ---------------------------------------------------------------------------

DEFAULT_DRY_MASS_TARGET_HPA = 983.2  # ERA5 global-mean sp - g*tcw, Jan-Mar 2015, 1-deg and 0.25-deg grids


def _dry_mass_fixer_hpa(exp):
    """The dry-mass fixer's target in hPa, or None when off: `dry_mass_fixer`
    (true/false, default false) switches it on, `dry_mass_target_hpa` sets the
    global-mean dry surface pressure (default DEFAULT_DRY_MASS_TARGET_HPA)."""
    on = exp.get('dry_mass_fixer', False)
    if not isinstance(on, bool):
        raise ValueError(f"dry_mass_fixer must be true or false (set the value with dry_mass_target_hpa), got {on!r}")
    if not on:
        return None
    pdry = float(exp.get('dry_mass_target_hpa', DEFAULT_DRY_MASS_TARGET_HPA))
    if not 900.0 <= pdry <= 1050.0:
        raise ValueError(f"dry_mass_target_hpa must be a dry surface pressure in hPa (~983), got {pdry!r}")
    return pdry


def _aifs_ic_reader(model):
    """The AIFS IC/verification reader: the model's own `ic_reader`
    (AIFS3ZarrModel: the training zarrs), else the module it names in
    `ic_module` (aifs3_ic for AIFS3Model), else aifs_ic. All three provide
    build_input_state(runner, date, cache_dir, lagged) and
    read_single_date_fields(runner, date, cache_dir)."""
    reader = getattr(model, 'ic_reader', None)
    if reader is not None:
        return reader
    return importlib.import_module(getattr(model, 'ic_module', 'aifs_ic'))


def aifs_attention(exp):
    """exp.aifs_attention, or, when unset on ROCm (no flash-attn build),
    'flex_sliding_window': the same sliding-window attention without
    flash-attn (backends/aifs/aifs_attention.py), so one config runs on an
    H100 and on an MI300X."""
    attention = exp.get('aifs_attention')
    if attention is None and getattr(torch.version, 'hip', None):
        attention = 'flex_sliding_window'
        logging.getLogger(__name__).info('aifs_attention: flex_sliding_window (ROCm, no flash-attn)')
    return attention


def get_model(exp):
    backend = exp['model_backend']
    if backend == 'aifs':
        _ensure_backend_on_path('aifs')
        # The aifs3 env (anemoi-inference >= 0.12, multi-dataset API; e.g. the
        # 1-degree aifs2-1deg-ic1 checkpoint) needs AIFS3Model; the aifs1/aifs2
        # envs keep AIFSModel. Chosen by the installed API, since each
        # checkpoint only loads in its own env anyway.
        import importlib.util
        kwargs = {}
        if importlib.util.find_spec('anemoi.inference.tensors') is not None:
            import aifs3_model as aifs_model
            model_class = aifs_model.AIFS3Model
            if exp.get('aifs_ic_source', 'grib') == 'training_zarr':
                # ICs, verification and loaded forcings from the checkpoint's
                # own training zarrs (backends/aifs/training_zarr.py)
                model_class = aifs_model.AIFS3ZarrModel
                kwargs['zarr_paths'] = exp.get('aifs_zarr_paths')
        elif exp.get('aifs_ic_source', 'grib') != 'grib':
            raise ValueError("exp.aifs_ic_source: training_zarr needs the aifs3 env (anemoi-inference >= 0.12)")
        else:
            import aifs_model
            model_class = aifs_model.AIFSModel
        model = model_class(
            checkpoint_path=exp['path_model'] + exp['model_name'],
            config_path=exp.get('aifs_config', 'aifs_inference.yaml'),
            device=exp.get('device', 'cuda'),
            autocast_dtype=_autocast_torch_dtype(exp, 'aifs'),
            compile_wrapper=exp.get('compile_wrapper', False),
            attention=aifs_attention(exp),
            **kwargs,
        )
        model.set_dry_mass_fixer(_dry_mass_fixer_hpa(exp))
        return model
    elif backend == 'fcn3':
        _ensure_backend_on_path('fcn3')
        import fcn3_model
        return fcn3_model.FCN3Model(
            package_root=exp['path_model'],
            device=exp.get('device', 'cuda'),
            atmo_chunk_size=exp.get('atmo_chunk_size', 2),
        )
    elif backend == 'sfno':
        # NVIDIA SFNO-73ch-small (NGC), run with makani in the fcstnet3 env;
        # path_model = the converted package dir (backends/sfno/ngc_cache/
        # sfno_73ch_small by default, see sfno_prefetch_checkpoint.py).
        _ensure_backend_on_path('sfno')
        import sfno_model
        return sfno_model.SFNOModel(
            package_root=exp.get('path_model', sfno_model.DEFAULT_PACKAGE),
            device=exp.get('device', 'cuda'),
            latent_block=exp.get('sfno_latent_block', -2),
            autocast_dtype=_autocast_torch_dtype(exp, 'sfno'),
        )
    elif backend == 'aurora':
        _ensure_backend_on_path('aurora')
        import aurora_model
        return aurora_model.AuroraModel(
            package_root=exp['path_model'],
            device=exp.get('device', 'cuda'),
            autocast_dtype=_autocast_torch_dtype(exp, 'aurora'),
            compile_wrapper=exp.get('compile_wrapper', False),
        )
    elif backend == 'ace2':
        _ensure_backend_on_path('ace2')
        import ace2_model
        return ace2_model.ACE2Model(
            checkpoint_path=exp['path_model'] + exp.get('model_name', 'ace2_era5_ckpt.tar'),
            forcing_dir=exp.get('forcing_dir', exp['path_model'] + 'forcing_data/'),
            device=exp.get('device', 'cuda'),
        )
    elif backend == 'ngcm':
        # JAX model (ngcm-train's NeuralGCM-style TL63 model) behind the
        # torch interface via backends/jax_bridge.py; ngcm-torch env
        # (run_ngcm.sh).
        _ensure_backend_on_path('ngcm')
        import ngcm_model
        return ngcm_model.NGCMModel(
            exp_dir=exp['ngcm_exp'],
            step=int(exp['ngcm_step']),
            data_dir=exp['ngcm_data'],
            ngcm_train_path=exp.get('ngcm_train_path', '/scratch4/BMC/gsienkf/whitaker/python/ngcm-train'),
            device=exp.get('device', 'cuda'),
            use_ema=exp.get('ngcm_use_ema', True),
            state_scales=exp.get('ngcm_state_scales'),
        )
    elif backend == 'neuralgcm':
        # the official NeuralGCM checkpoint (ngcm-torch env, run_ngcm.sh)
        _ensure_backend_on_path('neuralgcm')
        import neuralgcm_model
        return neuralgcm_model.NeuralGCMModel(
            checkpoint_path=exp['neuralgcm_checkpoint'],
            input_dir=exp['neuralgcm_input_dir'],
            device=exp.get('device', 'cuda'),
            state_scales=exp.get('neuralgcm_state_scales'),
            ngcm_train_path=exp.get('ngcm_train_path', '/scratch4/BMC/gsienkf/whitaker/python/ngcm-train'),
        )
    elif backend == 'graphcast':
        # GraphCast_small (graphcast-torch env, run_graphcast.sh)
        _ensure_backend_on_path('graphcast')
        import graphcast_model
        return graphcast_model.GraphCastModel(
            checkpoint_path=exp['graphcast_checkpoint'],
            stats_dir=exp['graphcast_stats_dir'],
            input_dir=exp['graphcast_input_dir'],
            device=exp.get('device', 'cuda'),
            frozen=exp.get('graphcast_frozen'),
        )
    raise ValueError(f"unknown model_backend {backend!r} (expected 'aifs', 'fcn3', 'aurora', 'ace2', 'sfno', 'ngcm', 'neuralgcm', or 'graphcast')")


def get_grid_interpolator(model, exp):
    """AIFS's N320 reduced Gaussian grid defaults to
    aifs_grid.ReducedGaussianBilinearInterpolator (row-wise bilinear,
    exact for linear fields, ~5-100x smaller error on smooth fields);
    `grid_interp: 'kdtree'` selects the k-d-tree/k-NN inverse-distance
    scheme used by every AIFS result before 2026-10-08. FCN3's and Aurora's regular grids both
    default to the exact, ~50x-faster BilinearGridInterpolator -- see
    fcn3_grid.py's module docstring and verify_bilinear_grid_interp.py (in
    the original long-window-4dvar-fcstnetv3 repo) for the
    ported-from-NeuralGCM math and the correctness/speed checks.
    `grid_interp: 'kdtree'` in the config falls back to the k-d-tree
    implementation for either regular-grid backend too (kept as an A/B
    check; there's no reason to use it for a regular grid)."""
    backend = exp['model_backend']
    if backend == 'aifs':
        _ensure_backend_on_path('aifs')
        import aifs_grid
        # default 'bilinear' (row-wise reduced-Gaussian) since 2026-10-08;
        # set 'kdtree' to reproduce earlier AIFS results
        kind = exp.get('grid_interp', 'bilinear')
        if kind == 'bilinear':
            return aifs_grid.ReducedGaussianBilinearInterpolator(model.lons, model.lats)
        if kind == 'kdtree':
            return aifs_grid.GridInterpolator(model.lons, model.lats)
        raise ValueError(f"unknown grid_interp kind: {kind!r} (expected 'bilinear' or 'kdtree')")
    elif backend in ('fcn3', 'aurora', 'sfno', 'graphcast'):
        # GraphCast's 1-degree grid is regular with pole rows too.
        # Aurora shares FCN3's regular-grid machinery directly (same 0.25deg
        # ERA5 grid, just 720 rather than 721 rows -- fcn3_grid.py's classes
        # derive nlat/nlon from the data itself). Deliberately imports from
        # backends/fcn3/ even when backend=='aurora' -- the one intentional
        # exception to "each backend's imports stay in its own directory":
        # fcn3_grid.py's own dependencies (numpy/torch/scipy) are already
        # present in both envs, so this carries none of the cross-backend
        # dependency risk _ensure_backend_on_path exists to avoid.
        _ensure_backend_on_path('fcn3')
        import fcn3_grid
        kind = exp.get('grid_interp', 'bilinear')
        if kind == 'bilinear':
            return fcn3_grid.BilinearGridInterpolator(model.lons, model.lats)
        if kind == 'kdtree':
            return fcn3_grid.GridInterpolator(model.lons, model.lats)
        raise ValueError(f"unknown grid_interp kind: {kind!r} (expected 'bilinear' or 'kdtree')")
    elif backend in ('ace2', 'ngcm', 'neuralgcm'):
        # F90 (ACE2) / TL63 (NGCM) Gaussian grids: unevenly spaced latitudes, so fcn3_grid's
        # uniform-latitude BilinearGridInterpolator doesn't apply --
        # ace2_grid's rectilinear version is the same scheme on the real
        # latitudes. 'kdtree' falls back to fcn3_grid.GridInterpolator.
        kind = exp.get('grid_interp', 'bilinear')
        if kind == 'bilinear':
            _ensure_backend_on_path('ace2')
            import ace2_grid
            return ace2_grid.RectilinearBilinearInterpolator(model.lons, model.lats)
        if kind == 'kdtree':
            _ensure_backend_on_path('fcn3')
            import fcn3_grid
            return fcn3_grid.GridInterpolator(model.lons, model.lats)
        raise ValueError(f"unknown grid_interp kind: {kind!r} (expected 'bilinear' or 'kdtree')")
    raise ValueError(f"unknown model_backend {backend!r} (expected 'aifs', 'fcn3', 'aurora', 'ace2', 'sfno', 'ngcm', 'neuralgcm', or 'graphcast')")


# ---------------------------------------------------------------------------
# initial conditions / verification
# ---------------------------------------------------------------------------

def get_input(exp, model, logger):
    """Get the initial model state.

    AIFS: two lagged time levels packed into one tensor, with forcings
    living inside the packed state itself (refreshed automatically by
    `model.advance()`). FCN3: a single physical-space time level
    (`n_history == 0` is hard-enforced by the checkpoint).
    """
    backend = exp['model_backend']
    date = exp['date']
    cache_dir = exp.get('ic_cache', exp['path_output'] + 'ic_cache/')

    if exp['restart_window']:
        ic_file = exp['rpath'] + date + '_optimal_inputs_' + exp['ic_suffix'] + '.pkl'
        logger.info('restarting from this initial condition file: ' + ic_file)
        with open(ic_file, 'rb') as handle:
            input_encoded = pickle.load(handle)
        # A pickled state carries only the packed tensor + date; per-process
        # bookkeeping model.advance() depends on for determinism (AIFS's
        # anemoi Runner input-tensor cache; FCN3's stochastic-noise state)
        # is not part of the pickle -- rebuild it.
        input_encoded = model.prime_from_state(input_encoded)
        # the restarted cycle's aircraft VarBC coefficients (read by
        # get_aircraft only when observations.aircraft.bias_correction is on)
        exp['aircraft_bias_restart_file'] = exp['rpath'] + date + '_aircraft_bias_' + exp['ic_suffix'] + '.json'
        exp['restart_window'] = False
    else:
        back_date = add_hours(date, -exp['nhrs_back'])
        logger.info('perfect model experiment: making initial condition from ERA5: ' + back_date)
        back_dt = _to_utc_datetime(back_date, backend)
        if backend == 'aifs':
            _ensure_backend_on_path('aifs')
            aifs_ic = _aifs_ic_reader(model)
            input_state = aifs_ic.build_input_state(model.runner, back_dt, cache_dir, lagged=True)
        elif backend == 'fcn3':
            _ensure_backend_on_path('fcn3')
            import fcn3_ic
            input_state = fcn3_ic.build_input_state(back_dt, cache_dir)
        elif backend == 'sfno':
            # FCN3's cached ERA5 fields + a small per-date 'sp' file (sfno_ic.py)
            _ensure_backend_on_path('sfno')
            import sfno_ic
            input_state = sfno_ic.build_input_state(back_dt, cache_dir)
        elif backend == 'aurora':
            _ensure_backend_on_path('aurora')
            import aurora_ic
            input_state = aurora_ic.build_input_state(back_dt, cache_dir)
        elif backend == 'ace2':
            # ICs are prefetched from a LOGIN node (ace2ic env):
            # `python backends/ace2/ace2_ic.py YYYY-MM-DDTHH` -- this only
            # reads the cached netCDF.
            _ensure_backend_on_path('ace2')
            import ace2_ic
            input_state = ace2_ic.build_input_state(back_dt, cache_dir)
        elif backend in ('ngcm', 'neuralgcm', 'graphcast'):
            # read straight from local files (ngcm_data zarr / neuralgcm and
            # graphcast per-time netCDFs) -- no login-node prefetch needed.
            input_state = model.read_inputs(back_dt)
        else:
            raise ValueError(f"unknown model_backend {backend!r} (expected 'aifs', 'fcn3', 'aurora', 'ace2', 'sfno', 'ngcm', 'neuralgcm', or 'graphcast')")
        input_encoded = model.prepare_initial_state(input_state, back_dt)
        dt_hours = exp['nhrs_back']
        logger.info('generating input state from a forecast...')
        input_encoded = model.advance(input_encoded, steps=int(round(dt_hours / (model.timestep.total_seconds() / 3600))))

    return input_encoded, exp


def z500_field(decoded, nlev500):
    """500 hPa geopotential (m^2/s^2, (n_points,)) from a decode_state dict or
    a get_verif dict: a backend-supplied 'z500' if present (ACE2 -- its own
    h500 output / ERA5 z500, since its pressure-level 'geopotential' is only
    a hydrostatic derivation), else the pressure-level 'geopotential' family
    at index nlev500 (AIFS/FCN3/Aurora)."""
    if 'z500' in decoded:
        return decoded['z500']
    return decoded['geopotential'][nlev500, :]


def get_verif(exp, model, logger, date_override=None):
    """Get the ERA5 verification state at the window's start date (used for
    the ps-obs forward operator's orography and the driver's z500 diagnostic).

    `date_override` (a '%Y-%m-%dT%H' string) fetches truth at a date other than
    `exp['date']`. Used for the z500 before/after
    diagnostic, whose analysis is valid at `window_start + dt_verif`, not
    `window_start` -- the driver scores it against ERA5 truth fetched there.
    """
    backend = exp['model_backend']
    date = date_override if date_override is not None else exp['date']
    cache_dir = exp.get('ic_cache', exp['path_output'] + 'ic_cache/')
    logger.info('reading verification (ERA5) data for ' + date)
    date_dt = _to_utc_datetime(date, backend)

    verif_ic = {}
    if backend == 'aifs':
        _ensure_backend_on_path('aifs')
        aifs_ic = _aifs_ic_reader(model)
        raw_fields = aifs_ic.read_single_date_fields(model.runner, date_dt, cache_dir)
        # Single-date snapshot: pack directly rather than through
        # model.prepare_initial_state() (which expects a full
        # multi_step-length state), mirroring AIFSModel.decode_state()'s
        # per-level stacking and base-name aliasing.
        raw = {
            name: torch.as_tensor(np.asarray(field), dtype=torch.float32, device=model.device)
            for name, field in raw_fields.items()
        }
        for base, levels in model._levels_by_base.items():
            names = [f"{base}_{lev}" for lev, _ in levels]
            if all(n in raw for n in names):
                verif_ic[base] = torch.stack([raw[n] for n in names], dim=0)
        for name in model._single_by_base:
            # AIFS's checkpoint has a real orography INPUT column read under
            # the raw 'z' (surface geopotential) name -- resolve it the same
            # way any other model input is resolved.
            src = "z" if name == "geopotential_at_surface" else name
            if src in raw:
                verif_ic[name] = raw[src]
    elif backend in ('fcn3', 'sfno'):
        # same 721x1440 grid and channel naming; SFNO's reader adds native 'sp'
        if backend == 'sfno':
            _ensure_backend_on_path('sfno')
            import sfno_ic as ic_module
        else:
            _ensure_backend_on_path('fcn3')
            import fcn3_ic as ic_module
        raw_fields = ic_module.read_single_date_fields(date_dt, cache_dir)
        # decode_state's flat n_points convention (see FCN3Model.decode_state)
        # is a row-major flatten of the native (721, 1440) grid -- flatten
        # here too so verif_ic's tensors line up with decoded model fields.
        raw = {
            name: torch.as_tensor(np.asarray(field), dtype=torch.float32, device=model.device).reshape(-1)
            for name, field in raw_fields.items()
        }
        for base, levels in model._levels_by_base.items():
            names = [f"{base}{lev}" for lev, _ in levels]
            if all(n in raw for n in names):
                verif_ic[base] = torch.stack([raw[n] for n in names], dim=0)
        for name in model._single_by_base:
            if name in raw:
                verif_ic[name] = raw[name]
        # FCN3 has no orography INPUT channel (unlike AIFS) -- fcn3_ic.py
        # fetches ERA5's own surface geopotential directly as an extra
        # field specifically to give the ps-obs QC code a
        # 'geopotential_at_surface' to compare station elevations against.
        verif_ic['geopotential_at_surface'] = raw['geopotential_at_surface']
    elif backend == 'aurora':
        _ensure_backend_on_path('aurora')
        import aurora_ic
        raw_fields = aurora_ic.read_single_date_fields(date_dt, cache_dir)
        # aurora_ic.py already returns atmos fields pre-stacked per family
        # (13, 720, 1440), in the same descending-level order as
        # model._levels_by_base -- no per-level key assembly needed here,
        # unlike AIFS/FCN3's flat per-level keys.
        for base in model._levels_by_base:
            if base in raw_fields:
                arr = torch.as_tensor(raw_fields[base], dtype=torch.float32, device=model.device)
                verif_ic[base] = arr.reshape(arr.shape[0], -1)  # (13, n_points)
        for name in model._single_by_base:
            if name in raw_fields:
                verif_ic[name] = torch.as_tensor(
                    raw_fields[name], dtype=torch.float32, device=model.device
                ).reshape(-1)
        # Like FCN3 (and unlike AIFS), Aurora's own checkpoint-bundled
        # orography is static, not a per-date fetch -- aurora_ic.py fetches
        # ERA5's own surface geopotential fresh, as an extra field, rather
        # than relying on the unverified assumption that Aurora's static
        # 'z' equals real ERA5 orography (see aurora_ic.py's docstring).
        verif_ic['geopotential_at_surface'] = torch.as_tensor(
            raw_fields['geopotential_at_surface'], dtype=torch.float32, device=model.device
        ).reshape(-1)
    elif backend == 'ace2':
        # Orography for the ps-obs QC/station reduction: ACE2's OWN static
        # HGTsfc (what its PRESsfc is consistent with), not a separate ERA5
        # fetch. Truth for the z500 diagnostic: ERA5 z500/t850 conservatively
        # regridded to F90 (prefetched from a login node:
        # `python backends/ace2/ace2_ic.py --verif YYYY-MM-DDTHH`), stored
        # under 'z500' so the driver compares it with ACE2's own h500.
        _ensure_backend_on_path('ace2')
        import ace2_ic
        verif_ic['geopotential_at_surface'] = model.surface_geopotential
        truth = ace2_ic.load_verif(date_dt, cache_dir)
        verif_ic['z500'] = GRAV * torch.as_tensor(truth['h500'], dtype=torch.float32, device=model.device).reshape(-1)
        verif_ic['TMP850'] = torch.as_tensor(truth['TMP850'], dtype=torch.float32, device=model.device).reshape(-1)
    elif backend == 'ngcm':
        # Orography: the model's own T63 orography (what its ps is consistent
        # with). Truth for the z500 diagnostic: ERA5 z500 on the model grid
        # from the store's pressure.zarr.
        verif_ic['geopotential_at_surface'] = model.surface_geopotential
        verif_ic['z500'] = model.read_z500(date_dt)
    elif backend in ('neuralgcm', 'graphcast'):
        # ERA5 z500 and surface geopotential from the per-time input file.
        verif_ic.update(model.read_verif(date_dt))
    else:
        raise ValueError(f"unknown model_backend {backend!r} (expected 'aifs', 'fcn3', 'aurora', 'ace2', 'sfno', 'ngcm', 'neuralgcm', or 'graphcast')")

    if "z" in verif_ic:
        verif_ic["geopotential"] = verif_ic["z"]
    if "t" in verif_ic:
        verif_ic["temperature"] = verif_ic["t"]
    if "q" in verif_ic:
        verif_ic["specific_humidity"] = verif_ic["q"]
    if "sp" in verif_ic:
        verif_ic["surface_pressure"] = verif_ic["sp"]
    return verif_ic


def reset_skt_over_ocean(model, model_state, verif_ic, lsm_threshold=0.5, extra_vars=()):
    """AIFS and Aurora only -- never called for FCN3 (load_config rejects
    `reset_skt_ocean: True` under `model_backend: 'fcn3'` up front, since
    FCN3 has no `skt`/`lsm` decode_state field at all).

    Overwrite `model_state`'s `skt` (skin temperature) at ocean grid points
    (`lsm < lsm_threshold`) with fresh ERA5 truth from `verif_ic`, at both
    lagged time levels, instead of letting the model's own carried-forward/
    predicted skt persist there across DA cycles.

    This checkpoint has no separate SST or sea-ice variable -- `skt` is its
    only surface-temperature-like prognostic field, covering land, ocean, and
    ice alike (checked directly against the checkpoint metadata: `sst` does
    not appear anywhere in it, including training provenance). ECMWF's own
    operational/ERA5 `skt` field is already defined as the SST analysis over
    open ocean (land-sea-mask-blended upstream of this whole pipeline, not by
    any code here), so resetting `skt` at ocean points from ERA5 is the
    closest available proxy for "reset SST from ERA5 every analysis time" --
    see the long-window-4dvar-aifsv2 repo's CLAUDE.md. The AIFS-single
    checkpoints have no sea-ice variable (`lsm` is a static land-sea mask,
    constant in time, with no time-varying ice-extent field to reset).

    `extra_vars` (`exp.reset_ocean_vars`): further fields reset the same way,
    at the same ocean points, from `verif_ic` -- for checkpoints that carry
    them as prognostics, e.g. `[siconc]` for the 37-level T1 model, whose
    sea ice would otherwise drift from cycle to cycle. A listed field the
    model or `verif_ic` lacks is an error.

    `lsm` is itself part of the packed state (constant across both time
    levels and across the whole rollout), so no extra fetch is needed for
    the mask -- only `skt`'s replacement values come from `verif_ic`.

    Indexes the `(1, multi_step, n_points, n_vars)` ('channels_last')
    packing directly -- this function is only ever reachable for AIFS or
    Aurora (both use this same layout, just with different `n_points`/
    `n_vars` counts; see this module's docstring), never FCN3, so it
    doesn't need to branch on `model.state_layout` the way backend-agnostic
    code in this file does.
    """
    skt_idx = model.resolve_columns("skt")[0]
    lsm_idx = model.resolve_columns("lsm")[0]
    state = model_state.state.clone()
    ocean_mask = state[0, 0, :, lsm_idx] < lsm_threshold  # constant across time levels
    skt_era5 = verif_ic["skt"].to(device=state.device, dtype=state.dtype)
    skt_col = state[0, :, :, skt_idx]  # (multi_step, n_points)
    state[0, :, :, skt_idx] = torch.where(ocean_mask, skt_era5, skt_col)
    for var in extra_vars:
        cols = model.resolve_columns(var)
        if len(cols) != 1 or var not in verif_ic:
            raise ValueError(f"reset_ocean_vars: {var!r} must be a single-level model field present in the ERA5 verification")
        values = verif_ic[var].to(device=state.device, dtype=state.dtype)
        state[0, :, :, cols[0]] = torch.where(ocean_mask, values, state[0, :, :, cols[0]])
    return model.wrap_state(state, model_state.date)


def reset_vars_from_era5(model, model_state, verif_ic, variables):
    """Overwrite the listed single-level fields (`exp.reset_all_vars`, e.g.
    `[sd]`, snow depth) with ERA5 from `verif_ic` at every grid point and
    both lagged time levels -- for slow land fields a checkpoint carries as
    prognostics, which otherwise drift from cycle to cycle. Off by default.
    A listed field the model or `verif_ic` lacks is an error."""
    state = model_state.state.clone()
    for var in variables:
        cols = model.resolve_columns(var)
        if len(cols) != 1 or var not in verif_ic:
            raise ValueError(f"reset_all_vars: {var!r} must be a single-level model field present in the ERA5 verification")
        state[0, :, :, cols[0]] = verif_ic[var].to(device=state.device, dtype=state.dtype)
    return model.wrap_state(state, model_state.date)


def hydrostatic_adjust(model, model_state, rebuild_z=False, reset_sp=False, p_top=100.0, logger=None):
    """Hydrostatic reset of an analysis before it seeds the next cycle
    (`exp.hydrostatic_rebuild_z` / `exp.reset_sp_from_z`; AIFS, channels_last
    layout). Only the NEWEST time level of the packed state is changed; the
    older ones were adjusted when they were newest.

    rebuild_z: geopotential from the lowest above-ground level up to `p_top`
      (hPa) is rebuilt from T and q with the hypsometric equation (trapezoidal
      in ln p, Tv = T (1 + 0.608 q), q = 0 on levels without q). Levels above
      `p_top` are shifted by the change at `p_top` (their thicknesses kept);
      the anchor level and levels below ground are unchanged. In cycled
      T1-TEND2Z analyses the T-derived layer thicknesses are about twice as
      accurate as the analyses' own z differences, which carry level-to-level
      noise.
    reset_sp: surface pressure is replaced by the ps diagnosed from the
      (rebuilt) z at the model orography (`get_surface_pressure`, log p
      linear in geopotential). In cycled T1-TEND2Z-B2 analyses that ps is
      0.94 hPa rms from ERA5, against 3.48 hPa for the model's own sp.
    """
    if not (rebuild_z or reset_sp):
        return model_state
    if getattr(model, 'state_layout', None) != 'channels_last':
        raise NotImplementedError('hydrostatic_adjust supports the AIFS (channels_last) state layout only')
    state = model_state.state.clone()
    x = state[0, -1].to(torch.float64)  # (n_points, n_vars)
    zc, tc = model.resolve_columns('z'), model.resolve_columns('t')
    pz, pt = model.pressure_levels('z'), model.pressure_levels('t')
    if not np.array_equal(pz, pt):
        raise ValueError('hydrostatic_adjust needs t and z on the same pressure levels')
    qlev = {float(p): c for p, c in zip(model.pressure_levels('q'), model.resolve_columns('q'))}
    p = torch.as_tensor(pz.astype(np.float64), device=x.device)  # descending (surface first)
    phi, t = x[:, zc].T, x[:, tc].T  # (L, N)
    q = torch.stack([x[:, qlev[float(pp)]] if float(pp) in qlev else torch.zeros_like(x[:, 0]) for pp in pz])
    spc = model.resolve_columns('sp')[0]
    sp = x[:, spc] / 100.0  # hPa
    if rebuild_z:
        rd = 287.05
        tv = t * (1 + 0.608 * q)
        dlnp = torch.log(p[:-1] / p[1:])[:, None]
        th = rd * 0.5 * (tv[1:] + tv[:-1]) * dlnp  # (L-1, N) geopotential thickness of each layer
        above = p[:, None] <= sp[None, :]  # level above ground
        k0 = torch.argmax(above.to(torch.int8), dim=0)  # lowest above-ground level (the anchor)
        ktop = int(torch.nonzero(p >= p_top)[-1])
        n = torch.arange(phi.shape[1], device=x.device)
        nlev = phi.shape[0]
        lay = torch.arange(nlev - 1, device=x.device)[:, None]
        use = (lay >= k0[None, :]) & (lay < ktop)  # layers from the anchor up to p_top
        cum = torch.cat([torch.zeros_like(phi[:1]), torch.cumsum(torch.where(use, th, 0.), 0)])
        cum = cum - cum[k0, n][None, :]
        lev = torch.arange(nlev, device=x.device)[:, None]
        new = torch.where((lev > k0[None, :]) & (lev <= ktop), phi[k0, n][None, :] + cum, phi)
        shift = new[ktop] - phi[ktop]
        new = torch.where(lev > ktop, phi + shift[None, :], new)
        if logger is not None:
            d = (new - phi) / GRAV
            shown = [v for v in (850, 500, 250, 100) if v in list(pz)]
            logger.info('hydrostatic_adjust: z rebuild change rms (m) ' + ' '.join(
                f'z{v} {float(d[list(pz).index(v)].pow(2).mean().sqrt()):.2f}' for v in shown))
        phi = new
        x[:, zc] = phi.T
    if reset_sp:
        oro = x[:, model.resolve_columns('geopotential_at_surface')[0]]
        ps = get_surface_pressure(p.to(phi.dtype), phi, oro)  # hPa
        if logger is not None:
            logger.info('hydrostatic_adjust: sp reset change rms %.3f hPa', float((ps - sp).pow(2).mean().sqrt()))
        x[:, spc] = ps * 100.0
    state[0, -1] = x.to(state.dtype)
    return model.wrap_state(state, model_state.date)


def get_psobs(exp, model, logger, grid_interp):
    """Read the ps observations spanning the window from the normalized,
    cycle-partitioned PREPBUFR parquet archive (`exp['obspath']` is the
    archive root, e.g. `.../prepbufr_to_parquet/data/prepbufr_parquet/`;
    see `psobs_parquet.py` and `docs/integrate_multiple_parquetobs.md`).

    Entirely backend-agnostic (only uses `model.device`/`model.timestep`/
    `grid_interp.weights`). Obs are sampled every `dt_obs` hours (default
    `dt_verif`), which may be finer than the model's 6h timestep. Each obs
    slot `j` (time `t_j = j*dt_obs`) is tagged with the lower bracketing 6h
    model-step index `step_lo[j]` and the in-step fraction `alpha[j] in [0,
    1]`, so the loss / diagnostics code can linearly interpolate the model
    state in time between steps `step_lo` and `step_lo+1` before applying
    the forward operator. `dt_obs == dt_verif` reproduces the mainline (one
    slot per 6h step, `alpha == 0` everywhere).
    """
    n_verif = exp['n_verif']
    dt_verif = exp['dt_verif']
    dt_obs = exp['dt_obs']
    timestep_h = int(round(model.timestep.total_seconds() / 3600))
    n_steps = n_verif * dt_verif // timestep_h          # total 6h model steps in the window
    n_obs = n_verif * dt_verif // dt_obs + 1            # number of obs slots (inclusive of both ends)
    obspath = exp['obspath']
    oberrstart = exp.get('oberrstart', 0.)
    if oberrstart > 0:
        logger.info('ob error at start of window:' + str(oberrstart))
    oberrdeltaperday = exp.get('oberrdeltaperday', 0.)
    if oberrdeltaperday > 0:
        logger.info('ob error increase per day:' + str(oberrdeltaperday))
    date = exp['date']
    device = model.device
    psobs_traj = {}
    psobs_datestrings = []
    vdate = copy.copy(date)
    verification_times = []
    for j in range(n_obs):
        yyyymmddhh = get_YYYYMMDDHH(vdate)
        psobs_datestrings.append(yyyymmddhh)
        verification_times.append(vdate)
        vdate = add_hours(vdate, dt_obs)

    from psobs_parquet import load_psobs_parquet
    # Default 0.5h, matching the legacy psobs1_*.txt archive's own generator
    # (/scratch3/NCEPDEV/da/Jeffrey.Whitaker/psobs/read_ps_prepbufr1.py:
    # halfwindow = 1800s = 0.5h) -- dt_obs-independent, so every mainline
    # ps-only config's behavior is unchanged by this PR unless it opts in.
    # A dt_obs/2 tolerance (tiling the window edge to edge with no gaps,
    # capturing every archived report -- see docs/integrate_
    # multiple_parquetobs.md) was tried as the new default instead, but
    # reviewed as an unvalidated ~6x change in assimilated-ob count
    # for every ps-only run at the mainline dt_obs: 6 (jc_ps_weight/
    # weight_decay were tuned at the old count) -- pass
    # observations.psobs.time_tolerance_hours: <dt_obs/2 value> explicitly to
    # get that behavior instead. raobs has no pre-existing mainline default
    # to preserve, so its own time_tolerance_hours below still defaults to
    # dt_obs/2.
    time_tolerance_hours = exp.get('psobs_time_tolerance_hours', 0.5)
    parquet_data = load_psobs_parquet(
        obspath,
        verification_times,
        time_tolerance_hours,
        prepbufr_classes=exp.get('psobs_prepbufr_classes', ('ADPSFC', 'SFCSHP')),
        report_types=exp.get('psobs_report_types', (180, 181, 187)),
        quality_mark_max=exp.get('psobs_quality_mark_max', 4),
        observation_error_std_hpa=exp.get('surface_pressure_error_std_hpa', 1.),
        use_source_error=exp.get('psobs_use_source_error', False),
        logger=logger,
    )
    nobs_list = [arr.size for arr in parquet_data['ob']]
    if 'nobs_max' in exp:
        nobs_max = exp['nobs_max']
    else:
        nobs_max = max(nobs_list)
    logger.info('max number of obs at each slot in window:' + str(nobs_max))

    for k in ['obtype', 'lon', 'lat', 'elev', 'ob', 'oberr', 'oberr_qc']:
        if k in ('ob', 'elev'):
            psobs_traj[k] = torch.zeros((n_obs, nobs_max), dtype=torch.float32, device=device)
        elif k == 'obtype':
            psobs_traj[k] = torch.full((n_obs, nobs_max), 999, device=device)
        else:
            psobs_traj[k] = torch.full((n_obs, nobs_max), 1.e10, dtype=torch.float32, device=device)
    psobs_traj['n_valid'] = torch.as_tensor(nobs_list, dtype=torch.int32, device=device)

    for j in range(n_obs):
        nobs = nobs_list[j]
        if nobs > nobs_max:
            raise ValueError(
                'psobs slot ' + str(j) + ' has ' + str(nobs)
                + ' observations, exceeding configured nobs_max ' + str(nobs_max) + '.'
            )
        psobs_traj['obtype'][j, :nobs] = torch.as_tensor(parquet_data['obtype'][j], device=device)
        psobs_traj['lon'][j, :nobs] = torch.as_tensor(parquet_data['lon'][j], dtype=torch.float32, device=device)
        psobs_traj['lat'][j, :nobs] = torch.as_tensor(parquet_data['lat'][j], dtype=torch.float32, device=device)
        psobs_traj['elev'][j, :nobs] = torch.as_tensor(parquet_data['elev'][j], dtype=torch.float32, device=device)
        psobs_traj['ob'][j, :nobs] = torch.as_tensor(parquet_data['ob'][j], dtype=torch.float32, device=device)
        tday = j * dt_obs / 24.
        if oberrstart > 0:
            base_err = torch.full((nobs,), float(oberrstart), dtype=torch.float32, device=device)
        else:
            base_err = torch.as_tensor(parquet_data['oberr'][j], dtype=torch.float32, device=device)
        psobs_traj['oberr'][j, :nobs] = base_err + oberrdeltaperday * tday
        # start-of-window error, without the oberrdeltaperday growth -- used by
        # the gross check instead of 'oberr' when qc_fixed_oberr is set
        psobs_traj['oberr_qc'][j, :nobs] = base_err
    logger.info('ps ob times:' + str(psobs_datestrings))

    # Per-slot time-bracketing metadata: step_lo = floor(t_j / 6h), alpha =
    # the leftover fraction into that 6h step. The final slot lands exactly on
    # step n_steps (alpha would be 0 with no upper bracket) -- pin it to
    # (n_steps-1, alpha=1) instead so every slot has a valid (step_lo,
    # step_lo+1) pair.
    step_lo, alpha = [], []
    for j in range(n_obs):
        t_hours = j * dt_obs
        s = t_hours // timestep_h
        a = (t_hours - s * timestep_h) / timestep_h
        if s >= n_steps:
            s, a = n_steps - 1, 1.0
        step_lo.append(int(s))
        alpha.append(float(a))
    psobs_traj['step_lo'] = torch.as_tensor(step_lo, dtype=torch.int64, device=device)
    psobs_traj['alpha'] = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    psobs_traj['n_steps'] = n_steps
    logger.info('ps ob slot step_lo:' + str(step_lo))
    logger.info('ps ob slot alpha:' + str([round(a, 4) for a in alpha]))

    # Precompute k-NN obs->grid interpolation indices/weights once per window
    # (not per epoch): the loss function's inner loop then does a fixed
    # gather + fixed-weight dot product, never a repeated tree query.
    idx_list, wts_list = [], []
    lon_np = psobs_traj['lon'].detach().cpu().numpy()
    lat_np = psobs_traj['lat'].detach().cpu().numpy()
    for j in range(n_obs):
        idx, wts = grid_interp.weights(lon_np[j], lat_np[j], k=4, device=device)
        idx_list.append(idx)
        wts_list.append(wts)
    psobs_traj['interp_idx'] = torch.stack(idx_list, dim=0)  # (n_obs, nobs_max, k)
    psobs_traj['interp_wts'] = torch.stack(wts_list, dim=0)

    return psobs_traj


def _raobs_vertical_interp_weights(levels_hpa_base, pressure):
    """JEDI/UFO VertInterp's own 'log-linear' bracket (`vert_interp_weights`
    in ufo/utils/vert_interp.F90): for each (model level L, station)
    element of `pressure` -- the real reported pressure of whichever raw
    observation `raobs_parquet.py`'s 'log-linear' mode assigned to model
    level L -- find the ADJACENT model level (L-1 or L+1, whichever side
    the real pressure actually falls on) and the ln(p) blend weight toward
    it. `levels_hpa_base` is `model.pressure_levels(base)` (1D, any
    monotonic order); `pressure` is 2D, shape `(len(levels_hpa_base),
    n_stations)`, NaN where there is no observation at that cell.

    Returns `(neighbor_idx, alpha)`, both shaped like `pressure`: alpha in
    [0, 1] (0 = no correction needed, exactly at level L; 1 = fully at the
    neighbor). Out of the model's own top/bottom level, or no observation
    at this cell (NaN pressure): `neighbor_idx = L` (self), `alpha = 0` --
    clamp-extrapolate to the edge level's own value, never reject, exactly
    JEDI's own boundary rule. See docs/integrate_multiple_parquetobs.md.
    """
    levels_hpa_base = np.asarray(levels_hpa_base, dtype=np.float64)
    return _vertical_interp_weights(levels_hpa_base, np.arange(levels_hpa_base.size)[:, None], pressure)


def _nearest_level_index(levels_hpa_base, pressure):
    """Index of the model level nearest each pressure, by raw hPa distance
    (first on a tie) -- the same snapping raobs_parquet.py's 'nearest'/
    'log-linear' modes use. NaN pressure gives 0."""
    levels_hpa_base = np.asarray(levels_hpa_base, dtype=np.float64)
    pressure = np.asarray(pressure, dtype=np.float64)
    safe = np.where(np.isfinite(pressure), pressure, levels_hpa_base[0])
    return np.argmin(np.abs(safe[..., None] - levels_hpa_base), axis=-1).astype(np.int64)


def _vertical_interp_weights(levels_hpa_base, level_idx, pressure):
    """`_raobs_vertical_interp_weights`'s log-linear bracket for an
    observation at real pressure `pressure` that was snapped to model level
    `level_idx` (both broadcast to one shape): returns `(neighbor_idx,
    alpha)` so that H(x) = (1 - alpha) * x[level_idx] + alpha *
    x[neighbor_idx]. Shared by raobs (level_idx = every model level) and
    aircraft (level_idx = each point's own nearest level)."""
    levels_hpa_base = np.asarray(levels_hpa_base, dtype=np.float64)
    pressure = np.asarray(pressure, dtype=np.float64)
    n_levels = levels_hpa_base.size
    level_idx = np.broadcast_to(np.asarray(level_idx, dtype=np.int64), np.broadcast(level_idx, pressure).shape)
    own_lnp = np.log(levels_hpa_base)[level_idx]
    finite = np.isfinite(pressure)
    safe_pressure = np.where(finite, pressure, levels_hpa_base[level_idx])
    ob_lnp = np.log(safe_pressure)
    cmp = ob_lnp - own_lnp
    increasing = levels_hpa_base[-1] > levels_hpa_base[0]
    same_direction = (cmp >= 0) if increasing else (cmp <= 0)
    candidate_neighbor = level_idx + np.where(same_direction, 1, -1)
    out_of_bounds = (candidate_neighbor < 0) | (candidate_neighbor >= n_levels)
    skip = out_of_bounds | ~finite
    neighbor_idx = np.where(skip, level_idx, candidate_neighbor)
    neighbor_lnp = np.log(levels_hpa_base)[neighbor_idx]
    denom = np.where(skip, 1., neighbor_lnp - own_lnp)  # avoid 0-division; discarded by `skip` below
    alpha = np.where(skip, 0., np.clip(np.abs(cmp) / np.abs(denom), 0., 1.))
    return neighbor_idx.astype(np.int64), alpha.astype(np.float32)


def _raobs_gather_per_level(field, idx, wts, field_level_idx=None):
    """Horizontal k-NN/bilinear interpolation with PER-LEVEL weights
    (`observations.raobs.use_drift_position`), vs. `grid_interp.interp`'s
    own per-STATION-shared weights (`field[..., idx]`, broadcasting one
    set of weights across every level of `field`).

    `field`: (n_levels, n_points) -- the decoded model field. `idx`/`wts`:
    (n_levels, capacity, k) -- level `L`'s own weights, e.g. from
    `get_raobs`'s drift-corrected `grid_interp.weights` call at that
    level's own position. Returns (n_levels, capacity).

    `field_level_idx` (optional): (n_levels, capacity) int tensor
    selecting which row of `field` each cell gathers from -- defaults to
    the row's own index (`arange(n_levels)`, i.e. `field[L]` interpolated
    at `idx[L]`/`wts[L]`, level `L`'s own position). Pass the log-linear
    neighbor index here to interpolate the NEIGHBOR level's field at the
    CURRENT level's own horizontal position (`idx`/`wts` stay level `L`'s
    own), instead of reusing the neighbor's own, different position --
    see `_compute_raobs_observation_diagnostics_at_time`.

    Uses advanced indexing (two same-shaped index tensors) rather than
    expanding `field` to (capacity, n_points) first -- that would
    materialize a huge intermediate for a large unstructured grid (AIFS's
    N320 mesh has 542080 points).
    """
    n_levels, capacity = idx.shape[:2]
    if field_level_idx is None:
        field_level_idx = torch.arange(n_levels, device=field.device)[:, None].expand(n_levels, capacity)
    level_rows = field_level_idx[:, :, None].expand_as(idx)
    gathered = field[level_rows, idx]          # (n_levels, capacity, k)
    return (gathered * wts).sum(-1)             # (n_levels, capacity)


def get_raobs(exp, model, logger, grid_interp, psobs_traj):
    """Read radiosonde (ADPUPA) profile observations for the SAME obs-slot
    grid `get_psobs` already built (`psobs_traj['step_lo']`/`['alpha']`,
    same `dt_obs`-spaced verification times) -- real ADPUPA launches are
    synoptic (00/06/12/18Z), matching the slot times `dt_obs` is normally
    set to anyway, so this piggybacks on psobs's rollout/time-bracketing
    instead of needing a second one (see `_resolve_loss_interp_specs`,
    `compute_loss_4dvar`). Returns `None` if `exp['raobs_enabled']` is not
    True -- callers (`compute_optimal`, `compute_loss_4dvar`,
    `compute_ps_observation_hx`, `save_trajectory_diagnostics`) all accept
    `raobs_traj=None` and skip the raobs term entirely, so a config that
    never sets `raobs_enabled` assimilates surface pressure only, exactly as
    before.

    Each requested variable is matched against the MODEL's own pressure
    levels for that variable's family (`model.pressure_levels(base)`).
    `observations.raobs.vertical_interpolation` ('exact' default, or
    'nearest'/'log-linear') controls how: 'exact' keeps today's mandatory-
    level matching (see raobs_parquet.py and docs/integrate_multiple_
    parquetobs.md) -- a level is kept only within `pressure_match_
    tolerance_hpa` of a model level, everything else discarded, forward
    operator is a plain horizontal-interp + level-index gather, no vertical
    interpolation. 'nearest'/'log-linear' keep every level (snapped to its
    nearest model level, no distance cutoff -- so a model with few/coarse
    levels still gets an observation at each one); 'log-linear' additionally
    corrects the comparison for the level not sitting exactly at the
    nearest model level (JEDI/UFO's own `log-linear` VertInterp method --
    see docs/integrate_multiple_parquetobs.md).

    `observations.raobs.use_drift_position` (default False, independent
    of `vertical_interpolation` and `use_drift_time`): compares each
    level against the model's state at that level's own balloon-drift-
    corrected horizontal position instead of the station's single launch
    position shared by every level -- JEDI's own `ProfileHorizontalDrift`
    does the analogous correction (by overwriting MetaData per row,
    rather than needing per-level interpolation weights the way this
    repo's per-station weight-sharing design does). See
    docs/integrate_multiple_parquetobs.md.
    """
    if not exp.get('raobs_enabled', False):
        return None
    from raobs_parquet import load_raobs_parquet, _RAOBS_PHYSICAL_BOUNDS

    variables = exp['raobs_variables']
    bases = [RAOBS_VARIABLE_MODEL_BASE[v] for v in variables]
    # ACE2-specific: the released checkpoint's native 'q' is
    # specific_total_water (vapor + cloud condensate), not a pure
    # water-vapor specific humidity like a real radiosonde reports --
    # assimilating specific_humidity against it would silently compare two
    # different physical quantities (see docs/integrate_multiple_parquetobs.md's
    # ACE2-specific caveat). Checkpoints whose humidity family IS
    # specific_humidity (CRTM+land) are unaffected -- getattr defaults to
    # None for every other backend, which never has this ambiguity.
    if 'q' in bases and getattr(model, 'humidity_family', None) == 'specific_total_water':
        raise ValueError(
            "observations.raobs.variables includes specific_humidity, but this ACE2 "
            "checkpoint's humidity is specific_total_water (vapor + condensate), not a "
            "comparable water-vapor specific humidity -- drop specific_humidity from "
            "raobs.variables for this checkpoint (see docs/integrate_multiple_parquetobs.md)"
        )
    levels_hpa = {base: model.pressure_levels(base) for base in bases}

    dt_obs = exp['dt_obs']
    date = exp['date']
    vdate = copy.copy(date)
    verification_times = []
    for _ in range(len(psobs_traj['step_lo'])):
        verification_times.append(vdate)
        vdate = add_hours(vdate, dt_obs)

    time_tolerance_hours = exp.get('raobs_time_tolerance_hours', dt_obs / 2.)
    # GSI's real q-error mechanism (RH_fraction * qsat(background), per
    # jswhit's PR #29 review comment) -- needs the archive's own static
    # background_temperature_c (qsat at each level's pressure), read in
    # raobs_parquet.py, so the table is resolved and passed in here
    # rather than applied afterward the way error_std's t/u/v tables are.
    # A configured table REPLACES the default wholesale rather than being
    # merged knot-by-knot with it: merging would leave
    # default pressure knots sitting between the user's own entries,
    # silently changing the ln(p)-interpolated value at every pressure
    # that falls near one of those leftover default knots instead of
    # interpolating directly between the user's own table entries. `or`
    # also treats an explicit `null` the same as omitted, instead of
    # crashing _interp_rh_percent_table's dict expansion on it.
    q_error_rh_percent = (
        (exp.get('raobs_q_error_rh_percent') or RAOBS_Q_ERROR_RH_PERCENT)
        if 'q' in bases else None
    )
    # Per-variable [min, max] override of _RAOBS_PHYSICAL_BOUNDS -- unlike
    # q_error_rh_percent's pressure-knot table, each entry here is a
    # complete, self-contained bound, so merging per-variable key (an
    # explicit override replaces just that variable, others keep the
    # default) is safe and desired, the same pattern error_std uses.
    physical_bounds = {**_RAOBS_PHYSICAL_BOUNDS, **(exp.get('raobs_physical_bounds') or {})}
    data = load_raobs_parquet(
        exp.get('raobs_path', exp['obspath']),
        verification_times,
        time_tolerance_hours,
        levels_hpa,
        bases,
        prepbufr_classes=exp.get('raobs_prepbufr_classes', ('ADPUPA',)),
        quality_mark_max=exp.get('raobs_quality_mark_max', 3),
        geopotential_height_min_m=exp.get('raobs_height_min_m', -1000.),
        geopotential_height_max_m=exp.get('raobs_height_max_m', 60000.),
        below_station_tolerance_m=exp.get('raobs_below_station_tolerance_m', 100.),
        pressure_match_tolerance_hpa=exp.get('raobs_pressure_match_tolerance_hpa', 0.05),
        humidity_min_pressure_hpa=exp.get('raobs_humidity_min_pressure_hpa', 300.),
        # Both drift corrections default to True when raobs is enabled and
        # the key is omitted -- matching the PR description; an explicit
        # False in the config still disables either one (previously False
        # here regardless of the committed template's own True, so a
        # config built without copying that template line got no drift
        # correction at all).
        use_drift_time=exp.get('raobs_use_drift_time', True),
        vertical_interpolation=exp.get('raobs_vertical_interpolation', 'exact'),
        # Independent of use_drift_time: that corrects WHICH slot a level
        # is compared against; this corrects WHERE, horizontally. See
        # docs/integrate_multiple_parquetobs.md.
        use_drift_position=exp.get('raobs_use_drift_position', True),
        q_error_rh_percent=q_error_rh_percent,
        physical_bounds=physical_bounds,
        logger=logger,
    )
    vertical_interpolation = exp.get('raobs_vertical_interpolation', 'exact')
    use_drift_position = exp.get('raobs_use_drift_position', True)

    device = model.device
    n_obs = len(verification_times)
    station_capacity = [arr.size for arr in data['lat']]
    capacity = exp.get('raobs_station_capacity', max(station_capacity))
    if max(station_capacity) > capacity:
        raise ValueError(
            f"raobs station count {max(station_capacity)} exceeds configured "
            f"raobs_station_capacity {capacity}"
        )

    raobs_traj = {
        'n_valid': torch.as_tensor(station_capacity, dtype=torch.int32, device=device),
        'levels_hpa': {base: torch.as_tensor(levels_hpa[base], dtype=torch.float32, device=device) for base in bases},
        'vertical_interpolation': vertical_interpolation,
        'use_drift_position': use_drift_position,
    }
    for name in ('lat', 'lon', 'elev'):
        padded = torch.zeros((n_obs, capacity), dtype=torch.float32, device=device)
        for j in range(n_obs):
            padded[j, :data[name][j].size] = torch.as_tensor(data[name][j], device=device)
        raobs_traj[name] = padded

    # t/u/v: a per-level table (RAOBS_TUV_ERROR_STD, GSI's own real
    # prepobs_errtable.global, by default). q: RH_fraction * qsat(background)
    # (RAOBS_Q_ERROR_RH_PERCENT by default, resolved above and already
    # applied in raobs_parquet.py -- see `default_error_q` below). Merged
    # BY VARIABLE NAME (t/u/v each override independently, unlike
    # q_error_rh_percent's per-knot table above) -- `or {}` treats an
    # explicit `raobs_error_std: null` the same as omitted, instead of
    # crashing on `**None`.
    error_std = {**RAOBS_TUV_ERROR_STD, **(exp.get('raobs_error_std') or {})}
    # Per-variable {threshold, absolute} (or null to disable) override of
    # RAOBS_BG_CHECK -- the only background-check mechanism (see its own
    # comment); same whole-variable-replacement convention as error_std
    # above, not a per-field merge.
    bg_check = {**RAOBS_BG_CHECK, **(exp.get('raobs_bg_check') or {})}

    for base in bases:
        n_levels = levels_hpa[base].size
        values = torch.zeros((n_obs, n_levels, capacity), dtype=torch.float32, device=device)
        mask = torch.zeros((n_obs, n_levels, capacity), dtype=torch.bool, device=device)
        for j in range(n_obs):
            n = data['values_'+base][j].shape[-1]
            values[j, :, :n] = torch.as_tensor(data['values_'+base][j], device=device)
            mask[j, :, :n] = torch.as_tensor(data['mask_'+base][j], device=device)
        raobs_traj['values_'+base] = values
        raobs_traj['mask_'+base] = mask
        if vertical_interpolation != 'exact':
            # The real reported pressure at each kept cell -- ignored by
            # 'nearest', consumed below (and by the forward operator) for
            # 'log-linear'. Computed once per window, like interp_idx/
            # interp_wts/step_lo/alpha -- not per epoch.
            pressure = torch.full((n_obs, n_levels, capacity), float('nan'), dtype=torch.float32, device=device)
            if vertical_interpolation == 'log-linear':
                neighbor_idx = torch.zeros((n_obs, n_levels, capacity), dtype=torch.int64, device=device)
                alpha = torch.zeros((n_obs, n_levels, capacity), dtype=torch.float32, device=device)
            for j in range(n_obs):
                n = data['pressure_'+base][j].shape[-1]
                pressure[j, :, :n] = torch.as_tensor(data['pressure_'+base][j], device=device)
                if vertical_interpolation == 'log-linear':
                    nb, a = _raobs_vertical_interp_weights(levels_hpa[base], data['pressure_'+base][j])
                    neighbor_idx[j, :, :n] = torch.as_tensor(nb, dtype=torch.int64, device=device)
                    alpha[j, :, :n] = torch.as_tensor(a, dtype=torch.float32, device=device)
            raobs_traj['pressure_'+base] = pressure
            if vertical_interpolation == 'log-linear':
                raobs_traj['vert_neighbor_idx_'+base] = neighbor_idx
                raobs_traj['vert_alpha_'+base] = alpha
        if use_drift_position:
            # Each kept level's own drift-corrected position -- different
            # levels of the SAME station can now sit at different
            # horizontal locations, so interpolation weights must be
            # computed per (slot, level), not once per (slot, station)
            # the way the shared interp_idx/interp_wts below are. Computed
            # once per window, like everything else here -- not per epoch.
            lat_level = torch.zeros((n_obs, n_levels, capacity), dtype=torch.float32, device=device)
            lon_level = torch.zeros((n_obs, n_levels, capacity), dtype=torch.float32, device=device)
            idx_level = torch.zeros((n_obs, n_levels, capacity, 4), dtype=torch.int64, device=device)
            wts_level = torch.zeros((n_obs, n_levels, capacity, 4), dtype=torch.float32, device=device)
            for j in range(n_obs):
                n = data['lat_'+base][j].shape[-1]
                lat_level[j, :, :n] = torch.as_tensor(data['lat_'+base][j], device=device)
                lon_level[j, :, :n] = torch.as_tensor(data['lon_'+base][j], device=device)
                for lev in range(n_levels):
                    idx_lev, wts_lev = grid_interp.weights(
                        data['lon_'+base][j][lev], data['lat_'+base][j][lev], k=4, device=device)
                    idx_level[j, lev, :n] = idx_lev
                    wts_level[j, lev, :n] = wts_lev
            raobs_traj['lat_'+base] = lat_level
            raobs_traj['lon_'+base] = lon_level
            raobs_traj['interp_idx_'+base] = idx_level
            raobs_traj['interp_wts_'+base] = wts_level
        if base == 'q':
            # The q error (GSI/UFO's RH_fraction * qsat(background),
            # already computed per-(level, station) in raobs_parquet.py --
            # see q_error_rh_percent above).
            default = torch.full((n_obs, n_levels, capacity), float('nan'), dtype=torch.float32, device=device)
            for j in range(n_obs):
                n = data['default_error_q'][j].shape[-1]
                default[j, :, :n] = torch.as_tensor(data['default_error_q'][j], device=device)
            raobs_traj['default_error_q'] = default
            if bg_check.get('q') is not None:
                raobs_traj['bg_check_threshold_q'] = float(bg_check['q']['threshold'])
                if bg_check['q'].get('absolute') is not None:
                    raobs_traj['bg_check_absolute_q'] = float(bg_check['q']['absolute'])
        else:
            # error_std[base]: a flat scalar, or a {hPa: value} table
            # (same ln(p) interpolation convention as q's own RH-percent
            # table) -- defaults to GSI's real prepobs_errtable.global
            # (RAOBS_TUV_ERROR_STD).
            raw = error_std[base]
            if isinstance(raw, dict) and vertical_interpolation != 'exact':
                # 'nearest'/'log-linear' drop the exact-match discard, so
                # a kept observation can sit meaningfully far from its
                # assigned NOMINAL model level -- evaluate the table at
                # each cell's own REAL reported pressure
                # (raobs_traj['pressure_'+base], already built above)
                # instead, the same convention q's own error already uses.
                # NaN where no observation was kept
                # (pressure_<base> is NaN there) propagates through
                # np.interp as NaN, same as default_error_q's padding.
                pressure_cells = raobs_traj['pressure_'+base].detach().cpu().numpy()
                raobs_traj['error_'+base] = torch.as_tensor(
                    _interp_level_table(raw, pressure_cells), dtype=torch.float32, device=device)
            elif isinstance(raw, dict):
                flat_error = torch.as_tensor(
                    _interp_level_table(raw, levels_hpa[base]), dtype=torch.float32, device=device)
                # Per-level table -- broadcast across every obs slot/
                # station (a view, not a copy).
                raobs_traj['error_'+base] = flat_error[None, :, None].expand(n_obs, n_levels, capacity)
            else:
                raobs_traj['error_'+base] = float(raw)
            if bg_check.get(base) is not None:
                raobs_traj['bg_check_threshold_'+base] = float(bg_check[base]['threshold'])
                if bg_check[base].get('absolute') is not None:
                    raobs_traj['bg_check_absolute_'+base] = float(bg_check[base]['absolute'])

    # Shared k-NN horizontal interpolation (same mechanism as psobs, but
    # computed independently -- raobs stations are not at the same
    # locations as psobs stations, so only the time-slot grid is shared).
    idx_list, wts_list = [], []
    lon_np = raobs_traj['lon'].detach().cpu().numpy()
    lat_np = raobs_traj['lat'].detach().cpu().numpy()
    for j in range(n_obs):
        idx, wts = grid_interp.weights(lon_np[j], lat_np[j], k=4, device=device)
        idx_list.append(idx)
        wts_list.append(wts)
    raobs_traj['interp_idx'] = torch.stack(idx_list, dim=0)
    raobs_traj['interp_wts'] = torch.stack(wts_list, dim=0)
    raobs_traj['variables'] = bases
    raobs_traj['n_steps'] = psobs_traj['n_steps']
    raobs_traj['step_lo'] = psobs_traj['step_lo']
    raobs_traj['alpha'] = psobs_traj['alpha']
    return raobs_traj


def get_aircraft(exp, model, logger, grid_interp, psobs_traj):
    """Read aircraft (AIRCAR/AIRCFT) observations for the SAME obs-slot grid
    `get_psobs` built (`step_lo`/`alpha`), as flat per-slot point sets
    (`src/aircraft_parquet.py`). Returns None unless
    `exp['aircraft_enabled']`.

    Every archive level is its own point observation at its own flight-path
    position, time and pressure -- as in JEDI, whose VertInterp evaluates
    each location in its own model column with no merging of levels (there
    is no balloon-style drift for aircraft; the archive's `drift_*` columns
    just hold each level's own position/time along the flight path -- see
    src/aircraft_parquet.py). The forward operator is the raobs
    'log-linear' operator with per-level positions (what raobs calls
    `use_drift_position`) applied per point: k-NN/bilinear horizontal
    weights at the point's position (`grid_interp.weights`), the point's nearest model level by raw hPa
    distance (`_nearest_level_index`) and the log-linear bracket toward the
    adjacent level (`_vertical_interp_weights`, shared with raobs). Weights
    are computed once per window here, not per epoch.

    `observations.aircraft.vertical_interpolation` (default 'log-linear',
    the above) also takes raobs's other two modes: 'nearest' compares each
    point with its nearest model level's own value (alpha 0, no vertical
    correction); 'exact' does the same but keeps only points within
    `pressure_match_tolerance_hpa` (default 0.05) of that level -- the
    rest get the QC_PRESSURE_MATCH bit in `qc_flag_<base>` and mask False.

    Per-slot tensors are padded to a common `capacity` (the largest slot,
    or `observations.aircraft.capacity`); padding has mask False.
    """
    if not exp.get('aircraft_enabled', False):
        return None
    from aircraft_parquet import load_aircraft_parquet, QC_PRESSURE_MATCH

    variables = exp['aircraft_variables']
    bases = [RAOBS_VARIABLE_MODEL_BASE[v] for v in variables]
    if 'q' in bases and getattr(model, 'humidity_family', None) == 'specific_total_water':
        raise ValueError(
            "observations.aircraft.variables includes specific_humidity, but this ACE2 "
            "checkpoint's humidity is specific_total_water (vapor + condensate), not a "
            "comparable water-vapor specific humidity -- drop specific_humidity from "
            "aircraft.variables for this checkpoint (see docs/integrate_multiple_parquetobs.md)"
        )
    levels_hpa = {base: np.asarray(model.pressure_levels(base), dtype=np.float64) for base in bases}

    dt_obs = exp['dt_obs']
    vdate = copy.copy(exp['date'])
    verification_times = []
    for _ in range(len(psobs_traj['step_lo'])):
        verification_times.append(vdate)
        vdate = add_hours(vdate, dt_obs)

    quality_mark_max = exp.get('aircraft_quality_mark_max') or {}
    data = load_aircraft_parquet(
        exp['aircraft_path'],
        verification_times,
        exp.get('aircraft_time_tolerance_hours') or dt_obs / 2.,
        bases,
        prepbufr_classes=exp.get('aircraft_prepbufr_classes', ('AIRCAR', 'AIRCFT')),
        report_types=exp.get('aircraft_report_types'),
        quality_mark_max={b: quality_mark_max.get(b, AIRCRAFT_DEFAULT_QUALITY_MARK_MAX) for b in bases},
        error_std=exp.get('aircraft_error_std'),
        error_inflation=exp.get('aircraft_error_inflation'),
        logger=logger,
    )

    device = model.device
    n_obs = len(verification_times)
    counts = [arr.size for arr in data['lat']]
    capacity = int(exp.get('aircraft_capacity') or max(max(counts), 1))
    if max(counts) > capacity:
        raise ValueError(f"aircraft point count {max(counts)} exceeds configured aircraft_capacity {capacity}")

    def padded(name, dtype, fill):
        out = np.full((n_obs, capacity), fill, dtype=dtype)
        for j in range(n_obs):
            out[j, :counts[j]] = data[name][j]
        return out

    traj = {
        'variables': bases,
        'n_valid': torch.as_tensor(counts, dtype=torch.int32, device=device),
        'levels_hpa': {b: torch.as_tensor(levels_hpa[b], dtype=torch.float32, device=device) for b in bases},
        'n_steps': psobs_traj['n_steps'],
        'step_lo': psobs_traj['step_lo'],
        'alpha': psobs_traj['alpha'],
        # Diagnostics-only metadata stays on the CPU.
        'meta': {
            'station_id': padded('station_id', object, ''),
            'report_type': padded('report_type', np.int32, -1),
            'time_offset_hours': padded('time_offset_hours', np.float32, np.nan),
        },
    }
    lat = padded('lat', np.float32, 0.)
    lon = padded('lon', np.float32, 0.)
    pressure = padded('pressure', np.float32, np.nan)
    for name, array in (('lat', lat), ('lon', lon), ('pressure', pressure)):
        traj[name] = torch.as_tensor(array, device=device)

    idx_list, wts_list = [], []
    for j in range(n_obs):
        idx, wts = grid_interp.weights(lon[j], lat[j], k=4, device=device)
        idx_list.append(idx)
        wts_list.append(wts)
    traj['interp_idx'] = torch.stack(idx_list, dim=0)
    traj['interp_wts'] = torch.stack(wts_list, dim=0).to(torch.float32)

    bg_check = {**AIRCRAFT_BG_CHECK, **(exp.get('aircraft_bg_check') or {})}
    vertical_interpolation = exp.get('aircraft_vertical_interpolation') or 'log-linear'
    tolerance = exp.get('aircraft_pressure_match_tolerance_hpa') or AIRCRAFT_DEFAULT_PRESSURE_MATCH_TOLERANCE_HPA
    traj['vertical_interpolation'] = vertical_interpolation
    for base in bases:
        level = _nearest_level_index(levels_hpa[base], pressure)
        mask = padded('mask_'+base, bool, False)
        qc_flag = padded('qc_flag_'+base, np.int16, 0)
        if vertical_interpolation == 'log-linear':
            neighbor, alpha = _vertical_interp_weights(levels_hpa[base], level, pressure)
        else:
            # 'nearest'/'exact' (raobs's modes of the same name): compare
            # with the nearest level's own value, no vertical correction.
            neighbor, alpha = level, np.zeros(level.shape, dtype=np.float32)
        if vertical_interpolation == 'exact':
            # keep only points within the tolerance of a model level
            available = padded('available_'+base, bool, False)
            with np.errstate(invalid='ignore'):
                matched = np.abs(pressure - levels_hpa[base][level]) <= tolerance
            qc_flag = qc_flag | np.where(available & ~matched, QC_PRESSURE_MATCH, 0).astype(np.int16)
            n_read_ok = int(mask.sum())
            mask = mask & matched
            if logger is not None:
                logger.info(f'aircraft {base}: vertical_interpolation exact, pressure_match_tolerance_hpa '
                            f'{tolerance:g}: kept {int(mask.sum())} of {n_read_ok} points that passed '
                            f'read-time QC')
        traj['level_idx_'+base] = torch.as_tensor(level, device=device)
        traj['vert_neighbor_idx_'+base] = torch.as_tensor(neighbor, device=device)
        traj['vert_alpha_'+base] = torch.as_tensor(np.asarray(alpha, dtype=np.float32), device=device)
        traj['values_'+base] = torch.as_tensor(padded('values_'+base, np.float32, 0.), device=device)
        traj['mask_'+base] = torch.as_tensor(mask, device=device)
        traj['error_'+base] = torch.as_tensor(padded('error_'+base, np.float32, np.nan), device=device)
        traj['meta']['available_'+base] = padded('available_'+base, bool, False)
        traj['meta']['qc_flag_'+base] = qc_flag
        quality = padded('quality_'+base, np.float32, np.nan)
        traj['meta']['quality_'+base] = quality
        if bg_check.get(base) is not None:
            traj['bg_check_threshold_'+base] = float(bg_check[base]['threshold'])
            if bg_check[base].get('absolute') is not None:
                traj['bg_check_absolute_'+base] = float(bg_check[base]['absolute'])
            # threshold x quality_mark_factor for the listed quality marks
            marks = bg_check[base].get('quality_marks')
            if marks:
                tight = np.isin(quality, marks)
                factor = float(bg_check[base].get('quality_mark_factor', 1.0))
                traj['bg_check_scale_'+base] = torch.as_tensor(
                    np.where(tight, factor, 1.0).astype(np.float32), device=device)
    gross = exp.get('aircraft_wind_gross_check', AIRCRAFT_WIND_GROSS_CHECK)
    if gross is not None and 'u' in bases and 'v' in bases:
        # WindsSPDBCheck (needs both components' O-B)
        gross = {**AIRCRAFT_WIND_GROSS_CHECK, **gross}
        obs_type_w = padded('obs_type_w', np.int32, -1)
        cgross = np.full(obs_type_w.shape, np.nan, dtype=np.float32)
        for wind_type, value in gross['cgross'].items():
            cgross[obs_type_w == int(wind_type)] = float(value)
        for base in ('u', 'v'):
            tight = np.isin(traj['meta']['quality_'+base], gross['quality_marks'])
            traj['wind_gross_cgross_'+base] = torch.as_tensor(
                np.where(tight, float(gross['quality_mark_factor']), 1.0).astype(np.float32) * cgross, device=device)
        traj['wind_gross_check'] = {'error_min': float(gross['error_min']), 'error_max': float(gross['error_max'])}
    elif gross is not None and ('u' in bases or 'v' in bases) and logger is not None:
        logger.warning('aircraft: only one wind component assimilated -- the WindsSPDBCheck gross check '
                       'needs both and is skipped')

    # GDASApp's ObsErrorFactorPressureCheck (+ the optional hard reject):
    # background-dependent, so it is resolved later, on the first background
    # pass (compute_ps_observation_hx, _resolve_aircraft_below_surface), which
    # writes the depth below the background surface here.
    traj['below_surface'] = exp.get('aircraft_below_surface')
    if traj['below_surface'] is not None:
        traj['below_surface_resolved'] = False
        traj['meta']['below_surface_hpa'] = np.full((n_obs, capacity), np.nan, dtype=np.float32)

    # observations.aircraft.density_control: the Jo weights themselves follow
    # the used mask, so they are computed in the loss
    # (_aircraft_density_weights); here only each point's time bin.
    traj['density_control'] = _setup_aircraft_density_time_bins(
        exp.get('aircraft_density_control'), float(dt_obs), traj, device)

    bias_cfg = exp.get('aircraft_bias_correction') or {}
    if bias_cfg.get('enabled') and 't' in bases:
        _setup_aircraft_bias(exp, traj, bias_cfg, padded('bias_tail', object, ''),
                             padded('altitude_rate', np.float64, np.nan), logger)
    return traj


def get_gpsro(exp, model, logger, grid_interp, psobs_traj):
    """Read GPSRO bending angles for the SAME obs-slot grid `get_psobs` built
    (`step_lo`/`alpha`), as flat per-slot observation sets
    (src/gpsro_parquet.py: GDASApp read-time QC and NBAM errors). Returns
    None unless `exp['gpsro_enabled']`.

    Every bending angle is its own observation at its own tangent-point
    position, with its own model column (k-NN/bilinear weights from
    `grid_interp.weights`, computed once here). The operator works on the
    t levels bottom-to-top; z must be on the same levels; q, where the model
    has fewer humidity levels (AIFS T1: 1000-70 hPa), is zero above its top.
    Per-slot tensors are padded to a common `capacity` (the largest slot, or
    observations.gpsro.capacity); padding has `valid` False and its own
    record, so it never counts in a profile's checks.
    """
    if not exp.get('gpsro_enabled', False):
        return None
    import gpsro_parquet
    if getattr(model, 'humidity_family', None) == 'specific_total_water':
        raise ValueError("observations.gpsro needs water-vapor specific humidity, but this checkpoint's humidity is "
                         "specific_total_water (vapor + condensate)")
    p_t = np.asarray(model.pressure_levels('t'), dtype=np.float64)
    p_z = np.asarray(model.pressure_levels('z'), dtype=np.float64)
    p_q = np.asarray(model.pressure_levels('q'), dtype=np.float64)
    order = np.argsort(-p_t, kind='stable')
    pressure = p_t[order]
    z_index = np.array([int(np.flatnonzero(np.isclose(p_z, p))[0]) if np.isclose(p_z, p).any() else -1
                        for p in pressure])
    if (z_index < 0).any():
        raise ValueError(f"observations.gpsro: geopotential has no level at {pressure[z_index < 0].tolist()} hPa "
                         "(z must be on every temperature level)")
    q_index = np.array([int(np.flatnonzero(np.isclose(p_q, p))[0]) if np.isclose(p_q, p).any() else -1
                        for p in pressure])
    if q_index[0] < 0:
        raise ValueError('observations.gpsro: specific humidity has no level at the lowest temperature level')
    missing_q = pressure[q_index < 0]
    if missing_q.size and missing_q.max() > 100.:
        raise ValueError(f"observations.gpsro: specific humidity missing below 100 hPa, at {missing_q.tolist()} hPa")

    dt_obs = exp['dt_obs']
    vdate = copy.copy(exp['date'])
    verification_times = []
    for _ in range(len(psobs_traj['step_lo'])):
        verification_times.append(vdate)
        vdate = add_hours(vdate, dt_obs)
    data = gpsro_parquet.load_gpsro_parquet(
        exp['gpsro_path'], verification_times, exp.get('gpsro_time_tolerance_hours') or dt_obs / 2.,
        satellites=exp['gpsro_satellites'], monitor_satellites=exp['gpsro_monitor_satellites'],
        impact_height_range_km=exp['gpsro_impact_height_range_km'],
        satellite_height_limits_km=exp['gpsro_satellite_height_limits_km'],
        pccf_satellites=exp['gpsro_pccf_satellites'], qfro_satellites=exp['gpsro_qfro_satellites'],
        qfro_reject_mask=exp['gpsro_qfro_reject_mask'], thinning_km=exp['gpsro_thinning_km'], logger=logger)

    device = model.device
    n_obs = len(verification_times)
    counts = [arr.size for arr in data['lat']]
    capacity = int(exp.get('gpsro_capacity') or max(max(counts), 1))
    if max(counts) > capacity:
        raise ValueError(f"gpsro observation count {max(counts)} exceeds configured observations.gpsro.capacity "
                         f"{capacity}")

    def padded(name, dtype, fill):
        out = np.full((n_obs, capacity), fill, dtype=dtype)
        for j in range(n_obs):
            out[j, :counts[j]] = data[name][j]
        return out

    valid = np.arange(capacity)[None, :] < np.asarray(counts)[:, None]
    record = padded('record', np.int64, 0)
    n_records = np.array([int(r.max()) + 1 if r.size else 0 for r in data['record']])
    record = np.where(valid, record, n_records[:, None])   # padding: one extra record per slot
    lat = padded('lat', np.float32, 0.)
    lon = padded('lon', np.float32, 0.)
    traj = {
        'n_valid': torch.as_tensor(counts, dtype=torch.int32, device=device),
        'n_steps': psobs_traj['n_steps'],
        'step_lo': psobs_traj['step_lo'],
        'alpha': psobs_traj['alpha'],
        'pressure_hpa': torch.as_tensor(pressure, dtype=torch.float32, device=device),
        't_index': torch.as_tensor(order, dtype=torch.int64, device=device),
        'z_index': torch.as_tensor(z_index, dtype=torch.int64, device=device),
        'q_index': torch.as_tensor(np.maximum(q_index, 0), dtype=torch.int64, device=device),
        'q_present': torch.as_tensor(q_index >= 0, device=device),
        'valid': torch.as_tensor(valid, device=device),
        'lat': torch.as_tensor(lat, device=device),
        'lon': torch.as_tensor(lon, device=device),
        'impact_height': torch.as_tensor(padded('impact_height', np.float32, 10000.), device=device),
        'radius_base': torch.as_tensor(padded('radius_base', np.float32, 6371000.), device=device),
        'geoid': torch.as_tensor(padded('geoid', np.float32, 0.), device=device),
        'values': torch.as_tensor(padded('bending_angle', np.float32, 0.), device=device),
        'error': torch.as_tensor(padded('error', np.float32, np.nan), device=device),
        'satellite_id': torch.as_tensor(padded('satellite_id', np.int32, -1), device=device),
        'record': torch.as_tensor(record, device=device),
        'monitor': torch.as_tensor(padded('monitor', bool, False), device=device),
        'refractivity_constants': exp['gpsro_refractivity_constants'],
        'top_extrapolation_m': exp['gpsro_top_extrapolation_m'],
        'min_model_level': exp['gpsro_min_model_level'],
        'super_refraction': exp['gpsro_super_refraction'],
        'sr_steps': exp['gpsro_sr_steps'],
        'bg_check': exp['gpsro_bg_check'],
        'error_inflation': exp['gpsro_error_inflation'],
        'error_scale': exp['gpsro_error_scale'],
        'checkpoint': exp['gpsro_checkpoint'],
        # Diagnostics-only metadata stays on the CPU.
        'meta': {
            'profile_id': padded('profile_id', object, ''),
            'time_offset_hours': padded('time_offset_hours', np.float32, np.nan),
        },
    }
    idx_list, wts_list = [], []
    for j in range(n_obs):
        idx, wts = grid_interp.weights(lon[j], lat[j], k=4, device=device)
        idx_list.append(idx)
        wts_list.append(wts)
    traj['interp_idx'] = torch.stack(idx_list, dim=0)
    traj['interp_wts'] = torch.stack(wts_list, dim=0).to(torch.float32)
    if logger is not None:
        logger.info(f'gpsro: {len(pressure)} operator levels {pressure[0]:g}-{pressure[-1]:g} hPa '
                    f'(q on {int((q_index >= 0).sum())}, zero above), capacity {capacity} per slot')
    return traj


def _setup_aircraft_bias(exp, traj, bias_cfg, tail, rate, logger):
    """Install the VarBC tables (`traj['bias_t']`) for this window (src/
    aircraft_bias.py, JEDI UFO VarBC). `error_t` already carries every
    error inflation (observations.aircraft.error_inflation, applied at read
    time, VarBC on or off, incl. GDASApp's altitude-rate one), and VarBC's H
    uses it as is. The coefficient state is carried in
    `exp['_aircraft_bias_state']`, started on the first window from the
    restart file / init_file / zeros.

    The tables in `traj['bias_t']` are in the optimizer's scaled units
    (coefficients x rate_scale^k, predictors / rate_scale^k, variances x
    rate_scale^2k; the bias and J_beta are unchanged); `window` keeps UFO's
    raw units for the state file."""
    import aircraft_bias
    if '_aircraft_bias_state' not in exp:
        exp['_aircraft_bias_state'] = aircraft_bias.initial_state(
            bias_cfg, exp.get('aircraft_bias_restart_file'), logger)
    device = traj['values_t'].device
    dtype = traj['values_t'].dtype
    usable_t = traj['mask_t'].detach().cpu().numpy()
    window = aircraft_bias.build_window(exp['_aircraft_bias_state'], bias_cfg, tail, rate, usable_t,
                                        traj['error_t'].detach().cpu().numpy())
    scales = aircraft_bias.rate_scales(bias_cfg)
    beta_prior = torch.as_tensor(window['beta_prior'] * scales, dtype=dtype, device=device)
    traj['bias_t'] = {
        'tail_idx': torch.as_tensor(window['tail_idx'], device=device),
        'predictors': torch.as_tensor(window['predictors'] / scales, dtype=dtype, device=device),
        'beta': beta_prior,
        'beta_prior': beta_prior,
        'prior_variance': torch.as_tensor(window['prior_variance'] * scales ** 2, dtype=dtype, device=device),
        'scales': scales,
        'update': torch.as_tensor(window['update'], device=device),
        'window': window,
    }
    traj['meta']['altitude_rate'] = rate.astype(np.float32)
    traj['meta']['bias_tail'] = tail
    if logger is not None:
        n_corrected = int(((window['tail_idx'] >= 0) & usable_t).sum())
        logger.info(f"aircraft bias correction: {len(window['tails'])} tails in window, "
                    f"{int(window['update'].sum())} to update (> {bias_cfg['minimal_required_obs_number']} t obs), "
                    f"{n_corrected} of {int(usable_t.sum())} usable t obs on a tail, hessian_factor "
                    f"{bias_cfg['hessian_factor'] if bias_cfg['hessian_factor'] is not None else 1.0:.4g} "
                    f"({bias_cfg.get('hessian_factor_source', 'unresolved: 1')})")


def _refresh_aircraft_bias(exp, aircraft_traj, logger):
    """Recount the VarBC window (`aircraft_traj['bias_t']`) after the first
    background pass: `_setup_aircraft_bias` ran at read time, before the
    below-surface check rejected obs (`mask_t`) and inflated their errors
    (`error_t`), so its obs counts, Hessian and update flags included obs
    that are never assimilated, with their pre-inflation errors. With
    observations.aircraft.density_control on t, H also takes each usable
    ob's Jo weight min(1, cap/n) (_aircraft_density_weights over each
    slot's usable t obs), as Jo does. The tails, their indices and priors
    stay as they are (the background pass already used them for the
    corrected innovation)."""
    bias_t = aircraft_traj.get('bias_t')
    if bias_t is None:
        return
    import aircraft_bias
    window = bias_t['window']
    n_before, update_before = int(window['n_obs'].sum()), int(window['update'].sum())
    mask_t = aircraft_traj['mask_t']
    weight_t = None
    density = aircraft_traj.get('density_control')
    if density is not None and 't' in density['variables']:
        weight_t = torch.stack([_aircraft_density_weights(aircraft_traj, j, 't', mask_t[j])
                                for j in range(mask_t.shape[0])]).detach().cpu().numpy()
    aircraft_bias.refresh_window(window, exp.get('aircraft_bias_correction') or {},
                                 mask_t.detach().cpu().numpy(),
                                 aircraft_traj['error_t'].detach().cpu().numpy(), weight_t)
    bias_t['update'] = torch.as_tensor(window['update'], device=bias_t['update'].device)
    if logger is not None:
        logger.info(f"aircraft bias correction after the below-surface check"
                    f"{' and with the density_control weights' if weight_t is not None else ''}: "
                    f"{int(window['n_obs'].sum())} "
                    f"t obs on a tail (was {n_before}), {int(window['update'].sum())} tails to update "
                    f"(was {update_before})")


# ---------------------------------------------------------------------------
# forward operator (station-elevation surface pressure) + QC
# ---------------------------------------------------------------------------

def get_surface_pressure(pressure_levels, geopotential, orography):
    """Surface pressure from geopotential on pressure levels, by
    interpolating/extrapolating log(pressure) linearly in
    surface_geopotential-geopotential (unlimited linear extrapolation at
    either end, via clamping the searchsorted bracket to the first/last
    interval). Fully vectorized across observations via a batched
    torch.searchsorted, rather than a per-observation Python loop with
    repeated in-place index-assignment into a shared buffer.

    pressure_levels : (n_levels,)
    geopotential : (n_levels, n_obs)
    orography : (n_obs,)  (already * grav)
    returns : (n_obs,)
    """
    n_levels, n_obs = geopotential.shape
    # torch.searchsorted requires its search array to be ascending.
    # {AIFS,FCN3}Model.pressure_levels()/decode_state() order levels
    # surface-first (1000hPa, ..., 10 or 50hPa) -- geopotential *increases*
    # with altitude along that ordering, so relative_height = orography -
    # geopotential *decreases* along it. Flip to top-of-atmosphere-first so
    # relative_height is ascending, as this function's search requires.
    # Without this, searchsorted's result on a descending array is
    # undefined (not an error -- it silently returns nonsense bracket
    # indices), which produced a systematic ~200-280 hPa high bias in the
    # AIFS port before this fix (confirmed via saved diagnostics) -- ported
    # to FCN3 already fixed, not rediscovered there.
    pressure_levels = torch.flip(pressure_levels, dims=(0,))
    geopotential = torch.flip(geopotential, dims=(0,))
    relative_height = orography[None, :] - geopotential  # (n_levels, n_obs)
    log_p = -torch.log(pressure_levels)  # (n_levels,)

    xp = relative_height.transpose(0, 1).contiguous()  # (n_obs, n_levels)
    x = torch.zeros((n_obs, 1), dtype=xp.dtype, device=xp.device)
    u = torch.searchsorted(xp, x, right=True).squeeze(-1)  # (n_obs,)
    u = torch.clamp(u, 1, n_levels - 1)

    idx_lo = (u - 1).unsqueeze(-1)
    idx_hi = u.unsqueeze(-1)
    xp_lo = torch.gather(xp, 1, idx_lo).squeeze(-1)
    xp_hi = torch.gather(xp, 1, idx_hi).squeeze(-1)
    fp_lo = log_p[idx_lo.squeeze(-1)]
    fp_hi = log_p[idx_hi.squeeze(-1)]

    w = (0.0 - xp_lo) / (xp_hi - xp_lo)
    out = (1 - w) * fp_lo + w * fp_hi
    return torch.exp(-out)


def preduce(ps, tpress, t, q, zmodel, zob, rlapse=0.0065, grav=GRAV, rd=RD, rv=RV):
    """MAPS pressure reduction from model to station elevation.
    See Benjamin and Miller (1990, MWR, p. 2100). Used by
    `ps_operator='ps'` (AIFS; `tpress` = the scalar 700 hPa level) and
    `ps_operator='ps_native'` (ACE2; `tpress` = the lowest native level's
    per-point pressure) -- elementwise, so either works.
    """
    alpha = rd * rlapse / grav
    fv = rv / rd - 1.
    tv = t * (1. + fv * q)
    t0 = tv * (ps / tpress) ** alpha
    return ps * ((t0 + rlapse * (zmodel - zob)) / t0) ** (1.0 / alpha)


def _compute_ps_observation_diagnostics_at_time(model, decoded, verif_ic, psobs_traj, exp, oind, grid_interp,
                                                 frozen_qc=False):
    """Evaluate surface-pressure H(x) and the loss QC masks at time index oind.

    `frozen_qc`: if True, the background gross check is NOT recomputed
    from `innovation` here -- instead `psobs_traj['bg_used'][oind]`
    (resolved ONCE in `compute_optimal`, before optimization, against the
    uncorrected background) is consulted directly. Used only by
    `compute_loss_4dvar`'s optimization-loop calls, so the accept/reject
    decision stays fixed throughout the minimization instead of letting
    the optimizer lower Jo by pushing an observation out of QC instead of
    fitting it. `compute_ps_observation_hx`'s own
    calls (background AND analysis snapshots) never set this -- both are
    meant to score fresh at whatever state they're handed, not reuse a
    frozen decision. Every other QC component (availability,
    interpolation, orography) stays live either way -- they're either
    state-independent already (orography) or need to keep catching a
    live failure mode (interpolation)."""
    zthresh = exp['zthresh']
    zconst = exp['zconst']
    bg_check = exp['bg_check']
    nobs_max = exp['nobs_max']

    device = decoded['geopotential'].device
    lon = psobs_traj['lon'][oind, :]
    lat = psobs_traj['lat'][oind, :]
    elevation = psobs_traj['elev'][oind, :]
    observation = psobs_traj['ob'][oind, :]
    assigned_error = psobs_traj['oberr'][oind, :]
    nobs_valid = psobs_traj['n_valid'][oind]
    available = torch.arange(nobs_max, device=device) < nobs_valid

    idx = psobs_traj['interp_idx'][oind]
    wts = psobs_traj['interp_wts'][oind]

    era5_orography = verif_ic['geopotential_at_surface'] / GRAV  # (n_points,) or scalar broadcastable
    geopotential_obspace = grid_interp.interp(idx, wts, decoded['geopotential'])  # (n_levels, n_obs)
    model_orography = grid_interp.interp(idx, wts, era5_orography)  # (n_obs,)

    interpolation_failed = ~torch.isfinite(geopotential_obspace[0]) | ~torch.isfinite(model_orography)
    preliminary_rejected = ~available | interpolation_failed

    safe_elevation = torch.where(preliminary_rejected, torch.zeros_like(elevation), elevation)
    safe_model_orography = torch.where(preliminary_rejected, torch.zeros_like(model_orography), model_orography)

    ps_operator = exp.get('ps_operator', 'logpinterp')
    if ps_operator == 'ps':
        # AIFS ONLY in practice -- unreachable for FCN3 (no native 'sp' at
        # all) and currently also blocked for Aurora (has a native 'sp',
        # but this path hasn't been tested for it yet); load_config()
        # rejects both combinations up front, see module docstring.
        nlev700 = exp['nlev700']
        plevs = torch.as_tensor(model.pressure_levels('z'), device=device)
        tpress = plevs[nlev700]
        t700 = decoded['temperature'][nlev700, :]
        q700 = decoded['specific_humidity'][nlev700, :]
        # AIFS's `sp` is in Pa (~98526); observations, tpress and the
        # `safe_ps` fallback below are all hPa -- convert.
        ps = decoded['surface_pressure'][:] / 100.0
        ps_obspace = grid_interp.interp(idx, wts, ps)
        t700_obspace = grid_interp.interp(idx, wts, t700)
        q700_obspace = grid_interp.interp(idx, wts, q700)
        safe_ps = torch.where(preliminary_rejected, torch.full_like(ps_obspace, 985.), ps_obspace)
        safe_t700 = torch.where(preliminary_rejected, torch.full_like(t700_obspace, 300.), t700_obspace)
        safe_q700 = torch.where(preliminary_rejected, torch.full_like(q700_obspace, 1.e-5), q700_obspace)
        model_equivalent = preduce(safe_ps, tpress, safe_t700, safe_q700, safe_model_orography, safe_elevation)
    elif ps_operator == 'ps_native':
        # ACE2 only (load_config enforces): same MAPS reduction as 'ps', but
        # with the lowest NATIVE model level's t/q and its own per-point
        # pressure instead of t/q interpolated to the fixed 700 hPa level --
        # ACE2's layers are hybrid sigma-pressure, so no pressure-level
        # interpolation at all. preduce is elementwise, so a per-point
        # `tpress` works unchanged. Pressures in Pa -> hPa.
        ps_obspace = grid_interp.interp(idx, wts, decoded['surface_pressure'] / 100.0)
        pl_obspace = grid_interp.interp(idx, wts, decoded['p_lowest'] / 100.0)
        tl_obspace = grid_interp.interp(idx, wts, decoded['t_lowest'])
        ql_obspace = grid_interp.interp(idx, wts, decoded['q_lowest'])
        safe_ps = torch.where(preliminary_rejected, torch.full_like(ps_obspace, 985.), ps_obspace)
        safe_pl = torch.where(preliminary_rejected, torch.full_like(pl_obspace, 925.), pl_obspace)
        safe_tl = torch.where(preliminary_rejected, torch.full_like(tl_obspace, 285.), tl_obspace)
        safe_ql = torch.where(preliminary_rejected, torch.full_like(ql_obspace, 1.e-3), ql_obspace)
        model_equivalent = preduce(safe_ps, safe_pl, safe_tl, safe_ql, safe_model_orography, safe_elevation)
    elif ps_operator == 'logpinterp':
        areaw = torch.as_tensor(model.area_weights, dtype=decoded['geopotential'].dtype, device=device)
        geopotential_mean = (areaw[None, :] * decoded['geopotential']).sum(dim=-1) / areaw.sum()
        safe_geopotential = torch.where(
            preliminary_rejected[None, :], geopotential_mean[:, None], geopotential_obspace
        )
        plevs = torch.as_tensor(model.pressure_levels('z'), device=device)
        model_equivalent = get_surface_pressure(plevs, safe_geopotential, GRAV * safe_elevation)
    else:
        raise ValueError(f"unknown ps_operator {ps_operator!r} (expected 'ps', 'ps_native' or 'logpinterp')")

    orography_difference = torch.where(preliminary_rejected, torch.zeros_like(safe_elevation), torch.abs(safe_model_orography - safe_elevation))
    orography_failed = orography_difference > zthresh
    effective_error = assigned_error + zconst * orography_difference
    # qc_fixed_oberr: gross-check against the START-of-window error (no
    # oberrdeltaperday growth), so down-weighting late-window obs in the loss
    # doesn't also loosen their QC (bg_check * sigma would otherwise grow from
    # e.g. 4 to 14 hPa by 120h at oberrdeltaperday=0.5). Opt-in, so earlier
    # runs with oberrdeltaperday > 0 stay reproducible.
    if exp.get('qc_fixed_oberr', False):
        qc_error = psobs_traj['oberr_qc'][oind, :] + zconst * orography_difference
    else:
        qc_error = effective_error
    base_rejected = preliminary_rejected | interpolation_failed | orography_failed
    innovation = observation - model_equivalent
    if frozen_qc:
        gross_check_failed = (~base_rejected) & ~psobs_traj['bg_used'][oind]
    else:
        gross_check_failed = (~base_rejected) & (torch.abs(innovation / qc_error) > bg_check)
    total_rejected = preliminary_rejected | interpolation_failed | orography_failed | gross_check_failed
    used = ~total_rejected

    qc_flag = torch.zeros(nobs_max, dtype=torch.int16, device=device)
    qc_flag = torch.where(~available, qc_flag | 1, qc_flag)
    qc_flag = torch.where(interpolation_failed, qc_flag | 2, qc_flag)
    qc_flag = torch.where(orography_failed, qc_flag | 4, qc_flag)
    qc_flag = torch.where(gross_check_failed, qc_flag | 8, qc_flag)

    return innovation, model_equivalent, effective_error, available, used, qc_flag


def _raobs_gross_check_threshold(raobs_traj, base):
    """The resolved (threshold, absolute) gross-check pair for one raobs
    variable, from `bg_check_threshold_<base>`/`bg_check_absolute_<base>`
    (get_raobs's resolution of `observations.raobs.bg_check`, merged with
    RAOBS_BG_CHECK's defaults -- the only background-check mechanism).
    `threshold` is `None` if this variable's check is disabled (`bg_check:
    {<base>: null}`)."""
    threshold = raobs_traj.get('bg_check_threshold_'+base)
    return (float(threshold) if threshold else None), raobs_traj.get('bg_check_absolute_'+base)


def _compute_raobs_observation_diagnostics_at_time(model, decoded, raobs_traj, grid_interp, oind, frozen_qc=False):
    """Evaluate radiosonde H(x) for every configured variable at slot `oind`.

    `raobs_traj['values_<base>'][oind]`'s level axis was matched against
    `model.pressure_levels(base)` AT READ TIME, in the same order
    `decoded[base]`'s rows are in. For `vertical_interpolation` ('exact'/
    'nearest'), that's the whole story -- the forward operator is just
    horizontal interpolation, no vertical correction. For 'log-linear',
    one extra step blends in the adjacent model level
    (`vert_neighbor_idx_<base>`/`vert_alpha_<base>`, precomputed once per
    window by `get_raobs`/`_raobs_vertical_interp_weights`) so the
    comparison is made at the observation's own real pressure instead of
    pretending it sits exactly on the nearest model level -- JEDI/UFO's
    own `log-linear` VertInterp method; see
    docs/integrate_multiple_parquetobs.md.

    Returns `{base: (innovation, model_equivalent, effective_error, used)}`,
    one entry per `raobs_traj['variables']`. Unlike the ps forward
    operator, there is no orography QC and no elevation-based reduction --
    each variable is compared against the model's own native level directly.

    `observations.raobs.use_drift_position`: if `raobs_traj['interp_idx_
    <base>']` exists (per-(level, station) horizontal weights at that
    level's own drift-corrected position, from `get_raobs`), horizontal
    interpolation uses `_raobs_gather_per_level` instead of `grid_interp.
    interp`'s single weight set shared across every level -- see
    docs/integrate_multiple_parquetobs.md. Combined with `log-linear`, the
    neighbor level's value for the vertical blend is ALSO sampled via
    `_raobs_gather_per_level` (at the CURRENT level's own `interp_idx_
    <base>`/`interp_wts_<base>`, just naming the neighbor's row of
    `decoded[base]` via `field_level_idx`) rather than gathered out of the
    already-interpolated `model_obspace` -- that would reuse the
    NEIGHBOR's own drift position instead of the current level's,
    mixing horizontal locations into the vertical correction.

    QC is the read-time QC already folded into `mask_<base>`, plus an
    optional background check evaluated at the current state: reject
    |O-B| > threshold * qc_error, OR (if configured) |O-B| > an absolute
    limit -- `threshold`/`absolute` resolved per variable by
    `_raobs_gross_check_threshold` (RAOBS_BG_CHECK's default, or
    `observations.raobs.bg_check`'s override). `qc_error` is always
    `effective_error` (the actual Jo weight) -- no additional clamp.

    Regardless of whether a background check is configured, `used` is
    always additionally restricted to cells with a finite, positive
    `effective_error` -- a missing archived background (leaving both the
    default and source q errors NaN) could otherwise pass read-time QC
    and reach `_raobs_term` with no finite weight, making the total loss
    non-finite.

    `frozen_qc`: if True, the background check above is NOT recomputed
    from the live `innovation` -- `raobs_traj['bg_used'][base][oind]`
    (resolved ONCE in `compute_optimal`, before optimization, against
    the uncorrected background) is consulted directly instead. Used
    only by `compute_loss_4dvar`'s optimization-loop calls -- see
    `_compute_ps_observation_diagnostics_at_time`'s matching parameter
    for the full rationale and why
    `compute_ps_observation_hx`'s own calls never set this.
    """
    idx = raobs_traj['interp_idx'][oind]
    wts = raobs_traj['interp_wts'][oind]
    results = {}
    for base in raobs_traj['variables']:
        own_idx = raobs_traj.get('interp_idx_'+base)
        own_wts = raobs_traj.get('interp_wts_'+base)
        if own_idx is not None:
            own_idx, own_wts = own_idx[oind], own_wts[oind]
            model_obspace = _raobs_gather_per_level(decoded[base], own_idx, own_wts)
        else:
            model_obspace = grid_interp.interp(idx, wts, decoded[base])  # (n_levels, capacity)
        if raobs_traj.get('vertical_interpolation', 'exact') == 'log-linear':
            # Blend in the adjacent model level toward the ob's own real
            # pressure (alpha=0 leaves model_obspace unchanged -- the ob
            # sits exactly on its assigned level, or there was none here).
            neighbor_idx = raobs_traj['vert_neighbor_idx_'+base][oind]  # (n_levels, capacity)
            alpha = raobs_traj['vert_alpha_'+base][oind]
            if own_idx is not None:
                # use_drift_position: the neighbor LEVEL's value must be
                # sampled at the CURRENT level's own drift-corrected
                # horizontal position (own_idx/own_wts), not the
                # neighbor's -- gathering the neighbor's row straight out
                # of model_obspace (as below) would reuse the neighbor's
                # OWN position instead, mixing horizontal locations into
                # the vertical blend.
                neighbor_vals = _raobs_gather_per_level(
                    decoded[base], own_idx, own_wts, field_level_idx=neighbor_idx)
            else:
                neighbor_vals = torch.gather(model_obspace, 0, neighbor_idx)
            model_obspace = (1. - alpha) * model_obspace + alpha * neighbor_vals
        observation = raobs_traj['values_'+base][oind]
        mask = raobs_traj['mask_'+base][oind]
        interpolation_failed = ~torch.isfinite(model_obspace)
        used = mask & ~interpolation_failed
        safe_model_obspace = torch.where(interpolation_failed, torch.zeros_like(model_obspace), model_obspace)
        innovation = observation - safe_model_obspace
        if base == 'q':
            # RH_fraction * qsat(background), already computed per-
            # (level, station) in raobs_parquet.py.
            effective_error = raobs_traj['default_error_q'][oind]
            if frozen_qc:
                used = used & raobs_traj['bg_used']['q'][oind]
            else:
                threshold, absolute = _raobs_gross_check_threshold(raobs_traj, 'q')
                if threshold:
                    passes = innovation.abs() <= threshold * effective_error
                    if absolute is not None:
                        passes = passes & (innovation.abs() <= absolute)
                    used = used & passes.detach()
        else:
            error_spec = raobs_traj['error_'+base]
            # A tensor here is a per-level error_std TABLE: broadcast
            # across every obs/station at the NOMINAL model level
            # ('exact'), or evaluated per-cell at each observation's own
            # real reported pressure ('nearest'/'log-linear') -- see
            # get_raobs.
            effective_error = error_spec[oind] if torch.is_tensor(error_spec) else \
                torch.full_like(observation, error_spec)
            if frozen_qc:
                used = used & raobs_traj['bg_used'][base][oind]
            else:
                threshold, absolute = _raobs_gross_check_threshold(raobs_traj, base)
                if threshold:
                    passes = innovation.abs() <= threshold * effective_error
                    if absolute is not None:
                        passes = passes & (innovation.abs() <= absolute)
                    used = used & passes.detach()
        # Independent of whether a background check ran above: an
        # observation whose effective error is non-finite (e.g. a missing
        # archived background left source/default q error NaN, with no
        # bg_check configured to screen it) or non-positive must never be
        # used -- otherwise _raobs_term divides by it and the total loss
        # goes non-finite.
        used = used & torch.isfinite(effective_error) & (effective_error > 0)
        results[base] = (innovation, safe_model_obspace, effective_error, used)
    return results


def _aircraft_t_bias(aircraft_traj, oind, dtype=None):
    """VarBC temperature bias (capacity,) at slot `oind`: sum_k beta_k[tail]
    * p_k, 0 where the point has no corrected tail (src/aircraft_bias.py).
    None when bias correction is off. Differentiable in
    `aircraft_traj['bias_t']['beta']`, which compute_optimal swaps for its
    optimized coefficients."""
    bc = aircraft_traj.get('bias_t')
    if bc is None:
        return None
    idx = bc['tail_idx'][oind]
    pred = bc['predictors'][oind]
    beta = bc['beta']
    if dtype is not None:
        pred, beta = pred.to(dtype), beta.to(dtype)
    if beta.shape[0] == 0:
        return torch.zeros(idx.shape, dtype=pred.dtype, device=pred.device)
    bias = (beta[idx.clamp(min=0)] * pred).sum(-1)
    return torch.where(idx >= 0, bias, torch.zeros_like(bias))


def _aircraft_below_surface_depth(pressure_hpa, sp_hpa, cfg):
    """Depth of each point below the surface pressure `sp_hpa` (both hPa,
    same shape): returns (depth_hpa = p - sp, rlow, reject).
    rlow = max(ln(p / sp), 0) / cfg['level_dlnp'], UFO
    ObsErrorFactorPressureCheck's number of model levels below the surface
    (see AIRCRAFT_BELOW_SURFACE); reject = depth_hpa > cfg['max_depth_hpa']
    (all False when that is None). Non-finite inputs give rlow 0 and no
    rejection."""
    depth = pressure_hpa - sp_hpa
    finite = torch.isfinite(depth) & (pressure_hpa > 0) & (sp_hpa > 0)
    safe_ratio = torch.where(finite, pressure_hpa / torch.where(finite, sp_hpa, torch.ones_like(sp_hpa)),
                             torch.ones_like(pressure_hpa))
    rlow = torch.clamp(torch.log(safe_ratio) / cfg['level_dlnp'], min=0.0)
    if cfg.get('max_depth_hpa') is None:
        reject = torch.zeros_like(finite)
    else:
        reject = finite & (depth > cfg['max_depth_hpa'])
    return depth, rlow, reject


def _aircraft_slot_surface_pressure_hpa(aircraft_traj, oind, decoded_lo, decoded_hi, alpha, grid_interp):
    """Background surface pressure (hPa) at slot `oind`'s aircraft points:
    decode_state's 'surface_pressure' (Pa) linearly in time between the two
    bracketing model states (weight `alpha` on `decoded_hi`, as the loss's
    _interp_decoded), horizontally with the points' own weights."""
    if 'surface_pressure' not in decoded_lo:
        raise KeyError("observations.aircraft.below_surface needs 'surface_pressure' from the model's "
                       "decode_state, which this backend does not provide")
    sp_pa = decoded_lo['surface_pressure'] if alpha == 0.0 else (
        (1.0 - alpha) * decoded_lo['surface_pressure'] + alpha * decoded_hi['surface_pressure'])
    sp_pa = grid_interp.interp(aircraft_traj['interp_idx'][oind], aircraft_traj['interp_wts'][oind], sp_pa)
    finite = sp_pa[torch.isfinite(sp_pa)]
    if finite.numel() and not 3.0e4 < float(finite.median()) < 1.2e5:
        raise ValueError(f"observations.aircraft.below_surface: background surface pressure median "
                         f"{float(finite.median()):g} is not in Pa (expected ~1e5)")
    return sp_pa / 100.0


def _resolve_aircraft_below_surface(aircraft_traj, oind, sp_hpa):
    """Apply observations.aircraft.below_surface (`aircraft_traj
    ['below_surface']`) to slot `oind`, given the BACKGROUND surface
    pressure at its points (`sp_hpa`, hPa): GDASApp's
    ObsErrorFactorPressureCheck, error_<base> += inflation_per_level[base]
    x rlow (additive, as UFO), and, with max_depth_hpa set, mask_<base> off
    (qc_flag bit QC_BELOW_SURFACE) for points deeper than it. Also records
    p - sp_b in meta['below_surface_hpa']. Called once per slot and window,
    from the first background pass (compute_ps_observation_hx), so the
    errors and rejections stay fixed through the minimization -- UFO runs
    this filter once per outer loop."""
    from aircraft_parquet import QC_BELOW_SURFACE
    cfg = aircraft_traj['below_surface']
    # float64: ln(p / sp) for p close to sp loses ~1e-5 (relative) in float32
    pressure = aircraft_traj['pressure'][oind].to(torch.float64)
    depth, rlow, reject = _aircraft_below_surface_depth(pressure, sp_hpa.to(torch.float64), cfg)
    capacity = pressure.shape[-1]
    valid = torch.arange(capacity, device=pressure.device) < aircraft_traj['n_valid'][oind]
    rlow = torch.where(valid, rlow, torch.zeros_like(rlow))
    reject = reject & valid
    reject_np = reject.detach().cpu().numpy()
    meta = aircraft_traj['meta']
    for base in aircraft_traj['variables']:
        c = cfg['inflation_per_level'].get(base, 0.0)
        if c:
            error = aircraft_traj['error_'+base]
            error[oind] = error[oind] + (c * rlow).to(error.dtype)
        if reject_np.any():
            aircraft_traj['mask_'+base][oind] = aircraft_traj['mask_'+base][oind] & ~reject
            flag = meta['qc_flag_'+base]
            flag[oind] = flag[oind] | np.where(meta['available_'+base][oind] & reject_np,
                                               QC_BELOW_SURFACE, 0).astype(flag.dtype)
    meta['below_surface_hpa'][oind] = np.where(valid.detach().cpu().numpy(),
                                               depth.detach().cpu().numpy(), np.nan).astype(np.float32)


def _log_aircraft_below_surface(aircraft_traj, logger):
    """One log line per variable: points below the background surface
    (inflated) and rejected by max_depth_hpa, among the available points."""
    from aircraft_parquet import QC_BELOW_SURFACE
    meta = aircraft_traj['meta']
    depth = meta['below_surface_hpa']
    cfg = aircraft_traj['below_surface']
    for base in aircraft_traj['variables']:
        available = meta['available_'+base]
        with np.errstate(invalid='ignore'):
            below = available & (depth > 0)
        rejected = available & ((meta['qc_flag_'+base] & QC_BELOW_SURFACE) != 0)
        median = float(np.median(depth[below])) if below.any() else float('nan')
        logger.info(f"aircraft {base} below_surface: {int(below.sum())} of {int(available.sum())} available "
                    f"points below the background surface (median {median:.1f} hPa), error + "
                    f"{cfg['inflation_per_level'].get(base, 0.0):g} per GFS level; {int(rejected.sum())} rejected "
                    f"(> {cfg['max_depth_hpa']} hPa)")


def _compute_aircraft_observation_diagnostics_at_time(model, decoded, aircraft_traj, grid_interp, oind, frozen_qc=False):
    """Aircraft H(x) and QC for every configured variable at slot `oind`.

    H(x): the raobs 'log-linear' forward operator with per-level positions
    (raobs's `use_drift_position`) applied per point -- `decoded[base]`
    horizontally interpolated at the point's own position (`interp_idx`/`interp_wts`) on its nearest model level and
    on the adjacent level, blended in ln(p) to the point's own pressure
    (`level_idx_<base>`, `vert_neighbor_idx_<base>`, `vert_alpha_<base>`,
    all from `get_aircraft`). JEDI UFO VertInterp's log-linear method,
    including its clamp to the edge level outside the model's range.

    QC (GDASApp aircraft.yaml.j2): the read-time checks already folded
    into `mask_<base>`, then, evaluated at the current state --
      - Background Check per variable: reject |O-B| > min(absolute,
        threshold * scale * error) (`bg_check_threshold_<base>`,
        `bg_check_absolute_<base>`, per-point `bg_check_scale_<base>`;
        t 7, q 8, x0.7 for quality marks 3 (t) / 3, 7 (q));
      - winds: WindsSPDBCheck (`wind_gross_check`, per-point
        `wind_gross_cgross_<base>`, NaN = type not checked): reject u where
        |u_o - u_b| > cgross * clamp(error_u, error_min, error_max) *
        |u_o - u_b| / |V_o - V_b|, and likewise v. Only where both
        components are present and interpolated (a missing component is
        stored as 0, which would make up a departure); the verdicts of the
        background check above don't enter this.
    `frozen_qc`: use `aircraft_traj['bg_used'][base][oind]` (all checks
    resolved once against the background in `compute_optimal`) instead of
    recomputing them. `used` always also requires a finite H(x) and a
    finite, positive error.

    With bias correction on (`aircraft_traj['bias_t']`, src/aircraft_bias.py)
    the temperature innovation is O - bias - H(x) (`_aircraft_t_bias`), and
    the background check tests that corrected innovation, as GSI does.

    Returns `{base: (innovation, model_equivalent, effective_error, used)}`.
    """
    idx = aircraft_traj['interp_idx'][oind][None]   # (1, capacity, k)
    wts = aircraft_traj['interp_wts'][oind][None]
    results = {}
    valid = {}
    for base in aircraft_traj['variables']:
        field = decoded[base]
        level = aircraft_traj['level_idx_'+base][oind][None]
        neighbor = aircraft_traj['vert_neighbor_idx_'+base][oind][None]
        alpha = aircraft_traj['vert_alpha_'+base][oind]
        own = _raobs_gather_per_level(field, idx, wts, field_level_idx=level)[0]
        other = _raobs_gather_per_level(field, idx, wts, field_level_idx=neighbor)[0]
        model_obspace = (1. - alpha) * own + alpha * other
        observation = aircraft_traj['values_'+base][oind]
        interpolation_failed = ~torch.isfinite(model_obspace)
        used = aircraft_traj['mask_'+base][oind] & ~interpolation_failed
        valid[base] = used
        safe_model_obspace = torch.where(interpolation_failed, torch.zeros_like(model_obspace), model_obspace)
        innovation = observation - safe_model_obspace
        if base == 't':
            bias = _aircraft_t_bias(aircraft_traj, oind, dtype=innovation.dtype)
            if bias is not None:
                innovation = innovation - bias
        effective_error = aircraft_traj['error_'+base][oind]
        if frozen_qc:
            used = used & aircraft_traj['bg_used'][base][oind]
        else:
            threshold = aircraft_traj.get('bg_check_threshold_'+base)
            if threshold:
                limit = float(threshold) * effective_error
                scale = aircraft_traj.get('bg_check_scale_'+base)
                if scale is not None:
                    limit = limit * scale[oind].to(limit.dtype)
                absolute = aircraft_traj.get('bg_check_absolute_'+base)
                if absolute is not None:
                    limit = torch.clamp(limit, max=float(absolute))
                used = used & (innovation.abs() <= limit).detach()
        results[base] = [innovation, safe_model_obspace, effective_error, used]

    gross = aircraft_traj.get('wind_gross_check')
    if gross is not None and not frozen_qc:
        du = results['u'][0].detach()
        dv = results['v'][0].detach()
        residual = torch.sqrt(du * du + dv * dv)
        pair = valid['u'] & valid['v']
        for base, own in (('u', du), ('v', dv)):
            cgross = aircraft_traj['wind_gross_cgross_'+base][oind].to(own.dtype)
            error = torch.clamp(results[base][2].to(own.dtype), min=gross['error_min'], max=gross['error_max'])
            # UFO: |own| > cgross * error * |own| / residual (no check where
            # cgross is NaN; never rejected where own == 0)
            limit = cgross * error * own.abs() / torch.where(residual > 0, residual, torch.ones_like(residual))
            fails = pair & torch.isfinite(cgross) & (own.abs() > limit)
            results[base][3] = results[base][3] & ~fails

    for base, entry in results.items():
        effective_error = entry[2]
        entry[3] = entry[3] & torch.isfinite(effective_error) & (effective_error > 0)
        results[base] = tuple(entry)
    return results


def _gpsro_columns(t_field, q_field, z_field, gpsro_traj, oind):
    """Model t, q, z columns (capacity, n_levels), bottom-to-top, at slot
    `oind`'s GPSRO observations (q zero above its top level)."""
    idx = gpsro_traj['interp_idx'][oind]
    wts = gpsro_traj['interp_wts'][oind]
    t = t_field[gpsro_traj['t_index']]
    z = z_field[gpsro_traj['z_index']]
    q = q_field[gpsro_traj['q_index']] * gpsro_traj['q_present'][:, None].to(q_field.dtype)
    return tuple(((f[:, idx] * wts.to(f.dtype)).sum(-1)).transpose(0, 1) for f in (t, q, z))


def _compute_gpsro_observation_diagnostics_at_time(model, decoded, gpsro_traj, oind, frozen_qc=False,
                                                   use_checkpoint=False):
    """GPSRO bending-angle H(x) and QC at slot `oind` (src/gpsro_operator.py).

    QC, evaluated at the current state (no gradients): the column must be
    integrable (`gpsro_operator.column_validity`) and the impact parameter
    above any ducting layer (`gpsro_operator.duct_floor_m`); NBAM's level checks and
    super-refraction steps (`gpsro_operator.nbam_screen`); then GDASApp's
    Background Check RONBAM (reject |H(x) - y| > y x cutoff, cutoff from
    the impact height, latitude, satellite and the model Tv at the
    observation) and RONBAMErrInflate (error x sqrt(N), N = observations
    still used in the same profile and model layer; observations.gpsro.
    error_inflation). `frozen_qc`: RONBAM's decision and the inflation are
    `gpsro_traj['bg_used']`/`['bg_inflation']`, resolved once against the
    background in `compute_optimal`; the operator's own checks stay live.

    `use_checkpoint`: wrap the gather + Abel integral in
    torch.utils.checkpoint (recomputed in the backward pass) -- without it
    the graph of a slot of ~2e5 observations keeps ~1.2 GB until backward.

    Returns a dict of (capacity,) tensors: 'innovation' (y - H(x), 0 where
    not simulated), 'model_equivalent' (NaN where not simulated),
    'effective_error' (inflated, x error_scale), 'used' (passes every check; includes
    monitored satellites), 'assimilated' (used and not monitored -- the Jo
    observations), 'qc_flag' (gpsro_parquet.QC_* background-dependent bits),
    'layer' (NBAM modelLayerIndex), 'inflation' (the error factor).
    """
    import gpsro_operator as op
    import gpsro_parquet
    traj = gpsro_traj
    t_field, q_field, z_field = decoded['t'], decoded['q'], decoded['z']
    sp_field = decoded['sp'] if 'sp' in decoded else decoded['surface_pressure']
    pressure = traj['pressure_hpa']
    lat = traj['lat'][oind]
    radius_base = traj['radius_base'][oind]
    impact = traj['impact_height'][oind]
    observation = traj['values'][oind]
    valid = traj['valid'][oind]
    record = traj['record'][oind]
    constants = traj['refractivity_constants']
    n_levels = int(pressure.numel())

    with torch.no_grad():
        t, q, z = _gpsro_columns(t_field.detach(), q_field.detach(), z_field.detach(), traj, oind)
        idx, wts = traj['interp_idx'][oind], traj['interp_wts'][oind]
        sp_hpa = (sp_field.detach()[idx] * wts.to(sp_field.dtype)).sum(-1) / 100.
        n_below = op.levels_below_surface(pressure, sp_hpa)
        zs = op.surface_geopotential_height_m(z, pressure, sp_hpa)
        refractivity, height, refractional_height = op.column_geometry(t, q, z, pressure, lat, radius_base, constants)
        column_ok = op.column_validity(t, q, z, refractivity, refractional_height, radius_base, n_below)
        below_duct = impact < op.duct_floor_m(refractional_height, n_below)
        screen = op.nbam_screen(
            refractivity, height, refractional_height, impact, observation, record, n_below, zs, t * (1. + FV * q),
            min_model_level=traj['min_model_level'], top_extrapolation_m=traj['top_extrapolation_m'],
            super_refraction=traj['super_refraction'], sr_steps=traj['sr_steps'])
        simulate = (valid & column_ok & ~below_duct & ~screen['below_model_levels'] & ~screen['above_model_top']
                    & ~screen['super_refraction'] & ~screen['super_refraction_step2'])

    def _hx(t_full, q_full, z_full):
        tc, qc, zc = _gpsro_columns(t_full, q_full, z_full, traj, oind)
        return op.simulate_bending_angles(tc, qc, zc, pressure, lat, radius_base, impact, simulate, constants)

    if use_checkpoint and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint as torch_checkpoint
        model_equivalent = torch_checkpoint(_hx, t_field, q_field, z_field, use_reentrant=False)
    else:
        model_equivalent = _hx(t_field, q_field, z_field)

    with torch.no_grad():
        finite = torch.isfinite(model_equivalent) & (model_equivalent > 0)
        used = simulate & finite
        qc_flag = torch.zeros(observation.shape, dtype=torch.int16, device=observation.device)
        for bit, failed in ((gpsro_parquet.QC_COLUMN_INVALID, valid & ~column_ok),
                            (gpsro_parquet.QC_BELOW_DUCT, valid & column_ok & below_duct),
                            (gpsro_parquet.QC_BELOW_MODEL_LEVELS, valid & screen['below_model_levels']),
                            (gpsro_parquet.QC_ABOVE_MODEL_TOP, valid & screen['above_model_top']),
                            (gpsro_parquet.QC_SUPER_REFRACTION, valid & screen['super_refraction']),
                            (gpsro_parquet.QC_SUPER_REFRACTION_STEP2, valid & screen['super_refraction_step2'])):
            qc_flag = qc_flag | torch.where(failed, bit, 0).to(torch.int16)
        if traj['bg_check']:
            imp_km = (impact + traj['geoid'][oind]) / 1000.   # impact parameter - curvature (UFO's)
            cutoff = op.ronbam_relative_cutoff(imp_km, lat, screen['virtual_temperature'], traj['satellite_id'][oind])
            ronbam_fail = used & ((model_equivalent.detach() - observation).abs() > observation * cutoff)
            qc_flag = qc_flag | torch.where(ronbam_fail, gpsro_parquet.QC_BACKGROUND_CHECK, 0).to(torch.int16)
        else:
            ronbam_fail = torch.zeros_like(used)
        monitor = traj['monitor'][oind]
        if frozen_qc:
            used = used & traj['bg_used'][oind]
            inflation = traj['bg_inflation'][oind]
        else:
            used = used & ~ronbam_fail
            inflation = (op.layer_inflation_factor(used & ~monitor, record, screen['layer'], n_levels)
                         if traj['error_inflation'] else torch.ones_like(observation))
        effective_error = traj['error'][oind] * inflation.to(traj['error'].dtype) * traj['error_scale']
        used = used & torch.isfinite(effective_error) & (effective_error > 0)

    safe = torch.where(simulate & finite, model_equivalent, torch.zeros_like(model_equivalent))
    return {
        'innovation': torch.where(simulate & finite, observation - safe, torch.zeros_like(safe)),
        'model_equivalent': torch.where(simulate & finite, model_equivalent.detach(),
                                        torch.full_like(safe, float('nan'))),
        'effective_error': effective_error,
        'used': used,
        'assimilated': used & ~monitor,
        'qc_flag': qc_flag,
        'layer': screen['layer'],
        'inflation': inflation,
    }


def _resolve_loss_interp_specs(model, exp):
    """Which decoded fields must be linearly time-interpolated between the two
    bracketing 6h model states for a sub-6h obs slot.

    Returns a list of `(base_key, [alias_keys])` -- e.g. `('z', ['geopotential'])`
    -- covering exactly the `loss_variables` config list (base names), plus
    'z' (always: `_compute_ps_observation_diagnostics_at_time` reads
    `decoded['geopotential']` unconditionally -- for its `.device` and the
    obs-space finiteness QC check -- even for `ps_operator='ps'`, whose H(x)
    itself needs only t/q/sp). Defaults `loss_variables` to what the active
    `ps_operator` reads, and errors if an explicit list omits something the
    operator needs or names a non-variable.
    """
    ps_operator = exp.get('ps_operator', 'logpinterp')
    required = _PS_OPERATOR_REQUIRES.get(ps_operator)
    if required is None:
        raise ValueError(f"unknown ps_operator {ps_operator!r}")
    names = exp.get('loss_variables')
    if names is None:
        names = set(required)
    else:
        names = set(names)
        missing = required - names
        if missing:
            raise ValueError(
                f"loss_variables {sorted(names)} is missing {sorted(missing)} "
                f"required by ps_operator={ps_operator!r}"
            )
    names |= {'z'}
    # raobs variable bases ('t'/'u'/'v'/'q') need the same time-interpolated
    # decode -- folded in here rather than a second decode_state call, since
    # raobs observations share psobs's obs-slot grid (see get_raobs).
    if exp.get('raobs_enabled', False):
        names |= {RAOBS_VARIABLE_MODEL_BASE[v] for v in exp['raobs_variables']}
    # aircraft shares the same obs-slot grid (see get_aircraft).
    if exp.get('aircraft_enabled', False):
        names |= {RAOBS_VARIABLE_MODEL_BASE[v] for v in exp['aircraft_variables']}
    # gpsro (same obs-slot grid): refractivity and heights from t, q, z; the
    # surface pressure for its model-surface checks
    if exp.get('gpsro_enabled', False):
        names |= {'t', 'q', 'z', 'sp'}
    # the radiance operators' fields (t, q and the surface fields this model
    # has; get_radobs checks that every field a decoder reads is there)
    names |= {f for f in radiance_obs.model_fields(exp) if model.is_known_variable(f)}
    specs = []
    for base in sorted(names):
        if not model.is_known_variable(base):
            raise KeyError(f"loss_variables entry {base!r} is not a model variable or family")
        specs.append((base, list(_DECODE_ALIASES.get(base, []))))
    return specs


def _interp_decoded(decoded_lo, decoded_hi, alpha, interp_specs):
    """Linear time interpolation of just the fields in `interp_specs` between
    two decoded model states. `alpha` in [0, 1]: 0 -> `decoded_lo`, 1 ->
    `decoded_hi`. The result carries the base key and each alias key pointing
    at the same interpolated tensor (the forward operator reads the aliases).
    """
    out = {}
    for base, aliases in interp_specs:
        v = (1.0 - alpha) * decoded_lo[base] + alpha * decoded_hi[base]
        out[base] = v
        for al in aliases:
            out[al] = v
    return out


def _resolve_control_mask(model, exp, n_vars, device):
    """Bool `(n_vars,)` packed-state column mask for `control_variables`
    (config, family/single base names).

    True  -> the latent increment MAY modify this variable at the injection
             step.
    False -> the variable is overwritten there with the uncorrected
             first-step forecast, so the increment's *direct* effect on it is
             exactly zeroed (it can still evolve downstream in response to the
             controlled variables).

    A backend's `diagnostic_columns` (output-only fields, if it declares
    any) are always True, whatever `control_variables` says -- see below.

    Returns `None` when `control_variables` is absent (no masking -- the
    increment is free on every variable, the default behaviour).

    Column lookup (`model.resolve_columns`) checks pressure-level families
    before any single-level/raw-checkpoint fallback -- see the long-window-4dvar-aifsv2 repo's CLAUDE.md for the
    bug that shipped from getting that order backwards, which is exactly
    what `resolve_columns` closes off at the source for every backend behind
    the `LatentForecastModel` interface, not just AIFS.

    `n_vars` (and hence the mask's meaning) is layout-dependent -- callers
    pass `input_encoded.state.shape[1]` for `model.state_layout ==
    'channels_first'` (FCN3) or `input_encoded.state.shape[-1]` for
    `'channels_last'` (AIFS); see `compute_optimal` and `_apply_control_mask`.
    """
    names = exp.get('control_variables')
    if names is None:
        return None
    mask = torch.zeros(n_vars, dtype=torch.bool, device=device)
    for base in names:
        try:
            cols = model.resolve_columns(base)
        except KeyError:
            raise KeyError(f"control_variables entry {base!r} is not a model variable or family")
        for i in cols:
            mask[i] = True
    # Output-only diagnostic columns (backend-declared, e.g. ACE2's h500/
    # TMP850/fluxes) are never reset: they don't feed the next step, so
    # resetting them protects nothing and only replaces the analysis's own
    # diagnosis with the background's -- which made ACE2's h500-based z500
    # "after" line identical to "before" whenever control_variables omitted
    # h500.
    for i in getattr(model, 'diagnostic_columns', ()):
        mask[i] = True
    return mask


@torch.no_grad()
def compute_ps_observation_hx(model, model_state, verif_ic, psobs_traj, exp, grid_interp,
                              interp_specs, step_start=0, raobs_traj=None, aircraft_traj=None, rad_trajs=None,
                              wc_state=None, gpsro_traj=None):
    """Evaluate a trajectory at every surface-pressure observation slot.
    `wc_state` (under weak constraint: `exp['wc_state']` for an analysis, the
    carried first guess for a background): the model-error corrections added
    along the way (see `_wc_step`).
    Post-optimization diagnostics only -- no gradients anywhere here.

    Returns `(obs_trajectory, model_trajectory, raobs_trajectory,
    aircraft_trajectory, gpsro_trajectory, rad_trajectories)`; the last four
    are None when `raobs_traj` / `aircraft_traj` / `gpsro_traj` / `rad_trajs`
    is None.
      - `model_trajectory`: the decoded model state at every 6h step, from
        `step_start` to `n_steps` inclusive (native rollout cadence).
      - `obs_trajectory`: H(x)/QC at every obs slot `j` with
        `step_lo[j] >= step_start`, using the same time-interpolation as the
        loss (`_interp_decoded` over `interp_specs`). Slots earlier than
        `step_start` are omitted -- the caller pads them.
      - `raobs_trajectory`: `None` if `raobs_traj` is None, else the same
        shape of thing as `obs_trajectory` but per raobs variable base
        (`{base: {name: array}}`) -- raobs shares psobs's obs-slot grid
        (`step_lo`/`alpha`), so the same per-step loop records both.
      - `aircraft_trajectory`: the same for `aircraft_traj` (`{base: {name:
        (slot, capacity) array}}`), from
        `_compute_aircraft_observation_diagnostics_at_time`.
      - `rad_trajectories`: per radiance sensor, in `rad_trajs` order,
        `model_equivalent` `(slot, capacity, nch)` and `screened` / `used`
        from `radiance_obs.hx_at_time` (with each sensor's `zeta_eval`
        emissivity control, None = 0).
      - `gpsro_trajectory`: `{name: (slot, capacity) array}` from
        `_compute_gpsro_observation_diagnostics_at_time` (model_equivalent,
        effective_error, used, assimilated, qc_flag, layer, inflation), QC
        live (the background pass is what frozen_qc freezes).

    `step_start`: the 6h-step index `model_state` sits at. 0 for the
    background; `dt_verif // 6` for a latent analysis (valid at
    `window_start + dt_verif` -- see `compute_optimal`'s docstring).

    observations.aircraft.below_surface (`aircraft_traj['below_surface']`)
    is resolved here, once: on the first call with `step_start == 0` (the
    background pass, compute_optimal's or save_trajectory_diagnostics's
    fallback), each slot's background surface pressure sets that slot's
    error inflation / rejection (`_resolve_aircraft_below_surface`) before
    its H(x) and QC, and `aircraft_traj['below_surface_resolved']` keeps
    later calls (the analysis) from changing them.

    Entirely backend-agnostic (only uses `model.advance`/`model.decode_state`).
    Does NOT re-prime FCN3's stochastic noise state before running (see
    module docstring's note on which call sites do and don't) -- this
    trajectory's exact noise realization is whatever the model happens to
    carry at call time. A no-op for AIFS.
    """
    n_steps = psobs_traj['n_steps']
    step_lo = psobs_traj['step_lo'].tolist()
    alpha = psobs_traj['alpha'].tolist()
    n_obs = len(step_lo)
    nobs_max = exp['nobs_max']

    slots_by_step = {}
    for j in range(n_obs):
        if step_lo[j] >= step_start:
            slots_by_step.setdefault(step_lo[j], []).append(j)

    diagnostics = {}
    model_outputs = {}
    raobs_diagnostics = {base: {} for base in raobs_traj['variables']} if raobs_traj is not None else None
    aircraft_diagnostics = {base: {} for base in aircraft_traj['variables']} if aircraft_traj is not None else None
    gpsro_diagnostics = {}
    gpsro_fields = ('model_equivalent', 'effective_error', 'used', 'assimilated', 'qc_flag', 'layer', 'inflation')
    rad_diagnostics = [{} for _ in rad_trajs] if rad_trajs is not None else None

    def _record_rad(j, decoded_j):
        for rad_traj, rad_diag in zip(rad_trajs, rad_diagnostics):
            _, model_equivalent, screened, used = radiance_obs.hx_at_time(model, decoded_j, rad_traj, grid_interp, j)
            for name, value in {'model_equivalent': model_equivalent, 'screened': screened, 'used': used}.items():
                rad_diag.setdefault(name, []).append(value.detach().cpu().numpy())

    def _record_obs(j, decoded_j):
        innovation, model_equivalent, effective_error, available, used, qc_flag = \
            _compute_ps_observation_diagnostics_at_time(model, decoded_j, verif_ic, psobs_traj, exp, j, grid_interp)
        for name, value in {
            'model_equivalent': model_equivalent,
            'effective_error': effective_error,
            'available': available,
            'used': used,
            'qc_flag': qc_flag,
        }.items():
            diagnostics.setdefault(name, []).append(value.detach().cpu().numpy())

    def _record_raobs(j, decoded_j):
        results = _compute_raobs_observation_diagnostics_at_time(model, decoded_j, raobs_traj, grid_interp, j)
        for base, (innovation, model_equivalent, effective_error, used) in results.items():
            for name, value in {
                'model_equivalent': model_equivalent,
                'effective_error': effective_error,
                'used': used,
            }.items():
                raobs_diagnostics[base].setdefault(name, []).append(value.detach().cpu().numpy())

    def _record_aircraft(j, decoded_j):
        results = _compute_aircraft_observation_diagnostics_at_time(model, decoded_j, aircraft_traj, grid_interp, j)
        for base, (innovation, model_equivalent, effective_error, used) in results.items():
            fields = {'model_equivalent': model_equivalent, 'used': used}
            if base == 't' and aircraft_traj.get('bias_t') is not None:
                fields['bias'] = _aircraft_t_bias(aircraft_traj, j, dtype=model_equivalent.dtype)
            for name, value in fields.items():
                aircraft_diagnostics[base].setdefault(name, []).append(value.detach().cpu().numpy())

    def _record_gpsro(j, decoded_j):
        results = _compute_gpsro_observation_diagnostics_at_time(model, decoded_j, gpsro_traj, j)
        for name in gpsro_fields:
            gpsro_diagnostics.setdefault(name, []).append(results[name].detach().cpu().numpy())

    resolve_below_surface = (aircraft_traj is not None and aircraft_traj.get('below_surface') is not None
                             and step_start == 0 and not aircraft_traj.get('below_surface_resolved', False))

    f_state = model_state
    decoded_prev = model.decode_state(f_state)
    for name, value in decoded_prev.items():
        model_outputs.setdefault(name, []).append(value.detach().cpu().numpy())

    if wc_state:
        _prime_noise_at(model, f_state, step_start)   # the noise of the cost's rollout (see _wc_step)
    for s in range(step_start + 1, n_steps + 1):
        with torch.no_grad():
            f_state = _wc_step(model, f_state, s, wc_state)
        decoded_cur = model.decode_state(f_state)
        for name, value in decoded_cur.items():
            model_outputs.setdefault(name, []).append(value.detach().cpu().numpy())
        for j in slots_by_step.get(s - 1, []):
            a = alpha[j]
            if a == 0.0:
                decoded_j = decoded_prev
            elif a == 1.0:
                decoded_j = decoded_cur
            else:
                decoded_j = _interp_decoded(decoded_prev, decoded_cur, a, interp_specs)
            _record_obs(j, decoded_j)
            if raobs_traj is not None:
                _record_raobs(j, decoded_j)
            if aircraft_traj is not None:
                if resolve_below_surface:
                    _resolve_aircraft_below_surface(aircraft_traj, j, _aircraft_slot_surface_pressure_hpa(
                        aircraft_traj, j, decoded_prev, decoded_cur, a, grid_interp))
                _record_aircraft(j, decoded_j)
            if gpsro_traj is not None:
                _record_gpsro(j, decoded_j)
            if rad_trajs is not None:
                _record_rad(j, decoded_j)
        decoded_prev = decoded_cur
    if resolve_below_surface:
        aircraft_traj['below_surface_resolved'] = True

    model_trajectory = {name: np.stack(v, axis=0) for name, v in model_outputs.items()}
    if not diagnostics:
        # No obs slot at or after step_start (only possible if step_start
        # covers the whole window -- e.g. dt_verif >= window length). Return
        # empty arrays so a caller that pads still has the expected keys.
        diagnostics = {k: [] for k in
                       ('model_equivalent', 'effective_error', 'available', 'used', 'qc_flag')}
    obs_trajectory = {
        name: (np.stack(v, axis=0) if v else np.empty((0, nobs_max)))
        for name, v in diagnostics.items()
    }
    raobs_trajectory = None
    if raobs_traj is not None:
        # No obs slot at or after step_start for a base (same corner case as
        # `diagnostics` above -- e.g. a one-step window, dt_verif >=
        # window length) leaves that base's dict missing its field keys
        # entirely. Ensure all three are present (as empty lists) before
        # stacking, so a caller that pads (`_pad_leading`, which needs
        # `.shape[1:]`/`.dtype`) still finds correctly shaped empty arrays
        # instead of a KeyError.
        for base in raobs_traj['variables']:
            for name in ('model_equivalent', 'effective_error', 'used'):
                raobs_diagnostics[base].setdefault(name, [])
        raobs_trajectory = {
            base: {
                name: (np.stack(v, axis=0) if v else np.empty(
                    (0, raobs_traj['levels_hpa'][base].shape[0], raobs_traj['values_' + base].shape[-1]),
                    dtype=(bool if name == 'used' else np.float32),
                ))
                for name, v in fields.items()
            }
            for base, fields in raobs_diagnostics.items()
        }
    aircraft_trajectory = None
    if aircraft_traj is not None:
        capacity = aircraft_traj['values_' + aircraft_traj['variables'][0]].shape[-1]
        aircraft_trajectory = {
            base: {
                name: (np.stack(fields[name], axis=0) if fields.get(name) else np.empty(
                    (0, capacity), dtype=(bool if name == 'used' else np.float32)))
                for name in ('model_equivalent', 'used') + (
                    ('bias',) if base == 't' and aircraft_traj.get('bias_t') is not None else ())
            }
            for base, fields in aircraft_diagnostics.items()
        }
    rad_trajectories = None
    if rad_trajs is not None:
        rad_trajectories = []
        for rad_traj, d in zip(rad_trajs, rad_diagnostics):
            cap, nch = rad_traj['y'].shape[1:]
            empty = {'model_equivalent': np.empty((0, cap, nch), np.float32),
                     'screened': np.empty((0, cap), bool), 'used': np.empty((0, cap, nch), bool)}
            rad_trajectories.append({name: (np.stack(d[name], axis=0) if d.get(name) else empty[name])
                                     for name in empty})
    gpsro_trajectory = None
    if gpsro_traj is not None:
        capacity = gpsro_traj['values'].shape[-1]
        dtypes = {'used': bool, 'assimilated': bool, 'qc_flag': np.int16, 'layer': np.int64}
        gpsro_trajectory = {
            name: (np.stack(gpsro_diagnostics[name], axis=0) if gpsro_diagnostics.get(name) else
                   np.empty((0, capacity), dtype=dtypes.get(name, np.float32)))
            for name in gpsro_fields
        }
    return obs_trajectory, model_trajectory, raobs_trajectory, aircraft_trajectory, gpsro_trajectory, rad_trajectories


# ---------------------------------------------------------------------------
# rollout / loss / optimizer
# ---------------------------------------------------------------------------

def forecast(model, model_state, steps):
    return model.advance(model_state, steps=steps)


def _apply_control_mask(state, keep_mask, ref_state, state_layout):
    """Broadcast `keep_mask` (n_vars,) against the packed state and select
    between `state`/`ref_state`. `state_layout` (`model.state_layout` --
    'channels_first' for FCN3's `(1, n_vars, H, W)` packing, 'channels_last'
    for AIFS's `(1, multi_step, n_points, n_vars)` packing, `n_vars`
    trailing) determines whether the mask needs an explicit reshape or
    already broadcasts as-is."""
    if state_layout == 'channels_first':
        return torch.where(keep_mask.view(1, -1, 1, 1), state, ref_state)
    elif state_layout == 'channels_last':
        return torch.where(keep_mask, state, ref_state)
    raise ValueError(f"unknown state_layout {state_layout!r} (expected 'channels_first' or 'channels_last')")


def _box_centre_cos(ilat, box_deg):
    """cos(latitude) at the centre of latitude band `ilat` of `box_deg`-degree
    boxes counted from 90S, with the band clipped at 90N: when box_deg does
    not divide 180 the last band would run past the pole, and its unclipped
    centre (110 for 80-degree boxes) has a negative cosine."""
    south = -90.0 + ilat.to(torch.float32) * box_deg
    north = torch.clamp(south + box_deg, max=90.0)
    return torch.cos(torch.deg2rad(0.5 * (south + north)))


def _obs_density_weights(used, lat, lon, box_deg):
    """Per-ob Jo weights that make one obs slot's Jo an area-weighted rather
    than an obs-weighted sum (exp['obs_density_box_deg']; ported from the
    JAX ensemble branch, lw4dvar-torch-frolovsa, where it cut z500 RMSE ~7%
    globally / ~10% in the SH over 60 cycles of the deterministic control).

    Used obs are binned into box_deg x box_deg lat-lon boxes; an ob in box b
    gets cos(lat of b's centre) / (number of used obs in b), so every unit of
    AREA with at least one ob counts equally -- dense networks (NH land) are
    down-weighted, isolated obs (SH, oceans) up-weighted. The weights are
    then rescaled to sum to the number of used obs, so Jo keeps its scale
    against Jc (which is normalized by N_obs). A weight w acts like an ob
    error sigma / sqrt(w). Unused slots (QC-rejected, padding) get 0.

    `used` is boolean (nobs_max,); lat/lon in degrees, same shape. The
    weights depend only on ob locations and the QC mask, so no gradient flows
    through them; they do follow the dynamic background check each epoch."""
    m = used.to(torch.float32)
    nlat_b = int(math.ceil(180.0 / box_deg))
    nlon_b = int(math.ceil(360.0 / box_deg))
    # padding slots carry lat/lon = 1e10 -- the clamp keeps their (unused)
    # box index in range; their weight is zeroed by m anyway
    ilat = torch.clamp(torch.floor((lat + 90.0) / box_deg), 0, nlat_b - 1).to(torch.int64)
    ilon = torch.clamp(torch.floor(torch.remainder(lon, 360.0) / box_deg), 0, nlon_b - 1).to(torch.int64)
    box = ilat * nlon_b + ilon
    counts = torch.zeros(nlat_b * nlon_b, dtype=torch.float32, device=m.device).scatter_add_(0, box, m)
    area = _box_centre_cos(ilat, box_deg)
    w = m * area / torch.clamp(counts[box], min=1.0)
    return w * m.sum() / torch.clamp(w.sum(), min=1e-30)


def _level_density_weights(used, lat, lon, level, n_levels, box_deg):
    """`_obs_density_weights` for an upper-air observation type in one obs
    slot (`observations.raobs.obs_density_box_deg` /
    `observations.aircraft.obs_density_box_deg`): the same scheme --
    cos(box-centre latitude) / (number of used obs sharing the box), then
    rescaled so the weights sum to the number of used obs -- but obs are
    counted per (box_deg x box_deg lat-lon box, MODEL LEVEL), not per box,
    so the levels of one sounding or one aircraft ascent in a box are not
    lumped together as if they were a single observation. Called once per
    slot and per variable, so a box count never spans two obs slots and
    each slot's (and variable's) Jo keeps its scale.

    `used`, `lat`, `lon` (degrees) and `level` (the model-level index each
    ob is compared at: raobs's row, aircraft's `level_idx_<base>`) share
    one shape, any shape; `n_levels` bounds `level`. Unused/padding obs get
    weight 0. No gradient flows through the weights; like the ps ones they
    follow the live background check each epoch."""
    shape = used.shape
    m = used.reshape(-1).to(torch.float32)
    lat = torch.nan_to_num(lat.reshape(-1).to(torch.float32))
    lon = torch.nan_to_num(lon.reshape(-1).to(torch.float32))
    level = torch.clamp(level.reshape(-1).to(torch.int64), 0, n_levels - 1)
    nlat_b = int(math.ceil(180.0 / box_deg))
    nlon_b = int(math.ceil(360.0 / box_deg))
    ilat = torch.clamp(torch.floor((lat + 90.0) / box_deg), 0, nlat_b - 1).to(torch.int64)
    ilon = torch.clamp(torch.floor(torch.remainder(lon, 360.0) / box_deg), 0, nlon_b - 1).to(torch.int64)
    box = (ilat * nlon_b + ilon) * n_levels + level
    counts = torch.zeros(nlat_b * nlon_b * n_levels, dtype=torch.float32, device=m.device).scatter_add_(0, box, m)
    area = _box_centre_cos(ilat, box_deg)
    w = m * area / torch.clamp(counts[box], min=1.0)
    w = w * m.sum() / torch.clamp(w.sum(), min=1e-30)
    return w.reshape(shape)


def _density_cap_weights(used, lat, lon, level, n_levels, box_deg, cap, time_bin=None):
    """Per-ob Jo weights min(1, cap / n) (observations.aircraft.
    density_control), n = the number of USED obs sharing the ob's cell
    (box_deg x box_deg lat-lon box, model level `level`, and `time_bin` when
    given). Unlike _level_density_weights there is no area factor and no
    rescaling: a cell of n > cap obs counts as `cap` obs in Jo, a cell of
    n <= cap is unchanged, so the total weight drops. Unused/padding obs get
    0. Inputs share one shape (any); no gradient flows through the weights.
    Cells are counted with torch.unique over the used obs only, so memory
    scales with the obs, not the grid."""
    shape = used.shape
    m = used.reshape(-1)
    w = torch.zeros(m.shape, dtype=torch.float32, device=m.device)
    if not bool(m.any()):
        return w.reshape(shape)
    nlat_b = int(math.ceil(180.0 / box_deg))
    nlon_b = int(math.ceil(360.0 / box_deg))
    lat = torch.nan_to_num(lat.reshape(-1)[m].to(torch.float64))
    lon = torch.nan_to_num(lon.reshape(-1)[m].to(torch.float64))
    ilat = torch.clamp(torch.floor((lat + 90.0) / box_deg), 0, nlat_b - 1).to(torch.int64)
    ilon = torch.clamp(torch.floor(torch.remainder(lon, 360.0) / box_deg), 0, nlon_b - 1).to(torch.int64)
    lev = torch.clamp(level.reshape(-1)[m].to(torch.int64), 0, n_levels - 1)
    cell = (ilat * nlon_b + ilon) * n_levels + lev
    if time_bin is not None:
        cell = cell + time_bin.reshape(-1)[m].to(torch.int64) * (nlat_b * nlon_b * n_levels)
    _, inverse, counts = torch.unique(cell, return_inverse=True, return_counts=True)
    w[m] = torch.clamp(float(cap) / counts[inverse].to(torch.float32), max=1.0)
    return w.reshape(shape)


def _setup_aircraft_density_time_bins(cfg, dt_obs, traj, device):
    """get_aircraft's part of observations.aircraft.density_control: checks
    `time_hours` against dt_obs and, when it splits a slot, gives each point
    its sub-bin of the slot (`density_time_bin`, (n_obs, capacity) int64):
    points sit within (-dt_obs/2, dt_obs/2] h of their slot time
    (aircraft_parquet._nearest_slot), split into dt_obs / time_hours equal
    bins; points outside (the window edges' time tolerance) join the end
    bins. Returns cfg (None = off)."""
    if cfg is None:
        return None
    time_hours = cfg['time_hours']
    if time_hours is None or abs(time_hours - dt_obs) < 1e-9:
        return cfg
    n_bins = dt_obs / time_hours
    if time_hours > dt_obs or abs(n_bins - round(n_bins)) > 1e-6:
        raise ValueError(f"observations.aircraft.density_control.time_hours ({time_hours:g}) must divide "
                         f"dt_obs ({dt_obs:g} h) into a whole number of bins")
    n_bins = int(round(n_bins))
    dt = np.nan_to_num(np.asarray(traj['meta']['time_offset_hours'], dtype=np.float64))
    # (-dt_obs/2, dt_obs/2] -> 0..n_bins-1 (the closed upper edge joins the last bin)
    edge = np.ceil((dt + dt_obs / 2.0) / time_hours - 1e-9) - 1
    traj['density_time_bin'] = torch.as_tensor(np.clip(edge, 0, n_bins - 1).astype(np.int64), device=device)
    return cfg


def _aircraft_density_weights(aircraft_traj, oind, base, used):
    """observations.aircraft.density_control's Jo weights for one obs slot
    and variable (None when it is off or excludes `base`): _density_cap_
    weights over the slot's used points, per (box, the point's model level
    `level_idx_<base>`, time bin)."""
    cfg = aircraft_traj.get('density_control')
    if cfg is None or base not in cfg['variables']:
        return None
    time_bin = aircraft_traj['density_time_bin'][oind] if 'density_time_bin' in aircraft_traj else None
    return _density_cap_weights(
        used, aircraft_traj['lat'][oind], aircraft_traj['lon'][oind], aircraft_traj['level_idx_'+base][oind],
        int(aircraft_traj['levels_hpa'][base].numel()), cfg['box_deg'], cfg['cap'], time_bin)


def _check_first_step_penalty_window(exp, increment_at_start, n_steps):
    """`jc_ps_weight` and `jc_z_weight` penalize the change over the first
    step after injection -- steps 0 -> 1 with `increment_at_start`, else
    1 -> 2 -- so the window must reach its end."""
    if not (exp.get('jc_ps_weight') or exp.get('jc_z_weight')):
        return
    need = 1 if increment_at_start else 2
    if n_steps < need:
        raise ValueError(f"jc_ps_weight/jc_z_weight need a window of at least {need} model steps "
                         f"for this backend; this one has {n_steps}")


def _jc_z_penalty(z0, z1, w, factor):
    """`jc_z_weight` penalty (see compute_loss_4dvar):
    factor * sum_i w_i * mean_k ((z1 - z0)_ki / zstd_k)^2, with zstd_k the
    w-weighted spatial std of z0 on level k. z0, z1: (n_levels, n_points)
    (or anything reshapeable to it); w: (n_points,) summing to 1."""
    z0 = z0.reshape(-1, w.shape[0])
    z1 = z1.reshape(-1, w.shape[0])
    zmean = (w * z0).sum(dim=1, keepdim=True)
    zstd = torch.sqrt((w * (z0 - zmean) ** 2).sum(dim=1, keepdim=True))
    return factor * (w * (((z1 - z0) / zstd) ** 2).mean(dim=0)).sum()


# ---------------------------------------------------------------------------
# weak constraint (exp.weak_constraint): model-error corrections, carried and handed
# off from cycle to cycle
# ---------------------------------------------------------------------------

WEAK_CONSTRAINT_KEYS = ('every_hours', 'learn_rate_factor', 'weight_decay')


def _resolve_weak_constraint(exp, n_steps, timestep_h):
    """Window hours of the model-error corrections (`exp.weak_constraint.every_hours`:
    one every N h, first at N h, last before the window end), or [] when
    `exp.weak_constraint` is unset (strong constraint).

    A correction at hour h is a latent increment injected, like the window-start
    increment, on the step ARRIVING at hour h (window step h / timestep, see
    `_wc_steps`): the analysis at hour h includes it, so the next cycle's
    initial condition (this analysis advanced to +dt_init) carries the correction
    at dt_init -- the correction is handed off. The first correction must come after
    the window-start increment's own step."""
    wc = exp.get('weak_constraint') or {}
    if not wc:
        return []
    every = int(wc['every_hours'])
    if every % timestep_h:
        raise ValueError(f'weak_constraint.every_hours ({every}) must be a multiple of the {timestep_h} h model step')
    if every < 2 * timestep_h:
        raise ValueError(f'weak_constraint.every_hours ({every}) must be at least two model steps ({2 * timestep_h} h): '
                         'a correction on the first step would coincide with the window-start increment')
    hours = list(range(every, n_steps * timestep_h, every))
    if not hours:
        raise ValueError(f'weak_constraint.every_hours ({every}) leaves no correction inside the '
                         f'{n_steps * timestep_h} h window: it must be shorter than the window')
    return hours


def _wc_steps(wc_hours, timestep_h):
    """Window steps (1-based; step s arrives at hour s * timestep_h) carrying the corrections at `wc_hours`."""
    return [h // timestep_h for h in wc_hours]


def _prime_noise_at(model, state, step):
    """Set a stochastic backend's noise (FCN3) to where a rollout primed at the
    window start has it at window step `step`: re-prime (fixed seed), then skip
    `step` draws (`model.skip_noise`). Every rollout then gives window step s
    the same draw, however it got there -- the cost's rollout, a replay from
    the analysis, the hand-off, a restart. A no-op for deterministic backends."""
    model._prime_noise()
    if step and hasattr(model, 'skip_noise'):
        model.skip_noise(state, step)


def _wc_step(model, state, s, wc, use_checkpoint=False):
    """One model step to window step `s`, adding the correction injected on that
    step if there is one. `wc`: None (a plain step) or
    {'step_index': {s: k}, 'scaled': (n_corrections, *latent_shape), already
    divided by latent_scale, 'keep_mask': control_variables mask or None}.
    With a mask, the uncontrolled columns take the uncorrected step (not
    detached: they still depend on the earlier controls). The uncorrected step
    re-uses the corrected step's noise draw (`_prime_noise_at`), so a
    stochastic backend sees one draw per step, as without corrections; this
    assumes the rollout was primed at the window start."""
    k = wc['step_index'].get(s) if wc else None
    if k is None:
        return model.advance(state, steps=1, use_checkpoint=use_checkpoint)
    new = model.advance(state, steps=1, latent_increment=wc['scaled'][k], use_checkpoint=use_checkpoint)
    if wc['keep_mask'] is not None:
        _prime_noise_at(model, state, s - 1)          # the draw the corrected step used
        ref = model.advance(state, steps=1, use_checkpoint=use_checkpoint)
        new = model.wrap_state(_apply_control_mask(new.state, wc['keep_mask'], ref.state, model.state_layout),
                               new.date)
    return new


def advance_with_corrections(model, state, step_start, steps, wc):
    """`model.advance` (no grad, no checkpointing) of `state`, sitting at
    window step `step_start`, by `steps` steps, adding the corrections of `wc` (see
    `_wc_step`) that fall in that range. A plain advance when `wc` is None.
    With `wc`, a stochastic backend's noise is first set to window step
    `step_start` (`_prime_noise_at`), so the replay, the hand-off and a restart
    all see the noise of the cost's rollout."""
    with torch.no_grad():
        if not wc:
            return model.advance(state, steps=steps, use_checkpoint=False)
        _prime_noise_at(model, state, step_start)
        for s in range(step_start + 1, step_start + steps + 1):
            state = _wc_step(model, state, s, wc)
    return state


def _wc_file(exp, date):
    return (exp['path_output'] + date + '_wc_correction_' + exp['window_name'] + 'h' + exp['suffix']
            + '_' + str(exp['max_epoch']) + 'it.pt')


def _previous_wc_controls(exp, prev_wc, logger):
    """The corrections (latent_scale'd, as optimized) and their window hours
    of the cycle dt_init before this one: `prev_wc`, the `exp['wc_state']`
    that cycle left (in-process, or rebuilt by `load_wc_state` on a
    restart). None for the first cycle of a run."""
    prev_date = add_hours(exp['date'], -int(exp['dt_init']))
    if prev_wc and prev_wc.get('date') == prev_date:
        return prev_wc['corrections'], prev_wc['hours']
    logger.info(f'weak_constraint: no corrections from {prev_date} -- this cycle starts its corrections at zero')
    return None


def _shift_wc_controls(prev, prev_hours, hours, dt):
    """Move the previous window's correction controls `prev` (n_prev, ...) at window
    hours `prev_hours` to this window's `hours`, a window starting `dt` h
    later: correction k takes the previous window's value at hour hours[k] + dt (the
    same valid time), linearly interpolated between the previous corrections, with 0
    at hour 0 (the window-start increment is not a correction) and 0 one correction
    spacing past the last correction (no information beyond the previous window)."""
    every = prev_hours[1] - prev_hours[0] if len(prev_hours) > 1 else prev_hours[0]
    knots = [0] + list(prev_hours) + [prev_hours[-1] + every]
    vals = torch.cat([torch.zeros_like(prev[:1]), prev, torch.zeros_like(prev[:1])])
    out = []
    for h in hours:
        t = min(max(h + dt, knots[0]), knots[-1])
        i = max(j for j in range(len(knots) - 1) if knots[j] <= t)
        w = (t - knots[i]) / (knots[i + 1] - knots[i])
        out.append((1 - w) * vals[i] + w * vals[i + 1])
    return torch.stack(out)


def load_wc_state(exp, model, date, state, logger):
    """The `exp['wc_state']` of the cycle at `date`, rebuilt from its saved
    `<rpath><date>_wc_correction_<ic_suffix>.pt` (found as the restart
    analysis `<date>_optimal_inputs_<ic_suffix>.pkl` is, see `get_input`),
    for a restart: the driver then advances the saved
    analysis to the next cycle's start WITH the corrections, as the in-process
    cycling branch does, and the next cycle's corrections start from these.
    `state`: the restart analysis (sizes the control mask)."""
    f = exp['rpath'] + date + '_wc_correction_' + exp['ic_suffix'] + '.pt'
    if not os.path.exists(f):
        raise FileNotFoundError(f'weak_constraint restart: no corrections file {f}')
    st = torch.load(f, map_location='cpu', weights_only=False)
    timestep_h = int(round(model.timestep.total_seconds() / 3600))
    steps = _wc_steps(list(st['hours']), timestep_h)
    if list(st['steps']) != steps:
        raise ValueError(f'{f}: corrections on steps {st["steps"]}, expected {steps} for hours {st["hours"]}')
    device = state.state.device
    n_vars = state.state.shape[1] if model.state_layout == 'channels_first' else state.state.shape[-1]
    logger.info(f'weak_constraint restart: corrections from {f} on steps {steps}')
    return _wc_state(st['hours'], steps, st['corrections'].to(device), float(st['latent_scale']),
                     _resolve_control_mask(model, exp, n_vars, device), date)


def _wc_state(hours, steps, corrections, latent_scale, keep_mask, date):
    """`exp['wc_state']`: one cycle's corrections, as `_wc_step` and the next cycle read them."""
    return {'hours': list(hours), 'steps': list(steps), 'step_index': {s: k for k, s in enumerate(steps)},
            'scaled': corrections / latent_scale, 'keep_mask': keep_mask, 'date': date,
            'corrections': corrections}


def save_window_end_state(exp, model, input_encoded, analysis_state, logger):
    """Weak constraint: the analysis at the window end -- the analysis state
    advanced through the window WITH the corrections -- as
    `<date>_wcend_inputs_<window>h..it.pkl`. Forecasts from the window end
    must start from it: advancing `optimal_inputs` (valid at +dt_verif)
    without the corrections would drop them."""
    timestep = model.timestep.total_seconds()
    step_start = int(round((analysis_state.date - input_encoded.date).total_seconds() / timestep))
    n_steps = exp['n_verif'] * exp['dt_verif'] * 3600 // int(timestep)
    end_state = advance_with_corrections(model, analysis_state, step_start, n_steps - step_start, exp['wc_state'])
    ofile = (exp['path_output'] + exp['date'] + '_wcend_inputs_' + exp['window_name'] + 'h' + exp['suffix']
             + '_' + str(exp['max_epoch']) + 'it.pkl')
    with open(ofile, 'wb') as f:
        pickle.dump(end_state, f)
    logger.info(f'saved window-end analysis (valid {end_state.date}): {ofile}')
    return end_state


def compute_loss_4dvar(model, latent_increment, latent_scale, input_state, verif_ic,
                       psobs_traj, epoch, exp, grid_interp, print_every, interp_specs,
                       keep_mask=None, ref_state1=None, jc_ref=None, jcz_ref=None, raobs_traj=None,
                       aircraft_traj=None, rad_trajs=None, wc=None, gpsro_traj=None):
    """Latent-space 4D-Var cost function, with sub-6h observations.

    Returns `(J, Jol_np, Jraobs_np, Jaircraft_np, Jgpsro_np, Jrad_np)`: the
    scalar total, the per-obs-slot ps, raobs, aircraft and GPSRO Jo (None when
    that observation type is off), and per radiance sensor its per-slot Jo
    (None without radiances). Aircraft Jo (`_aircraft_term`) is, like
    raobs's, a sum of (innovation / error)^2 over every used (variable,
    point), weighted only with observations.aircraft.density_control or
    obs_density_box_deg. GPSRO Jo (`_gpsro_term`) is the same sum over the
    assimilated bending angles, with each error inflated by
    RONBAMErrInflate's sqrt(N); each slot's operator is checkpointed
    (observations.gpsro.checkpoint).

    `wc` (weak constraint, from `compute_optimal`): the model-error corrections,
    latent increments injected on later window steps the way
    `latent_increment` is on the first (see `_wc_step`); None for strong
    constraint.

    `latent_increment` lives in the model's latent space -- AIFS's hidden-
    mesh encoder-output space, or FCN3's processed-latent space (see
    `model.latent_shape`). It is injected once, as a forcing on the first
    6h rollout step -- there is no decoder path that reconstructs a
    corrected t=0 physical state, so:

      - the window-start (t=0) obs term is scored against the UNMODIFIED
        background (no gradient path to `latent_increment`);
      - obs in the first 6h bracket `background(0) <-> analysis(6h)`; only the
        `analysis(6h)` end depends on the increment, weighted by `alpha`.

    Exception: backends with `model.increment_at_start` (ngcm, neuralgcm,
    whose latent is the state itself) add the increment at window start
    (`model.apply_increment`), so every obs, including t=0, sees the
    corrected state; `keep_mask` then applies at step 0 (ref_state1 is the
    background at window start) and Jc's "first step" is steps 0 -> 1.

    `keep_mask` / `ref_state1` (both from `compute_optimal`, present iff
    `control_variables` is configured): after the injection step, packed-state
    columns with `keep_mask == False` are overwritten with `ref_state1` (the
    detached uncorrected first-step forecast), so the increment's direct
    effect -- and hence its gradient -- is confined to the controlled
    variables. Non-controlled variables still evolve freely on steps 2..N.
    Broadcast against the packed state via `_apply_control_mask`, which
    branches on `model.state_layout` (FCN3 packs `n_vars` at a different
    tensor dim than AIFS/Aurora, which share the same 'channels_last'
    layout -- see module docstring).

    Sub-6h obs: the rollout is one 6h model step at a time (`n_steps` total).
    Obs slot `j` is bracketed by steps `step_lo[j]` and `step_lo[j]+1` with
    in-step fraction `alpha[j]` (from `get_psobs`); the decoded fields named
    in `interp_specs` are linearly interpolated in time between those two
    steps before the ordinary spatial interp + forward operator + QC
    (`_compute_ps_observation_diagnostics_at_time`). `dt_obs == dt_verif`
    reduces to one slot per step with every `alpha == 0`.

    `exp['checkpoint_stride']` (default 1, i.e. every step -- unchanged
    behavior): only every `checkpoint_stride`-th step is wrapped in
    `torch.utils.checkpoint` (trading memory for speed -- a non-checkpointed
    step keeps its activations for backward instead of recomputing them). Set
    to 0 to disable checkpointing entirely for a memory-rich GPU/short
    window; validate with the usual "does AdamW still monotonically reduce
    the loss" check before trusting a non-default value on a new window
    length.

    `jc_ref` (from `compute_optimal`, present iff `exp['jc_ps_weight']` is
    set): `(field, bg_p_6h, bg_p_12h, weights, factor)` -- the pressure
    field used ('sp' where the backend has it, else 'msl' -- FCN3), the
    uncorrected background's values of it (Pa) one and two steps in, area
    weights summing to 1, and factor = kappa * N_obs (N_obs = obs available
    in the window). Adds a balance penalty on how fast the increment changes
    over the first step after injection, which damps the transient
    mass-field part of the increment the model otherwise sheds within ~a
    day:
        Jc = kappa * N_obs * sum_i weights_i * Delta_i^2,
        Delta = (an - bg)(t+12h) - (an - bg)(t+6h)   [pressure, hPa]
    i.e. the analysis pressure tendency minus the background's over the same
    step, so tides/real tendencies common to both cancel. The grid mean
    makes kappa independent of resolution; the N_obs factor keeps Jc / Jo
    roughly fixed as obs counts change.

    `jcz_ref` (from `compute_optimal`, present iff `exp['jc_z_weight']` is
    set): `(weights, factor)` -- area weights summing to 1 and
    factor = lam * N_obs. The original JAX NeuralGCM runs' (long-window-4dvar-psobs,
    `lam`) penalty on the TOTAL geopotential tendency of the analysis over
    the first model step after injection, on every pressure level of 'z':
        Jz = lam * N_obs * sum_i weights_i * mean_k (dz_ki / zstd_k)^2,
        dz = z(first step after injection + 1) - z(first step after injection)
    with zstd_k the (same-weighted) spatial std of the analysis z on level k
    at the first of those times. This is the original's August 2026 form
    (area weights); its July 2026 form (the GRL paper runs) used a uniform
    grid mean and the std of the ERA5 z at window start. Unlike
    Jc this penalizes the analysis' own tendency, not the change of the
    increment, so real tendencies (tides, moving systems) are penalized too.

    Callers (`compute_optimal`) must re-prime the model's stochastic noise
    state (`model._prime_noise()`) immediately before calling this, once per
    epoch -- not once before the epoch loop -- so every epoch evaluates the
    same underlying noise realization (see this module's docstring; a no-op
    for AIFS); this function itself does not re-prime, since it has no way
    to know whether it is being called as part of a fresh epoch or a
    diagnostic re-evaluation.
    """
    scaled_increment = latent_increment / latent_scale
    dt_verif = exp['dt_verif']
    n_verif = exp['n_verif']
    dt_obs = exp['dt_obs']
    timestep_h = int(round(model.timestep.total_seconds() / 3600))
    n_steps = n_verif * dt_verif // timestep_h
    checkpoint_stride = int(exp.get('checkpoint_stride', 1))

    loss_bases = [b for b, _ in interp_specs]

    step_lo = psobs_traj['step_lo'].tolist()
    alpha = psobs_traj['alpha'].tolist()
    n_obs = len(step_lo)
    slots_by_step = {}
    for j in range(n_obs):
        slots_by_step.setdefault(step_lo[j], []).append(j)

    do_print = print_every > 0 and (epoch % print_every == 0 or epoch == 1)
    Jol = [None] * n_obs
    Jraobs = [None] * n_obs if raobs_traj is not None else None
    Jaircraft = [None] * n_obs if aircraft_traj is not None else None
    Jgpsro = [None] * n_obs if gpsro_traj is not None else None
    gpsro_frozen_qc = gpsro_traj is not None and gpsro_traj.get('bg_used') is not None
    aircraft_frozen_qc = aircraft_traj is not None and aircraft_traj.get('bg_used') is not None
    # rad_trajs (radiance_obs.get_radobs, the sensors in J): per sensor and
    # slot, radiance_obs.cost_at_time on the same decoded_j; plus each
    # sensor's emissivity-control penalty Jz (radiance_obs.zeta_penalty)
    Jrad = [[None] * n_obs for _ in rad_trajs] if rad_trajs is not None else None
    obs_density_box_deg = float(exp.get('obs_density_box_deg', 0.0))
    raobs_density_box_deg = float(exp.get('raobs_obs_density_box_deg') or 0.0) if raobs_traj is not None else 0.0
    aircraft_density_box_deg = (
        float(exp.get('aircraft_obs_density_box_deg') or 0.0) if aircraft_traj is not None else 0.0)
    # Derived from whether 'bg_used' is present, not read from exp directly:
    # compute_optimal resolves psobs_traj['bg_used']/raobs_traj['bg_used']
    # once before this loop, against the uncorrected background, but only
    # when observations.psobs.frozen_qc / observations.raobs.frozen_qc
    # (independently defaulted -- see compute_optimal's own comment) says
    # to. A caller that builds its own psobs_traj/raobs_traj without that
    # step at all (e.g. tests/math/'s toy-model gates) also lands here as
    # False, i.e. today's live-recomputed background check.
    psobs_frozen_qc = psobs_traj.get('bg_used') is not None
    raobs_frozen_qc = raobs_traj is not None and raobs_traj.get('bg_used') is not None

    def _obs_term(j, decoded_j):
        innovation, model_equivalent, effective_error, available, used, qc_flag = \
            _compute_ps_observation_diagnostics_at_time(
                model, decoded_j, verif_ic, psobs_traj, exp, j, grid_interp, frozen_qc=psobs_frozen_qc)
        innov = torch.where(used, innovation, torch.zeros_like(innovation))
        oberr_stdev = torch.where(used, effective_error, torch.full_like(effective_error, 1.e10))
        if obs_density_box_deg > 0:
            # area-weighted Jo (see _obs_density_weights); sum(w) = n_used
            w = _obs_density_weights(used, psobs_traj['lat'][j, :], psobs_traj['lon'][j, :], obs_density_box_deg)
            Jt = (w * (innov / oberr_stdev) ** 2).sum()
        else:
            Jt = ((innov / oberr_stdev) ** 2).sum()
        if do_print:
            wtag = f", max ob weight {w.max().item():.2f}" if obs_density_box_deg > 0 else ''
            tag = (' [background, uncorrected]'
                   if (step_lo[j] == 0 and alpha[j] == 0.0 and not model.increment_at_start) else '')
            print(f"epoch {epoch}, oind {j} (t+{j * dt_obs}h): J {Jt.item()}, "
                  f"{int(used.sum().item())} obs used (out of {int(psobs_traj['n_valid'][j])}){wtag}{tag}")
        return Jt

    def _raobs_term(j, decoded_j):
        results = _compute_raobs_observation_diagnostics_at_time(
            model, decoded_j, raobs_traj, grid_interp, j, frozen_qc=raobs_frozen_qc)
        Jt = 0.
        # used.sum().item() is a CUDA sync; only pay it when do_print will
        # actually read counts, same as _obs_term's own diagnostic prints.
        counts = {} if do_print else None
        # By default a straight sum of (innov/err)^2 over every used
        # (base, level, station) cell -- no area weighting, no
        # normalization by level/variable count. observations.raobs.
        # obs_density_box_deg > 0 turns on _level_density_weights (the ps
        # obs_density_box_deg scheme, counted per box AND model level,
        # per slot and variable; the weights sum to the used count, so
        # raobs Jo keeps its total weight against ps/aircraft).
        max_w = {} if do_print and raobs_density_box_deg > 0 else None
        for base, (innovation, model_equivalent, effective_error, used) in results.items():
            innov = torch.where(used, innovation, torch.zeros_like(innovation))
            err = torch.where(used, effective_error, torch.full_like(effective_error, 1.e10))
            if raobs_density_box_deg > 0:
                w = _raobs_density_weights(j, base, used)
                Jt = Jt + (w * (innov / err) ** 2).sum()
                if max_w is not None:
                    max_w[base] = round(w.max().item(), 2)
            else:
                Jt = Jt + ((innov / err) ** 2).sum()
            if do_print:
                counts[base] = int(used.sum().item())
        if do_print:
            wtag = f", max ob weight {max_w}" if max_w is not None else ''
            print(f"epoch {epoch}, oind {j} (t+{j * dt_obs}h): raobs J "
                  f"{Jt.item() if torch.is_tensor(Jt) else Jt}, obs used {counts}{wtag}")
        return Jt

    def _raobs_density_weights(j, base, used):
        # positions as the forward operator uses them: each level's own
        # drift-corrected position, or the station's launch position
        if raobs_traj.get('use_drift_position') and ('lat_'+base) in raobs_traj:
            lat, lon = raobs_traj['lat_'+base][j], raobs_traj['lon_'+base][j]
        else:
            lat = raobs_traj['lat'][j].expand_as(used)
            lon = raobs_traj['lon'][j].expand_as(used)
        n_levels = used.shape[0]
        level = torch.arange(n_levels, device=used.device)[:, None].expand_as(used)
        return _level_density_weights(used, lat, lon, level, n_levels, raobs_density_box_deg)

    def _aircraft_term(j, decoded_j):
        results = _compute_aircraft_observation_diagnostics_at_time(
            model, decoded_j, aircraft_traj, grid_interp, j, frozen_qc=aircraft_frozen_qc)
        Jt = 0.
        counts = {} if do_print else None
        # observations.aircraft.obs_density_box_deg > 0: _level_density_
        # weights per (box, nearest model level), per slot and variable
        # (see _raobs_term).
        max_w = {} if do_print and aircraft_density_box_deg > 0 else None
        # observations.aircraft.density_control: weights min(1, cap/n) per
        # (box, model level, slot or time bin), per variable; logged as the
        # share of the used obs' weight kept.
        kept_w = {} if do_print and aircraft_traj.get('density_control') is not None else None
        for base, (innovation, model_equivalent, effective_error, used) in results.items():
            innov = torch.where(used, innovation, torch.zeros_like(innovation))
            err = torch.where(used, effective_error, torch.full_like(effective_error, 1.e10))
            w_cap = _aircraft_density_weights(aircraft_traj, j, base, used)
            if w_cap is not None:
                Jt = Jt + (w_cap * (innov / err) ** 2).sum()
                if kept_w is not None:
                    kept_w[base] = round(w_cap.sum().item() / max(int(used.sum().item()), 1), 3)
            elif aircraft_density_box_deg > 0:
                w = _level_density_weights(
                    used, aircraft_traj['lat'][j], aircraft_traj['lon'][j], aircraft_traj['level_idx_'+base][j],
                    int(aircraft_traj['levels_hpa'][base].numel()), aircraft_density_box_deg)
                Jt = Jt + (w * (innov / err) ** 2).sum()
                if max_w is not None:
                    max_w[base] = round(w.max().item(), 2)
            else:
                Jt = Jt + ((innov / err) ** 2).sum()
            if do_print:
                counts[base] = int(used.sum().item())
        if do_print:
            wtag = f", max ob weight {max_w}" if max_w is not None else ''
            if kept_w is not None:
                wtag += f", density_control weight kept {kept_w}"
            print(f"epoch {epoch}, oind {j} (t+{j * dt_obs}h): aircraft J "
                  f"{Jt.item() if torch.is_tensor(Jt) else Jt}, obs used {counts}{wtag}")
        return Jt

    def _gpsro_term(j, decoded_j):
        results = _compute_gpsro_observation_diagnostics_at_time(
            model, decoded_j, gpsro_traj, j, frozen_qc=gpsro_frozen_qc, use_checkpoint=gpsro_traj['checkpoint'])
        assimilated = results['assimilated']
        innov = torch.where(assimilated, results['innovation'], torch.zeros_like(results['innovation']))
        err = torch.where(assimilated, results['effective_error'], torch.ones_like(results['effective_error']))
        Jt = ((innov / err) ** 2).sum()
        if do_print:
            n_valid = int(gpsro_traj['n_valid'][j])
            n_used = int(assimilated.sum().item())
            mean_inflation = (results['inflation'][assimilated].mean().item() if n_used else float('nan'))
            print(f"epoch {epoch}, oind {j} (t+{j * dt_obs}h): gpsro J {Jt.item()}, {n_used} bending angles "
                  f"used (out of {n_valid}), mean error inflation {mean_inflation:.2f}")
        return Jt

    jc_sp = {}
    jcz = {}
    # increment_at_start (JAX backends: the latent is the state): the
    # increment and the control mask apply at step 0, so the window-start
    # obs and the first in-step interpolations see the corrected state.
    at_start = model.increment_at_start
    inj_step = 0 if at_start else 1
    jc_steps = (inj_step, inj_step + 1)   # Jc: the first step after injection
    f_state = input_state
    if at_start:
        f_state = model.apply_increment(f_state, scaled_increment)
        if keep_mask is not None:
            f_state = model.wrap_state(
                _apply_control_mask(f_state.state, keep_mask, ref_state1.state, model.state_layout),
                f_state.date,
            )
    # step 0: the uncorrected background unless increment_at_start
    decoded_prev = model.decode_state(f_state, only=loss_bases)

    def _penalty_fields(s, f_state, decoded):
        # Jc / Jz endpoints, reusing the loss decode (always has 'z'; has
        # jc_ref's pressure field when the operator reads it) -- decoding
        # again would repeat the backend's full decoder, forward and adjoint
        if s not in jc_steps:
            return
        if jc_ref is not None:
            f = jc_ref[0]
            jc_sp[s] = decoded[f] if f in decoded else model.decode_state(f_state, only=[f])[f]
        if jcz_ref is not None:
            jcz[s] = decoded['z']

    _penalty_fields(0, f_state, decoded_prev)
    for s in range(1, n_steps + 1):
        use_ckpt = (checkpoint_stride > 0) and (s % checkpoint_stride == 0)
        if s == inj_step:
            f_state = model.advance(f_state, steps=1, latent_increment=scaled_increment, use_checkpoint=use_ckpt)
        else:   # a plain step, or a model-error correction's
            f_state = _wc_step(model, f_state, s, wc, use_checkpoint=use_ckpt)
        if s == inj_step and keep_mask is not None:
            # Confine the increment's direct effect to the controlled
            # columns; the rest revert to the uncorrected forecast
            # (ref_state1 is detached, so those columns carry no gradient to
            # `latent_increment`).
            f_state = model.wrap_state(
                _apply_control_mask(f_state.state, keep_mask, ref_state1.state, model.state_layout),
                f_state.date,
            )
        decoded_cur = model.decode_state(f_state, only=loss_bases)
        _penalty_fields(s, f_state, decoded_cur)
        for j in slots_by_step.get(s - 1, []):
            a = alpha[j]
            if a == 0.0:
                decoded_j = decoded_prev
            elif a == 1.0:
                decoded_j = decoded_cur
            else:
                decoded_j = _interp_decoded(decoded_prev, decoded_cur, a, interp_specs)
            Jol[j] = _obs_term(j, decoded_j)
            if raobs_traj is not None:
                Jraobs[j] = _raobs_term(j, decoded_j)
            if aircraft_traj is not None:
                Jaircraft[j] = _aircraft_term(j, decoded_j)
            if gpsro_traj is not None:
                Jgpsro[j] = _gpsro_term(j, decoded_j)
            for k, rad_traj in enumerate(rad_trajs or []):
                Jrad[k][j] = radiance_obs.cost_at_time(
                    model, decoded_j, rad_traj, grid_interp, j,
                    log_prefix=f"epoch {epoch}, oind {j} (t+{j * dt_obs}h)" if do_print else None)
        decoded_prev = decoded_cur

    J = sum(Jol)
    if raobs_traj is not None:
        J = J + sum(Jraobs)
    if aircraft_traj is not None:
        J = J + sum(Jaircraft)
    if gpsro_traj is not None:
        J = J + sum(Jgpsro)
    for k, rad_traj in enumerate(rad_trajs or []):
        J = J + sum(Jrad[k])
        Jz = radiance_obs.zeta_penalty(rad_traj)
        if Jz is not None:
            J = J + Jz
            if do_print:
                print(f"epoch {epoch}, {rad_traj['sensor']} Jz = {Jz.item()} (emissivity control)")
    if jc_ref is not None:
        jc_field, bg1, bg2, jc_w, jc_factor = jc_ref   # background at jc_steps
        delta = ((jc_sp[jc_steps[1]] - bg2) - (jc_sp[jc_steps[0]] - bg1)) / 100.0   # hPa
        Jc = jc_factor * (jc_w * delta ** 2).sum()
        J = J + Jc
        if do_print:
            rms = torch.sqrt((jc_w * delta ** 2).sum() / jc_w.sum()).item()
            print(f"epoch {epoch}, Jc = {Jc.item()} (first-step {jc_field} increment change {rms:.4f} hPa rms)")
    if jcz_ref is not None:
        jcz_w, jcz_factor = jcz_ref
        Jz = _jc_z_penalty(jcz[jc_steps[0]], jcz[jc_steps[1]], jcz_w, jcz_factor)
        J = J + Jz
        if do_print:
            rms = (Jz.item() / jcz_factor) ** 0.5 if jcz_factor > 0 else float('nan')   # no obs: factor 0
            print(f"epoch {epoch}, Jz = {Jz.item()} (first-step normalized z tendency {rms:.4g} rms)")
    if do_print:
        print(f"epoch {epoch}, Jtot = {J.item()}")

    Jol_np = np.array([j.item() for j in Jol])
    # Returned as an explicitly separate per-slot series rather than
    # merged into Jol_np -- raobs's own contribution to the scalar total
    # J above was already included, but was invisible in the per-slot
    # diagnostics (Jol_np/jo_per_slot_first/_last), which previously
    # reported only the surface-pressure contribution.
    # None when raobs is disabled, so existing psobs-only callers/golden
    # values are unaffected.
    Jraobs_np = np.array([j.item() for j in Jraobs]) if raobs_traj is not None else None
    Jaircraft_np = np.array([float(j) for j in Jaircraft]) if aircraft_traj is not None else None
    # Per sensor in J, its per-slot Jo (the emissivity-control penalty Jz is
    # not a slot term and is left out); None without radiances.
    Jrad_np = None if rad_trajs is None else {
        rad_traj['sensor']: np.array([float(j) for j in Jrad[k]]) for k, rad_traj in enumerate(rad_trajs)}
    Jgpsro_np = np.array([float(j.detach()) if torch.is_tensor(j) else float(j) for j in Jgpsro]) \
        if gpsro_traj is not None else None
    return J, Jol_np, Jraobs_np, Jaircraft_np, Jgpsro_np, Jrad_np


_JB_CACHE = {}


def get_jb_operator(exp, model, logger):
    """Static-ensemble latent B (`latent_b.EnsembleB`) from `exp['jb_samples']`
    (built by diagnostics/build_latent_ens_b.py) with Gaussian horizontal
    localization of scale `exp['jb_loc_km']` (default 1500 km). Loaded once
    per process (~8 GB of fp16 samples on the GPU) and cached across cycles.
    Refuses samples built for a different checkpoint or latent shape -- the
    latent space is specific to the checkpoint. `exp['jb_inflation']` c
    (default 1) multiplies B by c (samples by sqrt(c))."""
    import hashlib
    from latent_b import EnsembleB
    path, loc = exp['jb_samples'], float(exp.get('jb_loc_km', 1500.0))
    infl = float(exp.get('jb_inflation', 1.0))
    key = (path, loc, infl)
    if key not in _JB_CACHE:
        d = torch.load(path, map_location='cpu', weights_only=False)
        meta = d['meta']
        if model.checkpoint_id() is not None:
            # spectral-state JAX backends (diagnostics/build_jax_nmc_b.py)
            if meta.get('backend') != exp['model_backend'] or meta.get('checkpoint_id') != model.checkpoint_id():
                raise ValueError(f"jb_samples {path} was built for {meta.get('backend')} checkpoint "
                                 f"{meta.get('checkpoint_id')}, not the running {model.checkpoint_id()}")
            scales = exp.get(f"{exp['model_backend']}_state_scales")
            if meta.get('state_scales') != scales:
                raise ValueError(f"jb_samples {path} are in latent units for state_scales {meta.get('state_scales')}, "
                                 f"not this run's {scales}")
            ck = meta['checkpoint_id']
        else:
            ckpt = exp['path_model'] + exp.get('model_name', 'ace2_era5_ckpt.tar')
            h = hashlib.sha256()
            with open(ckpt, 'rb') as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
            if meta.get('backend') != exp['model_backend'] or h.hexdigest() != meta['checkpoint_sha256']:
                raise ValueError(f"jb_samples {path} was built for {meta.get('backend')} checkpoint "
                                 f"{meta['checkpoint']} (sha256 {meta['checkpoint_sha256'][:12]}), not the running "
                                 f"{ckpt} (sha256 {h.hexdigest()[:12]})")
            ck = f"sha256 {meta['checkpoint_sha256'][:12]}"
        if tuple(meta['latent_shape']) != tuple(model.latent_shape):
            raise ValueError(f"jb_samples latent shape {meta['latent_shape']} != model {model.latent_shape}")
        samples = d['samples'].to(model.device)
        if infl != 1.0:
            samples = samples * infl ** 0.5
        del d
        _JB_CACHE.clear()   # one B at a time (GPU memory)
        _JB_CACHE[key] = EnsembleB(samples, loc, meta['sht_grid']).to(model.device)
        logger.info(f"jb: {meta['n_samples']} latent samples from {meta.get('run_dir', meta.get('method'))} "
                    f"({meta['dates'][0]} .. {meta['dates'][-1]}), localization {loc:.0f} km, inflation {infl:g}, control "
                    f"{tuple(_JB_CACHE[key].control_shape)}; checkpoint {ck} ok")
    return _JB_CACHE[key]


def _lr_scheduler(optimizer, exp):
    """Linear warmup from lr * start_factor to lr over warmup_steps, then cosine
    decay to lr * end_factor at max_epoch -- per parameter group, each from its
    own initial lr (the weak-constraint corrections have lr * learn_rate_factor)."""
    # linear warmup/cosine decay
    # (parameters: warmup_steps, start_factor, end_factor)
    total_steps = exp['max_epoch']
    warmup_steps = exp['warmup_steps']
    start_factor = exp['start_factor']
    eta_min      = optimizer.param_groups[0]['lr']*exp['end_factor']
    decay_steps = total_steps - warmup_steps
    # Create the individual schedulers
    # Linear Warmup: starts from lr * start_factor and scales up to lr
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
     optimizer,
     start_factor=start_factor,
     end_factor=1.0,
     total_iters=warmup_steps
    )
    # Cosine Decay: decays from lr down to eta_min over decay_steps.
    # CosineAnnealingLR's eta_min is one absolute floor for every parameter
    # group; with the weak-constraint group (lr * learn_rate_factor) each
    # group decays to its own initial lr * end_factor instead.
    if len(optimizer.param_groups) == 1:
        decay_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
         optimizer,
         T_max=decay_steps,
         eta_min=eta_min
        )
    else:
        end_factor = exp['end_factor']
        decay_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda t: end_factor + (1. - end_factor) * 0.5 * (1. + math.cos(math.pi * t / max(decay_steps, 1))))
    # Combine them sequentially
    # milestones indicates the step index at which to switch schedulers
    scheduler = torch.optim.lr_scheduler.SequentialLR(
     optimizer,
     schedulers=[warmup_scheduler, decay_scheduler],
     milestones=[warmup_steps]
    )
    return scheduler


def compute_optimal(exp, model, input_encoded, verif_ic, psobs_traj, grid_interp, logger, raobs_traj=None,
                    aircraft_traj=None, rad_trajs=None, gpsro_traj=None):
    """Optimize a latent-space increment against the ps obs.

    No backend's encoder/decoder is used to produce a corrected t=0
    physical state from a latent-space increment -- it is only ever
    injected as a one-time forcing at the model's first forward step, so
    the earliest a corrected physical state exists is
    `input_encoded.date + dt_verif hours`. (AIFS and FCN3 were both
    checked directly for whether an earlier injection point could exist at
    all -- AIFS's decoder structurally cannot, since it only ever produces
    a residual onto the most recent input state, never a t=0
    reconstruction; FCN3's t=0 reconstruction path was tested empirically
    and found badly damped/biased, ~7-9x worse than a real 6h step, since
    `decode()` was never trained downstream of anything but the processor
    step -- see the long-window-4dvar-fcstnetv3 repo's CLAUDE.md. Aurora has not been separately investigated;
    the same `t+timestep` injection point is used uniformly for all three
    backends by design, not because it has been confirmed to be the only
    option for each one.) This therefore returns a state dated at
    `input_encoded.date + dt_verif`, NOT at `input_encoded.date` --
    callers
    (`save_trajectory_diagnostics`, the driver's cycling loop,
    `printz500err`) all use its `.date` rather than assuming it matches the
    background's. Also saves `*_latent_increment_*.pt` for offline
    inspection of the raw increment.

    Backends with `model.increment_at_start` (ngcm, neuralgcm: the latent
    is the state itself) are the exception: the increment is added at window
    start and the returned analysis is valid at `input_encoded.date`.

    With `exp['jb_samples']` the control is not the latent increment itself
    but v, with increment = B^1/2 v (`get_jb_operator`, static-ensemble B
    with horizontal localization), and the loss gains Jb = jb_weight *
    ||v||^2 (no 1/2, matching Jo = sum (d/sigma_o)^2). AdamW's weight decay
    is then turned off (Jb is the regularizer) and latent_scale is unused.

    `rad_trajs` (radiance_obs.get_radobs): satellite radiances. Sensors with
    `monitor_only` are left out of the cost (scored in the diagnostics only).
    A sensor with `emis_control: per_obs` adds a per-ob emissivity control
    zeta (prior-std units, a fresh zero each window) as its own AdamW group
    (lr `z_learn_rate`, held constant: not on the warmup / cosine schedule;
    no weight decay: Jz = sum zeta^2 is its prior);
    the best epoch's zeta is kept as `traj['zeta_best']` for the diagnostics.
    """
    logger.info('starting optimization (latent control space)...')
    lr = exp['learn_rate']
    wd = exp['weight_decay']
    max_epoch = exp['max_epoch']
    print_every = exp.get('print_every', -1)
    beta1 = exp.get('beta1',0.9)
    beta2 = exp.get('beta2',0.99)
    latent_scale = float(exp.get('latent_scale', 1.0))

    # Which decoded fields must be time-interpolated for a sub-6h obs slot
    # (dt_obs < 6h). Resolved once here, not per epoch.
    interp_specs = _resolve_loss_interp_specs(model, exp)
    logger.info('loss time-interp fields: ' + str([b for b, _ in interp_specs]))

    device = input_encoded.state.device

    # control_variables mask, needed by the background pass below under weak constraint.
    # n_vars's position in the packed state depends on model.state_layout
    # (dim 1 for FCN3's 'channels_first', the trailing dim for AIFS's and
    # Aurora's shared 'channels_last').
    n_vars = (input_encoded.state.shape[1] if model.state_layout == 'channels_first'
              else input_encoded.state.shape[-1])
    keep_mask = _resolve_control_mask(model, exp, n_vars, device)

    # weak constraint (exp.weak_constraint): one latent model-error correction
    # per correction hour, injected like the window-start increment (see
    # _resolve_weak_constraint). When cycling, the first guess is the previous
    # cycle's corrections moved to the same valid times. Built before the
    # background pass, which carries it: the background is the trajectory the
    # minimization starts from.
    timestep_h = int(round(model.timestep.total_seconds() / 3600))
    wc_hours = _resolve_weak_constraint(exp, exp['n_verif'] * exp['dt_verif'] // timestep_h, timestep_h)
    wc_steps = _wc_steps(wc_hours, timestep_h)
    prev_wc = exp.get('wc_state')
    exp['wc_state'] = None
    eta = eta_best = eta_first_guess = background_wc = None
    if wc_hours:
        if model.increment_at_start:
            raise ValueError('weak_constraint is not supported for backends with increment_at_start')
        eta = torch.zeros((len(wc_hours),) + tuple(model.latent_shape), device=device, requires_grad=True)
        prev = _previous_wc_controls(exp, prev_wc, logger) if exp.get('cycle', False) else None
        if prev is not None:
            with torch.no_grad():
                eta.copy_(_shift_wc_controls(prev[0].to(device=device, dtype=eta.dtype), list(prev[1]),
                                             wc_hours, int(exp['dt_init'])))
            logger.info('weak_constraint: first guess = previous cycle\'s corrections shifted '
                        f"{exp['dt_init']} h, rms " + ', '.join(
                            f'{h} h {eta[k].pow(2).mean().sqrt().item():.4g}' for k, h in enumerate(wc_hours)))
        eta_first_guess = eta.detach().clone()
        if prev is not None:       # else the first guess is zero: a plain advance
            background_wc = _wc_state(wc_hours, wc_steps, eta_first_guess, latent_scale, keep_mask, exp['date'])

    # Background H(x) -- no window-start increment, but under weak constraint
    # WITH the carried corrections -- evaluated ONCE here against
    # input_encoded -- always needed, regardless of frozen_qc below,
    # since save_trajectory_diagnostics reuses it (via 'background_hx')
    # instead of recomputing this same no-grad pass a second time, for its
    # 'quality_control_reference': 'background' saved-diagnostics
    # convention.
    #
    # 'bg_used', by contrast, is populated conditionally -- it freezes the
    # gross-check accept/reject decision at the background for the whole
    # minimization, read by _compute_ps_observation_diagnostics_at_time/
    # _compute_raobs_observation_diagnostics_at_time whenever
    # compute_loss_4dvar sets frozen_qc=True (automatic below: a dict key
    # present vs. absent, not a passed-down bool). Without this, the live
    # gross check is recomputed from the CURRENT, still-optimizing state
    # every epoch, which lets the optimizer lower Jo by pushing an
    # observation's live O-A far enough to fail the gross check (and so
    # drop out of the loss) instead of actually fitting it (Copilot's
    # adversarial example -- see
    # test_raobs_frozen_qc_prevents_gaming_the_gross_check) -- matching
    # traditional 4DVar/GSI/JEDI practice instead.
    #
    # Both default to False (live QC), matching GSI/JEDI's own practice:
    # GSI re-evaluates its gross check every outer loop against the
    # current state for BOTH obs types, via the same mechanism either
    # way -- errormod in read_prepbufr.F90, driven by a per-kx convinfo
    # gross value (this module's own RAOBS_BG_CHECK default now uses
    # UFO's richer per-variable-plus-absolute-limit numbers instead of
    # GSI's flat one, but the underlying live-QC practice this defaults
    # to is GSI's either way). So "live QC" here isn't a ps-specific
    # precedent extended to raobs for mere consistency -- it's the same
    # GSI practice applying to both (PR #29's review, jswhit). One
    # caveat, for either obs type: GSI's own
    # outer loop runs only ~2-3 times, so its "live" QC is re-derived
    # only that often; this module's AdamW inner loop runs on the order
    # of 100 epochs, so "live" here is a finer-grained, more aggressive
    # version of GSI's practice, with correspondingly more opportunity
    # for the adversarial gaming example above to matter in practice --
    # accepted as a known tradeoff rather than closed off by default.
    # Set observations.psobs.frozen_qc / observations.raobs.frozen_qc:
    # True (independently) to close it off for a given run.
    model._prime_noise()  # no-op for AIFS
    # radiances: the background pass below is each slot's first evaluation,
    # so it also fixes the 'scene_cloud' per-ob errors at x_b
    for rad_traj in rad_trajs or []:
        rad_traj['zeta'] = rad_traj['zeta_eval'] = rad_traj['zeta_best'] = None
    # online radiance bias (varbc): the previous cycle's estimate
    radiance_bias.start_cycle(exp, rad_trajs, logger)
    background_hx, background_model_trajectory, raobs_background_hx, aircraft_background_hx, gpsro_background_hx, \
        rad_background_hx = \
        compute_ps_observation_hx(
            model, input_encoded, verif_ic, psobs_traj, exp, grid_interp, interp_specs, step_start=0,
            raobs_traj=raobs_traj, aircraft_traj=aircraft_traj, rad_trajs=rad_trajs, wc_state=background_wc,
            gpsro_traj=gpsro_traj,
        )
    for rad_traj, rad_bg in zip(rad_trajs or [], rad_background_hx or []):
        rad_traj['background_hx'] = rad_bg
    psobs_traj['background_hx'] = background_hx
    psobs_traj['background_model_trajectory'] = background_model_trajectory
    if exp.get('psobs_frozen_qc', False):
        # qc_flag bit 8 == gross_check_failed (_compute_ps_observation_
        # diagnostics_at_time) -- the ONLY component being frozen; available/
        # interpolation/orography (bits 1/2/4) stay live on every later call
        # regardless, so re-deriving just this bit (rather than reusing
        # background_hx['used'] wholesale) keeps that distinction explicit.
        psobs_traj['bg_used'] = torch.as_tensor(
            (background_hx['qc_flag'].astype(np.int64) & 8) == 0, device=device)
    if raobs_traj is not None:
        raobs_traj['background_hx'] = raobs_background_hx
        if exp.get('raobs_frozen_qc', False):
            raobs_traj['bg_used'] = {
                base: torch.as_tensor(raobs_background_hx[base]['used'], device=device)
                for base in raobs_traj['variables']
            }
    if aircraft_traj is not None:
        aircraft_traj['background_hx'] = aircraft_background_hx
        if exp.get('aircraft_frozen_qc', False):
            # Background Check + WindDirAngleDiff, resolved once against
            # the uncorrected background (same convention as raobs above).
            aircraft_traj['bg_used'] = {
                base: torch.as_tensor(aircraft_background_hx[base]['used'], device=device)
                for base in aircraft_traj['variables']
            }
        if aircraft_traj.get('below_surface') is not None:
            _log_aircraft_below_surface(aircraft_traj, logger)
        density = aircraft_traj.get('density_control')
        if aircraft_traj.get('below_surface') is not None or (density is not None and 't' in density['variables']):
            _refresh_aircraft_bias(exp, aircraft_traj, logger)
    if gpsro_traj is not None:
        gpsro_traj['background_hx'] = gpsro_background_hx
        if exp.get('gpsro_frozen_qc', False):
            # RONBAM and the RONBAMErrInflate factor, resolved once against
            # the uncorrected background (the operator's checks stay live)
            gpsro_traj['bg_used'] = torch.as_tensor(gpsro_background_hx['used'], device=device)
            gpsro_traj['bg_inflation'] = torch.as_tensor(gpsro_background_hx['inflation'], device=device)
        _log_gpsro_background(gpsro_traj, gpsro_background_hx, logger)

    jb_op = get_jb_operator(exp, model, logger) if exp.get('jb_samples') else None
    jb_weight = float(exp.get('jb_weight', 1.0))
    if jb_op is not None:
        control = torch.zeros(jb_op.control_shape, device=device, requires_grad=True)
        if wd:
            logger.info(f'jb on: AdamW weight_decay {wd} -> 0 (Jb is the regularizer)')
            wd = 0.0
    else:
        control = torch.zeros(model.latent_shape, device=device, requires_grad=True)

    # control_variables: restrict which packed-state columns the increment may
    # modify at the injection step (see _resolve_control_mask /
    # compute_loss_4dvar; resolved above, for the background pass). `ref_state1`
    # -- the detached uncorrected first-step forecast the masked-out columns
    # revert to -- is built once here.
    ref_state1 = None
    if keep_mask is not None:
        n_ctl = int(keep_mask.sum())
        logger.info(f'control_variables: {list(exp["control_variables"])} '
                    f'-> {n_ctl}/{keep_mask.numel()} packed-state columns controlled')
        if not any(b in exp['control_variables'] for b, _ in interp_specs):
            logger.warning('control_variables contains none of the forward-operator fields '
                           f'{[b for b, _ in interp_specs]} -- the first-6h obs terms will have '
                           'no gradient to the increment (only downstream-coupled terms will)')
        model._prime_noise()  # no-op for AIFS
        if model.increment_at_start:
            # the mask applies at window start: revert to the background there
            ref_state1 = model.wrap_state(input_encoded.state.detach(), input_encoded.date)
        else:
            with torch.no_grad():
                ref_state1 = model.advance(input_encoded, steps=1, use_checkpoint=False)

    # jc_ps_weight (kappa, hPa^-2): balance penalty on the first-step change
    # of the pressure increment -- see compute_loss_4dvar's docstring. Needs
    # the uncorrected background's pressure one and two steps in (no
    # gradient), computed once here.
    _check_first_step_penalty_window(exp, model.increment_at_start, psobs_traj['n_steps'])
    jc_ref = None
    if exp.get('jc_ps_weight'):
        # Pressure field for the penalty: surface pressure where the backend
        # decodes it (ACE2, AIFS, Aurora), else mean sea-level pressure
        # (FCN3, which has no surface-pressure channel). Both in Pa.
        if model.is_known_variable('sp'):
            jc_field = 'sp'
        elif model.is_known_variable('msl'):
            jc_field = 'msl'
        else:
            raise ValueError("jc_ps_weight needs a surface ('sp') or mean-sea-level ('msl') pressure field")
        # The background at the first step after injection and the next:
        # steps 1, 2 (one-shot injection inside step 1), or 0, 1 with
        # increment_at_start.
        model._prime_noise()
        with torch.no_grad():
            bg1 = model.advance(input_encoded, steps=1, use_checkpoint=False)
            if model.increment_at_start:
                bg1, bg2 = input_encoded, bg1
            else:
                bg2 = model.advance(bg1, steps=1, use_checkpoint=False)
            p1 = model.decode_state(bg1, only=[jc_field])[jc_field].detach()
            p2 = model.decode_state(bg2, only=[jc_field])[jc_field].detach()
        # Jc = kappa * N_obs * mean_w(Delta^2): area-weighted grid mean
        # (resolution-independent) scaled by the number of obs AVAILABLE in
        # the window (fixed for the whole optimization, unlike the used
        # count), so Jc / Jo stays ~constant as obs counts change.
        areaw = torch.as_tensor(model.area_weights, dtype=p1.dtype, device=p1.device)
        jc_w = areaw / areaw.sum()
        n_obs = int(psobs_traj['n_valid'].sum())
        jc_factor = float(exp['jc_ps_weight']) * n_obs
        logger.info(f"jc_ps_weight: {exp['jc_ps_weight']} hPa^-2 x N_obs={n_obs} on '{jc_field}' -- "
                    f"first-step pressure balance penalty on (a per-point sigma of "
                    f"{(model.n_points / jc_factor) ** 0.5:.4g} hPa on this grid)")
        jc_ref = (jc_field, p1, p2, jc_w, jc_factor)

    # jc_z_weight (lam): the original JAX NeuralGCM runs' penalty on the
    # analysis' first-step geopotential tendency -- see compute_loss_4dvar.
    jcz_ref = None
    if exp.get('jc_z_weight'):
        if not model.is_known_variable('z'):
            raise ValueError("jc_z_weight needs decoded geopotential 'z' on pressure levels")
        areaw = torch.as_tensor(model.area_weights, dtype=torch.float32, device=model.device)
        n_obs = int(psobs_traj['n_valid'].sum())
        jcz_factor = float(exp['jc_z_weight']) * n_obs
        logger.info(f"jc_z_weight: {exp['jc_z_weight']} x N_obs={n_obs} -- first-step geopotential "
                    f"tendency penalty (per-level std normalized, area grid mean)")
        jcz_ref = (areaw / areaw.sum(), jcz_factor)

    # weak constraint: the corrections are their own parameter group; their penalty
    # is its AdamW weight decay, as the increment's is without jb_samples.
    param_groups = [{'params': [control]}]
    if wc_hours:
        wc_cfg = exp['weak_constraint']
        param_groups.append({'params': [eta], 'lr': lr * float(wc_cfg.get('learn_rate_factor', 1.0)),
                             'weight_decay': float(wc_cfg.get('weight_decay', exp['weight_decay']))})
        logger.info(f"weak constraint: {len(wc_hours)} model-error corrections at window hours {wc_hours} "
                    f"(steps {wc_steps}), learn_rate x {float(wc_cfg.get('learn_rate_factor', 1.0))}, "
                    f"weight_decay {param_groups[-1]['weight_decay']}")

    # Aircraft VarBC (observations.aircraft.bias_correction, src/aircraft_
    # bias.py): the per-tail coefficients are one more parameter group, with
    # their own learning rate and no weight decay (J_beta below is their
    # regularizer). Tails with too few obs (minimal_required_obs_number) are
    # held at the prior (torch.where, so they get no gradient). With more than
    # one group, _lr_scheduler decays each group to its own initial lr x
    # end_factor (before the weak-constraint merge, beta decayed toward the
    # control's floor).
    bias_t = aircraft_traj.get('bias_t') if aircraft_traj is not None else None
    beta = None
    if bias_t is not None:
        import aircraft_bias
        bias_lr = float(exp['aircraft_bias_correction']['learn_rate'])
        beta = bias_t['beta_prior'].clone().requires_grad_(True)
        param_groups.append({'params': [beta], 'lr': bias_lr, 'weight_decay': 0.0})
        bias_update = bias_t['update'][:, None]
        logger.info(f"aircraft bias correction: {beta.shape[0]} tails, {int(bias_t['update'].sum())} updated, "
                    f"learn_rate {bias_lr}, per-tail prior variance (UFO ObsBiasCovariance)")
    # radiances: the per-ob emissivity controls, one group per sensor
    rad_loss = [t for t in (rad_trajs or []) if not t['monitor_only']] or None
    zeta = {}   # sensor -> per-ob emissivity control
    for rad_traj in rad_loss or []:
        z = radiance_obs.init_zeta(rad_traj, device, dtype=control.dtype)
        if z is None:
            continue
        zeta[rad_traj['sensor']] = z
        param_groups.append({'params': [z], 'lr': rad_traj['z_learn_rate'], 'weight_decay': 0.0, 'zeta': True})
        logger.info(f"{rad_traj['sensor']} emissivity control: per-ob zeta ({z.shape[-1]} PCs) on "
                    f"{int(rad_traj['z_active'].sum())} land/snow/sea-ice obs, lr {rad_traj['z_learn_rate']}, "
                    f"window channels {rad_traj['emis_channels']}")

    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd, betas=(beta1,beta2))

    scheduler = _lr_scheduler(optimizer, exp)

    lsave = []
    loss_min = 1e19
    epoch_min = 1
    increment_best = None
    control_best = None
    beta_best = None
    zeta_best = {sensor: None for sensor in zeta}

    # '_loss_latent_' kept (not '_loss_') for continuity with existing
    # loss-history file naming.
    json_file = exp['path_output'] + exp['date'] + '_loss_latent_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(max_epoch) + 'it.json'
    if os.path.exists(json_file):
        with open(json_file, 'r') as f:
            try:
                history = json.load(f)
            except json.JSONDecodeError:
                history = []
    else:
        history = []

    epoch = 0
    while epoch < max_epoch:
        epoch += 1
        # Re-prime FCN3's stochastic noise state at the START of every
        # epoch, not just once before the loop -- confirmed necessary (not
        # just tidy) by the FCN3 model-backend smoke test: without this,
        # every epoch evaluates a different, uncorrelated noise draw and
        # AdamW chases a moving target instead of optimizing a well-defined
        # loss surface for the fixed `increment`. No-op for AIFS.
        model._prime_noise()
        optimizer.zero_grad()
        # B works on grid-point samples; latent_from_grid is the identity
        # for grid latents (ACE2) and the model's SHT for spectral states.
        increment = control if jb_op is None else model.latent_from_grid(jb_op(control))
        if beta is not None:
            beta_eff = torch.where(bias_update, beta, bias_t['beta_prior'])
            bias_t['beta'] = beta_eff
        wc = None if eta is None else {'step_index': {s: k for k, s in enumerate(wc_steps)},
                                       'scaled': eta / latent_scale, 'keep_mask': keep_mask}
        loss, all_loss, all_loss_raobs, all_loss_aircraft, all_loss_gpsro, all_loss_rad = compute_loss_4dvar(
            model, increment, latent_scale, input_encoded, verif_ic, psobs_traj, epoch, exp, grid_interp,
            print_every, interp_specs, keep_mask, ref_state1, jc_ref, jcz_ref,
            raobs_traj=raobs_traj, aircraft_traj=aircraft_traj, rad_trajs=rad_loss, wc=wc,
            gpsro_traj=gpsro_traj)
        if jb_op is not None:
            Jb = jb_weight * control.pow(2).sum()
            if print_every > 0 and (epoch % print_every == 0 or epoch == 1):
                print(f"epoch {epoch}, Jb = {Jb.item()}, Jo+Jc = {loss.item()}, Jtot = {loss.item() + Jb.item()}")
            loss = loss + Jb
        Jbeta = None
        if beta is not None:
            # divided by hessian_factor, as the carried variance counts H (aircraft_bias.prior_penalty)
            Jbeta = aircraft_bias.prior_penalty(beta_eff, bias_t['beta_prior'], bias_t['prior_variance'],
                                                bias_update, exp['aircraft_bias_correction'].get('hessian_factor'))
            if print_every > 0 and (epoch % print_every == 0 or epoch == 1):
                print(f"epoch {epoch}, J_aircraft_bias = {Jbeta.item()}")
            loss = loss + Jbeta

        if not torch.isfinite(loss):
            logger.warning(f'epoch={epoch}: non-finite loss ({loss.item()}), stopping optimization early')
            break

        loss.backward()

        # A finite loss does not guarantee a finite gradient -- confirmed
        # 2026-09-18 (Aurora, 16-step window): a NaN gradient w.r.t.
        # `increment` survives `clip_grad_norm_` unchanged (NaN propagates
        # through the norm computation, so the rescale factor is NaN too),
        # `optimizer.step()` then corrupts `increment` to NaN, and the
        # corrupted increment's downstream obs terms are correctly QC-
        # rejected as non-finite (`interpolation_failed`) rather than
        # producing a NaN loss -- so the *loss* itself looks deceptively
        # finite and lower than before, and the corrupted increment gets
        # saved as "new best" rather than caught here. See integrate_multiple_backends.md
        # "Aurora 16-step divergence" for the full root-cause writeup.
        #
        # Originally a skip-and-continue (warn, zero the grad, proceed to
        # the next epoch) rather than fatal -- changed 2026-09-21 after a
        # real aifs-single-1.1 5-day/100-epoch run hit this on 4+
        # consecutive epochs: skip-and-continue silently burned through
        # the rest of the epoch budget (and would have done so again every
        # subsequent cycle) with zero further progress, then exited 0 as
        # if the run had succeeded. Every prior occurrence of this guard
        # firing in this codebase's history (see the Aurora writeup above)
        # was likewise a persistent, deterministic condition, not a
        # transient one-off recoverable by skipping a single step -- so
        # there is no known case where skip-and-continue actually helped.
        # Raising here makes that failure visible (nonzero exit, full
        # traceback) instead of silently masking a stalled optimization.
        if not all(torch.isfinite(p.grad).all() for p in [
                control, *([] if eta is None else [eta]), *([] if beta is None else [beta]), *zeta.values()]):
            raise RuntimeError(
                f'epoch={epoch}: non-finite gradient in the control -- stopping. '
                f'This indicates a real numerical instability (e.g. an overly '
                f'aggressive learn_rate/window-length for this backend/checkpoint), '
                f'not a transient blip -- see the "non-finite gradient" comment above.'
            )

        history.append({
            'time': time.ctime(),
            'epoch': epoch,
            'loss': float(loss.item()),
            'all_loss': all_loss.tolist(),
            'all_loss_raobs': all_loss_raobs.tolist() if all_loss_raobs is not None else None,
            'all_loss_aircraft': all_loss_aircraft.tolist() if all_loss_aircraft is not None else None,
            'all_loss_gpsro': all_loss_gpsro.tolist() if all_loss_gpsro is not None else None,
            **({'J_aircraft_bias': float(Jbeta.item())} if Jbeta is not None else {}),
            'all_loss_rad': {k: v.tolist() for k, v in all_loss_rad.items()} if all_loss_rad is not None else None,
        })
        with open(json_file, 'w') as f:
            json.dump(history, f, indent=4)

        is_best = loss.item() < loss_min
        if is_best:
            logger.info('new best optimal...')
            lsave.append(loss.item())
            loss_min = loss.item()
            epoch_min = epoch
            increment_best = increment.detach().clone()
            control_best = control.detach().clone() if jb_op is not None else None
            beta_best = beta_eff.detach().clone() if beta is not None else None
            eta_best = eta.detach().clone() if eta is not None else None
            for sensor, z in zeta.items():
                zeta_best[sensor] = z.detach().clone()
        else:
            lsave.append(lsave[-1])
        radiance_bias.end_epoch(rad_loss, is_best)

        torch.nn.utils.clip_grad_norm_([control], max_norm=1.0)
        if eta is not None:
            torch.nn.utils.clip_grad_norm_([eta], max_norm=1.0)

        # the emissivity control keeps a constant rate: its per-ob problem is
        # small and is re-fit from zero every window. Set before every step:
        # building the warmup scheduler already scaled it by start_factor
        for group in optimizer.param_groups:
            if group.get('zeta'):
                group['lr'] = group['initial_lr']
        optimizer.step()
        scheduler.step()
        logger.info(f'epoch={epoch}, lr={scheduler.get_last_lr()[0]}, loss={loss.item()}')

    if increment_best is not None:
        pt_file = exp['path_output'] + exp['date'] + '_latent_increment_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(max_epoch) + 'it.pt'
        torch.save({'increment': increment_best, 'latent_scale': latent_scale, 'control': control_best,
                    'jb_samples': exp.get('jb_samples'), 'jb_loc_km': exp.get('jb_loc_km')}, pt_file)
        logger.info(f'saved best latent increment (for epoch={epoch_min}) to {pt_file}')
    else:
        logger.warning('no epoch improved on the background -- returning an UNCORRECTED forecast advance')
        lsave = lsave or [float('nan')]
    radiance_bias.end_cycle(exp, rad_loss, logger)
    for rad_traj in rad_loss or []:
        sensor = rad_traj['sensor']
        if sensor not in zeta:
            continue
        # the analysis diagnostics evaluate H with the best zeta; the live one is retired
        rad_traj['zeta_best'], rad_traj['zeta'] = zeta_best[sensor], None
        if zeta_best[sensor] is not None:
            za = zeta_best[sensor][rad_traj['z_active']]
            logger.info(f'{sensor} zeta at the analysis: rms {za.pow(2).mean().sqrt().item():.3f}, '
                        f'|zeta| > 2 for {(za.abs() > 2).float().mean().item() * 100:.1f}% of components')

    if bias_t is not None:
        _finish_aircraft_bias(exp, bias_t, beta_best, max_epoch, logger)

    # Materialize the actual corrected physical state once, under no_grad
    # (training is done -- increment_best is already detached). This is the
    # earliest point a real physical analysis exists (see docstring). Falls
    # back to a plain (uncorrected) forecast advance if no epoch improved on
    # the background, keeping the contract "always returns a state dated
    # `+dt_verif`" (window start with increment_at_start) regardless of
    # optimization success. Re-primes FCN3's
    # noise once more first (no-op for AIFS), so this materialization is a
    # deterministic function of increment_best rather than whatever noise
    # state the epoch loop happened to leave behind.
    if eta is not None:
        # The analysis trajectory past the injection step is advanced WITH
        # these corrections: the materialization below, save_trajectory_diagnostics,
        # save_window_end_state and the driver's hand-off all read
        # exp['wc_state']. No improving epoch: the first guess.
        corrections = (eta_best if eta_best is not None else eta_first_guess).detach()
        exp['wc_state'] = _wc_state(wc_hours, wc_steps, corrections, latent_scale, keep_mask, exp['date'])
        wc_file = _wc_file(exp, exp['date'])
        torch.save({'hours': wc_hours, 'steps': wc_steps, 'corrections': corrections.cpu(), 'latent_scale': latent_scale},
                   wc_file)
        logger.info(f'saved model-error corrections to {wc_file}; latent rms '
                    + ', '.join(f'{h} h {corrections[k].pow(2).mean().sqrt().item():.4g}' for k, h in enumerate(wc_hours)))

    dt_verif = exp['dt_verif']
    steps_per_verif = dt_verif // int(round(model.timestep.total_seconds() / 3600))
    scaled_increment_best = increment_best / latent_scale if increment_best is not None else None
    model._prime_noise()
    with torch.no_grad():
        if model.increment_at_start:
            # the latent is the state: the analysis is valid at window start
            analysis_state = input_encoded
            if scaled_increment_best is not None:
                analysis_state = model.apply_increment(input_encoded, scaled_increment_best)
                if keep_mask is not None:
                    analysis_state = model.wrap_state(
                        _apply_control_mask(analysis_state.state, keep_mask, ref_state1.state, model.state_layout),
                        analysis_state.date,
                    )
        elif keep_mask is None and exp['wc_state'] is None:
            analysis_state = model.advance(
                input_encoded, steps=steps_per_verif, use_checkpoint=False,
                latent_increment=scaled_increment_best,
            )
        else:
            # Split the advance so the same control_variables mask the loss
            # used is applied between the injection step and the rest.
            analysis_state = model.advance(
                input_encoded, steps=1, use_checkpoint=False,
                latent_increment=scaled_increment_best,
            )
            if keep_mask is not None:
                analysis_state = model.wrap_state(
                    _apply_control_mask(analysis_state.state, keep_mask, ref_state1.state, model.state_layout),
                    analysis_state.date,
                )
            if steps_per_verif > 1:   # with any model-error corrections on those steps
                analysis_state = advance_with_corrections(model, analysis_state, 1, steps_per_verif - 1,
                                                    exp['wc_state'])

    return analysis_state, lsave


def _log_gpsro_background(gpsro_traj, background, logger):
    """One log line of the GPSRO background QC: observations read, rejected
    by each background-dependent check, used, and the mean error inflation."""
    import gpsro_parquet
    valid = gpsro_traj['valid'].detach().cpu().numpy()
    qc = background['qc_flag']
    names = gpsro_parquet.QC_FLAG_MEANINGS.split()
    rejected = ', '.join(f'{name} {int((valid & ((qc & int(bit)) != 0)).sum())}'
                         for bit, name in zip(gpsro_parquet.QC_FLAG_MASKS, names))
    assimilated = background['assimilated'].astype(bool)
    n_used = int(assimilated.sum())
    inflation = float(background['inflation'][assimilated].mean()) if n_used else float('nan')
    logger.info(f'gpsro background QC: {int(valid.sum())} bending angles, rejected: {rejected}; '
                f'{int(background["used"].sum())} pass, {n_used} assimilated (mean error inflation {inflation:.2f})')


def _finish_aircraft_bias(exp, bias_t, beta_best, max_epoch, logger):
    """After the minimization: the best epoch's VarBC coefficients become the
    analysis coefficients (`bias_t['beta']`, read by the analysis
    diagnostics), the carried state (`exp['_aircraft_bias_state']`) is
    updated, and it is written as `<date>_aircraft_bias_<window>h<suffix>_
    <n>it.json` -- the file a restarted run reads. No improving epoch: the
    prior coefficients are kept and not counted as an update."""
    import aircraft_bias
    window = bias_t['window']
    if beta_best is None:
        bias_t['beta'] = bias_t['beta_prior']
        state = exp['_aircraft_bias_state']
    else:
        bias_t['beta'] = beta_best
        state = aircraft_bias.update_state(
            exp['_aircraft_bias_state'], window, beta_best.detach().cpu().numpy() / bias_t['scales'], exp['date'])
    exp['_aircraft_bias_state'] = state
    bias_file = (exp['path_output'] + exp['date'] + '_aircraft_bias_' + exp['window_name'] + 'h'
                 + exp['suffix'] + '_' + str(max_epoch) + 'it.json')
    aircraft_bias.save_state(bias_file, state, exp['aircraft_bias_correction'], exp['date'])
    logger.info('aircraft bias correction: ' + aircraft_bias.summarize(
                    window, bias_t['beta'].detach().cpu().numpy() / bias_t['scales'],
                    exp['aircraft_bias_correction']['predictors'])
                + ' -- saved ' + bias_file)


# ---------------------------------------------------------------------------
# diagnostics / output
# ---------------------------------------------------------------------------

def _pad_leading(arr, n_lead, fill):
    """Pad an (obs-slot, ...) array with `n_lead` copies of `fill` at the
    front -- used because a latent analysis trajectory only starts at
    `window_start + dt_verif` (see compute_ps_observation_hx's `step_start`),
    so its obs-slot arrays are shorter than the full-window background's and
    must be padded before the two are stacked into one Dataset.
    """
    if n_lead == 0:
        return arr
    pad = np.full((n_lead,) + arr.shape[1:], fill, dtype=arr.dtype)
    return np.concatenate([pad, arr], axis=0)


def save_trajectory_diagnostics(exp, model, input_encoded, analysis_state, verif_ic, psobs_traj, save_levs, grid_interp, logger, raobs_traj=None,
                                aircraft_traj=None, rad_trajs=None, gpsro_traj=None):
    interp_specs = _resolve_loss_interp_specs(model, exp)
    timestep_h = int(round(model.timestep.total_seconds() / 3600))
    dt_obs = exp['dt_obs']
    n_obs = int(psobs_traj['n_valid'].shape[0])
    step_lo = psobs_traj['step_lo'].tolist()

    # Reuse compute_optimal's own background pass (same model_state,
    # same step_start=0 call) instead of recomputing it here -- also
    # guarantees this saved file's background QC matches exactly what
    # fed the optimization's frozen gross check. Falls
    # back to computing it fresh if called without compute_optimal
    # having run first (not the production call pattern, but keeps this
    # function usable standalone).
    cached_background_hx = psobs_traj.get('background_hx')
    if cached_background_hx is not None:
        background = cached_background_hx
        initial_traj = psobs_traj['background_model_trajectory']
        raobs_background = raobs_traj.get('background_hx') if raobs_traj is not None else None
        aircraft_background = aircraft_traj.get('background_hx') if aircraft_traj is not None else None
        gpsro_background = gpsro_traj.get('background_hx') if gpsro_traj is not None else None
        rad_background = [t['background_hx'] for t in rad_trajs] if rad_trajs is not None else None
    else:
        for rad_traj in rad_trajs or []:
            rad_traj['zeta_eval'] = None   # background: z = 0
        background, initial_traj, raobs_background, aircraft_background, gpsro_background, rad_background = \
            compute_ps_observation_hx(
                model, input_encoded, verif_ic, psobs_traj, exp, grid_interp, interp_specs, step_start=0,
                raobs_traj=raobs_traj, aircraft_traj=aircraft_traj, rad_trajs=rad_trajs, gpsro_traj=gpsro_traj,
            )
    for rad_traj in rad_trajs or []:
        rad_traj['zeta_eval'] = rad_traj.get('zeta_best')   # analysis: the fitted z (None without control)

    # The latent analysis_state is valid at input_encoded.date + dt_verif
    # (see compute_optimal). compute_ps_observation_hx starts its trajectory
    # at that 6h-step index; obs slots earlier than it have no analysis value
    # and are NaN/0-padded here so the analysis arrays line up with the
    # full-window background arrays.
    shift_hours = (analysis_state.date - input_encoded.date).total_seconds() / 3600.0
    step_start = int(round(shift_hours / timestep_h))
    j_start = sum(1 for s in step_lo if s < step_start)
    analysis, final_traj, raobs_analysis, aircraft_analysis, gpsro_analysis, rad_analysis = compute_ps_observation_hx(
        model, analysis_state, verif_ic, psobs_traj, exp, grid_interp, interp_specs, step_start=step_start,
        raobs_traj=raobs_traj, aircraft_traj=aircraft_traj, rad_trajs=rad_trajs, wc_state=exp.get('wc_state'),
        gpsro_traj=gpsro_traj,
    )
    analysis['model_equivalent'] = _pad_leading(analysis['model_equivalent'], j_start, np.nan)
    analysis['used'] = _pad_leading(analysis['used'], j_start, False)
    analysis['qc_flag'] = _pad_leading(analysis['qc_flag'], j_start, 0)
    if raobs_traj is not None:
        for base in raobs_traj['variables']:
            raobs_analysis[base]['model_equivalent'] = _pad_leading(raobs_analysis[base]['model_equivalent'], j_start, np.nan)
            raobs_analysis[base]['used'] = _pad_leading(raobs_analysis[base]['used'], j_start, False)
    if aircraft_traj is not None:
        for base in aircraft_traj['variables']:
            aircraft_analysis[base]['model_equivalent'] = _pad_leading(aircraft_analysis[base]['model_equivalent'], j_start, np.nan)
            aircraft_analysis[base]['used'] = _pad_leading(aircraft_analysis[base]['used'], j_start, False)
            if 'bias' in aircraft_analysis[base]:
                aircraft_analysis[base]['bias'] = _pad_leading(aircraft_analysis[base]['bias'], j_start, np.nan)
    if gpsro_traj is not None:
        for name, fill in (('model_equivalent', np.nan), ('effective_error', np.nan), ('used', False),
                           ('assimilated', False), ('qc_flag', 0), ('layer', 0), ('inflation', np.nan)):
            gpsro_analysis[name] = _pad_leading(gpsro_analysis[name], j_start, fill)
    for rad_a in rad_analysis or []:
        rad_a['model_equivalent'] = _pad_leading(rad_a['model_equivalent'], j_start, np.nan)
        rad_a['screened'] = _pad_leading(rad_a['screened'], j_start, False)
        rad_a['used'] = _pad_leading(rad_a['used'], j_start, False)

    available = background['available'].astype(bool)
    used = background['used'].astype(bool)
    analysis_used = analysis['used'].astype(bool)
    observation = psobs_traj['ob'].detach().cpu().numpy().astype(np.float32)
    background_hx = background['model_equivalent'].astype(np.float32)
    analysis_hx = analysis['model_equivalent'].astype(np.float32)
    valid_times = np.asarray([
        np.datetime64(add_hours(exp['date'], j * dt_obs), 'h')
        for j in range(n_obs)
    ])
    lead_hours = np.arange(n_obs, dtype=np.int32) * dt_obs
    observation_slots = np.arange(observation.shape[1], dtype=np.int32)
    dims = ('time', 'observation_slot')

    ds = xarray.Dataset(
        coords={
            'time': ('time', valid_times),
            'observation_slot': ('observation_slot', observation_slots),
            'lead_time_hours': ('time', lead_hours),
        },
        attrs={
            'title': f'4D-Var surface-pressure observation diagnostics ({type(model).__name__})',
            'window_start': str(exp['date']),
            'window_length_hours': int(exp['n_verif'] * exp['dt_verif']),
            'dt_obs_hours': int(dt_obs),
            'analysis_valid_from': str(analysis_state.date),
            'innovation_convention': 'observation_minus_model',
            'quality_control_reference': 'background',
            'history': 'Created by long_window_4dvar.py',
        },
    )
    ds['lead_time_hours'].attrs.update({'long_name': 'elapsed time from assimilation-window start', 'units': 'h'})

    location_fields = {
        'observation_latitude': (psobs_traj['lat'], 'observation latitude', 'degrees_north'),
        'observation_longitude': (psobs_traj['lon'], 'observation longitude', 'degrees_east'),
        'station_elevation': (psobs_traj['elev'], 'station elevation above mean sea level', 'm'),
    }
    for name, (values, long_name, units) in location_fields.items():
        values = values.detach().cpu().numpy().astype(np.float32)
        ds[name] = (dims, np.where(available, values, np.nan))
        ds[name].attrs.update({'long_name': long_name, 'units': units})

    fields = {
        'surface_pressure_observation': (observation, 'observed surface pressure'),
        'surface_pressure_background': (background_hx, 'background model equivalent H(x_b)'),
        'surface_pressure_analysis': (analysis_hx, 'analysis model equivalent H(x_a)'),
        'surface_pressure_omb': (observation - background_hx, 'observation minus background'),
        'surface_pressure_oma': (observation - analysis_hx, 'observation minus analysis'),
        'surface_pressure_error_std': (background['effective_error'], 'observation-error standard deviation after orography adjustment'),
    }
    for name, (values, long_name) in fields.items():
        values = np.squeeze(np.asarray(values, dtype=np.float32))
        ds[name] = (dims, np.where(available, values, np.nan))
        units = 'm' if name in ('model_orography', 'orography_difference') else 'hPa'
        ds[name].attrs.update({'long_name': long_name, 'units': units})

    for name, values, long_name in (
        ('surface_pressure_available', available, 'valid source observation'),
        ('surface_pressure_used', used, 'observation passing background quality control'),
        ('surface_pressure_analysis_used', analysis_used, 'observation passing quality control when reevaluated at the analysis'),
    ):
        ds[name] = (dims, np.squeeze(values.astype(np.int8)))
        ds[name].attrs.update({'long_name': long_name, 'flag_values': np.array([0, 1], dtype=np.int8), 'flag_meanings': 'not_used used'})

    for name, values, long_name in (
        ('surface_pressure_qc_flag', background['qc_flag'], 'background quality-control bit mask'),
        ('surface_pressure_analysis_qc_flag', analysis['qc_flag'], 'quality-control bit mask reevaluated at the analysis'),
    ):
        ds[name] = (dims, np.squeeze(np.asarray(values, dtype=np.int16)))
        ds[name].attrs.update({'long_name': long_name, 'flag_masks': PSOBS_QC_FLAG_MASKS, 'flag_meanings': PSOBS_QC_FLAG_MEANINGS})

    ofile1 = exp['path_output'] + exp['date'] + '_observation_diagnostics_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
    encoding = {name: {'zlib': True, 'complevel': 2} for name in ds.data_vars}
    ds.to_netcdf(ofile1, encoding=encoding)
    logger.info('saved observation diagnostics: ' + ofile1)

    if raobs_traj is not None:
        ofile_raobs = (
            exp['path_output'] + exp['date'] + '_raobs_diagnostics_' + exp['window_name'] + 'h'
            + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
        )
        save_raobs_diagnostics(
            exp, raobs_traj, raobs_background, raobs_analysis, valid_times, lead_hours, ofile_raobs, logger,
        )
    if aircraft_traj is not None:
        ofile_aircraft = (
            exp['path_output'] + exp['date'] + '_aircraft_diagnostics_' + exp['window_name'] + 'h'
            + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
        )
        save_aircraft_diagnostics(
            exp, aircraft_traj, aircraft_background, aircraft_analysis, valid_times, lead_hours, ofile_aircraft, logger,
        )
    if gpsro_traj is not None:
        ofile_gpsro = (
            exp['path_output'] + exp['date'] + '_gpsro_diagnostics_' + exp['window_name'] + 'h'
            + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
        )
        save_gpsro_diagnostics(exp, gpsro_traj, gpsro_background, gpsro_analysis, valid_times, lead_hours,
                               ofile_gpsro, logger)

    for rad_traj, rad_b, rad_a in zip(rad_trajs or [], rad_background or [], rad_analysis or []):
        ofile_rad = (
            exp['path_output'] + exp['date'] + f"_{rad_traj['sensor']}_diagnostics_" + exp['window_name'] + 'h'
            + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
        )
        radiance_obs.save_diagnostics(exp, rad_traj, rad_b, rad_a, valid_times, lead_hours, ofile_rad, logger)

    ofile2 = exp['path_output'] + exp['date'] + '_control_forecast_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
    ofile3 = exp['path_output'] + exp['date'] + '_optimal_forecast_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.nc'
    _ = save_xr_trajectory(model, initial_traj, save_levs, ofile2, start_date=str(input_encoded.date))
    logger.info('saved initial trajectory: ' + ofile2)
    # initial_traj / final_traj are on the native 6h model grid (NOT the
    # dt_obs obs-slot grid). final_traj's bare 'time' dim starts at
    # analysis_state.date (window_start + dt_verif), not window_start --
    # recorded as an attribute so a later reader isn't misled.
    _ = save_xr_trajectory(model, final_traj, save_levs, ofile3, start_date=str(analysis_state.date))
    logger.info('saved final trajectory: ' + ofile3)

    return ofile1, ofile2, ofile3


def save_raobs_diagnostics(exp, raobs_traj, background, analysis, valid_times, lead_hours, ofile, logger):
    """Save per-variable radiosonde O-B/O-A diagnostics, mirroring the ps
    obs diagnostics netCDF but with an extra per-variable pressure-level
    dimension and no cross-time station identity (`station_slot` is a
    plain index, same convention as psobs's `observation_slot`).

    `level_<base>`'s coordinate is always the nominal MODEL level (see
    get_raobs); when `vertical_interpolation` ('exact' default, or
    'nearest'/'log-linear') is not 'exact', `<base>_real_pressure` is also
    written -- the kept observation's own actual reported pressure at
    that same (level, station) cell, which may differ from the nominal
    coordinate (see docs/integrate_multiple_parquetobs.md).
    """
    n_obs, _, capacity = raobs_traj['values_'+raobs_traj['variables'][0]].shape
    vertical_interpolation = raobs_traj['vertical_interpolation']
    forward_operator_desc = {
        'exact': 'horizontal interpolation only -- obs matched to model pressure levels at read time, no vertical interpolation',
        'nearest': 'horizontal interpolation only -- obs snapped to the nearest model pressure level, no vertical correction',
        'log-linear': 'horizontal interpolation plus log-linear vertical interpolation to the observation\'s own real pressure (JEDI/UFO VertInterp)',
    }[vertical_interpolation]
    ds = xarray.Dataset(
        coords={
            'time': ('time', valid_times),
            'station_slot': ('station_slot', np.arange(capacity, dtype=np.int32)),
            'lead_time_hours': ('time', lead_hours),
        },
        attrs={
            'title': f'4D-Var radiosonde observation diagnostics ({", ".join(raobs_traj["variables"])})',
            'window_start': str(exp['date']),
            'window_length_hours': int(exp['n_verif'] * exp['dt_verif']),
            'dt_obs_hours': int(exp['dt_obs']),
            'innovation_convention': 'observation_minus_model',
            'forward_operator': forward_operator_desc,
            'history': 'Created by long_window_4dvar.py',
        },
    )
    # station_slot beyond a time's actual station count is zero-padding
    # (see get_raobs), not a real station at (0N, 0E) -- mask it with
    # n_valid, same as the psobs diagnostics do for their own location
    # fields via `available`.
    n_valid = raobs_traj['n_valid'].detach().cpu().numpy()
    station_valid = np.arange(capacity)[None, :] < n_valid[:, None]
    for name in ('lat', 'lon', 'elev'):
        values = raobs_traj[name].detach().cpu().numpy().astype(np.float32)
        ds['station_'+name] = (('time', 'station_slot'), np.where(station_valid, values, np.nan))

    for base in raobs_traj['variables']:
        level_dim = 'level_'+base
        ds = ds.assign_coords({level_dim: raobs_traj['levels_hpa'][base].detach().cpu().numpy().astype(np.float32)})
        dims = ('time', level_dim, 'station_slot')
        long_name = _RAOBS_BASE_LONG_NAME[base]
        units = _RAOBS_BASE_UNITS[base]

        observation = raobs_traj['values_'+base].detach().cpu().numpy().astype(np.float32)
        mask = raobs_traj['mask_'+base].detach().cpu().numpy().astype(bool)
        background_hx = background[base]['model_equivalent'].astype(np.float32)
        analysis_hx = analysis[base]['model_equivalent'].astype(np.float32)
        background_used = background[base]['used'].astype(bool)
        analysis_used = analysis[base]['used'].astype(bool)

        ds[base+'_observation'] = (dims, np.where(mask, observation, np.nan))
        ds[base+'_observation'].attrs.update({'long_name': long_name+' observation', 'units': units})
        ds[base+'_background'] = (dims, np.where(mask, background_hx, np.nan))
        ds[base+'_background'].attrs.update({'long_name': long_name+' background model equivalent H(x_b)', 'units': units})
        ds[base+'_analysis'] = (dims, np.where(mask, analysis_hx, np.nan))
        ds[base+'_analysis'].attrs.update({'long_name': long_name+' analysis model equivalent H(x_a)', 'units': units})
        ds[base+'_omb'] = (dims, np.where(mask, observation - background_hx, np.nan))
        ds[base+'_omb'].attrs.update({'long_name': long_name+' observation minus background', 'units': units})
        ds[base+'_oma'] = (dims, np.where(mask, observation - analysis_hx, np.nan))
        ds[base+'_oma'].attrs.update({'long_name': long_name+' observation minus analysis', 'units': units})
        ds[base+'_available'] = (dims, mask.astype(np.int8))
        ds[base+'_available'].attrs.update({'long_name': long_name+' valid source observation after read-time QC', 'flag_values': np.array([0, 1], dtype=np.int8), 'flag_meanings': 'not_used used'})
        ds[base+'_used'] = (dims, background_used.astype(np.int8))
        ds[base+'_used'].attrs.update({'long_name': long_name+' observation used in the background loss', 'flag_values': np.array([0, 1], dtype=np.int8), 'flag_meanings': 'not_used used'})
        ds[base+'_analysis_used'] = (dims, analysis_used.astype(np.int8))
        ds[base+'_analysis_used'].attrs.update({'long_name': long_name+' observation used when reevaluated at the analysis', 'flag_values': np.array([0, 1], dtype=np.int8), 'flag_meanings': 'not_used used'})
        if 'pressure_'+base in raobs_traj:
            real_pressure = raobs_traj['pressure_'+base].detach().cpu().numpy().astype(np.float32)
            ds[base+'_real_pressure'] = (dims, np.where(mask, real_pressure, np.nan))
            ds[base+'_real_pressure'].attrs.update({
                'long_name': long_name+' observation\'s own real reported pressure '
                             '(may differ from the level_'+base+' nominal coordinate)',
                'units': 'hPa',
            })
        if 'lat_'+base in raobs_traj:
            for coord_name, long_suffix in (('lat', 'latitude'), ('lon', 'longitude')):
                drift = raobs_traj[coord_name+'_'+base].detach().cpu().numpy().astype(np.float32)
                ds[base+'_drift_'+coord_name] = (dims, np.where(mask, drift, np.nan))
                ds[base+'_drift_'+coord_name].attrs.update({
                    'long_name': long_name+' observation\'s own drift-corrected '+long_suffix,
                    'units': 'degrees',
                })

    encoding = {name: {'zlib': True, 'complevel': 2} for name in ds.data_vars}
    ds.to_netcdf(ofile, encoding=encoding)
    logger.info('saved raobs diagnostics: ' + ofile)
    return ofile


def save_aircraft_diagnostics(exp, aircraft_traj, background, analysis, valid_times, lead_hours, ofile, logger):
    """Save aircraft O-B/O-A diagnostics: one netCDF with dims (time,
    obs_slot), `obs_slot` a plain per-time index (padding beyond a time's
    point count is NaN / 0). Per point: position, pressure, report type,
    time offset from the slot time and the aircraft identifier; per
    variable: observation, H(x_b), H(x_a), O-B, O-A, observation error,
    availability, read-time QC flag and use in the background / analysis
    loss. With VarBC on, temperature also gets the bias with the prior
    (`t_bias_background`) and analysis (`t_bias_analysis`) coefficients and
    the bias-corrected O-B / O-A (`t_omb_bc`, `t_oma_bc`); `t_omb`/`t_oma`
    stay uncorrected. `<var>_error_std` includes GDASApp's error
    inflations, with observations.aircraft.below_surface on also its
    pressure-check inflation (`below_surface_hpa`: p - background sp). With
    observations.aircraft.density_control on, `<var>_density_weight` is each
    used point's Jo weight min(1, cap/n) at the background (not folded into
    `<var>_error_std`)."""
    from aircraft_parquet import QC_FLAG_MASKS as AIRCRAFT_QC_FLAG_MASKS, QC_FLAG_MEANINGS as AIRCRAFT_QC_FLAG_MEANINGS
    meta = aircraft_traj['meta']
    n_obs, capacity = aircraft_traj['lat'].shape
    dims = ('time', 'obs_slot')
    ds = xarray.Dataset(
        coords={
            'time': ('time', valid_times),
            'obs_slot': ('obs_slot', np.arange(capacity, dtype=np.int32)),
            'lead_time_hours': ('time', lead_hours),
        },
        attrs={
            'title': f'4D-Var aircraft observation diagnostics ({", ".join(aircraft_traj["variables"])})',
            'window_start': str(exp['date']),
            'window_length_hours': int(exp['n_verif'] * exp['dt_verif']),
            'dt_obs_hours': int(exp['dt_obs']),
            'innovation_convention': 'observation_minus_model',
            'forward_operator': 'horizontal interpolation at the point position plus log-linear vertical '
                                'interpolation to its pressure (JEDI/UFO VertInterp)'
            if aircraft_traj.get('vertical_interpolation', 'log-linear') == 'log-linear' else
            'horizontal interpolation at the point position, value at the nearest model level (vertical_'
            'interpolation ' + str(aircraft_traj['vertical_interpolation']) + ')',
            'obs_density_box_deg': float(exp.get('aircraft_obs_density_box_deg') or 0.0),
            'density_control': (
                'off' if aircraft_traj.get('density_control') is None else
                'Jo weight min(1, cap/n), n = used obs per ({box_deg:g} deg box, model level, {tb}); cap {cap:g}; '
                'variables {variables}'.format(
                    tb=(f"{aircraft_traj['density_control']['time_hours']:g} h bin"
                        if aircraft_traj['density_control']['time_hours'] else 'obs slot'),
                    **{k: v for k, v in aircraft_traj['density_control'].items() if k != 'time_hours'})),
            'quality_control_reference': (
                'GDASApp aircraft.yaml.j2 ('
                + ('ObsErrorFactorPressureCheck from the background surface pressure on GFS L127 levels, '
                   'plus rejection below observations.aircraft.below_surface.max_depth_hpa; '
                   if aircraft_traj.get('below_surface') is not None else 'no ObsErrorFactorPressureCheck, ')
                + 'no SurfaceWindScalingPressure; PREPBUFR quality marks above '
                'observations.aircraft.quality_mark_max rejected)'),
            'history': 'Created by long_window_4dvar.py',
        },
    )
    n_valid = aircraft_traj['n_valid'].detach().cpu().numpy()
    valid = np.arange(capacity)[None, :] < n_valid[:, None]
    for name, long_name, units in (
        ('lat', 'observation latitude', 'degrees_north'),
        ('lon', 'observation longitude', 'degrees_east'),
        ('pressure', 'observation pressure', 'hPa'),
    ):
        values = aircraft_traj[name].detach().cpu().numpy().astype(np.float32)
        ds[name] = (dims, np.where(valid, values, np.nan))
        ds[name].attrs.update({'long_name': long_name, 'units': units})
    ds['time_offset_hours'] = (dims, np.where(valid, meta['time_offset_hours'], np.nan).astype(np.float32))
    ds['time_offset_hours'].attrs.update({'long_name': 'observation time minus slot time', 'units': 'h'})
    ds['report_type'] = (dims, np.where(valid, meta['report_type'], -1).astype(np.int32))
    ds['report_type'].attrs.update({'long_name': 'acft_profiles PREPBUFR report type (3xx single-level, '
                                                 '4xx ascending, 5xx descending)'})
    ds['station_id'] = (dims, np.where(valid, meta['station_id'], '').astype(str))
    ds['station_id'].attrs.update({'long_name': 'aircraft identifier (aircraft_id, or station_id where empty)'})
    if 'below_surface_hpa' in meta:
        ds['below_surface_hpa'] = (dims, np.where(valid, meta['below_surface_hpa'], np.nan).astype(np.float32))
        ds['below_surface_hpa'].attrs.update({
            'long_name': 'observation pressure minus background surface pressure (> 0: below the model '
                         'surface; sets the observations.aircraft.below_surface inflation / rejection)',
            'units': 'hPa'})

    flag = {'flag_values': np.array([0, 1], dtype=np.int8), 'flag_meanings': 'not_used used'}
    for base in aircraft_traj['variables']:
        long_name = _RAOBS_BASE_LONG_NAME[base]
        units = _RAOBS_BASE_UNITS[base]
        available = meta['available_'+base]
        observation = aircraft_traj['values_'+base].detach().cpu().numpy().astype(np.float32)
        background_hx = background[base]['model_equivalent'].astype(np.float32)
        analysis_hx = analysis[base]['model_equivalent'].astype(np.float32)
        error = aircraft_traj['error_'+base].detach().cpu().numpy().astype(np.float32)
        for suffix, values, desc in (
            ('observation', observation, 'observation'),
            ('background', background_hx, 'background model equivalent H(x_b)'),
            ('analysis', analysis_hx, 'analysis model equivalent H(x_a)'),
            ('omb', observation - background_hx, 'observation minus background'),
            ('oma', observation - analysis_hx, 'observation minus analysis'),
            ('error_std', error, 'observation-error standard deviation'),
        ):
            ds[base+'_'+suffix] = (dims, np.where(available, values, np.nan))
            ds[base+'_'+suffix].attrs.update({'long_name': long_name+' '+desc, 'units': units})
        for suffix, values, desc in (
            ('available', available, 'valid source observation'),
            ('used', background[base]['used'].astype(bool), 'observation used in the background loss'),
            ('analysis_used', analysis[base]['used'].astype(bool), 'observation used when reevaluated at the analysis'),
        ):
            ds[base+'_'+suffix] = (dims, values.astype(np.int8))
            ds[base+'_'+suffix].attrs.update({'long_name': long_name+' '+desc, **flag})
        if aircraft_traj.get('density_control') is not None and base in aircraft_traj['density_control']['variables']:
            used_b = torch.as_tensor(background[base]['used'].astype(bool), device=aircraft_traj['lat'].device)
            w_b = np.stack([_aircraft_density_weights(aircraft_traj, j, base, used_b[j]).detach().cpu().numpy()
                            for j in range(n_obs)]).astype(np.float32)
            ds[base+'_density_weight'] = (dims, np.where(used_b.cpu().numpy(), w_b, np.nan))
            ds[base+'_density_weight'].attrs.update({
                'long_name': long_name+' observations.aircraft.density_control Jo weight min(1, cap/n) of the '
                                       'obs used in the background loss (effective error: error_std / sqrt(w))'})
        if 'quality_'+base in meta:
            ds[base+'_quality_mark'] = (dims, np.where(available, meta['quality_'+base], np.nan).astype(np.float32))
            ds[base+'_quality_mark'].attrs.update({'long_name': long_name+' PREPBUFR quality mark'})
        ds[base+'_qc_flag'] = (dims, meta['qc_flag_'+base].astype(np.int16))
        ds[base+'_qc_flag'].attrs.update({
            'long_name': long_name+' quality-control bit mask (read time, plus the pressure match and '
                                   'the below-surface rejection)',
            'flag_masks': AIRCRAFT_QC_FLAG_MASKS, 'flag_meanings': AIRCRAFT_QC_FLAG_MEANINGS,
        })

    if 't' in aircraft_traj['variables'] and 'bias' in background['t']:
        bias_cfg = exp['aircraft_bias_correction']
        ds.attrs['bias_correction'] = ('per-tail (SID) VarBC of temperature as JEDI UFO, predictors '
                                       + ', '.join(bias_cfg['predictors'])
                                       + ' (altitude rate in m/s); see src/aircraft_bias.py')
        available = meta['available_t']
        observation = aircraft_traj['values_t'].detach().cpu().numpy().astype(np.float32)
        bias_b = background['t']['bias'].astype(np.float32)
        bias_a = analysis['t']['bias'].astype(np.float32)
        for suffix, values, desc in (
            ('bias_background', bias_b, 'VarBC bias with the prior coefficients'),
            ('bias_analysis', bias_a, 'VarBC bias with the analysis coefficients'),
            ('omb_bc', observation - bias_b - background['t']['model_equivalent'].astype(np.float32),
             'bias-corrected observation minus background'),
            ('oma_bc', observation - bias_a - analysis['t']['model_equivalent'].astype(np.float32),
             'bias-corrected observation minus analysis'),
        ):
            ds['t_'+suffix] = (dims, np.where(available, values, np.nan))
            ds['t_'+suffix].attrs.update({'long_name': _RAOBS_BASE_LONG_NAME['t']+' '+desc, 'units': 'K'})
        ds['altitude_rate'] = (dims, np.where(valid, meta['altitude_rate'], np.nan).astype(np.float32))
        ds['altitude_rate'].attrs.update({'long_name': 'aircraft climb (+) / descent (-) rate, NaN where none',
                                          'units': 'm s-1'})
        ds['bias_tail'] = (dims, np.where(valid, meta['bias_tail'], '').astype(str))
        ds['bias_tail'].attrs.update({'long_name': "VarBC record key (UFO: the PREPBUFR station ID, SID); "
                                                   "empty where not corrected"})

    encoding = {name: {'zlib': True, 'complevel': 2} for name in ds.data_vars
                if ds[name].dtype != object and name not in ('station_id', 'bias_tail')}
    ds.to_netcdf(ofile, encoding=encoding)
    logger.info('saved aircraft diagnostics: ' + ofile)
    return ofile


def save_gpsro_diagnostics(exp, gpsro_traj, background, analysis, valid_times, lead_hours, ofile, logger):
    """Save GPSRO bending-angle O-B/O-A diagnostics: one netCDF with dims
    (time, obs_slot), `obs_slot` a plain per-time index (padding is NaN /
    0). Per observation: tangent-point position, impact height (impact
    parameter - curvature - geoid), satellite, profile (record and
    profile_id), time offset; observation, H(x_b), H(x_a), O-B, O-A, the
    NBAM error before (`error_std`) and after RONBAMErrInflate
    (`error_std_inflated`, background), the background-dependent QC bits,
    model layer, monitored flag, and use in the background / analysis loss.
    Every observation here passed read-time QC (src/gpsro_parquet.py)."""
    import gpsro_parquet
    meta = gpsro_traj['meta']
    n_obs, capacity = gpsro_traj['values'].shape
    dims = ('time', 'obs_slot')
    ds = xarray.Dataset(
        coords={
            'time': ('time', valid_times),
            'obs_slot': ('obs_slot', np.arange(capacity, dtype=np.int32)),
            'lead_time_hours': ('time', lead_hours),
        },
        attrs={
            'title': '4D-Var GPSRO bending-angle observation diagnostics',
            'window_start': str(exp['date']),
            'window_length_hours': int(exp['n_verif'] * exp['dt_verif']),
            'dt_obs_hours': int(exp['dt_obs']),
            'innovation_convention': 'observation_minus_model',
            'forward_operator': ('1D exponential-layer Abel integral on the model pressure levels (refractivity '
                                 f"constants {gpsro_traj['refractivity_constants']}, exponential extrapolation "
                                 f"{gpsro_traj['top_extrapolation_m']:g} m above the top); see src/gpsro_operator.py"),
            'quality_control_reference': (
                'GDASApp gnssro*.yaml.j2 (pccf, qfro, domain checks, ROobserror NBAM'
                + (', Background Check RONBAM' if gpsro_traj['bg_check'] else '')
                + (', RONBAMErrInflate' if gpsro_traj['error_inflation'] else '')
                + (f", error_scale {gpsro_traj['error_scale']:g}" if gpsro_traj['error_scale'] != 1. else '')
                + ') and UFO GnssroBndNBAM (model level check'
                + (f", super-refraction NBAM, sr_steps {gpsro_traj['sr_steps']}" if gpsro_traj['super_refraction']
                   else '') + ')'),
            'monitor_satellites': str(list(exp.get('gpsro_monitor_satellites', ()))),
            'history': 'Created by long_window_4dvar.py',
        },
    )
    valid = gpsro_traj['valid'].detach().cpu().numpy()
    for name, key, long_name, units in (
        ('lat', 'lat', 'tangent-point latitude', 'degrees_north'),
        ('lon', 'lon', 'tangent-point longitude', 'degrees_east'),
        ('impact_height', 'impact_height', 'impact height (impact parameter - earth local radius of curvature '
                                           '- geoid undulation)', 'm'),
        ('geoid_undulation', 'geoid', 'geoid undulation', 'm'),
    ):
        values = gpsro_traj[key].detach().cpu().numpy().astype(np.float32)
        ds[name] = (dims, np.where(valid, values, np.nan))
        ds[name].attrs.update({'long_name': long_name, 'units': units})
    ds['satellite_id'] = (dims, np.where(valid, gpsro_traj['satellite_id'].detach().cpu().numpy(), -1).astype(np.int32))
    ds['satellite_id'].attrs.update({'long_name': 'BUFR satellite identifier'})
    ds['record'] = (dims, np.where(valid, gpsro_traj['record'].detach().cpu().numpy(), -1).astype(np.int32))
    ds['record'].attrs.update({'long_name': 'profile index within the time slot'})
    ds['profile_id'] = (dims, np.where(valid, meta['profile_id'], '').astype(str))
    ds['profile_id'].attrs.update({'long_name': 'archive profile identifier'})
    ds['time_offset_hours'] = (dims, np.where(valid, meta['time_offset_hours'], np.nan).astype(np.float32))
    ds['time_offset_hours'].attrs.update({'long_name': 'profile time minus slot time', 'units': 'h'})
    ds['monitored'] = (dims, (valid & gpsro_traj['monitor'].detach().cpu().numpy()).astype(np.int8))
    ds['monitored'].attrs.update({'long_name': 'monitored satellite: simulated, no Jo weight'})

    observation = gpsro_traj['values'].detach().cpu().numpy().astype(np.float32)
    error = gpsro_traj['error'].detach().cpu().numpy().astype(np.float32)
    background_hx = background['model_equivalent'].astype(np.float32)
    analysis_hx = analysis['model_equivalent'].astype(np.float32)
    for name, values, long_name in (
        ('bending_angle_observation', observation, 'observed bending angle'),
        ('bending_angle_background', background_hx, 'background model equivalent H(x_b)'),
        ('bending_angle_analysis', analysis_hx, 'analysis model equivalent H(x_a)'),
        ('bending_angle_omb', observation - background_hx, 'observation minus background'),
        ('bending_angle_oma', observation - analysis_hx, 'observation minus analysis'),
        ('bending_angle_error_std', error, 'observation-error standard deviation (ROobserror NBAM)'),
        ('bending_angle_error_std_inflated', background['effective_error'].astype(np.float32),
         'observation-error standard deviation after RONBAMErrInflate and error_scale, at the background'),
    ):
        ds[name] = (dims, np.where(valid, values, np.nan))
        ds[name].attrs.update({'long_name': long_name, 'units': 'rad'})
    flag = {'flag_values': np.array([0, 1], dtype=np.int8), 'flag_meanings': 'not_used used'}
    for name, values, long_name in (
        ('bending_angle_used', background['assimilated'], 'observation used in the background loss'),
        ('bending_angle_analysis_used', analysis['assimilated'], 'observation used when reevaluated at the analysis'),
        ('bending_angle_qc_pass', background['used'], 'observation passing every check at the background '
                                                      '(includes monitored satellites)'),
    ):
        ds[name] = (dims, (valid & values.astype(bool)).astype(np.int8))
        ds[name].attrs.update({'long_name': long_name, **flag})
    for name, values, long_name in (
        ('bending_angle_qc_flag', background['qc_flag'], 'background-dependent quality-control bit mask'),
        ('bending_angle_analysis_qc_flag', analysis['qc_flag'], 'quality-control bit mask reevaluated at the '
                                                                'analysis'),
    ):
        ds[name] = (dims, np.where(valid, values, 0).astype(np.int16))
        ds[name].attrs.update({'long_name': long_name, 'flag_masks': gpsro_parquet.QC_FLAG_MASKS,
                               'flag_meanings': gpsro_parquet.QC_FLAG_MEANINGS})
    ds['model_layer'] = (dims, np.where(valid, background['layer'], 0).astype(np.int16))
    ds['model_layer'].attrs.update({'long_name': 'model layer of the impact parameter at the background (NBAM '
                                                 'modelLayerIndex, 1 = lowest, on the operator levels bottom-up)'})
    encoding = {name: {'zlib': True, 'complevel': 2} for name in ds.data_vars
                if ds[name].dtype != object and name != 'profile_id'}
    ds.to_netcdf(ofile, encoding=encoding)
    logger.info('saved gpsro diagnostics: ' + ofile)
    return ofile


def save_xr_trajectory(model, model_trajectory, olevels, ofile, save=True, start_date=None):
    """Save a (time, ...) dict-of-arrays trajectory (from compute_ps_observation_hx)
    to netCDF on the model's flat unstructured "values" grid -- lat/lon are
    1D coordinate arrays over that dimension (a row-major flatten of FCN3's
    native 721x1440 grid, or AIFS's native irregular N320 point ordering),
    not separate lon/lat dimensions.

    `start_date`: the 'time' dim has no coordinate values of its own (just an
    index) -- if given, recorded as a dataset attribute so a caller can tell
    what real date `time=0` corresponds to (needed when the trajectory
    doesn't start at the nominal window-start date
    -- see save_trajectory_diagnostics).
    """
    ds_new = xarray.Dataset(
        coords={
            'values': np.arange(model.n_points),
            'latitude': ('values', model.lats),
            'longitude': ('values', model.lons),
        },
        attrs={'trajectory_start_date': start_date} if start_date is not None else {},
    )
    for base, levels in model._levels_by_base.items():
        if base not in model_trajectory:
            continue
        all_levels = np.array([lev for lev, _ in levels])
        sel = [i for i, lev in enumerate(all_levels) if olevels == 'all' or lev in olevels]
        if not sel:
            continue
        ds_new[base] = (['time', 'level_' + base, 'values'], model_trajectory[base][:, sel, :])
        ds_new = ds_new.assign_coords({'level_' + base: all_levels[sel]})
    for name in model._single_by_base:
        if name in model_trajectory:
            ds_new[name] = (['time', 'values'], model_trajectory[name])
    if save:
        print('saving to: ', ofile)
        ds_new.to_netcdf(ofile)
    return ds_new


def save_inputs_pkl(exp, input_encoded, analysis_state, lsave):
    ofile_base = exp['path_output'] + exp['date'] + '_{}_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it'
    with open(ofile_base.format('control_inputs') + '.pkl', 'wb') as f:
        pickle.dump(input_encoded, f)
    with open(ofile_base.format('optimal_inputs') + '.pkl', 'wb') as f:
        pickle.dump(analysis_state, f)
    ofile = exp['path_output'] + exp['date'] + '_loss_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(exp['max_epoch']) + 'it.txt'
    with open(ofile, 'w') as f:
        for L in lsave:
            f.write(f"{L}\n")
    return


def save_inputs_nc(exp, model, input_encoded, analysis_state, logger):
    max_epoch = exp['max_epoch']

    def _state_to_dict(model_state):
        decoded = model.decode_state(model_state)
        return {k: v.detach().cpu().numpy() for k, v in decoded.items()}

    ds_control = _save_xr_state(model, _state_to_dict(input_encoded), date=str(input_encoded.date))
    ofile = exp['path_output'] + exp['date'] + '_control_inputs_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(max_epoch) + 'it.nc'
    ds_control.to_netcdf(ofile)

    # analysis_state.date may differ from input_encoded.date
    # recorded as an attribute
    # since this is a single-time snapshot with no 'time' dim of its own.
    ds_optimal = _save_xr_state(model, _state_to_dict(analysis_state), date=str(analysis_state.date))
    ofile = exp['path_output'] + exp['date'] + '_optimal_inputs_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(max_epoch) + 'it.nc'
    ds_optimal.to_netcdf(ofile)
    return


def _save_xr_state(model, decoded, date=None):
    ds = xarray.Dataset(
        coords={
            'values': np.arange(model.n_points),
            'latitude': ('values', model.lats),
            'longitude': ('values', model.lons),
        },
        attrs={'valid_date': date} if date is not None else {},
    )
    for base, levels in model._levels_by_base.items():
        if base not in decoded:
            continue
        all_levels = np.array([lev for lev, _ in levels])
        ds[base] = (['level_' + base, 'values'], decoded[base])
        ds = ds.assign_coords({'level_' + base: all_levels})
    for name in model._single_by_base:
        if name in decoded:
            ds[name] = (['values'], decoded[name])
    return ds


def make_forecasts(exp, model, input_encoded, analysis_state, save_levs, logger):
    """Long forecast from the analysis (`exp.dt_forecast`, `exp.n_forecast`).
    Under weak constraint (`exp['wc_state']`) it takes the model-error
    corrections on their window steps, so inside the window it is the
    trajectory the cost saw, and runs free after the last correction."""
    max_epoch = exp['max_epoch']
    dt_forecast = exp['dt_forecast']
    steps_per_output = int(round(dt_forecast / (model.timestep.total_seconds() / 3600)))
    step_start = int(round((analysis_state.date - input_encoded.date) / model.timestep))   # the analysis' window step
    logger.info('optimal forecast...')
    outputs = {}
    state = analysis_state
    with torch.no_grad():
        for n in range(exp['n_forecast']):
            state = advance_with_corrections(model, state, step_start + n * steps_per_output, steps_per_output,
                                             exp.get('wc_state'))
            decoded = model.decode_state(state)
            for k, v in decoded.items():
                outputs.setdefault(k, []).append(v.detach().cpu().numpy())
    outputs = {k: np.stack(v, axis=0) for k, v in outputs.items()}
    logger.info('...forecasts complete')
    ofile = exp['path_output'] + exp['date'] + '_optimal_longforecast_' + exp['window_name'] + 'h' + exp['suffix'] + '_' + str(max_epoch) + 'it.nc'
    # First output is `steps_per_output` (dt_forecast hours) past
    # analysis_state.date, which may itself already be shifted from
    # input_encoded.date  -- record it rather than
    # assume the window-start date.
    first_output_date = analysis_state.date + steps_per_output * model.timestep
    _ = save_xr_trajectory(model, outputs, save_levs, ofile, start_date=str(first_output_date))
    return
