"""Per-tail variational bias correction (VarBC) for aircraft temperature.

Switched by `observations.aircraft.bias_correction.enabled` (default off;
with it off nothing here is called and the solver is unchanged). Follows
JEDI UFO's VarBC as GDASApp configures it for aircraft
(`parm/jcb-gdas/observations/atmosphere/aircraft.yaml.j2`; UFO
`ObsBias.cc`, `ObsBiasCovariance.cc`):

  bias = sum_k beta_k[tail] * p_k,   innovation = O - bias - H(x)

per record (`bc by record: true`, records = `stationIdentification`, i.e.
the PREPBUFR SID), predictors p = [1, r, r^2] of the instantaneous
altitude rate r in m/s (`obsMetadataPredictor` on
`instantaneousAltitudeRate`, orders 1 and 2; uncapped; a missing rate, as
on single-level 3xx reports, contributes nothing, i.e. r = 0). The
coefficients are extra control variables of the minimization
(`compute_optimal`) with a diagonal prior around the previous cycle's
values:

  J_beta = sum over updated tails and predictors (beta - beta_prior)^2 / (f V)

with f = `hessian_factor` (below; 1 = plain UFO).

The prior variance V is UFO's `ObsBiasCovariance`, per tail and predictor:
  - carried: the previous analysis variance A and obs count n of the tail;
    a tail not in the state starts at A = new_record_variance (default
    largest_analysis_variance), n = 0;
  - n > minimal_required_obs_number: V = inflation_ratio * A + smallest;
    otherwise A = inflation_ratio_small * A + smallest and V = A;
    then V <= largest variance and A <= largest_analysis_variance;
  - this window: a tail with n <= minimal_required_obs_number usable t obs
    is frozen (UFO sets V to the smallest variance) and keeps A; otherwise
    A = 1 / (1/V + H), H = sum of p_k^2 / error^2 over its usable t obs
    (the diagonal of H^T R^-1 H), or largest_analysis_variance if H = 0.
  - H uses the t errors as the reader gives them, with every inflation
    (observations.aircraft.error_inflation, incl. GDASApp's x1.5 where
    r >= 30 m/s, `t_climb` -- applied VarBC on or off, as in GDASApp).

Coefficients and variances are kept in UFO's raw units (K, K/(m/s),
K/(m/s)^2). Internally the optimizer works on beta scaled by rate_scale_ms
(r / 10 m/s), which only rescales the control (the bias and J_beta are
unchanged) so that one AdamW step size fits all three coefficients.

Deliberate differences from UFO (each documented in
docs/integrate_multiple_parquetobs.md):
  - the obs count n is this window's count. UFO's by-record
    `ObsBiasCovariance::linearize` adds this cycle's count to the count read
    from the previous file without resetting it, so its n is cumulative over
    cycles (and outer loops); here a tail needs > minimal_required_obs_number
    obs in this window to be updated;
  - n and H use the read-time-usable obs (`mask_t`) and their errors, not
    the post-background-check set (UFO's EffectiveQC/EffectiveError);
  - H is multiplied by `hessian_factor`, by default the overlap
    correction 1 / (windows each ob is in) from `overlap_hessian_factor`
    (e.g. 6 h cycle / 120 h window = 0.05), resolved by load_config. This
    solver's windows overlap, so A from one window and the next window's
    data are mostly the same obs; plain UFO (factor 1) would count each ob
    ~20 times. Set `hessian_factor: 1` for plain UFO. J_beta is divided
    by f to match (`prior_penalty`): the minimization's precision for
    beta, 1/(f V) + H, is then the bookkeeping's 1/V + f H divided by f,
    so beta is fitted with the weight the carried variance assumes
    (same minimizer);
  - with observations.aircraft.density_control on t, each ob's term in H
    carries its Jo weight min(1, cap/n), as Jo does (`refresh_window`'s
    `weight_t`).

The coefficient state is a plain dict {tail: {'coef': [...],
'analysis_variance': [...], 'n_obs': int, 'n_updates': int,
'last_update': str}} carried in memory between cycles and written each
cycle as `<date>_aircraft_bias_<window>h<suffix>_<n>it.json`.
"""

import json
import os

import numpy as np

PREDICTORS = ('constant', 'rate', 'rate2')
# power of the rate in each predictor (for rescaling by rate_scale_ms)
_RATE_POWER = {'constant': 0, 'rate': 1, 'rate2': 2}
STATE_FORMAT = 'ufo-varbc-1'

DEFAULTS = {
    'enabled': False,
    'predictors': list(PREDICTORS),
    # UFO `obs bias.covariance` (GDASApp aircraft values)
    'minimal_required_obs_number': 20,
    'variance_range': [1.0e-6, 10.0],
    'largest_analysis_variance': 1.0e4,
    'new_record_variance': None,      # None: largest_analysis_variance (UFO)
    'inflation_ratio': 1.1,
    'inflation_ratio_small': 2.0,     # UFO "ratio for small dataset"
    # not in UFO: None = the overlap correction (overlap_hessian_factor)
    'hessian_factor': None,
    'rate_scale_ms': 10.0,
    'learn_rate': 0.01,
    'init_file': None,
}


def _positive(out, name, minimum=0.0, strict=True):
    value = out[name]
    ok = not isinstance(value, bool) and isinstance(value, (int, float, np.number)) and np.isfinite(value)
    ok = ok and (value > minimum if strict else value >= minimum)
    if not ok:
        bound = f"> {minimum:g}" if strict else f">= {minimum:g}"
        raise ValueError(f"observations.aircraft.bias_correction.{name} must be a number {bound}, got {value!r}")
    out[name] = float(value)


def validate_config(cfg):
    """Normalize `observations.aircraft.bias_correction` (None or a dict)
    into a full settings dict; raises ValueError on bad input."""
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(f"observations.aircraft.bias_correction must be a dict, got {cfg!r}")
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"observations.aircraft.bias_correction has unknown keys {sorted(unknown)}")
    out = {**DEFAULTS, **cfg}
    out['enabled'] = bool(out['enabled'])
    predictors = list(out['predictors'])
    if not predictors or len(set(predictors)) != len(predictors) or set(predictors) - set(PREDICTORS):
        raise ValueError(
            f"observations.aircraft.bias_correction.predictors must be a non-empty, duplicate-free "
            f"subset of {list(PREDICTORS)}, got {out['predictors']!r}")
    out['predictors'] = [p for p in PREDICTORS if p in predictors]  # canonical order
    for name in ('largest_analysis_variance', 'rate_scale_ms', 'learn_rate'):
        _positive(out, name)
    if out['hessian_factor'] is not None:
        _positive(out, 'hessian_factor')
    for name in ('inflation_ratio', 'inflation_ratio_small'):
        _positive(out, name, 1.0, strict=False)
    if out['new_record_variance'] is None:
        out['new_record_variance'] = out['largest_analysis_variance']
    _positive(out, 'new_record_variance')
    vr = out['variance_range']
    if (not isinstance(vr, (list, tuple)) or len(vr) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in vr)
            or not 0 < vr[0] < vr[1]):
        raise ValueError(f"observations.aircraft.bias_correction.variance_range must be [smallest, largest] "
                         f"with 0 < smallest < largest, got {vr!r}")
    out['variance_range'] = [float(vr[0]), float(vr[1])]
    n_min = out['minimal_required_obs_number']
    if isinstance(n_min, bool) or not (isinstance(n_min, (int, np.integer)) and n_min >= 0):
        raise ValueError(f"observations.aircraft.bias_correction.minimal_required_obs_number must be an "
                         f"integer >= 0, got {n_min!r}")
    out['minimal_required_obs_number'] = int(n_min)
    return out


def overlap_hessian_factor(window_hours, dt_init_hours, cycling):
    """1 / (number of windows an ob falls in): with cycling, every window
    of `window_hours` (one entry per window run each cycle) is run every
    `dt_init_hours`, so an ob is in sum(L / dt_init) windows; without
    cycling, in at most one per window. Capped at 1 (no overlap)."""
    window_hours = [float(h) for h in window_hours]
    if not window_hours or any(not (np.isfinite(h) and h > 0) for h in window_hours):
        raise ValueError(f"window lengths must be positive, got {window_hours!r}")
    if cycling:
        if not (np.isfinite(dt_init_hours) and dt_init_hours > 0):
            raise ValueError(f"dt_init must be positive, got {dt_init_hours!r}")
        n_windows = sum(h / float(dt_init_hours) for h in window_hours)
    else:
        n_windows = float(len(window_hours))
    return min(1.0, 1.0 / n_windows)


def tail_keys(station_id):
    """UFO's record key: the station ID (PREPBUFR SID) with surrounding
    whitespace removed; '' (no tail, not corrected) where missing/empty."""
    station_id = np.asarray(station_id, dtype=object)
    out = np.empty(station_id.shape, dtype=object)
    for i, sid in enumerate(station_id.ravel()):
        out.flat[i] = sid.strip() if isinstance(sid, str) else ''
    return out


def rate_scales(cfg):
    """(n_pred,) factors s^k: beta_scaled = beta_raw * s^k, p_scaled =
    p_raw / s^k, variance_scaled = variance_raw * s^(2k)."""
    s = cfg['rate_scale_ms']
    return np.array([s ** _RATE_POWER[p] for p in cfg['predictors']], dtype=np.float64)


def predictors(rate, cfg):
    """(..., n_pred) raw predictor values [1, r, r^2] (r in m/s, uncapped;
    missing/NaN rate -> 0, as UFO skips a missing predictor's term)."""
    r = np.where(np.isfinite(rate), np.asarray(rate, dtype=np.float64), 0.0)
    columns = {'constant': np.ones_like(r), 'rate': r, 'rate2': r * r}
    return np.stack([columns[p] for p in cfg['predictors']], axis=-1)


def empty_state():
    return {}


def load_state(path, cfg):
    """Read a coefficient file written by `save_state`. Raises if its format
    or predictor set differs from `cfg`."""
    with open(path) as f:
        data = json.load(f)
    if data.get('format') != STATE_FORMAT:
        raise ValueError(f"{path}: not a {STATE_FORMAT} aircraft bias file (format {data.get('format')!r})")
    if list(data.get('predictors', [])) != list(cfg['predictors']):
        raise ValueError(f"{path}: predictors {data.get('predictors')} differ from the configured {cfg['predictors']}")
    return {tail: dict(entry) for tail, entry in data['tails'].items()}


def save_state(path, state, cfg, date):
    data = {
        'format': STATE_FORMAT,
        'date': str(date),
        'predictors': list(cfg['predictors']),
        'units': 'K, K/(m/s), K/(m/s)^2 (rate in m/s, as UFO)',
        'n_tails': len(state),
        'tails': {tail: state[tail] for tail in sorted(state)},
    }
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def initial_state(cfg, restart_file=None, logger=None):
    """Coefficients for the first cycle of a run: on a restart the previous
    run's file, which must exist (as the weak-constraint corrections file
    must, `load_wc_state`): a missing one would silently restart the bias
    from scratch; else `init_file`; else none (cold start)."""
    for path, what in ((restart_file, 'restart'), (cfg.get('init_file'), 'init_file')):
        if not path:
            continue
        if not os.path.exists(path):
            if what == 'restart':
                raise FileNotFoundError(
                    f'aircraft bias correction restart: no coefficients file {path} (the restart date\'s '
                    '<date>_aircraft_bias_<ic_suffix>.json in rpath)')
            raise FileNotFoundError(f"observations.aircraft.bias_correction.init_file {path} not found")
        state = load_state(path, cfg)
        if logger is not None:
            logger.info(f'aircraft bias correction: {len(state)} tails from {what} {path}')
        return state
    if logger is not None:
        logger.info('aircraft bias correction: cold start (zero coefficients)')
    return empty_state()


def prior_variances(state, tails, cfg):
    """UFO's prior (`ObsBiasCovariance` constructor) for `tails`: returns
    (V, A), both (n_tail, n_pred) in raw units -- V the prior variance of
    this window, A the carried analysis variance after the small-dataset
    inflation (what a tail that is not updated this window keeps)."""
    n_pred = len(cfg['predictors'])
    smallest, largest = cfg['variance_range']
    V = np.empty((len(tails), n_pred))
    A = np.empty((len(tails), n_pred))
    for i, t in enumerate(tails):
        entry = state.get(t)
        if entry is None:
            a, n_prev = np.full(n_pred, cfg['new_record_variance']), 0
        else:
            a, n_prev = np.asarray(entry['analysis_variance'], dtype=np.float64), int(entry.get('n_obs', 0))
        if n_prev <= cfg['minimal_required_obs_number']:
            a = cfg['inflation_ratio_small'] * a + smallest
            v = a.copy()
        else:
            v = cfg['inflation_ratio'] * a + smallest
        V[i] = np.minimum(v, largest)
        A[i] = np.minimum(a, cfg['largest_analysis_variance'])
    return V, A


def build_window(state, cfg, tail, rate, usable_t, error_t):
    """Per-window tables, all numpy. Inputs are (n_slots, capacity) arrays:
    `tail` (object, '' = none), `rate` (m/s, NaN = missing), `usable_t`
    (read-time-usable t points) and `error_t` (the t ob errors, with every
    inflation already applied by the reader).

    Returns a dict:
      'tails' (list of str); 'tail_idx' (n_slots, capacity) int, -1 where not
      corrected; 'predictors' (n_slots, capacity, n_pred) raw;
      'n_obs' (n_tail,) usable t obs this window; 'update' (n_tail,) bool;
      'beta_prior', 'prior_variance', 'carried_variance', 'analysis_variance'
      (n_tail, n_pred) raw units; 'hessian' (n_tail, n_pred)."""
    tail = np.asarray(tail, dtype=object)
    usable_t = np.asarray(usable_t, dtype=bool)
    has_id = tail != ''
    tails = sorted(set(tail[has_id & usable_t].tolist()))
    index = {t: i for i, t in enumerate(tails)}
    tail_idx = np.full(tail.shape, -1, dtype=np.int64)
    for pos in zip(*np.nonzero(has_id)):
        tail_idx[pos] = index.get(tail[pos], -1)
    pred = predictors(rate, cfg)
    n_pred = pred.shape[-1]
    beta_prior = np.zeros((len(tails), n_pred))
    for t, i in index.items():
        entry = state.get(t)
        if entry is not None:
            beta_prior[i] = entry['coef']
    V, A_carried = prior_variances(state, tails, cfg)
    window = {
        'tails': tails,
        'tail_idx': tail_idx,
        'predictors': pred,
        'beta_prior': beta_prior,
        'prior_variance': V,
        'carried_variance': A_carried,
    }
    refresh_window(window, cfg, usable_t, error_t)
    return window


def refresh_window(window, cfg, usable_t, error_t, weight_t=None):
    """(Re)compute a window's `n_obs`, `hessian`, `update` and
    `analysis_variance` in place from the t obs usable NOW (`usable_t`) and
    their errors (`error_t`), keeping its tails, indices and priors.
    build_window calls it with the read-time usable obs; the solver calls it
    again after the first background pass, once the below-surface check
    has rejected and inflated obs (UFO's VarBC counts only the obs that
    pass the filters, with their final errors). A tail left with no usable
    obs gets n_obs 0: not updated, and `update_state` leaves its entry as
    it was, as for a tail absent from the window. `weight_t` (same shape,
    None = 1): each ob's Jo weight (observations.aircraft.density_control),
    applied to its term in H; n_obs still counts obs."""
    tail_idx = window['tail_idx']
    pred = window['predictors']
    usable_t = np.asarray(usable_t, dtype=bool)
    n_tail, n_pred = len(window['tails']), pred.shape[-1]
    used = (tail_idx >= 0) & usable_t
    n_obs = np.bincount(tail_idx[used], minlength=n_tail)
    err = np.asarray(error_t, dtype=np.float64)[used]
    w = 1.0 if weight_t is None else np.asarray(weight_t, dtype=np.float64)[used]
    hessian = np.zeros((n_tail, n_pred))
    np.add.at(hessian, tail_idx[used], pred[used] ** 2 * (w / err ** 2)[:, None])
    # None only where load_config did not resolve it (direct callers/tests)
    hessian *= 1.0 if cfg['hessian_factor'] is None else cfg['hessian_factor']
    V = window['prior_variance']
    update = n_obs > cfg['minimal_required_obs_number']
    A = window['carried_variance'].copy()
    with np.errstate(divide='ignore'):
        A_new = np.where(hessian > 0, 1.0 / (1.0 / V + hessian), cfg['largest_analysis_variance'])
    A[update] = A_new[update]
    window.update({'n_obs': n_obs, 'update': update, 'analysis_variance': A, 'hessian': hessian})
    return window


def prior_penalty(beta, beta_prior, prior_variance, update, hessian_factor):
    """J_beta = sum over updated tails and predictors (beta - beta_prior)^2 /
    (f V), f = `hessian_factor` (None = 1). Dividing by f gives the
    minimization the precision 1/(f V) + H, i.e. (1/V + f H) / f: the same
    minimizer as the bookkeeping's 1/V + f H (refresh_window), so each
    window's obs pull beta only as hard as the carried variance assumes.
    Arrays or tensors (any units, as long as V matches beta's)."""
    f = 1.0 if hessian_factor is None else float(hessian_factor)
    return ((beta - beta_prior) ** 2 / (f * prior_variance) * update).sum()


def update_state(state, window, beta, date):
    """New state after one window: every tail seen (n_obs > 0) takes its
    analysis variance and this window's n_obs; updated tails also take `beta`
    (n_tail, n_pred, raw units), the rest keep their coefficients."""
    out = {t: dict(entry) for t, entry in state.items()}
    for i, t in enumerate(window['tails']):
        if window['n_obs'][i] == 0:      # no usable obs left (refresh_window): not seen
            continue
        entry = out.get(t, {'coef': [0.0] * beta.shape[1], 'n_updates': 0, 'last_update': None})
        entry['n_obs'] = int(window['n_obs'][i])
        entry['analysis_variance'] = [float(v) for v in window['analysis_variance'][i]]
        if window['update'][i]:
            entry['coef'] = [float(c) for c in beta[i]]
            entry['n_updates'] = int(entry.get('n_updates', 0)) + 1
            entry['last_update'] = str(date)
        out[t] = entry
    return out


def summarize(window, beta, predictor_names):
    """One-line log summary of a window's coefficients (raw units): first
    predictor's mean/std over updated tails and its prior std range."""
    upd = window['update']
    if not upd.any():
        return f"{len(window['tails'])} tails, none updated (minimal_required_obs_number)"
    b = beta[upd]
    sd = np.sqrt(window['prior_variance'][upd, 0])
    return (f"{len(window['tails'])} tails, {int(upd.sum())} updated; {predictor_names[0]} coefficient "
            f"mean {b[:, 0].mean():+.3f}, std {b[:, 0].std():.3f}, max |{predictor_names[0]}| "
            f"{np.abs(b[:, 0]).max():.3f}; prior std median {np.median(sd):.3f} "
            f"[{sd.min():.3f}, {sd.max():.3f}]")
