"""Satellite winds (AMVs) in the 4D-Var: config, forward operator, checks
against the model, cost term and diagnostics (`observations.amv`). The reader
and every check that needs no model state are in amv_parquet.py.

Follows NOAA-EMC GDASApp's retrieval_amv_*.yaml.j2 (commit 865998ca) and the
UFO functions they name:
- H(x): u and v at the wind's position (the solver's 4-point horizontal
  weights) and pressure (log-linear, UFO VertInterp; as aircraft winds);
- resolved once per window, from the background surface pressure:
  ObsErrorFactorPressureCheck (error + 4 m/s per GFS level below the model
  surface) and the rejection of winds too close to the surface over non-water
  (NEAR_SURFACE_HPA);
- at the current state (or once, at the background, with `frozen_qc`; UFO:
  once per outer loop): SatWindsLNVDCheck <= 3, WindDirAngleDiff <= 50 deg
  (247) and WindsSPDBCheck, the gross check.
u and v are used or rejected together. (UFO tests the two components of the
gross check separately, but both tests are |V_o - V_b| > limit, except where
a component's O-B is exactly 0.)

A wind is one point; the slots hold flat arrays of their own length, not
padded ones: a 5-day window has ~12 million winds with GDASApp's thinning.
"""

import os

import numpy as np
import torch
import xarray

import amv_parquet

CONFIG_KEYS = ('path', 'thinning', 'time_tolerance_hours', 'error_std', 'exclude_obs_types',
               'exclude_satellite_ids', 'cgross', 'lnvd_obs_types', 'frozen_qc', 'save_obs')

# WindsSPDBCheck: reject where |V_o - V_b| > cgross * clamp(error, ERROR_MIN, max)
CGROSS = {t: 2.5 for t in amv_parquet.AMV_ERROR_STD}
CGROSS.update({243: 1.5, 253: 1.5, 254: 1.5, 245: 1.3, 246: 1.3})
_ERROR_MIN = 1.4
_ERROR_MAX = {242: 15., 243: 15., **{t: 20.1 for t in range(255, 261)}}   # others 20
# ... with cgross x 0.7 where the observed speed is below the model's, for
# these types and (exclusive) pressure ranges, hPa
_TIGHTER = {244: (0., np.inf), 257: (0., np.inf), 258: (0., np.inf), 259: (0., np.inf),
            245: (300., 400.), 246: (300., 400.), 253: (200., 400.), 254: (200., 400.)}
_TIGHTER_FACTOR = 0.7
LNVD_OBS_TYPES = (244, 257, 258, 259, 260)   # GSI also 247
_LNVD_MAX = 3.
_DIRECTION_OBS_TYPE, _DIRECTION_MAX_DEG, _DIRECTION_MIN_UV = 247, 50., 0.5
# over non-water, no winds within this of the background surface pressure
NEAR_SURFACE_HPA = {247: 110., 244: 200., 257: 200., 258: 200., 259: 200., 260: 200.}
_WATER_MAX_LAND = 0.01               # GDASApp: water_area_fraction > 0.99
# ObsErrorFactorPressureCheck; the level spacing as AIRCRAFT_BELOW_SURFACE
_BELOW_SURFACE = {'level_dlnp': 0.002553, 'max_depth_hpa': None}
_BELOW_SURFACE_INFLATION = 4.        # m/s per level

LAYER_EDGES_HPA = (0., 200., 300., 400., 500., 700., 850., 1100.)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def resolve_config(exp, observations):
    """Flatten `observations.amv` into `exp['amv_<key>']`, `amv_enabled`."""
    block = observations.get('amv', {}) or {}
    unknown = set(block) - set(CONFIG_KEYS) - {'enabled'}
    if unknown:
        raise ValueError(f"exp.observations.amv has unknown keys {sorted(unknown)}")
    exp['amv_enabled'] = bool(block.get('enabled', False))
    if exp['amv_enabled']:
        path = block.get('path')
        if not (isinstance(path, str) and path.strip()):
            raise ValueError(f"exp.observations.amv.path is required (the amv_parquet archive root), got {path!r}")
        for key in CONFIG_KEYS:
            if key in block:
                exp['amv_'+key] = block[key]


def validate_config(exp, backend, supported_backends):
    """load_config's checks (only called when AMVs are enabled); fills in
    the defaults."""
    name = 'observations.amv'
    if backend not in supported_backends:
        raise ValueError(f"{name}.enabled is only supported for model_backend in {supported_backends}, got {backend!r}")

    def number(x):
        return isinstance(x, (int, float, np.number)) and not isinstance(x, bool) and np.isfinite(x)

    def integers(key, default, allowed=None):
        value = exp.get('amv_'+key)
        value = default if value is None else value
        if not (isinstance(value, (list, tuple))
                and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in value)):
            raise ValueError(f"{name}.{key} must be a list of integers, got {value!r}")
        bad = [] if allowed is None else sorted(set(value) - set(allowed))
        if bad:
            raise ValueError(f"{name}.{key}: {bad} are not used AMV ObsTypes {sorted(allowed)}")
        exp['amv_'+key] = tuple(value)

    types = amv_parquet.AMV_ERROR_STD
    exp['amv_thinning'] = 'gdasapp' if exp.get('amv_thinning') is None else exp['amv_thinning']
    if exp['amv_thinning'] not in amv_parquet.THINNING_MODES:
        raise ValueError(f"{name}.thinning must be one of {amv_parquet.THINNING_MODES}, got {exp['amv_thinning']!r}")
    tolerance = exp.get('amv_time_tolerance_hours')
    if tolerance is not None and not (number(tolerance) and tolerance > 0):
        raise ValueError(f"{name}.time_tolerance_hours must be positive (or null: dt_obs / 2), got {tolerance!r}")
    exp['amv_error_std'] = amv_parquet.resolve_error_std(exp.get('amv_error_std'))
    integers('exclude_obs_types', (), types)
    integers('exclude_satellite_ids', ())
    integers('lnvd_obs_types', LNVD_OBS_TYPES, types)
    cgross = exp.get('amv_cgross') or {}
    if not isinstance(cgross, dict) or not all(t in types and number(c) and c > 0 for t, c in cgross.items()):
        raise ValueError(f"{name}.cgross must be a {{ObsType: positive number}} dict, got {cgross!r}")
    exp['amv_cgross'] = {**CGROSS, **cgross}
    for key in ('frozen_qc', 'save_obs'):
        value = exp.get('amv_'+key)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name}.{key} must be true or false, got {value!r}")
        exp['amv_'+key] = bool(value)


def log_config(exp, logger):
    if not exp.get('amv_enabled', False):
        logger.info('   amv_enabled: (off)')
        return
    logger.info(f"   amv_enabled: u, v from {exp['amv_path']}")
    logger.info(f"   amv thinning: {exp['amv_thinning']}, excluded ObsTypes {list(exp['amv_exclude_obs_types'])}, "
                f"satellites {list(exp['amv_exclude_satellite_ids'])}")
    logger.info(f"   amv checks: cgross {exp['amv_cgross']}, LNVD for {list(exp['amv_lnvd_obs_types'])}, "
                f"frozen_qc {exp['amv_frozen_qc']}; save_obs {exp['amv_save_obs']}")


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

_CYCLES = {}   # {options: {cycle: winds}} of the last window (overlapping windows share most cycles)


def get_amv(exp, model, logger, grid_interp, psobs_traj, model_state):
    """AMVs on psobs's obs-slot grid, or None unless `amv_enabled`.
    `model_state`: any state of the run, for the model's land fraction
    (`lsm`; without it, the archive's own land/sea flag is used).

    Returns {'slots': [per obs slot, a dict of (n,) tensors], 'data': the
    reader's arrays, 'has_surface_pressure', 'frozen_qc'}."""
    if not exp.get('amv_enabled', False):
        return None
    import long_window_4dvar_utils as utils
    levels = np.asarray(model.pressure_levels('u'), dtype=np.float64)
    if not np.array_equal(levels, np.asarray(model.pressure_levels('v'), dtype=np.float64)):
        raise ValueError('observations.amv needs u and v on the same pressure levels')
    device = model.device

    lsm = None
    if model.is_known_variable('lsm'):
        with torch.no_grad():
            lsm = model.decode_state(model_state, only=['lsm'])['lsm'].detach().cpu().reshape(-1)
        if not (float(lsm.min()) >= -0.01 and 0.5 < float(lsm.max()) <= 1.01):
            raise ValueError(f"observations.amv: the model's lsm is not a land fraction "
                             f"(range {float(lsm.min()):g} to {float(lsm.max()):g})")
    else:
        logger.warning("amv: this model has no lsm; land checks use the archive's land/sea flag, "
                       'which Himawari and most LEO-GEO winds lack')

    def land_fraction(lat, lon):
        idx, wts = grid_interp.weights(lon, lat, k=4)
        return grid_interp.interp(idx, wts.to(lsm.dtype), lsm).numpy()

    times, when = [], exp['date']
    for _ in range(len(psobs_traj['step_lo'])):
        times.append(when)
        when = utils.add_hours(when, exp['dt_obs'])
    options = (exp['amv_path'], exp['amv_thinning'], exp['amv_exclude_obs_types'], exp['amv_exclude_satellite_ids'],
               id(grid_interp) if lsm is not None else None)
    if options not in _CYCLES:
        _CYCLES.clear()
    data = amv_parquet.load_amv_parquet(
        exp['amv_path'], times, exp.get('amv_time_tolerance_hours') or exp['dt_obs'] / 2.,
        error_std=exp['amv_error_std'], thinning=exp['amv_thinning'],
        land_fraction=land_fraction if lsm is not None else None,
        exclude_satellite_ids=exp['amv_exclude_satellite_ids'], exclude_obs_types=exp['amv_exclude_obs_types'],
        cache=_CYCLES.setdefault(options, {}), logger=logger)

    slots = []
    for j in range(len(times)):
        idx, wts = grid_interp.weights(data['lon'][j], data['lat'][j], k=4, device=device)
        pressure = data['pressure'][j]
        level = utils._nearest_level_index(levels, pressure)
        neighbor, alpha = utils._vertical_interp_weights(levels, level, pressure)
        if lsm is not None:
            water = (grid_interp.interp(idx, wts, lsm.to(device)) < _WATER_MAX_LAND).cpu().numpy()
        else:
            water = ~np.isin(data['land_sea'][j], (0, 2))
        slots.append(make_slot(
            idx, wts, level, neighbor, alpha, data['values_u'][j], data['values_v'][j], data['error'][j], pressure,
            data['obs_type'][j], water, exp['amv_cgross'], exp['amv_lnvd_obs_types'], device))
    has_sp = model.is_known_variable('sp')
    if not has_sp:
        logger.warning('amv: this model has no surface pressure; the near-surface and below-surface checks are skipped')
    return {'slots': slots, 'data': data, 'has_surface_pressure': has_sp, 'frozen_qc': exp['amv_frozen_qc']}


def make_slot(idx, wts, level, neighbor, alpha, u, v, error, pressure, obs_type, water, cgross, lnvd_obs_types,
              device, dtype=torch.float32):
    """One slot's tensors, with every per-ObsType parameter per wind."""
    obs_type, pressure = np.asarray(obs_type), np.asarray(pressure, dtype=np.float64)

    def per_type(table, default):
        out = np.full(obs_type.shape, default, dtype=np.float64)
        for t, value in table.items():
            out[obs_type == t] = value
        return out

    low = per_type({t: r[0] for t, r in _TIGHTER.items()}, np.inf)
    high = per_type({t: r[1] for t, r in _TIGHTER.items()}, -np.inf)
    floats = {'alpha': alpha, 'u': u, 'v': v, 'error': error, 'pressure': pressure,
              'cgross': per_type(cgross, np.nan), 'error_max': per_type(_ERROR_MAX, 20.),
              'near_surface': np.where(water, np.nan, per_type(NEAR_SURFACE_HPA, np.nan))}
    slot = {k: torch.as_tensor(np.asarray(x), dtype=dtype, device=device) for k, x in floats.items()}
    slot.update({k: torch.as_tensor(np.asarray(x), device=device) for k, x in {
        'level': level, 'neighbor': neighbor, 'tighter': (pressure > low) & (pressure < high),
        'lnvd': np.isin(obs_type, lnvd_obs_types), 'direction': obs_type == _DIRECTION_OBS_TYPE,
        'mask': np.ones(obs_type.shape, bool)}.items()})
    slot['idx'], slot['wts'] = idx, wts.to(dtype)
    return slot


# ---------------------------------------------------------------------------
# operator, checks, cost
# ---------------------------------------------------------------------------

def _interpolate(field, slot):
    """(levels, points) field at the slot's winds: horizontal weights at the
    nearest level and at the next one toward the wind, log-linear between."""
    own = (field[slot['level'][:, None], slot['idx']] * slot['wts']).sum(-1)
    other = (field[slot['neighbor'][:, None], slot['idx']] * slot['wts']).sum(-1)
    return (1. - slot['alpha']) * own + slot['alpha'] * other


def resolve_surface(traj, j, decoded_lo, decoded_hi, alpha, grid_interp):
    """The two checks on the BACKGROUND surface pressure at slot `j`, folded
    into the slot's `mask` and `error` for the whole window."""
    import long_window_4dvar_utils as utils
    slot = traj['slots'][j]
    if not traj['has_surface_pressure'] or slot['u'].numel() == 0:
        return
    sp = decoded_lo['surface_pressure'] if alpha == 0. else (
        (1. - alpha) * decoded_lo['surface_pressure'] + alpha * decoded_hi['surface_pressure'])
    sp = grid_interp.interp(slot['idx'], slot['wts'], sp).to(torch.float64) / 100.
    finite = sp[torch.isfinite(sp)]
    if finite.numel() and not 300. < float(finite.median()) < 1200.:
        raise ValueError(f"observations.amv: background surface pressure median {float(finite.median()) * 100.:g} is "
                         'not in Pa (expected ~1e5)')
    pressure = slot['pressure'].to(torch.float64)
    depth, below, _ = utils._aircraft_below_surface_depth(pressure, sp, _BELOW_SURFACE)
    slot['error'] = slot['error'] + (_BELOW_SURFACE_INFLATION * below).to(slot['error'].dtype)
    slot['mask'] = slot['mask'] & ~(depth > -slot['near_surface'])     # NaN: not checked


def model_checks(slot, hu, hv):
    """LNVD, direction and gross checks of the slot's winds against model
    winds `hu`, `hv`: True where a wind passes."""
    u, v = slot['u'], slot['v']
    speed2 = u * u + v * v
    speed = torch.sqrt(speed2)
    departure = torch.sqrt((u - hu) ** 2 + (v - hv) ** 2)
    fast = speed2 > 1.01
    lnvd = departure / torch.where(fast, torch.log(torch.where(fast, speed, torch.ones_like(speed) * 3.)),
                                   torch.ones_like(speed))
    ok = ~(slot['lnvd'] & (lnvd > _LNVD_MAX))
    angle = torch.rad2deg(torch.abs(torch.atan2(-u, -v) - torch.atan2(-hu, -hv)))
    angle = torch.minimum(angle, 360. - angle)
    calm = (u.abs() < _DIRECTION_MIN_UV) & (v.abs() < _DIRECTION_MIN_UV)
    ok = ok & ~(slot['direction'] & ~calm & (angle > _DIRECTION_MAX_DEG))
    slower = slot['tighter'] & (speed < torch.sqrt(hu * hu + hv * hv))
    cgross = torch.where(slower, _TIGHTER_FACTOR * slot['cgross'], slot['cgross'])
    limit = cgross * torch.minimum(torch.clamp(slot['error'], min=_ERROR_MIN), slot['error_max'])
    return ok & (departure <= limit)


def hx_at_time(decoded, traj, j, frozen_qc=False, fill=0.):
    """(H(x) u, H(x) v, used) at slot `j`. Where the model wind is not finite
    the wind is not used and its H(x) is `fill` (finite for the cost, so that
    the gradient is)."""
    slot = traj['slots'][j]
    hu, hv = _interpolate(decoded['u'], slot), _interpolate(decoded['v'], slot)
    finite = torch.isfinite(hu) & torch.isfinite(hv)
    hu, hv = (torch.where(finite, h, torch.zeros_like(h)) for h in (hu, hv))
    used = slot['mask'] & finite & torch.isfinite(slot['error']) & (slot['error'] > 0)
    if frozen_qc:
        used = used & traj['bg_used'][j]
    else:
        used = used & model_checks(slot, hu.detach(), hv.detach())
    if fill != 0.:
        hu, hv = (torch.where(finite, h, torch.full_like(h, fill)) for h in (hu, hv))
    return hu, hv, used


def cost_at_time(decoded, traj, j, log_prefix=None):
    """Sum of ((u_o - u)^2 + (v_o - v)^2) / error^2 over the used winds."""
    slot = traj['slots'][j]
    hu, hv, used = hx_at_time(decoded, traj, j, frozen_qc='bg_used' in traj)
    weight = torch.where(used, 1. / slot['error'] ** 2, torch.zeros_like(slot['error']))
    Jt = (weight * ((slot['u'] - hu) ** 2 + (slot['v'] - hv) ** 2)).sum()
    if log_prefix is not None:
        print(f"{log_prefix}: amv J {Jt.item()}, {int(used.sum())} winds used (out of {used.numel()})")
    return Jt


def record(traj, trajectory, j, decoded):
    """Append slot `j`'s H(x) and use to compute_ps_observation_hx's output,
    a list with one entry per obs slot (None: not evaluated). H(x) is NaN
    where the model wind is not finite."""
    trajectory[j] = tuple(x.detach().cpu().numpy() for x in hx_at_time(decoded, traj, j, fill=float('nan')))


def install_background(traj, background, device):
    """After the first background pass: keep its H(x) for the diagnostics
    and, with frozen_qc, its verdicts for the whole minimization."""
    traj['background_hx'] = background
    if traj['frozen_qc']:
        traj['bg_used'] = [torch.as_tensor(b[2], device=device) for b in background]


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def _statistics(traj, background, analysis):
    """Sums per (slot, ObsType, layer) for the winds used at the background
    (O-A: those with a finite H(x) at the analysis)."""
    types = np.asarray(sorted(amv_parquet.AMV_ERROR_STD))
    n_layers = len(LAYER_EDGES_HPA) - 1
    shape = (len(traj['slots']), types.size, n_layers)
    names = ['n_read', 'n_used', 'n_analysis', 'n_analysis_used'] + [
        f'{d}_{s}' for d in ('omb', 'oma') for s in ('u', 'v', 'speed', 'vector2', 'jo')]
    sums = {k: np.zeros(shape) for k in names}
    data = traj['data']
    for j, slot in enumerate(traj['slots']):
        cell = (np.searchsorted(types, data['obs_type'][j]) * n_layers
                + np.clip(np.digitize(data['pressure'][j], LAYER_EDGES_HPA) - 1, 0, n_layers - 1))

        def add(name, rows, values=None):
            sums[name][j] += np.bincount(cell[rows], None if values is None else values[rows].astype(np.float64),
                                         minlength=types.size * n_layers).reshape(shape[1:])

        u, v = data['values_u'][j], data['values_v'][j]
        error = slot['error'].cpu().numpy()
        used = background[j][2]
        add('n_read', np.ones(u.shape, bool))
        add('n_used', used)
        for kind, hx in (('omb', background[j]), ('oma', analysis[j])):
            if hx is None:
                continue
            rows = used & np.isfinite(hx[0]) & np.isfinite(hx[1])
            if kind == 'oma':
                add('n_analysis', rows)
                add('n_analysis_used', hx[2])
            du, dv = u - hx[0], v - hx[1]
            for name, values in (('u', du), ('v', dv), ('speed', np.hypot(u, v) - np.hypot(hx[0], hx[1])),
                                 ('vector2', du ** 2 + dv ** 2), ('jo', (du ** 2 + dv ** 2) / error ** 2)):
                add(f'{kind}_{name}', rows, values)
    return types, sums


def save_diagnostics(exp, traj, background, analysis, valid_times, lead_hours, ofile, logger):
    """`ofile`: O-B / O-A statistics per (time, ObsType, pressure layer).
    With `observations.amv.save_obs` also `<ofile>` with `_diagnostics_` ->
    `_obs_`: every wind that passed the read-time checks, one flat `obs`
    dimension (large: ~12 million winds per 5-day window)."""
    types, sums = _statistics(traj, background, analysis)
    if logger is not None:
        def ratio(a, b):
            return a / b if b else float('nan')
        for i, t in enumerate(types):
            s = {k: x[:, i].sum() for k, x in sums.items()}
            if s['n_read']:
                logger.info(
                    f"amv {t}: {int(s['n_used'])} of {int(s['n_read'])} winds used; O-B speed bias "
                    f"{ratio(s['omb_speed'], s['n_used']):.2f}, vector rms "
                    f"{ratio(s['omb_vector2'], s['n_used']) ** 0.5:.2f} m/s, Jo/n {ratio(s['omb_jo'], 2 * s['n_used']):.2f}"
                    f"; O-A {ratio(s['oma_speed'], s['n_analysis']):.2f}, "
                    f"{ratio(s['oma_vector2'], s['n_analysis']) ** 0.5:.2f}, "
                    f"{ratio(s['oma_jo'], 2 * s['n_analysis']):.2f}")
    attrs = {
        'title': '4D-Var satellite wind (AMV) observation diagnostics',
        'window_start': str(exp['date']), 'window_length_hours': int(exp['n_verif'] * exp['dt_verif']),
        'dt_obs_hours': int(exp['dt_obs']), 'innovation_convention': 'observation_minus_model',
        'thinning': str(exp['amv_thinning']), 'frozen_qc': int(exp['amv_frozen_qc']),
        'quality_control_reference': 'GDASApp retrieval_amv_*.yaml.j2 (see src/amv_obs.py, src/amv_parquet.py)',
        'history': 'Created by long_window_4dvar.py',
    }
    dims = ('time', 'obs_type', 'layer')
    ds = xarray.Dataset(coords={
        'time': ('time', valid_times), 'lead_time_hours': ('time', lead_hours), 'obs_type': ('obs_type', types),
        'layer_top_hpa': ('layer', np.asarray(LAYER_EDGES_HPA[:-1])),
        'layer_bottom_hpa': ('layer', np.asarray(LAYER_EDGES_HPA[1:]))}, attrs=attrs)
    for name, long_name in (('n_read', 'winds passing the read-time checks and thinning'),
                            ('n_used', 'winds used in the background loss'),
                            ('n_analysis_used', 'winds used when reevaluated at the analysis')):
        ds[name] = (dims, sums[name].astype(np.int32), {'long_name': long_name})
    for kind, count, what in (('omb', 'n_used', 'observation minus background'),
                              ('oma', 'n_analysis', 'observation minus analysis')):
        n = np.where(sums[count] > 0, sums[count], np.nan)
        for s, long_name in (('u', 'mean u'), ('v', 'mean v'), ('speed', 'mean wind speed')):
            ds[f'{kind}_{s}_mean'] = (dims, (sums[f'{kind}_{s}'] / n).astype(np.float32),
                                      {'long_name': f'{long_name}, {what}, winds used at the background',
                                       'units': 'm s-1'})
        ds[f'{kind}_vector_rms'] = (dims, np.sqrt(sums[f'{kind}_vector2'] / n).astype(np.float32),
                                    {'long_name': f'rms vector {what}, winds used at the background',
                                     'units': 'm s-1'})
        ds[f'{kind}_jo'] = (dims, np.where(sums[count] > 0, sums[f'{kind}_jo'], np.nan),
                            {'long_name': f'sum of squared normalized {what} (u and v), winds used at the background'})
    ds.to_netcdf(ofile)
    logger.info('saved amv diagnostics: ' + ofile)
    if exp['amv_save_obs']:
        folder, name = os.path.split(ofile)
        _save_obs(traj, background, analysis, valid_times, attrs,
                  os.path.join(folder, name.replace('_amv_diagnostics_', '_amv_obs_', 1)), logger)


def _save_obs(traj, background, analysis, valid_times, attrs, ofile, logger):
    data, n = traj['data'], [x.size for x in traj['data']['lat']]

    def column(trajectory, k, fill, dtype):
        return np.concatenate([np.full(n[j], fill, dtype) if hx is None else hx[k].astype(dtype)
                               for j, hx in enumerate(trajectory)])

    ds = xarray.Dataset(coords={'time': ('time', valid_times)}, attrs=attrs)
    ds['slot'] = ('obs', np.repeat(np.arange(len(n), dtype=np.int16), n), {'long_name': 'index into time'})
    for name, units in (('lat', 'degrees_north'), ('lon', 'degrees_east'), ('pressure', 'hPa'),
                        ('values_u', 'm s-1'), ('values_v', 'm s-1'), ('obs_type', ''), ('satellite_id', ''),
                        ('time_offset_hours', 'h'), ('quality_indicator', 'percent')):
        ds[name.replace('values_', '') + ('_observation' if name.startswith('values_') else '')] = (
            'obs', np.concatenate(data[name]), {'units': units} if units else {})
    ds['error_std'] = ('obs', np.concatenate([s['error'].cpu().numpy() for s in traj['slots']]).astype(np.float32),
                       {'units': 'm s-1', 'long_name': 'observation error, with the below-surface inflation'})
    for name, trajectory in (('background', background), ('analysis', analysis)):
        ds['u_'+name] = ('obs', column(trajectory, 0, np.nan, np.float32), {'units': 'm s-1'})
        ds['v_'+name] = ('obs', column(trajectory, 1, np.nan, np.float32), {'units': 'm s-1'})
        ds['used' if name == 'background' else 'analysis_used'] = ('obs', column(trajectory, 2, 0, np.int8))
    ds.to_netcdf(ofile, encoding={k: {'zlib': True, 'complevel': 1} for k in ds.data_vars})
    logger.info('saved amv winds: ' + ofile)
