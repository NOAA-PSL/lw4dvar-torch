"""Satellite radiances (ATMS, AMSU-A, IASI) through radianced's two-head
decoders: obs reader, forward operator with QC, observation-error model,
cost term and diagnostics file. See docs/radiances.md for the science and
configs/config.yml.template (`observations.atms|amsua|iasi`) for the keys.

The operator is `obs_radiance_operator.RadianceOperator` (a copy of
radianced's), one decoder bundle per sensor:

    surface head   P(x)     -> e_hat (per-channel emissivity), log sigma_k
    emissivity     e = e_hat + U z,  z ~ N(0, sigma_k^2)  (K = bundle['K'] PCs)
    radiance head  D(x, e)  -> Tb

`x` is the model state interpolated to the ob (t, q on pressure levels,
surface fields) plus the ob's own geometry and surface fractions. Over land,
snow and sea ice an optional per-ob emissivity control `z` (`emis_control:
per_obs`) absorbs the surface error through the window channels, so the
sounding channels see the atmosphere.

The solver (`long_window_4dvar_utils`) calls into this module at four
points: `resolve_config` (config parsing), `get_radobs` (read a window's
obs), `cost_at_time` / `zeta_penalty` (the loss), and `hx_at_time` /
`save_diagnostics` (the diagnostics). Each enabled sensor is one trajectory
dict (`traj['sensor']`), on psobs's obs-slot grid (`step_lo`/`alpha`), as
radiosondes are.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import torch

import radiance_bias
import radiance_screen

SENSORS = ('atms', 'amsua', 'iasi')
# The decoders were trained on AIFS (ERA5-trained, 37-level) model variables.
SUPPORTED_BACKENDS = ('aifs',)
# Scene classes (index = code), as radianced's scene_bc.SCENES: clear ocean,
# land, snow, sea ice, cloudy ocean; -1 = mixed footprint (not read).
SCENES = ('ocean_clear', 'land', 'snow', 'seaice', 'ocean_cloudy')
OCEAN_SCENES = (0, 4)
EMIS_SCENES = (1, 2, 3)   # where the emissivity control acts
# operator field name -> decode_state key
OPERATOR_FIELDS = {
    'sp': 'sp', 'msl': 'msl', 'skt': 'skt', '2t': '2t', '2d': '2d', '10u': '10u', '10v': '10v',
    'tcw': 'tcw', 'lsm': 'lsm', 'z': 'geopotential_at_surface', 'sdor': 'sdor', 'slor': 'slor',
    **{k: k for k in ('sd', 'siconc', 'swvl1', 'stl1', 'cvh', 'cvl', 'lai_hv', 'lai_lv', 'slt', 'fsr')},
}
# obs-file columns the operator takes (Obs_Time stays 0: the state is
# interpolated to the slot time)
OBS_INPUTS = ('land_frac', 'water_frac', 'ice_frac', 'snow_frac', 'Sat_Zenith_Angle',
              'Scan_Angle', 'Sat_Azimuth_Angle', 'sat_id')
# default channel sets (1-based); IASI has none: set assimilate_channels
DEFAULT_CHANNELS = {
    'atms': {'assimilate': [5, 6, 7], 'monitor': [8, 9, 10, 11], 'emis': [1, 2, 3, 4, 16, 17]},
    'amsua': {'assimilate': [4, 5, 6, 7, 8], 'monitor': [9, 10], 'emis': [1, 2, 3, 15]},
    'iasi': {'assimilate': [], 'monitor': [], 'emis': []},
}
# `observations.<sensor>` keys (besides `enabled`), flattened to `<sensor>_<key>`
CONFIG_KEYS = (
    'path', 'bundle', 'assimilate_channels', 'monitor_channels', 'monitor_only', 'sigma_o_scale', 'sigma_o',
    'bg_check', 'sat_alias', 'huber_c', 'water_frac_min', 'clw_max', 'lsm_max', 'detach_q_above_hpa',
    'time_tolerance_hours', 'capacity', 'scenes', 'emis_control', 'emis_channels', 'z_learn_rate',
    'oberr_model', 'oberr_table', 'cloud_max', 'window_state_scenes', 'corr_r', 'corr_cond_max',
    'corr_r_window', 'corr_r_masked', 'extra_bc', 'scene_bc', 'channel_scenes', 'detach_q_channels',
    'varbc', 'surface_check', 'cloud_check',
)

_DATE_FMT = '%Y-%m-%dT%H'
EXTRA_BC_MAX_DAYS = 7   # an extra_bc table is not used further than this from its days


def _add_hours(date_str, hours):
    return (datetime.strptime(date_str, _DATE_FMT) + timedelta(hours=hours)).strftime(_DATE_FMT)


def _yyyymmddhh(date_str):
    return datetime.strptime(date_str, _DATE_FMT).strftime('%Y%m%d%H')


def _cycle_offsets(date_str, tol, margin=1.0):
    """Hours from `date_str` to every 6-hourly cycle (00/06/12/18 UTC) whose
    obs (cycle time +- 3 h, plus `margin` for obs at or just past the edge)
    can fall in [date - tol, date + tol): -6, 0, +6 for a slot on a cycle
    with tol = 3."""
    hour = datetime.strptime(date_str, _DATE_FMT).hour
    reach = 3.0 + margin
    h = -(hour % 6) - 6 * int(np.ceil((tol + reach) / 6))
    out = []
    while h - reach < tol:
        if h + reach > -tol:
            out.append(h)
        h += 6
    return out


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def resolve_config(exp, observations):
    """Flatten each `observations.<sensor>` block into `exp['<sensor>_<key>']`
    and set `exp['<sensor>_enabled']`. `path` and `bundle` are required for
    an enabled sensor."""
    for sensor in SENSORS:
        block = observations.get(sensor, {}) or {}
        unknown = set(block) - set(CONFIG_KEYS) - {'enabled'}
        if unknown:
            raise ValueError(f"exp.observations.{sensor} has unknown keys {sorted(unknown)}")
        exp[f'{sensor}_enabled'] = bool(block.get('enabled', False))
        if exp[f'{sensor}_enabled']:
            for key in ('path', 'bundle'):
                if key not in block:
                    raise ValueError(f"exp.observations.{sensor}.{key} is required when {sensor} is enabled")
            for key in CONFIG_KEYS:
                if key in block:
                    exp[f'{sensor}_{key}'] = block[key]


def enabled_sensors(exp):
    return [s for s in SENSORS if exp.get(f'{s}_enabled', False)]


def model_fields(exp):
    """decode_state keys the radiance operators read (empty if no sensor is
    on): they join the loss's time-interpolated fields."""
    if not enabled_sensors(exp):
        return set()
    return {'t', 'q'} | set(OPERATOR_FIELDS.values())


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------

_OPERATORS = {}


def load_operator(bundle, device):
    """One RadianceOperator per (bundle, device), kept across windows."""
    key = (os.path.abspath(bundle), str(device))
    if key not in _OPERATORS:
        from obs_radiance_operator import RadianceOperator
        _OPERATORS[key] = RadianceOperator.load(bundle, device)
    return _OPERATORS[key]


def get_radobs(exp, model, logger, grid_interp, psobs_traj):
    """`read_sensor` for every enabled sensor: a list of trajectories, or
    None if no sensor is on."""
    trajs = [read_sensor(exp, model, logger, grid_interp, psobs_traj, s) for s in enabled_sensors(exp)]
    return trajs or None


def _scene_codes(d, water_frac_min, clw_max):
    import scene_bc
    return scene_bc.scene_codes(d['water_frac'].to_numpy(), d['ice_frac'].to_numpy(), d['snow_frac'].to_numpy(),
                                d['clw_obs'].to_numpy(), water_frac_min=water_frac_min, clw_max=clw_max)


def read_sensor(exp, model, logger, grid_interp, psobs_traj, sensor):
    """Read one sensor's radiances onto psobs's obs-slot grid.

    Obs files (radianced `scripts/build_lw4dvar_obs.py`, schema in its
    `docs/lw4dvar_obs_schema.md`): one parquet per 6-h cycle,
    `<path>/<YYYYMMDDHH>.parquet`, with `dt_hours` (obs time minus cycle
    time), `yobc_01..NN` (y_o - BC, K, GSI's bias correction; NaN where a
    channel is off), `lat`/`lon`, `sat_id`, scan geometry, FOV surface
    fractions, `clw_obs` and `withheld`. Slot j (time t_j) takes every ob
    with obs time in [t_j - tol, t_j + tol), tol = `time_tolerance_hours`
    (default dt_obs / 2), from every cycle whose +-3 h window overlaps
    that (t_j - 6 h, t_j, t_j + 6 h for 6-hourly slots). Slots with no cycle
    file are left empty.

    Read-time screens: the scene (`scenes`, default clear ocean only:
    water_frac >= `water_frac_min`, no ice, clw_obs <= `clw_max`). The
    model-side screens (all-ocean interpolation neighbours for ocean obs,
    finite H(x), background check, cloud amount) are in `hx_at_time`.
    Withheld obs are read and scored, never in the cost.
    """
    import pandas as pd

    def cfg(key, default=None):
        return exp.get(f'{sensor}_{key}', default)

    device = model.device
    op = load_operator(cfg('bundle'), device)
    if op.sensor != sensor:
        raise ValueError(f"observations.{sensor}.bundle {cfg('bundle')} is a {op.sensor!r} decoder")
    if op.layered:
        raise ValueError(f"observations.{sensor}.bundle {cfg('bundle')} is a model-layer decoder; "
                         f"only pressure-level decoders are supported")
    dt_obs = exp['dt_obs']
    tol = cfg('time_tolerance_hours', dt_obs / 2.)
    water_frac_min = cfg('water_frac_min', 0.99)
    clw_max = cfg('clw_max', 0.05)
    scenes = list(cfg('scenes', ['ocean_clear']))
    unknown = set(scenes) - set(SCENES)
    if unknown:
        raise ValueError(f"observations.{sensor}.scenes: unknown {sorted(unknown)}; known {list(SCENES)}")
    scene_codes = [SCENES.index(sc) for sc in scenes]
    n_obs = len(psobs_traj['step_lo'])

    cache = {}

    def read_cycle(date_str):
        if date_str not in cache:
            f = os.path.join(cfg('path'), _yyyymmddhh(date_str) + '.parquet')
            cache[date_str] = pd.read_parquet(f) if os.path.exists(f) else None
        return cache[date_str]

    slots, slot_days = [], []
    vdate = exp['date']
    for j in range(n_obs):
        slot_days.append(_yyyymmddhh(vdate)[:8])
        parts = []
        for h in _cycle_offsets(vdate, tol):
            d = read_cycle(_add_hours(vdate, h))
            if d is None:
                continue
            offset = h + d['dt_hours'].to_numpy()
            parts.append(d[(offset >= -tol) & (offset < tol)])
        if not parts:
            logger.warning(f"no {sensor} obs file within 6h of {vdate} under {cfg('path')} -- empty slot")
            slots.append(None)
        else:
            d = pd.concat(parts, ignore_index=True)
            if cfg('sat_alias'):
                # {from: to}: a satellite the decoder never saw in training -> its twin
                d['sat_id_orig'] = d['sat_id'].copy()
                for src, dst in cfg('sat_alias').items():
                    d.loc[d['sat_id_orig'] == float(src), 'sat_id'] = float(dst)
            d['scene'] = _scene_codes(d, water_frac_min, clw_max)
            slots.append(d[d['scene'].isin(scene_codes)].reset_index(drop=True))
        vdate = _add_hours(vdate, dt_obs)

    if all(d is None for d in slots):
        raise FileNotFoundError(f"no {sensor} obs files for the window starting {exp['date']} under {cfg('path')}")
    template = next(d for d in slots if d is not None).iloc[0:0]
    slots = [template.copy() if d is None else d for d in slots]
    counts = [len(d) for d in slots]
    capacity = cfg('capacity', max(max(counts), 1))
    if max(counts) > capacity:
        raise ValueError(f"{sensor} slot count {max(counts)} exceeds configured {sensor} capacity {capacity}")
    logger.info(f'{sensor} obs per slot after the scene screen: ' + str(counts)
                + ', withheld: ' + str([int(d['withheld'].sum()) for d in slots]))
    allobs = pd.concat(slots)
    logger.info(f'{sensor} obs by scene: '
                + str({sc: int((allobs['scene'] == SCENES.index(sc)).sum()) for sc in scenes}))

    nch = op.nch
    f32 = dict(dtype=torch.float32, device=device)
    traj = {
        'sensor': sensor,
        'op': op,
        'bundle': str(cfg('bundle')),
        'n_valid': torch.as_tensor(counts, dtype=torch.int32, device=device),
        'lat': torch.zeros((n_obs, capacity), **f32),
        'lon': torch.zeros((n_obs, capacity), **f32),
        'y': torch.zeros((n_obs, capacity, nch), **f32),
        'valid': torch.zeros((n_obs, capacity), dtype=torch.bool, device=device),
        'withheld': torch.zeros((n_obs, capacity), dtype=torch.bool, device=device),
        'scene': torch.full((n_obs, capacity), -1, dtype=torch.int8, device=device),
        # the satellite in the file, before `sat_alias`: varbc keeps one bias per real satellite
        'sat_id_file': torch.zeros((n_obs, capacity), dtype=torch.long, device=device),
    }
    # cloud-aware decoders also take the ob's own clw retrieval (clipped to [0, 3] by the operator)
    obs_inputs = OBS_INPUTS + (('clw_obs',) if 'clw_obs' in op.input_features else ())
    traj['obs_inputs'] = obs_inputs
    for name in obs_inputs:
        traj['obs_' + name] = torch.zeros((n_obs, capacity), **f32)
    ycols = [f'yobc_{c:02d}' for c in range(1, nch + 1)]
    for j, d in enumerate(slots):
        n = len(d)
        traj['lat'][j, :n] = torch.as_tensor(d['lat'].to_numpy(copy=True), **f32)
        traj['lon'][j, :n] = torch.as_tensor(d['lon'].to_numpy(copy=True), **f32)
        traj['y'][j, :n] = torch.as_tensor(d[ycols].to_numpy(copy=True), **f32)
        traj['valid'][j, :n] = True
        traj['withheld'][j, :n] = torch.as_tensor(d['withheld'].to_numpy(copy=True), device=device)
        traj['scene'][j, :n] = torch.as_tensor(d['scene'].to_numpy(copy=True), dtype=torch.int8, device=device)
        traj['sat_id_file'][j, :n] = torch.as_tensor(
            d['sat_id_orig' if 'sat_id_orig' in d else 'sat_id'].to_numpy(copy=True), dtype=torch.long, device=device)
        for name in obs_inputs:
            traj['obs_' + name][j, :n] = torch.as_tensor(d[name].to_numpy(copy=True), **f32)
    if cfg('extra_bc'):
        _apply_extra_bc(traj, cfg('extra_bc'), slot_days, counts, logger)
    if cfg('scene_bc'):
        _apply_scene_bc(traj, cfg('scene_bc'), slots, slot_days, logger)

    _setup_levels(traj, model, op, cfg('detach_q_above_hpa', 250.), device)
    _setup_channels(traj, cfg, op, logger, device)
    _setup_oberr(traj, cfg, nch, device)
    _setup_corr_r(traj, cfg('corr_r'), float(cfg('corr_cond_max', 50.)), bool(cfg('corr_r_window', False)),
                  logger, device, masked=bool(cfg('corr_r_masked', False)))
    traj['lsm_max'] = float(cfg('lsm_max', 0.01))
    radiance_screen.setup(traj, cfg, model, logger)
    _setup_varbc(traj, exp, slots, logger)

    idx_list, wts_list = [], []
    lon_np = traj['lon'].detach().cpu().numpy()
    lat_np = traj['lat'].detach().cpu().numpy()
    for j in range(n_obs):
        idx, wts = grid_interp.weights(lon_np[j], lat_np[j], k=4, device=device)
        idx_list.append(idx)
        wts_list.append(wts)
    traj['interp_idx'] = torch.stack(idx_list, dim=0)
    traj['interp_wts'] = torch.stack(wts_list, dim=0)
    traj['n_steps'] = psobs_traj['n_steps']
    traj['step_lo'] = psobs_traj['step_lo']
    traj['alpha'] = psobs_traj['alpha']
    traj['zeta'] = traj['zeta_eval'] = traj['zeta_best'] = None
    return traj


def _apply_extra_bc(traj, path, slot_days, counts, logger):
    """Decoder-bias table (radianced scripts/lw4dvar_tables/make_extra_bc.py):
    y -= b(channel, latitude band, day), the day nearest each slot's; only
    the table's channels change. A slot more than EXTRA_BC_MAX_DAYS from the
    table's nearest day is an error."""
    with open(path) as fh:
        xb = json.load(fh)
    days = [datetime.strptime(d, '%Y%m%d') for d in xb['days']]
    k = 0
    for j, day in enumerate(slot_days):
        n = int(counts[j])
        if n == 0:
            continue
        day = datetime.strptime(day, '%Y%m%d')
        k = min(range(len(days)), key=lambda i: abs((days[i] - day).days))
        if abs((days[k] - day).days) > EXTRA_BC_MAX_DAYS:
            raise ValueError(f"{traj['sensor']} extra_bc {path} covers {xb['days'][0]} to {xb['days'][-1]}: "
                             f"no day within {EXTRA_BC_MAX_DAYS} days of {day:%Y%m%d}")
        lat = traj['lat'][j, :n]
        for ib, (lo, hi) in enumerate(xb['bands']):
            m = (lat >= lo) & ((lat < hi) | (hi >= 90))
            for jc, c in enumerate(xb['channels']):
                traj['y'][j, :n, c - 1] -= m.float() * float(xb['bc'][k][ib][jc])
    logger.info(f"{traj['sensor']} extra_bc {path}: channels {xb['channels']}, day {xb['days'][k]}")


def _apply_scene_bc(traj, path, slots, slot_days, logger):
    """Static per-scene decoder bias (scene_bc.py; fitted by radianced
    scripts/lw4dvar_tables/fit_scene_bc.py): y -= b(scene, channel;
    obs-file predictors), once at read time."""
    import scene_bc as sbc
    sensor, nch = traj['sensor'], traj['y'].shape[-1]
    tab = sbc.load(path)
    if tab['sensor'] != sensor or tab['beta'].shape[1] != nch:
        raise ValueError(f"{sensor} scene_bc {path}: table is for {tab['sensor']} with {tab['beta'].shape[1]} channels")
    if tab.get('target', 'obsbc') != 'obsbc':
        raise ValueError(f"{sensor} scene_bc: target {tab.get('target')} needs raw y, but the obs files hold y - BC")
    f32 = dict(dtype=torch.float32, device=traj['y'].device)
    sums, cnt = np.zeros((len(sbc.SCENES), nch)), np.zeros(len(sbc.SCENES))
    for j, d in enumerate(slots):
        n = len(d)
        if n == 0:
            continue
        clw = d['clw_obs'].to_numpy(np.float64) if 'clw_obs' in d else np.zeros(n)
        sc = sbc.scene_codes(d['water_frac'].to_numpy(), d['ice_frac'].to_numpy(), d['snow_frac'].to_numpy(),
                             np.nan_to_num(clw, nan=0.0))
        doy = datetime.strptime(slot_days[j], '%Y%m%d').timetuple().tm_yday
        P = sbc.predictors(sensor, d['lat'].to_numpy(), d['Scan_Angle'].to_numpy(), d['sat_id'].to_numpy(),
                           np.full(n, doy), clw=clw,
                           tb89=d['yobc_16'].to_numpy() if sensor == 'atms' else None,
                           tb165=d['yobc_17'].to_numpy() if sensor == 'atms' else None, opts=tab['options'])
        b = sbc.apply(tab, sc, P)
        traj['y'][j, :n] -= torch.as_tensor(b, **f32)
        for kk in range(len(sbc.SCENES)):
            m = sc == kk
            sums[kk] += b[m].sum(0)
            cnt[kk] += m.sum()
    mb = sums / np.maximum(cnt, 1)[:, None]
    logger.info(f"{sensor} scene_bc {path}: mean bias removed by scene (first 3 fitted channels) "
                + ', '.join(f"{sn} {np.round(mb[kk][np.abs(mb[kk]) > 0][:3], 3).tolist()} (n {int(cnt[kk])})"
                            for kk, sn in enumerate(sbc.SCENES)))


def _setup_varbc(traj, exp, slots, logger):
    """Online bias correction (`varbc`, radiance_bias.RadianceBias): estimated
    with the state, subtracted from y wherever a departure is formed. On by
    default if the bundle was trained on raw brightness temperatures."""
    traj['varbc'] = None
    sensor = traj['sensor']
    block = radiance_bias.settings(exp, sensor)
    raw = radiance_bias.bundle_target(traj['bundle']) == 'raw'
    if block is None:
        if raw:
            logger.warning(f"{sensor}: the decoder was trained on raw brightness temperatures but varbc is off: "
                           f"its departures keep the instrument's bias")
        return
    if raw and exp.get(f'{sensor}_varbc') is None:
        logger.info(f'{sensor}: the decoder was trained on raw brightness temperatures: varbc is on')
    import scene_bc
    clw = torch.zeros_like(traj['lat'])
    for j, d in enumerate(slots):
        clw[j, :len(d)] = torch.as_tensor(d['clw_obs'].to_numpy(copy=True), dtype=clw.dtype, device=clw.device)
    window = exp['n_verif'] * exp['dt_verif']
    dt_init = int(exp['dt_init']) if exp.get('cycle', False) else window
    traj['varbc'] = radiance_bias.RadianceBias(
        traj, block, scene_bc.NSAT[traj['sensor']], clw,
        [j * exp['dt_obs'] for j in range(len(slots))], window, overlap=window / dt_init, dt_init=dt_init)


def _setup_levels(traj, model, op, detach_q_above_hpa, device):
    """Model levels -> the operator's (top -> bottom). q is detached (no
    gradient) above `detach_q_above_hpa`, where the decoder's q sensitivity
    is a learned proxy, not physics. Decoder q levels above the model's top
    q level are filled by the operator with its training mean."""
    sensor = traj['sensor']
    t_levels = [float(p) for p in model.pressure_levels('t')]
    q_levels = [float(p) for p in model.pressure_levels('q')]
    missing_t = [p for p in op.t_levels_hpa if p not in t_levels]
    if missing_t:
        raise ValueError(f"{sensor} decoder needs t on {missing_t} hPa, which the model does not have")
    op_q_levels = [p for p in op.q_levels_hpa if p in q_levels]
    if op_q_levels != op.q_levels_hpa[len(op.q_levels_hpa) - len(op_q_levels):]:
        raise ValueError(f"model q levels {q_levels} miss operator q levels below the top: {op.q_levels_hpa}")
    missing = [k for k in op.surface_inputs.values() if not model.is_known_variable(OPERATOR_FIELDS[k])]
    if missing:
        raise ValueError(f"{sensor} decoder needs model fields {missing} that this checkpoint does not have")
    traj['t_order'] = [t_levels.index(p) for p in op.t_levels_hpa]
    traj['q_order'] = [q_levels.index(p) for p in op_q_levels]
    traj['q_detach'] = torch.as_tensor([p < detach_q_above_hpa for p in op_q_levels], device=device)


def _setup_channels(traj, cfg, op, logger, device):
    sensor = traj['sensor']
    # detach_q_channels: channels differentiated w.r.t. everything but the
    # decoder's q inputs (T-only gradient; values unchanged)
    dq = list(cfg('detach_q_channels', []) or [])
    traj['detach_q_ch'] = None
    if dq:
        traj['detach_q_ch'] = torch.as_tensor([c in dq for c in range(1, op.nch + 1)], device=device)
        traj['q_input_cols'] = torch.as_tensor([f.startswith('spfh-') for f in op.input_features], device=device)
        logger.info(f"{sensor}: channels {dq} detached from q (T-only gradient)")
    defaults = DEFAULT_CHANNELS[sensor]
    assimilate = list(cfg('assimilate_channels', defaults['assimilate']))
    if not assimilate:
        raise ValueError(f"observations.{sensor}.assimilate_channels is empty")
    monitor = [c for c in cfg('monitor_channels', defaults['monitor']) if c not in assimilate]
    traj['assimilate_channels'] = assimilate
    traj['assimilate_idx'] = [c - 1 for c in assimilate]
    # emissivity control: one z per land/snow/sea-ice ob, moved only by the
    # window channels, which see the state detached
    emis_control = cfg('emis_control', 'none')
    if emis_control not in ('none', 'per_obs'):
        raise ValueError(f"observations.{sensor}.emis_control must be 'none' or 'per_obs', got {emis_control!r}")
    traj['emis_control'] = emis_control
    emis = list(cfg('emis_channels', defaults['emis'])) if emis_control == 'per_obs' else []
    if set(emis) & set(assimilate):
        raise ValueError(f"{sensor} emis_channels {emis} overlap assimilate_channels {assimilate}")
    traj['emis_channels'] = emis
    traj['emis_idx'] = [c - 1 for c in emis]
    traj['monitor_channels'] = [c for c in monitor if c not in emis]
    traj['z_learn_rate'] = float(cfg('z_learn_rate', 0.1))
    traj['z_active'] = traj['valid'] & (traj['scene'] >= min(EMIS_SCENES)) & (traj['scene'] <= max(EMIS_SCENES))
    # scenes where the window channels also act on the state, not only on z
    window_state = list(cfg('window_state_scenes', []))
    if [sc for sc in window_state if sc not in SCENES]:
        raise ValueError(f"observations.{sensor}.window_state_scenes must be among {SCENES}, got {window_state}")
    if window_state and emis_control != 'per_obs':
        raise ValueError(f"observations.{sensor}.window_state_scenes needs emis_control: 'per_obs'")
    ws_idx = torch.as_tensor([SCENES.index(sc) for sc in window_state], dtype=torch.long, device=device)
    traj['window_state'] = traj['valid'] & torch.isin(traj['scene'].long(), ws_idx)
    traj['window_state_scenes'] = window_state
    # channel_scenes {channel: [scenes]}: the listed channels are used only in
    # the listed scenes, monitored elsewhere; other channels in every scene
    ok = torch.ones(len(SCENES), op.nch, dtype=torch.bool, device=device)
    for c, scs in (cfg('channel_scenes') or {}).items():
        bad = [sc for sc in scs if sc not in SCENES]
        if bad:
            raise ValueError(f"observations.{sensor}.channel_scenes[{c}]: unknown scenes {bad}; known {list(SCENES)}")
        ok[:, int(c) - 1] = False
        ok[[SCENES.index(sc) for sc in scs], int(c) - 1] = True
    traj['chan_scene_ok'] = ok
    if cfg('channel_scenes'):
        logger.info(f"{sensor} channel_scenes: " + str({int(c): list(v) for c, v in cfg('channel_scenes').items()}))
    # per-channel overrides {channel: K}, then the global scale
    sigma_o = op.sigma_o.clone()
    for c, v in (cfg('sigma_o') or {}).items():
        sigma_o[int(c) - 1] = float(v)
    traj['sigma_o'] = sigma_o * float(cfg('sigma_o_scale', 1.0))
    traj['bg_check'] = float(cfg('bg_check', 4.0))
    huber_c = cfg('huber_c')
    traj['huber_c'] = float(huber_c) if huber_c else None
    # monitor_only: a hold-out sensor, read, QC'd and scored, never in J
    traj['monitor_only'] = bool(cfg('monitor_only', False))
    # channels the decoder predicts (a NaN y_mean is a channel without
    # training targets, e.g. AMSU-A 14): only these enter the finite-H(x) screen
    traj['tb_ok_idx'] = torch.isfinite(op.y_mean).nonzero().flatten().tolist()


# ---------------------------------------------------------------------------
# observation errors
# ---------------------------------------------------------------------------

def clw_from_tb(tb1, tb2, zenith_deg):
    """GSI `ret_amsua` cloud liquid water (kg/m2) over ocean from the 23.8 and
    31.4 GHz brightness temperatures (K), clipped to [0, 3]."""
    mu = torch.cos(torch.deg2rad(zenith_deg))
    c = mu * (8.240 - (2.622 - 1.846 * mu) * mu + 0.754 * torch.log((285.0 - tb1).clamp(min=1e-3))
              - 2.265 * torch.log((285.0 - tb2).clamp(min=1e-3)))
    return torch.nan_to_num(c, nan=3.0).clamp(0.0, 3.0)


def _setup_oberr(traj, cfg, nch, device):
    """Observation-error model (`oberr_model`).

    'none': sigma_o per channel. 'scene_cloud': sigma = sigma_o * r per ob,
    r from `oberr_table` (radianced atms_cloud_error.py; r = 1 for channels
    it does not list): over ocean the Geer & Bauer (2011) ramp in the
    symmetric cloud amount C = (clw(y_o) + clw(H(x_b))) / 2, r = 1 for
    C <= c0, ramp_ratio for C >= c1, linear between; over land, snow and sea
    ice the per-scene ratio; r >= 1. r is set from the first evaluation of
    each slot in a window (the background), then held fixed. Ocean obs with
    C > `cloud_max` (kg/m2, default 0.5) are not used.
    """
    sensor = traj['sensor']
    model_name = cfg('oberr_model', 'none')
    if model_name not in ('none', 'scene_cloud'):
        raise ValueError(f"observations.{sensor}.oberr_model must be 'none' or 'scene_cloud', got {model_name!r}")
    traj['oberr_model'] = model_name
    if model_name == 'none':
        return
    if nch < 2:
        raise ValueError(f"{sensor} oberr_model scene_cloud needs the 23.8/31.4 GHz channels 1-2")
    with open(cfg('oberr_table')) as fh:
        table = json.load(fh)['channels']
    f32 = dict(dtype=torch.float32, device=device)
    scene_ratio = torch.ones((len(SCENES), nch), **f32)
    c0, c1, ramp = torch.zeros(nch, **f32), torch.ones(nch, **f32), torch.ones(nch, **f32)
    for c, v in table.items():
        k = int(c) - 1
        for sc in ('land', 'snow', 'seaice'):
            scene_ratio[SCENES.index(sc), k] = v[sc]
        c0[k], c1[k], ramp[k] = v['c0'], v['c1'], v['ramp_ratio']
    traj.update(oberr_scene_ratio=scene_ratio.clamp(min=1.0), oberr_c0=c0, oberr_c1=c1,
                oberr_ramp=ramp.clamp(min=1.0), cloud_max=float(cfg('cloud_max', 0.5)))
    y = traj['y']
    traj['clw_obs_tb'] = clw_from_tb(y[..., 0], y[..., 1], traj['obs_Sat_Zenith_Angle'])
    shape = traj['valid'].shape
    traj['sigma_obs'] = torch.zeros(shape + (nch,), **f32)
    traj['cloud_sym'] = torch.zeros(shape, **f32)
    traj['cloud_ok'] = torch.ones(shape, dtype=torch.bool, device=device)
    traj['sigma_set'] = [False] * shape[0]


def _setup_corr_r(traj, path, cond_max, window, logger, device, masked=False):
    """Inter-channel correlated R for the assimilated channels (`corr_r`):
    per scene, the correlation matrix C from `path` (radianced
    atms_decoder_error.py / iasi_decoder_error.py: `channels`,
    `scenes.<scene>.corr`), reconditioned as C' = (C + d I) / (1 + d), d set
    so cond(C') <= `corr_cond_max` (unit diagonal kept, sigma unchanged).
    Stores `corr_whiten` (n_scenes, na, na) = L^-1 with C' = L L^T; identity
    for scenes the file does not list. No `corr_r`: diagonal R.
    `window` (`corr_r_window`) builds a separate block `corr_whiten_e` for
    the emis channels.

    `masked` (`corr_r_masked`, for IASI, whose clear channels differ per ob):
    keep C' itself (`corr_masked`) and whiten every ob over the channels it
    uses (exact r^T C_used^-1 r) instead of whitening only obs that use all
    channels."""
    sensor = traj['sensor']
    traj['corr_whiten'] = traj['corr_whiten_e'] = traj['corr_masked'] = None
    if not path:
        if window or masked:
            raise ValueError(f"{sensor} corr_r_window / corr_r_masked need corr_r")
        return
    with open(path) as fh:
        d = json.load(fh)
    chans = list(d['channels'])

    def build(sel, label, keep_corr=False):
        absent = [c for c in sel if c not in chans]
        if absent:
            raise ValueError(f"corr_r {path} lacks {label} channels {absent}")
        ii = [chans.index(c) for c in sel]
        na = len(sel)
        W = torch.eye(na, dtype=torch.float64).repeat(len(SCENES), 1, 1)
        for sc, v in d['scenes'].items():
            C = torch.tensor(v['corr'], dtype=torch.float64)[ii][:, ii]
            lam = torch.linalg.eigvalsh(C)
            dl = max(0.0, float((lam[-1] - cond_max * lam[0]) / (cond_max - 1)))
            Cr = (C + dl * torch.eye(na, dtype=torch.float64)) / (1 + dl)
            W[SCENES.index(sc)] = Cr if keep_corr else torch.linalg.inv(torch.linalg.cholesky(Cr))
            chan_txt = sel if na <= 30 else f"{na} ({sel[0]}..{sel[-1]})"
            logger.info(f"{sensor} corr_r {sc}: cond {float(lam[-1] / lam[0]):.0f} -> "
                        f"{float(torch.linalg.cond(Cr)):.0f} (d {dl:.3f}), {label} channels {chan_txt}"
                        + (", masked per ob" if keep_corr else ""))
        return W.to(device=device, dtype=torch.float32)

    if masked:
        if window:
            raise ValueError(f"{sensor} corr_r_masked does not support corr_r_window")
        traj['corr_masked'] = build(traj['assimilate_channels'], 'assimilated', keep_corr=True)
        return
    traj['corr_whiten'] = build(traj['assimilate_channels'], 'assimilated')
    if window:
        if not traj['emis_channels']:
            raise ValueError(f"{sensor} corr_r_window needs emis_control 'per_obs'")
        traj['corr_whiten_e'] = build(traj['emis_channels'], 'window')


def sigma_at(traj, oind, model_equivalent=None):
    """Observation error at slot `oind`: `(nch,)` sigma_o, or `(capacity,
    nch)` per ob for 'scene_cloud' (set from `model_equivalent` on the
    slot's first evaluation, see `_setup_oberr`)."""
    if traj['oberr_model'] == 'none':
        return traj['sigma_o']
    if not traj['sigma_set'][oind]:
        if model_equivalent is None:
            raise RuntimeError(f"{traj['sensor']} sigma for slot {oind} used before the slot was evaluated")
        hb = model_equivalent.detach()
        clw_b = clw_from_tb(hb[:, 0], hb[:, 1], traj['obs_Sat_Zenith_Angle'][oind])
        scene = traj['scene'][oind].long()
        ocean = (scene == 0) | (scene == 4)
        C = torch.where(ocean, 0.5 * (traj['clw_obs_tb'][oind] + clw_b), torch.zeros_like(clw_b))
        f = ((C[:, None] - traj['oberr_c0']) / (traj['oberr_c1'] - traj['oberr_c0'])).clamp(0.0, 1.0)
        r_cloud = 1.0 + (traj['oberr_ramp'] - 1.0) * f
        r = torch.where(ocean[:, None], r_cloud, traj['oberr_scene_ratio'][scene.clamp(min=0)])
        traj['sigma_obs'][oind] = traj['sigma_o'] * r
        traj['cloud_sym'][oind] = C
        traj['cloud_ok'][oind] = ~ocean | (C <= traj['cloud_max'])
        traj['sigma_set'][oind] = True
    return traj['sigma_obs'][oind]


def rho(r, huber_c=None):
    """Jo per normalized departure r: r^2, or the Huber norm (r^2 for
    |r| <= c, 2c|r| - c^2 beyond: same value and slope at c, linear tails)."""
    if huber_c is None:
        return r ** 2
    a = r.abs()
    return torch.where(a <= huber_c, r ** 2, 2. * huber_c * a - huber_c ** 2)


def zeta_to_z(traj, zeta, oind, log_sig):
    """Emissivity control at slot `oind` in PC units: z = zeta * sigma_k
    (sigma_k from the surface head, detached), 0 where `z_active` is off."""
    return zeta[oind] * torch.exp(log_sig.detach()) * traj['z_active'][oind][:, None]


# ---------------------------------------------------------------------------
# forward operator + QC
# ---------------------------------------------------------------------------

def _detach_q_channels(traj, x, z, model_equivalent):
    """`detach_q_channels`: on those channels, the same values with no
    gradient through the decoder's q inputs (T-only gradient)."""
    if traj.get('detach_q_ch') is None or not model_equivalent.requires_grad:
        return model_equivalent
    x_nq = torch.where(traj['q_input_cols'], x.detach(), x)   # same values, no gradient through q
    me_nq, _, _ = traj['op'](x_nq, z)
    return torch.where(traj['detach_q_ch'], me_nq, model_equivalent)


def hx_at_time(model, decoded, traj, grid_interp, oind, z=None, return_inputs=False):
    """H(x) and QC at obs slot `oind`.

    Returns `(innovation, model_equivalent, screened, used)`:
    innovation / model_equivalent `(capacity, nch)` K (y_o - BC minus H(x),
    minus the online bias correction with `varbc`);
    `screened` `(capacity,)`: a real ob with finite H(x) on the decoder's
    channels; ocean obs also need all 4 interpolation neighbours ocean
    (lsm <= `lsm_max`) and, with 'scene_cloud', cloud amount <= cloud_max.
    `used` `(capacity, nch)`: screened, passing the background check
    |innovation| <= bg_check * sigma for that channel (re-evaluated at
    every call), not withheld, and allowed in the ob's scene
    (`channel_scenes`).

    `z` `(capacity, K)`: emissivity control in PC units, None = 0. If None
    and `traj['zeta_eval']` is set (the analysis diagnostics), z is
    zeta_eval * sigma_k. `return_inputs`: also return `(x, log_sig)` for the
    cost's emissivity term.
    """
    op = traj['op']
    idx = traj['interp_idx'][oind]
    wts = traj['interp_wts'][oind]
    t = grid_interp.interp(idx, wts, decoded['t'][traj['t_order']])
    q = grid_interp.interp(idx, wts, decoded['q'][traj['q_order']])
    q = torch.where(traj['q_detach'][:, None], q.detach(), q)
    dtype = op.x_mean.dtype
    fields = {'t': t.to(dtype), 'q': q.to(dtype)}
    for name in op.surface_inputs.values():
        fields[name] = grid_interp.interp(idx, wts, decoded[OPERATOR_FIELDS[name]]).to(dtype)
    obs = {name: traj['obs_' + name][oind] for name in traj['obs_inputs']}
    x = op.assemble(fields, obs)
    if traj.get('varbc') is not None:
        traj['varbc'].set_background(oind, t, q)
    model_equivalent, _, log_sig = op(x, z)
    if z is None and traj.get('zeta_eval') is not None:
        z = zeta_to_z(traj, traj['zeta_eval'], oind, log_sig)
        model_equivalent, _, _ = op(x, z)
    model_equivalent = _detach_q_channels(traj, x, z, model_equivalent)
    innovation = traj['y'][oind] - model_equivalent
    if traj.get('varbc') is not None:
        innovation = innovation - traj['varbc'].bias(oind, innovation.dtype)

    scene = traj['scene'][oind]
    ocean = (scene == 0) | (scene == 4)
    all_ocean = decoded['lsm'][idx].max(dim=-1).values <= traj['lsm_max']
    finite = torch.isfinite(model_equivalent[:, traj['tb_ok_idx']]).all(dim=-1)
    screened = traj['valid'][oind] & (all_ocean | ~ocean) & finite
    sigma = sigma_at(traj, oind, model_equivalent)
    if traj['oberr_model'] != 'none':
        screened = screened & traj['cloud_ok'][oind]
    channel_ok = None
    if traj['surface_check'] or traj['cloud_check']:
        channel_ok = radiance_screen.screen(traj, oind, decoded, idx, innovation, sigma)
        screened = screened & channel_ok.any(dim=-1)
    passed = (innovation.abs() <= traj['bg_check'] * sigma).detach()
    used = screened[:, None] & passed & ~traj['withheld'][oind][:, None]
    used = used & traj['chan_scene_ok'][scene.long().clamp(min=0)]
    if channel_ok is not None:
        used = used & channel_ok
    if return_inputs:
        return innovation, model_equivalent, screened, used, (x, log_sig)
    return innovation, model_equivalent, screened, used


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

def cost_at_time(model, decoded, traj, grid_interp, oind, log_prefix=None):
    """The sensor's Jo at slot `oind`: sum over used obs of rho(r), r the
    departures on the assimilated channels normalized by sigma (whitened
    with `corr_r`), rho = r^2 or Huber.

    With the emissivity control on (`traj['zeta']` set), the sounding
    channels see z detached and the window channels (`emis_channels`) see x
    detached, so z is fitted by the window channels and the state by the
    sounding channels; obs in `window_state_scenes` see both attached in the
    window channels too. `log_prefix`: print a one-line summary after it.
    """
    zeta = traj.get('zeta')
    if zeta is None:
        innovation, _, screened, used = hx_at_time(model, decoded, traj, grid_interp, oind)
    else:
        # sigma_k depends on x only, so one surface-head pass gives z
        _, _, _, _, (x, log_sig) = hx_at_time(model, decoded, traj, grid_interp, oind, return_inputs=True)
        z = zeta_to_z(traj, zeta, oind, log_sig)
        innovation, _, screened, used = hx_at_time(model, decoded, traj, grid_interp, oind, z=z.detach())
    a = traj['assimilate_idx']
    u = used[:, a]
    innov = torch.where(u, innovation[:, a], torch.zeros_like(innovation[:, a]))
    sigma = sigma_at(traj, oind)
    huber_c = traj['huber_c']
    if traj.get('varbc') is not None:
        traj['varbc'].accumulate(oind, innovation, used, sigma, huber_c)
    rn = innov / sigma[..., a]
    scene_idx = traj['scene'][oind].long().clamp(min=0)
    W = traj['corr_whiten']
    if W is not None:
        # correlated R for obs used in all assimilated channels
        # (r^T C^-1 r = |L^-1 r|^2); obs with some channels rejected keep the
        # diagonal R; Huber acts on the whitened components
        full = u.all(-1)
        w = torch.einsum('nij,nj->ni', W[scene_idx].to(rn.dtype), rn)
        rn = torch.where(full[:, None], w, rn)
    Cm = traj['corr_masked']
    if Cm is not None:
        # per-ob correlated R over the channels it uses: C restricted to them,
        # identity on the rest (where rn = 0)
        m = u.to(rn.dtype)
        C = Cm[scene_idx].to(rn.dtype) * (m[:, :, None] * m[:, None, :])
        C = C + torch.diag_embed(1.0 - m)
        L = torch.linalg.cholesky(C.detach())
        rn = torch.linalg.solve_triangular(L, rn[:, :, None], upper=False)[:, :, 0]
    Jt = rho(rn, huber_c).sum()
    Je = None
    if zeta is not None:
        e = traj['emis_idx']
        tb_e, _, _ = traj['op'](x.detach(), z)
        act = traj['z_active'][oind]
        ws = traj['window_state'][oind]
        if ws.any():
            tb_s, _, _ = traj['op'](x, z)
            tb_s = _detach_q_channels(traj, x, z, tb_s)
            tb_e = torch.where(ws[:, None], tb_s, tb_e)
            if traj['oberr_model'] != 'none':
                ws = ws & traj['cloud_ok'][oind]
            act = act | ws
        innov_e = traj['y'][oind][:, e] - tb_e[:, e]
        if traj.get('varbc') is not None:
            innov_e = innov_e - traj['varbc'].bias(oind, innov_e.dtype)[:, e]
        sig_e = sigma[..., e]
        # `used` (hx_at_time, same values as tb_e) also drops withheld obs and
        # scenes that `channel_scenes` excludes, so those never fit z or the state
        ok = used[:, e] & act[:, None]
        rn_e = torch.where(ok, innov_e, torch.zeros_like(innov_e)) / sig_e
        We = traj['corr_whiten_e']
        if We is not None:
            # whiten only the obs that act on the state and are used in every
            # window channel; z-only obs keep the diagonal R
            full_e = ws & ok.all(-1)
            w_e = torch.einsum('nij,nj->ni', We[scene_idx].to(rn_e.dtype), rn_e)
            rn_e = torch.where(full_e[:, None], w_e, rn_e)
        Je = rho(rn_e, huber_c).sum()
        Jt = Jt + Je
    if log_prefix is not None:
        used_txt = (dict(zip(traj['assimilate_channels'], u.sum(0).tolist())) if len(a) <= 30
                    else f"{int(u.sum())} channel-obs over {len(a)} channels, {int(u.any(-1).sum())} obs")
        msg = (f"{log_prefix}: {traj['sensor']} J {Jt.item()}, obs used {used_txt} "
               f"of {int(screened.sum().item())} screened")
        if Cm is not None:
            msg += "; corr_r masked per ob"
        if W is not None:
            msg += f"; corr_r on {int(full.sum())} obs"
        if Je is not None:
            msg += f"; window-channel Jo {Je.item():.1f} over {int(ok.any(-1).sum())} obs"
        print(msg)
    return Jt


def zeta_penalty(traj):
    """Jz = sum zeta^2 over the active obs and PCs (z ~ N(0, sigma_k^2) in
    zeta = z / sigma_k units, same 'no 1/2' convention as Jo); None without
    the emissivity control."""
    zeta = traj.get('zeta')
    if zeta is None:
        return None
    return ((zeta ** 2) * traj['z_active'][..., None]).sum()


def init_zeta(traj, device, dtype=torch.float32):
    """A fresh zero emissivity control for the window (None if the sensor
    has no emissivity control), installed as `traj['zeta']`."""
    traj['zeta'] = traj['zeta_eval'] = traj['zeta_best'] = None
    if traj['emis_control'] != 'per_obs':
        return None
    traj['zeta'] = torch.zeros(traj['y'].shape[:2] + (traj['op'].K,), device=device, dtype=dtype,
                               requires_grad=True)
    return traj['zeta']


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def save_diagnostics(exp, traj, background, analysis, valid_times, lead_hours, ofile, logger):
    """O-B / O-A of the assimilated, monitored and window channels, one
    `(time, obs_slot, channel)` array per quantity (`obs_slot` a plain index
    within each time, as psobs's `observation_slot`). Channels are 1-based
    channel numbers of the sensor."""
    import xarray

    sensor = traj['sensor']
    channels = traj['assimilate_channels'] + traj['monitor_channels'] + traj['emis_channels']
    ci = [c - 1 for c in channels]
    capacity = traj['y'].shape[1]
    ds = xarray.Dataset(
        coords={
            'time': ('time', valid_times),
            'obs_slot': ('obs_slot', np.arange(capacity, dtype=np.int32)),
            'channel': ('channel', np.asarray(channels, dtype=np.int32)),
            'lead_time_hours': ('time', lead_hours),
        },
        attrs={
            'title': f'4D-Var {sensor.upper()} observation diagnostics (radianced two-head decoder)',
            'sensor': sensor,
            'window_start': str(exp['date']),
            'window_length_hours': int(exp['n_verif'] * exp['dt_verif']),
            'dt_obs_hours': int(exp['dt_obs']),
            'assimilated_channels': np.asarray(traj['assimilate_channels'], dtype=np.int32),
            'monitored_channels': np.asarray(traj['monitor_channels'], dtype=np.int32),
            'emissivity_channels': np.asarray(traj['emis_channels'], dtype=np.int32),
            'emis_control': str(traj['emis_control']),
            'window_state_scenes': ' '.join(traj['window_state_scenes']) or 'none',
            'monitor_only': int(traj['monitor_only']),
            'scenes': ' '.join(f'{i}={n}' for i, n in enumerate(SCENES)),
            'bundle': traj['bundle'],
            'huber_c': float(traj['huber_c'] or 0.),
            'oberr_model': str(traj['oberr_model']),
            'observation': 'y_o - BC (GSI bias correction) - optional extra_bc / scene_bc',
            'innovation_convention': 'observation_minus_model',
            'history': 'Created by long_window_4dvar.py',
        },
    )
    valid = traj['valid'].detach().cpu().numpy()
    ds['latitude'] = (('time', 'obs_slot'), np.where(valid, traj['lat'].detach().cpu().numpy(), np.nan))
    ds['longitude'] = (('time', 'obs_slot'), np.where(valid, traj['lon'].detach().cpu().numpy(), np.nan))
    ds['withheld'] = (('time', 'obs_slot'), traj['withheld'].detach().cpu().numpy().astype(np.int8))
    ds['scene'] = (('time', 'obs_slot'), traj['scene'].detach().cpu().numpy().astype(np.int8))
    ds['scene'].attrs['long_name'] = 'scene class, index into the scenes attribute (-1 = padding)'
    ds['sat_id'] = (('time', 'obs_slot'),
                    np.where(valid, traj['obs_sat_id'].detach().cpu().numpy(), -1).astype(np.int8))
    ds['sat_id'].attrs['long_name'] = 'satellite index as the decoder reads it (after sat_alias)'
    if traj.get('zeta_best') is not None:
        zb = traj['zeta_best'].detach().cpu().numpy().astype(np.float32)
        ds['zeta'] = (('time', 'obs_slot', 'emis_pc'), np.where(valid[..., None], zb, np.nan))
        ds['zeta'].attrs['long_name'] = 'analysis emissivity control in prior-std units (z = zeta * sigma_k)'
    ds['screened'] = (('time', 'obs_slot'), background['screened'].astype(np.int8))
    ds['screened'].attrs['long_name'] = 'real ob, finite H(x_b); ocean obs also need all-ocean interpolation neighbours'
    ds['sigma_o'] = (('channel',), traj['sigma_o'].detach().cpu().numpy()[ci])
    ds['sigma_o'].attrs.update({'long_name': 'observation error standard deviation', 'units': 'K'})
    if traj['oberr_model'] != 'none':
        so = traj['sigma_obs'].detach().cpu().numpy()[..., ci]
        ds['sigma_obs'] = (('time', 'obs_slot', 'channel'), np.where(valid[..., None], so, np.nan).astype(np.float32))
        ds['sigma_obs'].attrs.update({'long_name': 'per-ob observation error (oberr_model scene_cloud), set at x_b',
                                      'units': 'K'})
        cs = traj['cloud_sym'].detach().cpu().numpy()
        ds['cloud_sym'] = (('time', 'obs_slot'), np.where(valid, cs, np.nan).astype(np.float32))
        ds['cloud_sym'].attrs.update({'long_name': 'symmetric cloud liquid water (clw(y_o) + clw(H(x_b))) / 2, ocean',
                                      'units': 'kg m-2'})
    dims = ('time', 'obs_slot', 'channel')
    mask = valid[..., None]
    y = traj['y'].detach().cpu().numpy()[..., ci]
    hb = background['model_equivalent'][..., ci].astype(np.float32)
    ha = analysis['model_equivalent'][..., ci].astype(np.float32)
    # online bias correction: each departure uses its own trajectory's beta
    bb = ba = 0.0
    vb = traj.get('varbc')
    if vb is not None:
        bb, ba = vb.window_bias(vb.beta_background)[..., ci], vb.window_bias(vb.beta)[..., ci]
        for name, values, which in (('bias_background', bb, 'background'), ('bias_analysis', ba, 'analysis')):
            ds[name] = (dims, np.where(mask, values, np.nan).astype(np.float32))
            ds[name].attrs.update({'long_name': f'online bias correction (varbc) in the {which} departures',
                                   'units': 'K'})
        ds.attrs['varbc'] = f'channels {vb.channels}, anchors {vb.anchors}, predictors {vb.predictors}'
        ds.attrs['innovation_convention'] = 'observation_minus_bias_minus_model'
    for name, values, long_name in (
        ('observation', y, 'observed brightness temperature minus bias correction'),
        ('background', hb, 'background model equivalent H(x_b)'),
        ('analysis', ha, 'analysis model equivalent H(x_a)'),
        ('omb', y - bb - hb, 'observation minus background'),
        ('oma', y - ba - ha, 'observation minus analysis'),
    ):
        ds[name] = (dims, np.where(mask, values, np.nan).astype(np.float32))
        ds[name].attrs.update({'long_name': long_name, 'units': 'K'})
    for name, values, long_name in (
        ('used', background['used'][..., ci], 'screened, passing the background check at x_b, not withheld'),
        ('analysis_used', analysis['used'][..., ci], 'the same, reevaluated at the analysis'),
    ):
        ds[name] = (dims, values.astype(np.int8))
        ds[name].attrs.update({'long_name': long_name, 'flag_values': np.array([0, 1], dtype=np.int8),
                               'flag_meanings': 'not_used used'})
    encoding = {name: {'zlib': True, 'complevel': 2} for name in ds.data_vars}
    ds.to_netcdf(ofile, encoding=encoding)
    logger.info(f'saved {sensor} diagnostics: ' + ofile)
    return ofile
