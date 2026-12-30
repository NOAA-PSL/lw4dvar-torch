"""The resolved config: a run's config with every default filled in.

Every default of a config key is listed here. `load_config` calls `fill`, so
the solver runs with the values the driver writes next to its outputs
(`<exp_name>_resolved_config.<time>.yml`). The code that reads a key may keep a
fallback, `exp.get(key, default)`, for callers that do not go through
`load_config`; tests/unit/test_resolved_config.py fails if a fallback differs
from this table or its key is missing here. tests/data/golden/resolved_defaults.yml
freezes the result, so a changed default shows up in a PR.

Some defaults depend on the run (the window's `dt_obs`, the obs counts, the
decoder bundle). Those are left to the code that reads them; `resolve` describes
them in words, in <angle brackets>.

    python src/resolved_config.py CONFIG     # print the resolved config

To compare two commits: `make config-diff` (diagnostics/config_diff.py).
"""

import copy
import sys

import numpy as np
import yaml

import radiance_bias
import radiance_obs

DEFAULTS = {
    'device': 'cuda', 'n_init': 1, 'cycle': False, 'print_every': -1,
    # solver
    'beta1': 0.9, 'beta2': 0.99, 'latent_scale': 1.0, 'checkpoint_stride': 1, 'grid_interp': 'bilinear',
    'ps_operator': 'logpinterp',            # ace2 and ngcm: ps_native, set by load_config
    'jc_ps_weight': None, 'jc_z_weight': None, 'obs_density_box_deg': 0.0, 'weak_constraint': None,
    'jb_samples': None,
    # resets of the background and the analysis
    'reset_skt_ocean': False, 'skt_ocean_lsm_threshold': 0.5, 'reset_ocean_vars': (), 'reset_all_vars': None,
    'hydrostatic_rebuild_z': False, 'reset_sp_from_z': False, 'hydrostatic_p_top': 100.0,
    # surface pressure obs
    'oberrstart': 0.0, 'oberrdeltaperday': 0.0, 'qc_fixed_oberr': False,
    'psobs_time_tolerance_hours': 0.5, 'psobs_prepbufr_classes': ('ADPSFC', 'SFCSHP'),
    'psobs_report_types': (180, 181, 187), 'psobs_quality_mark_max': 4, 'surface_pressure_error_std_hpa': 1.0,
    'psobs_use_source_error': False, 'psobs_frozen_qc': False,
}
JB = {'jb_loc_km': 1500.0, 'jb_weight': 1.0, 'jb_inflation': 1.0}      # with jb_samples
_NGCM_TRAIN = '/scratch4/BMC/gsienkf/whitaker/python/ngcm-train'
BACKEND = {
    'aifs': {'aifs_ic_source': 'grib', 'aifs_zarr_paths': None, 'aifs_config': 'aifs_inference.yaml',
             'compile_wrapper': False, 'dry_mass_fixer': False, 'dry_mass_target_hpa': 983.2,
             'autocast_dtype': 'bfloat16'},
    'aurora': {'compile_wrapper': False, 'autocast_dtype': 'bfloat16'},
    'fcn3': {'atmo_chunk_size': 2},
    'sfno': {'sfno_latent_block': -2, 'autocast_dtype': 'float32'},
    'ace2': {'model_name': 'ace2_era5_ckpt.tar'},
    'ngcm': {'ngcm_train_path': _NGCM_TRAIN, 'ngcm_use_ema': True, 'ngcm_state_scales': None},
    'neuralgcm': {'ngcm_train_path': _NGCM_TRAIN, 'neuralgcm_state_scales': None},
    'graphcast': {'graphcast_frozen': None},
}
# with observations.raobs / .aircraft on; the per-variable tables are added in `fill`
RAOBS = {
    'raobs_prepbufr_classes': ('ADPUPA',), 'raobs_quality_mark_max': 3, 'raobs_height_min_m': -1000.0,
    'raobs_height_max_m': 60000.0, 'raobs_below_station_tolerance_m': 100.0,
    'raobs_pressure_match_tolerance_hpa': 0.05, 'raobs_humidity_min_pressure_hpa': 300.0,
    'raobs_use_drift_time': True, 'raobs_use_drift_position': True, 'raobs_vertical_interpolation': 'exact',
    'raobs_frozen_qc': False,
}
AIRCRAFT = {'aircraft_prepbufr_classes': ('AIRCAR', 'AIRCFT'), 'aircraft_report_types': None,
            'aircraft_frozen_qc': False}
# observations.<sensor>, flattened to <sensor>_<key>; the channel lists are radiance_obs.DEFAULT_CHANNELS
RADIANCE = {
    'monitor_only': False, 'sigma_o_scale': 1.0, 'bg_check': 4.0, 'sat_alias': None, 'huber_c': None,
    'water_frac_min': 0.99, 'clw_max': 0.05, 'lsm_max': 0.01, 'detach_q_above_hpa': 250.0,
    'scenes': ['ocean_clear'], 'emis_control': 'none', 'z_learn_rate': 0.1, 'oberr_model': 'none',
    'oberr_table': None, 'cloud_max': 0.5, 'window_state_scenes': [], 'corr_r': None, 'corr_cond_max': 50.0,
    'corr_r_window': False, 'corr_r_masked': False, 'extra_bc': None, 'scene_bc': None, 'channel_scenes': None,
    'detach_q_channels': [],
}

# defaults that depend on the run, in words
_HALF = '<dt_obs / 2>'
_COUNT = '<the largest obs count of a slot>'
DERIVED = {
    'loss_variables': '<what ps_operator reads>', 'control_variables': '<all>', 'nobs_max': _COUNT,
    'ic_cache': '<path_output>/ic_cache/',
}
BACKEND_DERIVED = {
    'aifs': {'aifs_attention': "<the checkpoint's; flex_sliding_window on ROCm>"},
    'sfno': {'path_model': '<sfno_model.DEFAULT_PACKAGE>'},
    'ace2': {'forcing_dir': '<path_model>/forcing_data/'},
}
RAOBS_DERIVED = {'raobs_time_tolerance_hours': _HALF, 'raobs_station_capacity': _COUNT}
AIRCRAFT_DERIVED = {'aircraft_time_tolerance_hours': _HALF, 'aircraft_capacity': _COUNT}
RADIANCE_DERIVED = {'time_tolerance_hours': _HALF, 'capacity': _COUNT, 'sigma_o': "<the bundle's>"}
_VARBC_DERIVED = {'predictors': '<radiance_bias.default_predictors>',
                  'channels': '<assimilated and monitored, without the anchors>'}


def fill(exp):
    """Set every default that does not depend on the run, in place. For
    `load_config`, after its checks (they need to see what the config sets)."""
    def put(defaults, prefix=''):
        for key, value in defaults.items():
            exp.setdefault(prefix + key, copy.deepcopy(value))

    put(DEFAULTS)
    put(BACKEND[exp['model_backend']])
    if exp['jb_samples']:
        put(JB)
    if exp['weak_constraint']:
        exp['weak_constraint'] = {'learn_rate_factor': 1.0, **exp['weak_constraint']}
    if exp['raobs_enabled']:
        import long_window_4dvar_utils as utils
        import raobs_parquet
        put(RAOBS)
        # merged by variable, as get_raobs does; the RH table is replaced as a whole
        for key, table in (('raobs_error_std', utils.RAOBS_TUV_ERROR_STD), ('raobs_bg_check', utils.RAOBS_BG_CHECK),
                           ('raobs_physical_bounds', raobs_parquet._RAOBS_PHYSICAL_BOUNDS)):
            exp[key] = copy.deepcopy({**table, **(exp.get(key) or {})})
        exp['raobs_q_error_rh_percent'] = dict(exp.get('raobs_q_error_rh_percent') or utils.RAOBS_Q_ERROR_RH_PERCENT)
    if exp['aircraft_enabled']:
        import long_window_4dvar_utils as utils
        put(AIRCRAFT)
        exp['aircraft_bg_check'] = copy.deepcopy({**utils.AIRCRAFT_BG_CHECK, **(exp.get('aircraft_bg_check') or {})})
    for sensor in radiance_obs.enabled_sensors(exp):
        put(RADIANCE, sensor + '_')
        put({f'{k}_channels': v for k, v in radiance_obs.DEFAULT_CHANNELS[sensor].items()}, sensor + '_')
        varbc = exp.get(sensor + '_varbc')      # None: on for a raw decoder, known once the bundle is read
        if varbc is True or isinstance(varbc, dict):
            exp[sensor + '_varbc'] = {**copy.deepcopy(radiance_bias.DEFAULTS), **({} if varbc is True else varbc)}


def _plain(x):
    """Tuples and numpy values as what YAML writes plainly."""
    if isinstance(x, dict):
        return {_plain(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


def resolve(exp, windows):
    """`load_config`'s (exp, windows) as one plain dict, with the defaults
    that depend on the run in words. For reading and comparing: the
    observation keys are the solver's flat ones, so it is not an input config."""
    exp, windows = _plain(exp), _plain(windows)
    exp.pop('observations', None)               # flattened by load_config
    words = {**DERIVED, **BACKEND_DERIVED.get(exp['model_backend'], {})}
    if exp['raobs_enabled']:
        words.update(RAOBS_DERIVED)
    if exp['aircraft_enabled']:
        words.update(AIRCRAFT_DERIVED)
    for sensor in radiance_obs.enabled_sensors(exp):
        words.update({f'{sensor}_{k}': v for k, v in RADIANCE_DERIVED.items()})
        varbc = exp.get(sensor + '_varbc')
        if varbc is None and exp[sensor + '_monitor_only']:
            varbc = exp[sensor + '_varbc'] = False
        elif varbc is None:
            varbc = {'enabled': '<if the decoder was trained on raw brightness temperatures>', **radiance_bias.DEFAULTS}
        if varbc is not False:
            exp[sensor + '_varbc'] = _plain({**_VARBC_DERIVED, **varbc})
    for key, text in words.items():
        if exp.get(key) is None:
            exp[key] = text
    if exp['weak_constraint']:
        exp['weak_constraint'].setdefault('weight_decay', "<the window's weight_decay>")
    for w in windows.values():
        w.setdefault('dt_obs', w['dt_verif'])
    return {'exp': exp, 'windows': windows}


class _Dumper(yaml.SafeDumper):
    """One key per line; lists and tables with number keys (by pressure, channel, ...) inline."""

    def ignore_aliases(self, data):
        return True


_Dumper.add_representer(dict, lambda d, x: d.represent_mapping(
    'tag:yaml.org,2002:map', x, flow_style=bool(x) and not any(isinstance(k, str) for k in x)))
_Dumper.add_representer(list, lambda d, x: d.represent_sequence('tag:yaml.org,2002:seq', x, flow_style=True))


def to_yaml(resolved):
    """Sorted, made to be diffed."""
    return yaml.dump(resolved, Dumper=_Dumper, sort_keys=True, width=110)


def write(exp, windows, path):
    with open(path, 'w') as f:
        f.write('# every config value of this run, defaults included (src/resolved_config.py); not an input config\n')
        f.write(to_yaml(resolve(exp, windows)))


if __name__ == '__main__':
    import long_window_4dvar_utils
    if len(sys.argv) != 2:
        sys.exit('usage: python src/resolved_config.py CONFIG')
    loaded = long_window_4dvar_utils.load_config(sys.argv[1])
    if loaded[0] is None:
        sys.exit(1)
    print(to_yaml(resolve(*loaded)), end='')
