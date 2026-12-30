"""load_config / get_window: every tracked config loads, and the validation
rules that guard against silent misconfiguration still fire."""

import glob
import os

import pytest
import yaml

import long_window_4dvar_utils as utils

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIGS_DIR = os.path.join(REPO_ROOT, 'configs')
TRACKED_CONFIGS = sorted(glob.glob(os.path.join(CONFIGS_DIR, 'config_test_*.yml'))
                         + [os.path.join(CONFIGS_DIR, 'config.yml.template')])

WINDOW = {'n_verif': 4, 'dt_verif': 6, 'learn_rate': 1e-3, 'weight_decay': 0.0, 'max_epoch': 10,
          'warmup_steps': 0, 'start_factor': 1.0, 'end_factor': 1.0, 'suffix': ''}


def write_config(tmp_path, windows=None, **exp):
    exp = {
        'model_backend': 'aifs', 'exp_name': 'unit', 'path_output': './output/',
        'observations': {'psobs': {'path': './psobs'}}, **exp,
    }
    path = tmp_path / 'config.yml'
    path.write_text(yaml.safe_dump({'exp': exp, 'windows': windows or {'1': dict(WINDOW)}}))
    return str(path)


@pytest.mark.parametrize('path', TRACKED_CONFIGS, ids=os.path.basename)
def test_tracked_configs_load(path):
    exp, windows = utils.load_config(path)
    assert exp['path_output'].endswith(exp['exp_name'] + '/')
    for name in windows:
        utils.get_window(dict(exp), name, windows)


def test_path_output_includes_exp_name(tmp_path):
    exp, _ = utils.load_config(write_config(tmp_path))
    assert exp['path_output'] == './output/unit/'


def test_missing_file_returns_none(tmp_path):
    assert utils.load_config(str(tmp_path / 'nope.yml')) == (None, None)


@pytest.mark.parametrize('exp, match', [
    ({'model_backend': 'gpt'}, 'model_backend'),
    ({'n_init': 4}, 'cycle: True'),
    ({'jc_ps_sigma': 0.1}, 'jc_ps_sigma has been removed'),
    ({'jc_ps_weight': -1}, 'jc_ps_weight must be > 0'),
    ({'jc_z_weight': -1}, 'jc_z_weight must be > 0'),
    ({'jb_samples': 'x.pt'}, r'jb_samples .*only implemented for the .*got .aifs.'),
    ({'jb_weight': 2.0}, 'jb_samples is not'),
    ({'obs_density_box_deg': -5}, 'obs_density_box_deg'),
    ({'ps_operator': 'ps_native'}, r"ps_operator='ps_native' is only supported for .*got .aifs."),
    ({'model_backend': 'fcn3', 'reset_skt_ocean': True}, 'reset_skt_ocean'),
    ({'model_backend': 'fcn3', 'ps_operator': 'ps'}, "ps_operator='ps'"),
    ({'model_backend': 'ace2', 'ps_operator': 'ps'}, "ps_operator='ps'"),
    ({'model_backend': 'fcn3', 'autocast_dtype': 'bf16'}, 'not implemented'),
    ({'autocast_dtype': 'int8'}, 'must be one of'),
    ({'model_backend': 'ace2', 'dry_mass_fixer': True}, 'dry_mass_fixer'),
    ({'observations': {'bogus': {}}}, "unknown keys \\['bogus'\\]"),
    ({'observations': {'psobs': {'bogus': 1}}}, 'observations.psobs has unknown keys'),
    ({'observations': {}}, 'observations.psobs.path is required'),
    ({'observations': {'psobs': {'path': None}}}, 'observations.psobs.path is required'),
    ({'observations': {'psobs': {'path': '  '}}}, 'observations.psobs.path is required'),
    ({'observations': {'psobs': {'path': './psobs'}, 'raobs': {'enabled': True, 'bogus': 1}}},
     'observations.raobs has unknown keys'),
    ({'model_backend': 'fcn3', 'observations': {'psobs': {'path': './psobs'}, 'raobs': {'enabled': True}}},
     r"observations.raobs.enabled is only supported for model_backend in .*got 'fcn3'"),
    ({'observations': {'psobs': {'path': './psobs'}, 'raobs': {'enabled': True, 'variables': ['bogus']}}},
     r"observations.raobs.variables entries must be a subset of .*got unsupported entries \['bogus'\]"),
    ({'observations': {'psobs': {'path': './psobs'}, 'raobs': {'enabled': True, 'variables': []}}},
     'observations.raobs.variables must be non-empty'),
    # tuv_bg_check/q_bg_check (flat scalar fallbacks) were removed --
    # bg_check (per-variable, see below) is the only mechanism now.
    ({'observations': {'psobs': {'path': './psobs'}, 'raobs': {'enabled': True, 'tuv_bg_check': 8.0}}},
     'observations.raobs has unknown keys'),
    ({'observations': {'psobs': {'path': './psobs'}, 'raobs': {'enabled': True, 'q_bg_check': 8.0}}},
     'observations.raobs has unknown keys'),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'error_std': {'t': {1000.: -1.0}}}}},
     r"observations.raobs.error_std\['t'\]\[1000.0\] must be positive and finite"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'error_std': {'t': {-1.0: 1.2}}}}},
     r"observations.raobs.error_std\['t'\] has a non-positive/non-finite pressure key -1.0"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'q_error_rh_percent': {1000.: -1.0}}}},
     r"observations.raobs.q_error_rh_percent\[1000.0\] must be positive and finite"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'bg_check': {'z': {'threshold': 7.0}}}}},
     r"observations.raobs.bg_check keys must be a subset of .*got \['z'\]"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'bg_check': {'t': {'absolute': 9.0}}}}},
     r"observations.raobs.bg_check\['t'\] must be null or a dict with a 'threshold' key"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'bg_check': {'t': {'threshold': 7.0, 'bogus': 1}}}}},
     r"observations.raobs.bg_check\['t'\] has unknown keys \['bogus'\]"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'bg_check': {'t': {'threshold': -7.0}}}}},
     r"observations.raobs.bg_check\['t'\].threshold must be positive and finite"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'bg_check': {'t': {'threshold': 7.0, 'absolute': 0.0}}}}},
     r"observations.raobs.bg_check\['t'\].absolute must be positive and finite"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'vertical_interpolation': 'bogus'}}},
     r"observations.raobs.vertical_interpolation must be 'exact', 'nearest', or 'log-linear', got 'bogus'"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'physical_bounds': {'z': [0., 1.]}}}},
     r"observations.raobs.physical_bounds keys must be a subset of .*got \['z'\]"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'physical_bounds': {'t': 195.}}}},
     r"observations.raobs.physical_bounds\['t'\] must be a 2-element \[min, max\]"),
    ({'observations': {'psobs': {'path': './psobs'},
                       'raobs': {'enabled': True, 'physical_bounds': {'t': [327., 195.]}}}},
     r"observations.raobs.physical_bounds\['t'\] must be finite with min < max"),
    ({'weak_constraint': {'every_hours': 24, 'warm_handoff': True}}, r"weak_constraint.warm_handoff is gone"),
    ({'weak_constraint': {'every_hours': 24, 'bogus': 1}}, r"weak_constraint has unknown keys \['bogus'\]"),
    ({'weak_constraint': {'learn_rate_factor': 0.5}}, r"weak_constraint must be a mapping with every_hours"),
])
def test_invalid_configs_rejected(tmp_path, exp, match):
    with pytest.raises(ValueError, match=match):
        utils.load_config(write_config(tmp_path, **exp))


def test_observations_psobs_resolved_to_flat_keys(tmp_path):
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={'psobs': {
            'path': '/archive/root', 'nobs_max': 1234, 'use_source_error': True,
            'quality_mark_max': 2,
        }},
    ))
    assert exp['obspath'] == '/archive/root'
    assert exp['nobs_max'] == 1234
    assert exp['psobs_use_source_error'] is True
    assert exp['psobs_quality_mark_max'] == 2
    assert exp['psobs_time_tolerance_hours'] == 0.5  # left unset -> the default (resolved_config.py)


def test_observations_raobs_resolved_to_flat_keys(tmp_path):
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={
            'psobs': {'path': './psobs'},
            'raobs': {
                'enabled': True, 'variables': ['temperature', 'u_component_of_wind'],
                'quality_mark_max': 2, 'bg_check': {'q': None, 't': {'threshold': 3.5}},
                'use_drift_time': True, 'use_drift_position': True,
                'physical_bounds': {'t': [100., 400.]},
            },
        },
    ))
    assert exp['raobs_enabled'] is True
    assert exp['raobs_variables'] == ['temperature', 'u_component_of_wind']
    assert exp['raobs_quality_mark_max'] == 2
    # variables left out keep their default entry
    assert exp['raobs_bg_check'] == {**utils.RAOBS_BG_CHECK, 'q': None, 't': {'threshold': 3.5}}
    assert exp['raobs_physical_bounds'].pop('t') == [100., 400.]
    assert set(exp['raobs_physical_bounds']) == {'q', 'u', 'v'}
    assert exp['raobs_use_drift_time'] is True
    assert exp['raobs_use_drift_position'] is True
    assert exp['raobs_path'] == exp['obspath']  # defaults to psobs's resolved path
    assert exp['raobs_vertical_interpolation'] == 'exact'  # left unset -> defaults to today's behavior


def test_observations_raobs_use_drift_position_on_by_default(tmp_path):
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={
            'psobs': {'path': './psobs'},
            'raobs': {'enabled': True},
        },
    ))
    assert exp['raobs_use_drift_position'] is True


@pytest.mark.parametrize('vertical_interpolation', ['exact', 'nearest', 'log-linear'])
def test_observations_raobs_vertical_interpolation_accepted(tmp_path, vertical_interpolation):
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={
            'psobs': {'path': './psobs'},
            'raobs': {'enabled': True, 'vertical_interpolation': vertical_interpolation},
        },
    ))
    assert exp['raobs_vertical_interpolation'] == vertical_interpolation


def test_observations_raobs_error_std_table_accepted(tmp_path):
    # error_std may be a per-variable {hPa: value} table (same convention
    # as q_error_rh_percent) instead of a flat scalar -- e.g. a UFO/GSI sonde
    # error table (PR #29's review comment).
    table = {1000.: 1.2, 500.: 0.8, 10.: 1.5}
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={
            'psobs': {'path': './psobs'},
            'raobs': {'enabled': True, 'error_std': {'t': table, 'u': 2.0}},
        },
    ))
    assert exp['raobs_error_std'] == {'t': table, 'u': 2.0, 'v': utils.RAOBS_TUV_ERROR_STD['v']}


def test_observations_raobs_q_error_rh_percent_table_accepted(tmp_path):
    # q's own {hPa: percent} RH-error table override -- GSI's real
    # mechanism (RH_fraction * qsat(background)), replacing the previous
    # Desroziers-based q_error_g_kg (PR #29 review discussion).
    table = {1000.: 10., 500.: 15., 10.: 20.}
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={
            'psobs': {'path': './psobs'},
            'raobs': {'enabled': True, 'q_error_rh_percent': table},
        },
    ))
    assert exp['raobs_q_error_rh_percent'] == table


def test_observations_raobs_bg_check_accepted(tmp_path):
    # UFO's per-variable gross-check form (PR #29's review comment):
    # threshold + an optional absolute limit, per variable -- the only
    # background-check mechanism (no separate flat-scalar fallback).
    # `null` for a listed variable disables the check entirely for it.
    cfg = {'t': {'threshold': 7.0, 'absolute': 9.0}, 'q': {'threshold': 8.0}, 'u': None}
    exp, _ = utils.load_config(write_config(
        tmp_path, observations={'psobs': {'path': './psobs'}, 'raobs': {'enabled': True, 'bg_check': cfg}},
    ))
    assert exp['raobs_bg_check'] == {**cfg, 'v': utils.RAOBS_BG_CHECK['v']}


def test_observations_raobs_disabled_by_default(tmp_path):
    exp, _ = utils.load_config(write_config(tmp_path))
    assert exp['raobs_enabled'] is False


@pytest.mark.parametrize('backend', ['aurora', 'ace2', 'ngcm', 'neuralgcm', 'graphcast'])
def test_raobs_enabled_backends_accepted(tmp_path, backend):
    extra = {}
    if backend == 'ngcm':
        extra = {'ngcm_exp': 'x', 'ngcm_step': 1, 'ngcm_data': 'y'}
    elif backend == 'neuralgcm':
        extra = {'neuralgcm_checkpoint': 'x', 'neuralgcm_input_dir': 'y'}
    elif backend == 'graphcast':
        extra = {'graphcast_checkpoint': 'x', 'graphcast_stats_dir': 'y', 'graphcast_input_dir': 'z'}
    exp, _ = utils.load_config(write_config(
        tmp_path, model_backend=backend,
        observations={'psobs': {'path': './psobs'}, 'raobs': {'enabled': True}},
        **extra,
    ))
    assert exp['raobs_enabled'] is True


def test_get_raobs_rejects_specific_humidity_for_total_water_checkpoint():
    """get_raobs must reject raobs.variables including specific_humidity
    against a checkpoint whose native humidity is specific_total_water
    (vapor + cloud condensate) -- not comparable to a real radiosonde's
    vapor-only specific humidity (the released ACE2-ERA5 checkpoint; see
    docs/integrate_multiple_parquetobs.md's ACE2-specific caveat). Must
    fire before any archive I/O, so a fake model with no other backend
    behavior is enough."""
    class FakeModel:
        humidity_family = 'specific_total_water'

    exp = {'raobs_enabled': True, 'raobs_variables': ['temperature', 'specific_humidity'],
           'dt_obs': 6, 'date': '2015-01-01T00'}
    with pytest.raises(ValueError, match='specific_total_water'):
        utils.get_raobs(exp, FakeModel(), utils.get_logger(), None, {'step_lo': [0]})


def test_get_raobs_allows_tuv_for_total_water_checkpoint():
    """The same checkpoint must NOT be rejected for t/u/v-only raobs --
    only specific_humidity is the problem. The guard passing through
    cleanly is confirmed by failing later, on model.pressure_levels (which
    a real backend would have, but FakeModel deliberately doesn't) --
    not on the humidity_family check."""
    class FakeModel:
        humidity_family = 'specific_total_water'

    exp = {'raobs_enabled': True, 'raobs_variables': ['temperature'],
           'dt_obs': 6, 'date': '2015-01-01T00'}
    with pytest.raises(AttributeError, match='pressure_levels'):
        utils.get_raobs(exp, FakeModel(), utils.get_logger(), None, {'step_lo': [0]})


def test_get_raobs_error_std_null_treated_as_omitted(tmp_path):
    """An explicit observations.raobs.error_std: null passes config
    validation (it's just a dict value) but must not crash get_raobs's
    dict-merge with the default table -- treated the same as omitted
    (PR #29's review comment)."""
    import numpy as np
    import torch
    from datetime import datetime
    from test_raobs_parquet import write_cycle, report, level

    t0 = datetime(2015, 1, 1, 0)
    write_cycle(tmp_path, t0, [report(1, time=t0)], [level(1, pressure=850., temperature=10.)])

    class FakeModel:
        device = torch.device('cpu')

        def pressure_levels(self, base):
            return np.array([850.], dtype=np.float32)

    class FakeGridInterp:
        def weights(self, lon, lat, k=4, device=None):
            return torch.zeros(k, dtype=torch.int64), torch.full((k,), 1. / k)

    exp = {
        'raobs_enabled': True, 'raobs_variables': ['temperature'],
        'dt_obs': 6, 'date': '2015-01-01T00', 'raobs_path': str(tmp_path), 'obspath': str(tmp_path),
        'raobs_error_std': None,
    }
    raobs_traj = utils.get_raobs(
        exp, FakeModel(), utils.get_logger(), FakeGridInterp(),
        {'step_lo': [0], 'alpha': [0.0], 'n_steps': 1},
    )
    expected = utils._interp_level_table(utils.RAOBS_TUV_ERROR_STD['t'], [850.])[0]
    assert raobs_traj['error_t'].item() == pytest.approx(expected)


def test_get_raobs_q_error_rh_percent_table_not_merged_with_defaults(tmp_path):
    """A configured raobs.q_error_rh_percent table REPLACES the default
    wholesale -- merging it knot-by-knot with RAOBS_Q_ERROR_RH_PERCENT
    would leave default pressure knots (almost certainly including 850
    hPa itself, a standard mandatory level) sitting between the user's
    own two entries, so interpolating at 850 would return the DEFAULT
    table's own value there instead of interpolating between the user's
    1000/500 hPa entries (PR #29's review comment)."""
    import math
    import numpy as np
    import torch
    from datetime import datetime
    from test_raobs_parquet import write_cycle, report, level
    from raobs_parquet import _saturation_specific_humidity

    t0 = datetime(2015, 1, 1, 0)
    write_cycle(tmp_path, t0, [report(1, time=t0)], [
        level(1, pressure=850., background_temperature=20., background_pressure=1000.)])

    class FakeModel:
        device = torch.device('cpu')

        def pressure_levels(self, base):
            return np.array([850.], dtype=np.float32)

    class FakeGridInterp:
        def weights(self, lon, lat, k=4, device=None):
            return torch.zeros(k, dtype=torch.int64), torch.full((k,), 1. / k)

    exp = {
        'raobs_enabled': True, 'raobs_variables': ['specific_humidity'],
        'dt_obs': 6, 'date': '2015-01-01T00', 'raobs_path': str(tmp_path), 'obspath': str(tmp_path),
        'raobs_q_error_rh_percent': {1000.: 20., 500.: 10.},
    }
    raobs_traj = utils.get_raobs(
        exp, FakeModel(), utils.get_logger(), FakeGridInterp(),
        {'step_lo': [0], 'alpha': [0.0], 'n_steps': 1},
    )
    tp = [math.log(500.), math.log(1000.)]
    tv = [10., 20.]
    expected_rh_fraction = np.interp(math.log(850.), tp, tv) / 100.
    expected = expected_rh_fraction * _saturation_specific_humidity(293.15, 850.)
    assert raobs_traj['default_error_q'].item() == pytest.approx(expected, rel=1e-6)


def test_get_raobs_physical_bounds_merged_per_variable(tmp_path):
    """Unlike q_error_rh_percent's pressure-knot table, each
    observations.raobs.physical_bounds entry is a complete, self-
    contained [min, max] -- get_raobs merges a configured override
    per-variable-key with the default table (_RAOBS_PHYSICAL_BOUNDS),
    rather than replacing it wholesale: overriding 't' alone must leave
    'q's own default bound (<=0.035 kg/kg) untouched."""
    import numpy as np
    import torch
    from datetime import datetime
    from test_raobs_parquet import write_cycle, report, level

    t0 = datetime(2015, 1, 1, 0)
    write_cycle(tmp_path, t0, [report(1, time=t0)], [
        level(1, pressure=850., temperature=300., q=50000.)])  # 573 K, 0.05 kg/kg

    class FakeModel:
        device = torch.device('cpu')

        def pressure_levels(self, base):
            return np.array([850.], dtype=np.float32)

    class FakeGridInterp:
        def weights(self, lon, lat, k=4, device=None):
            return torch.zeros(k, dtype=torch.int64), torch.full((k,), 1. / k)

    exp = {
        'raobs_enabled': True, 'raobs_variables': ['temperature', 'specific_humidity'],
        'dt_obs': 6, 'date': '2015-01-01T00', 'raobs_path': str(tmp_path), 'obspath': str(tmp_path),
        'raobs_physical_bounds': {'t': [100., 600.]},
    }
    raobs_traj = utils.get_raobs(
        exp, FakeModel(), utils.get_logger(), FakeGridInterp(),
        {'step_lo': [0], 'alpha': [0.0], 'n_steps': 1},
    )
    assert raobs_traj['mask_t'].item()  # 573 K rescued by the widened override
    assert not raobs_traj['mask_q'].item()  # q's default bound (<=0.035 kg/kg) still applies


def test_ace2_defaults_to_ps_native(tmp_path):
    exp, _ = utils.load_config(write_config(tmp_path, model_backend='ace2'))
    assert exp['ps_operator'] == 'ps_native'


def test_autocast_alias_normalized(tmp_path):
    exp, _ = utils.load_config(write_config(tmp_path, aifs_autocast_dtype='bf16'))
    assert exp['autocast_dtype'] == 'bfloat16' and 'aifs_autocast_dtype' not in exp


def test_get_window_defaults_dt_obs(tmp_path):
    exp, windows = utils.load_config(write_config(tmp_path))
    exp = utils.get_window(exp, '1', windows)
    assert (exp['dt_obs'], exp['window_name'], exp['n_verif']) == (6, '24', 4)


@pytest.mark.parametrize('dt_obs', [4, 5])
def test_get_window_rejects_bad_dt_obs(tmp_path, dt_obs):
    exp, windows = utils.load_config(write_config(tmp_path, windows={'1': {**WINDOW, 'dt_obs': dt_obs}}))
    with pytest.raises(ValueError, match='dt_obs'):
        utils.get_window(exp, '1', windows)


def _aircraft_config(tmp_path, backend='aifs', **aircraft):
    return write_config(tmp_path, model_backend=backend, observations={
        'psobs': {'path': './psobs'},
        'aircraft': {'enabled': True, 'path': './acft_profiles', **aircraft},
    })


def test_observations_aircraft_resolved_to_flat_keys(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(
        tmp_path, quality_mark_max={'q': 9}, report_types=[333], frozen_qc=True))
    assert exp['aircraft_enabled'] is True
    assert exp['aircraft_path'] == './acft_profiles'
    assert exp['aircraft_variables'] == [
        'temperature', 'u_component_of_wind', 'v_component_of_wind', 'specific_humidity']
    assert exp['aircraft_quality_mark_max'] == {'t': 3, 'u': 3, 'v': 3, 'q': 9}
    assert exp['aircraft_report_types'] == [333]
    assert exp['aircraft_frozen_qc'] is True
    # GDASApp defaults resolved in full
    assert exp['aircraft_error_std']['t'][130][800.] == 1.7 and exp['aircraft_error_std']['u'][235] == 3.0
    assert exp['aircraft_error_inflation']['t_climb'] == {'min_rate_ms': 30., 'factor': 1.5}
    assert exp['aircraft_wind_gross_check']['cgross'][233] == 7.5


def test_observations_aircraft_scalar_and_null_quality_mark(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(tmp_path, quality_mark_max=None))
    assert exp['aircraft_quality_mark_max'] == {'t': None, 'u': None, 'v': None, 'q': None}
    exp, _ = utils.load_config(_aircraft_config(tmp_path, quality_mark_max=5))
    assert exp['aircraft_quality_mark_max'] == {'t': 5, 'u': 5, 'v': 5, 'q': 5}


def test_observations_aircraft_disabled_by_default(tmp_path):
    exp, _ = utils.load_config(write_config(tmp_path))
    assert exp['aircraft_enabled'] is False


@pytest.mark.parametrize('aircraft, backend, match', [
    ({'path': None}, 'aifs', 'aircraft.path is required'),     # explicit null (or a bare `path:`)
    ({'path': ''}, 'aifs', 'aircraft.path is required'),
    ({}, 'fcn3', 'only supported for model_backend'),
    ({'path': './psobs'}, 'aifs', 'acft_profiles parquet archive, not the psobs'),
    ({'variables': ['pressure']}, 'aifs', 'subset of'),
    ({'variables': []}, 'aifs', 'non-empty'),
    # removed 2026-12-09 with UFO aircraft_gfs_qc.yaml's QC: now unknown keys
    ({'qc_reference': 'gdasapp'}, 'aifs', 'unknown keys'),
    ({'wind_direction_check': None}, 'aifs', 'unknown keys'),
    ({'quality_mark_max': {'w': 3}}, 'aifs', 'quality_mark_max keys'),
    ({'quality_mark_max': -1}, 'aifs', 'non-negative integer'),
    ({'bg_check': {'t': {'absolute': 5.}}}, 'aifs', "'threshold' key"),
    ({'bg_check': {'u': {'threshold': 6., 'limit': 1.}}}, 'aifs', 'unknown keys'),
    ({'physical_bounds': {'t': [195., 327.]}}, 'aifs', 'unknown keys'),
    ({'error_std': {'t': {230: 1.0}}}, 'aifs', 'ObsType integer in 100-199'),
    ({'error_std': {'w': {230: 1.0}}}, 'aifs', 'error_std keys'),
    ({'error_inflation': {'t_climb': {'min_rate_ms': 30.}}}, 'aifs', 'exactly the keys'),
    ({'error_inflation': {'quality_mark': {'marks': [3], 'factor': 0.}}}, 'aifs', 'factor must be a positive'),
    ({'bg_check': {'t': {'threshold': 7., 'quality_marks': 3}}}, 'aifs', 'list of integer quality marks'),
    ({'wind_gross_check': {'cgross': {130: 6.}}}, 'aifs', 'wind ObsTypes'),
    ({'wind_gross_check': {'error_min': 7.}}, 'aifs', 'error_min must not exceed error_max'),
    ({'wind_gross_check': {'bogus': 1}}, 'aifs', 'wind_gross_check has unknown keys'),
    ({'time_tolerance_hours': -1.}, 'aifs', 'positive and finite'),
    ({'bogus': 1}, 'aifs', 'unknown keys'),
    ({'vertical_interpolation': 'linear'}, 'aifs', "'exact', 'nearest', or 'log-linear'"),
    ({'pressure_match_tolerance_hpa': 0.}, 'aifs', 'pressure_match_tolerance_hpa must be positive'),
    ({'obs_density_box_deg': -5.}, 'aifs', r'aircraft.obs_density_box_deg must be >= 0'),
    ({'obs_density_box_deg': 200.}, 'aifs', 'at most 180'),
    ({'bias_correction': {'enabled': True, 'bogus': 1}}, 'aifs', 'bias_correction has unknown keys'),
    ({'bias_correction': {'enabled': True, 'predictors': ['rate3']}}, 'aifs', 'predictors must be'),
    ({'bias_correction': {'enabled': True, 'prior_std': 1.}}, 'aifs', 'bias_correction has unknown keys'),
    ({'bias_correction': {'enabled': True, 'learn_rate': -1.}}, 'aifs', 'learn_rate must be a number > 0'),
    ({'bias_correction': {'enabled': True, 'minimal_required_obs_number': -1}}, 'aifs',
     'minimal_required_obs_number'),
    ({'bias_correction': {'enabled': True, 'inflation_ratio': 0.5}}, 'aifs', 'must be a number >= 1'),
    ({'bias_correction': {'enabled': True, 'variance_range': [10., 1.]}}, 'aifs', 'variance_range'),
    ({'bias_correction': {'enabled': True}, 'variables': ['u_component_of_wind', 'v_component_of_wind']},
     'aifs', "needs 'temperature'"),
])
def test_observations_aircraft_invalid_rejected(tmp_path, aircraft, backend, match):
    with pytest.raises(ValueError, match=match):
        utils.load_config(_aircraft_config(tmp_path, backend=backend, **aircraft))


def test_observations_aircraft_path_key_required(tmp_path):
    path = write_config(tmp_path, observations={'psobs': {'path': './psobs'}, 'aircraft': {'enabled': True}})
    with pytest.raises(ValueError, match='aircraft.path is required'):
        utils.load_config(path)


def test_observations_aircraft_bias_correction_off_by_default(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(tmp_path))
    assert exp['aircraft_bias_correction']['enabled'] is False


def test_observations_aircraft_bias_correction_resolved(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(tmp_path, bias_correction={
        'enabled': True, 'predictors': ['rate', 'constant']}))
    bc = exp['aircraft_bias_correction']
    assert bc['enabled'] is True
    assert bc['predictors'] == ['constant', 'rate']  # canonical order
    # GDASApp aircraft.yaml.j2 values
    assert bc['minimal_required_obs_number'] == 20 and bc['variance_range'] == [1.0e-6, 10.0]
    assert bc['inflation_ratio'] == 1.1 and bc['inflation_ratio_small'] == 2.0
    assert bc['largest_analysis_variance'] == 1.0e4 and bc['new_record_variance'] == 1.0e4
    assert 'rate_error_threshold_ms' not in bc  # moved to error_inflation.t_climb
    assert bc['learn_rate'] == 0.01
    # one 24 h window (n_verif 4 x 6 h), no cycling: each ob in one window
    assert bc['hessian_factor'] == 1.0 and bc['hessian_factor_source'].startswith('overlap: no cycling')


@pytest.mark.parametrize('n_verif, dt_init, expected', [(20, 6, 0.05), (12, 6, 1 / 12), (12, 12, 1 / 6), (1, 6, 1.)])
def test_observations_aircraft_bias_hessian_factor_follows_windows(tmp_path, n_verif, dt_init, expected):
    path = write_config(tmp_path, windows={'5': {**WINDOW, 'n_verif': n_verif}}, cycle=True, n_init=10,
                        dt_init=dt_init, observations={
                            'psobs': {'path': './psobs'},
                            'aircraft': {'enabled': True, 'path': './acft_profiles',
                                         'bias_correction': {'enabled': True}}})
    bc = utils.load_config(path)[0]['aircraft_bias_correction']
    assert bc['hessian_factor'] == pytest.approx(expected)
    assert bc['hessian_factor_source'] == f'overlap: {dt_init:g} h cycle / {n_verif * 6:g} h window'


def test_observations_aircraft_bias_hessian_factor_override(tmp_path):
    path = write_config(tmp_path, windows={'5': {**WINDOW, 'n_verif': 20}}, cycle=True, n_init=10, dt_init=6,
                        observations={'psobs': {'path': './psobs'},
                                      'aircraft': {'enabled': True, 'path': './acft_profiles',
                                                   'bias_correction': {'enabled': True, 'hessian_factor': 1}}})
    bc = utils.load_config(path)[0]['aircraft_bias_correction']
    assert bc['hessian_factor'] == 1.0 and bc['hessian_factor_source'] == 'configured'


def test_observations_aircraft_vertical_and_density_defaults(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(tmp_path))
    assert exp['aircraft_vertical_interpolation'] == 'log-linear'
    assert exp['aircraft_pressure_match_tolerance_hpa'] == utils.AIRCRAFT_DEFAULT_PRESSURE_MATCH_TOLERANCE_HPA
    assert exp['aircraft_obs_density_box_deg'] == 0.0


def test_observations_aircraft_vertical_and_density_resolved(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(
        tmp_path, vertical_interpolation='exact', pressure_match_tolerance_hpa=5, obs_density_box_deg=5))
    assert exp['aircraft_vertical_interpolation'] == 'exact'
    assert exp['aircraft_pressure_match_tolerance_hpa'] == 5.0
    assert exp['aircraft_obs_density_box_deg'] == 5.0
    # the ps setting is a separate, top-level key and stays untouched
    assert exp['obs_density_box_deg'] == 0.0


BELOW_SURFACE_DEFAULTS = {
    'level_dlnp': 0.002553,
    'inflation_per_level': {'t': 8.0, 'u': 4.0, 'v': 4.0, 'q': 8.0},
    'max_depth_hpa': 10.0,
}


def test_observations_aircraft_below_surface_on_by_default(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(tmp_path))
    assert exp['aircraft_below_surface'] == BELOW_SURFACE_DEFAULTS


@pytest.mark.parametrize('value', [None, False])
def test_observations_aircraft_below_surface_can_be_turned_off(tmp_path, value):
    exp, _ = utils.load_config(_aircraft_config(tmp_path, below_surface=value))
    assert exp['aircraft_below_surface'] is None


def test_observations_aircraft_below_surface_defaults_and_overrides(tmp_path):
    for value in ({}, True):
        exp, _ = utils.load_config(_aircraft_config(tmp_path, below_surface=value))
        assert exp['aircraft_below_surface'] == BELOW_SURFACE_DEFAULTS
    exp, _ = utils.load_config(_aircraft_config(
        tmp_path, below_surface={'inflation_per_level': {'t': 2, 'q': None}, 'max_depth_hpa': None}))
    below = exp['aircraft_below_surface']
    assert below['inflation_per_level'] == {'t': 2.0, 'u': 4.0, 'v': 4.0, 'q': 0.0}
    assert below['max_depth_hpa'] is None and below['level_dlnp'] == 0.002553


@pytest.mark.parametrize('below_surface, match', [
    ('on', 'must be true, false, null or a dict'),
    ({'max_depth': 10.}, 'below_surface has unknown keys'),
    ({'level_dlnp': 0.}, 'level_dlnp must be positive'),
    ({'inflation_per_level': {'w': 1.}}, 'inflation_per_level keys'),
    ({'inflation_per_level': {'t': -1.}}, r"inflation_per_level\['t'\] must be >= 0"),
    ({'inflation_per_level': [8.]}, 'inflation_per_level must be a'),
    ({'max_depth_hpa': -1.}, 'max_depth_hpa must be >= 0'),
])
def test_observations_aircraft_below_surface_invalid(tmp_path, below_surface, match):
    with pytest.raises(ValueError, match=match):
        utils.load_config(_aircraft_config(tmp_path, below_surface=below_surface))


def test_observations_aircraft_below_surface_needs_surface_pressure():
    # set explicitly on a backend without surface pressure: an error ...
    with pytest.raises(ValueError, match="does not provide"):
        utils._resolve_aircraft_below_surface_config({}, 'graphcast')
    # ... while the default is simply off there
    assert utils._resolve_aircraft_below_surface_config(True, 'graphcast', explicit=False) is None
    assert utils._resolve_aircraft_below_surface_config(True, 'aifs', explicit=False) == BELOW_SURFACE_DEFAULTS


def test_observations_raobs_obs_density_box_deg(tmp_path):
    raobs = {'enabled': True}
    exp, _ = utils.load_config(write_config(tmp_path, observations={'psobs': {'path': './psobs'}, 'raobs': raobs}))
    assert exp['raobs_obs_density_box_deg'] == 0.0
    raobs['obs_density_box_deg'] = 5
    exp, _ = utils.load_config(write_config(tmp_path, observations={'psobs': {'path': './psobs'}, 'raobs': raobs}))
    assert exp['raobs_obs_density_box_deg'] == 5.0
    assert exp['obs_density_box_deg'] == 0.0
    raobs['obs_density_box_deg'] = -1
    with pytest.raises(ValueError, match=r'raobs.obs_density_box_deg must be >= 0'):
        utils.load_config(write_config(tmp_path, observations={'psobs': {'path': './psobs'}, 'raobs': raobs}))


@pytest.mark.parametrize('extra, match', [
    ({'aifs_ic_source': 'zarr'}, "'grib' or 'training_zarr'"),
    ({'aifs_zarr_paths': {'a.zarr': '/b/a.zarr'}}, 'only read with'),
    ({'model_backend': 'ace2', 'aifs_ic_source': 'training_zarr'}, 'model_backend: aifs only'),
    ({'reset_ocean_vars': ['siconc']}, 'set reset_skt_ocean'),
    ({'model_backend': 'fcn3', 'reset_all_vars': ['sd']}, 'aifs and aurora only'),
    ({'model_backend': 'ace2', 'hydrostatic_rebuild_z': True}, 'hydrostatic_rebuild_z'),
    ({'model_backend': 'fcn3', 'reset_sp_from_z': True}, 'reset_sp_from_z'),
    ({'hydrostatic_rebuild_z': True, 'hydrostatic_p_top': 0}, 'hydrostatic_p_top'),
    ({'hydrostatic_p_top': '100'}, 'hydrostatic_p_top'),
])
def test_aifs_ic_source_validation(tmp_path, extra, match):
    with pytest.raises(ValueError, match=match):
        utils.load_config(write_config(tmp_path, **extra))


def test_aifs_ic_reader_prefers_the_models_own_reader():
    """AIFS3ZarrModel carries its own reader (training zarrs); AIFS3Model names
    a module (aifs3_ic); AIFSModel neither (aifs_ic)."""
    class WithReader:
        ic_reader = object()

    class WithModule:
        ic_module = 'json'   # any importable module stands in for aifs3_ic

    assert utils._aifs_ic_reader(WithReader()) is WithReader.ic_reader
    assert utils._aifs_ic_reader(WithModule()).__name__ == 'json'


DENSITY_CONTROL_DEFAULTS = {'box_deg': 1.0, 'cap': 2.0, 'variables': ['t', 'u', 'v', 'q'], 'time_hours': None}


def test_observations_aircraft_density_control_off_by_default(tmp_path):
    exp, _ = utils.load_config(_aircraft_config(tmp_path))
    assert exp['aircraft_density_control'] is None
    for value in (None, False):
        exp, _ = utils.load_config(_aircraft_config(tmp_path, density_control=value))
        assert exp['aircraft_density_control'] is None


def test_observations_aircraft_density_control_defaults_and_overrides(tmp_path):
    for value in (True, {}):
        exp, _ = utils.load_config(_aircraft_config(tmp_path, density_control=value))
        assert exp['aircraft_density_control'] == DENSITY_CONTROL_DEFAULTS
    exp, _ = utils.load_config(_aircraft_config(
        tmp_path, density_control={'box_deg': 2, 'cap': 1, 'variables': ['u', 'v'], 'time_hours': 1}))
    assert exp['aircraft_density_control'] == {'box_deg': 2.0, 'cap': 1.0, 'variables': ['u', 'v'],
                                               'time_hours': 1.0}


@pytest.mark.parametrize('density_control, match', [
    ('on', 'must be true, false, null or a dict'),
    ({'box': 1.}, 'density_control has unknown keys'),
    ({'box_deg': 0.}, r'box_deg must be in \(0, 180\]'),
    ({'box_deg': 200.}, r'box_deg must be in \(0, 180\]'),
    ({'cap': 0}, 'cap must be positive'),
    ({'cap': True}, 'cap must be positive'),
    ({'variables': []}, 'variables must be a non-empty list'),
    ({'variables': ['w']}, 'variables must be a non-empty list'),
    ({'variables': ['t', 't']}, 'variables must be a non-empty list'),
    ({'time_hours': -1.}, 'time_hours must be positive'),
])
def test_observations_aircraft_density_control_invalid(tmp_path, density_control, match):
    with pytest.raises(ValueError, match=match):
        utils.load_config(_aircraft_config(tmp_path, density_control=density_control))


def test_observations_aircraft_density_control_excludes_obs_density_box_deg(tmp_path):
    with pytest.raises(ValueError, match='set only one'):
        utils.load_config(_aircraft_config(tmp_path, density_control={}, obs_density_box_deg=5.))
