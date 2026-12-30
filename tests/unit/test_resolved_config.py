"""src/resolved_config.py: its table holds every default the solver's code
applies, and what is written is what load_config returned."""

import ast
import copy
import glob
import importlib
import os

import pytest
import yaml

import long_window_4dvar_utils as utils
import radiance_bias
import radiance_obs
import resolved_config as rc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCES = sorted(glob.glob(os.path.join(REPO_ROOT, 'src', '*.py')))

# read with .get but not settings with a default:
REQUIRED = {'model_backend', 'dt_init', 'ngcm_exp', 'ngcm_step', 'path_model'}      # checked where they are used
RUN_STATE = {'wc_state', 'varbc_state', 'aircraft_bias_restart_file'}               # set by the solver
RESOLVED_EARLIER = {                                                               # by load_config, before `fill`
    'observations', 'raobs_enabled', 'raobs_variables', 'raobs_path', 'raobs_obs_density_box_deg',
    'raobs_error_std', 'raobs_bg_check', 'raobs_physical_bounds', 'raobs_q_error_rh_percent',
    'aircraft_enabled', 'aircraft_variables', 'aircraft_quality_mark_max', 'aircraft_bg_check',
    'aircraft_wind_gross_check', 'aircraft_error_std', 'aircraft_error_inflation', 'aircraft_vertical_interpolation',
    'aircraft_pressure_match_tolerance_hpa', 'aircraft_obs_density_box_deg', 'aircraft_below_surface',
    'aircraft_density_control', 'aircraft_bias_correction',
}
SENSOR_REQUIRED = {'path', 'bundle'}
SENSOR_CHANNELS = {'assimilate_channels', 'monitor_channels', 'emis_channels'}     # radiance_obs.DEFAULT_CHANNELS


def _table():
    """{key: the defaults listed for it} (a key may differ between backends)."""
    out = {}
    for d in (rc.DEFAULTS, rc.JB, rc.RAOBS, rc.AIRCRAFT, *rc.BACKEND.values()):
        for k, v in d.items():
            out.setdefault(k, []).append(v)
    return out


def _words():
    return {k for d in (rc.DERIVED, rc.RAOBS_DERIVED, rc.AIRCRAFT_DERIVED, *rc.BACKEND_DERIVED.values()) for k in d}


def _plain(x):
    return list(x) if isinstance(x, tuple) else x


def config_reads(source):
    """(reader, key, default node or None, line) of every exp.get('key'[, default]) and cfg('key'[, default])."""
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            continue
        f, default = node.func, node.args[1] if len(node.args) > 1 else None
        if (isinstance(f, ast.Attribute) and f.attr == 'get' and isinstance(f.value, ast.Name)
                and f.value.id in ('exp', 'exp_config')):
            yield 'exp', node.args[0].value, default, node.lineno
        elif isinstance(f, ast.Name) and f.id == 'cfg':
            yield 'cfg', node.args[0].value, default, node.lineno


def problems(source, namespace):
    """The reads that disagree with resolved_config's table."""
    table, words, out = _table(), _words(), []
    for reader, key, default, line in config_reads(source):
        if reader == 'cfg':
            listed = {k: [v] for k, v in rc.RADIANCE.items()}
            elsewhere = set(rc.RADIANCE_DERIVED) | SENSOR_REQUIRED | SENSOR_CHANNELS
        else:
            listed, elsewhere = table, words | REQUIRED | RUN_STATE | RESOLVED_EARLIER
        if key not in listed:
            if key not in elsewhere:
                out.append(f'line {line}: {key!r} is not in resolved_config.py')
            continue
        if default is None or key in ('autocast_dtype',):       # its one fallback is the deprecated alias's value
            continue
        value = _plain(eval(compile(ast.Expression(default), '<default>', 'eval'), dict(namespace)))
        # `x or {}` / `x or []` style empties mean the same as None
        if not any(value == _plain(v) or (not value and v is None and value is not False) for v in listed[key]):
            out.append(f'line {line}: {key!r} falls back to {value!r}, resolved_config.py says {listed[key]!r}')
    return out


@pytest.mark.parametrize('path', SOURCES, ids=os.path.basename)
def test_every_default_in_the_code_is_in_the_table(path):
    with open(path) as f:
        source = f.read()
    if not list(config_reads(source)):
        return
    name = os.path.splitext(os.path.basename(path))[0]
    # the driver runs on import; it has literal defaults only
    namespace = {} if name == 'long_window_4dvar' else vars(importlib.import_module(name))
    assert not problems(source, namespace)


def test_the_scan_catches_a_changed_and_a_missing_default():
    assert problems("exp.get('beta2', 0.99)", {}) == []
    assert 'falls back to 0.95' in problems("exp.get('beta2', 0.95)", {})[0]
    assert 'falls back to 3.0' in problems("cfg('bg_check', 3.0)", {})[0]
    assert "'new_key' is not in" in problems("exp.get('new_key', 1)", {})[0]
    assert "'new_key' is not in" in problems("cfg('new_key')", {})[0]


def test_the_table_agrees_with_the_modules():
    assert rc.BACKEND['aifs']['dry_mass_target_hpa'] == utils.DEFAULT_DRY_MASS_TARGET_HPA
    assert {b: d['autocast_dtype'] for b, d in rc.BACKEND.items() if 'autocast_dtype' in d} == utils._AUTOCAST_DEFAULT
    known = set(rc.RADIANCE) | set(rc.RADIANCE_DERIVED) | SENSOR_REQUIRED | SENSOR_CHANNELS | {'varbc'}
    assert set(radiance_obs.CONFIG_KEYS) == known
    assert set(radiance_bias.KEYS) == set(radiance_bias.DEFAULTS) | set(rc._VARBC_DERIVED)


def _load(tmp_path, **exp):
    window = {'n_verif': 4, 'dt_verif': 6}
    exp = {'model_backend': 'aifs', 'exp_name': 'unit', 'path_output': 'out/',
           'observations': {'psobs': {'path': 'psobs'}}, **exp}
    path = tmp_path / 'config.yml'
    path.write_text(yaml.safe_dump({'exp': exp, 'windows': {'1': window}}))
    return utils.load_config(str(path))


def test_the_config_wins_over_the_defaults(tmp_path):
    exp, _ = _load(tmp_path, beta2=0.5, weak_constraint={'every_hours': 12, 'learn_rate_factor': 3.0}, observations={
        'psobs': {'path': 'p', 'quality_mark_max': 2},
        'raobs': {'enabled': True, 'bg_check': {'t': {'threshold': 5.0}}},
        'atms': {'enabled': True, 'path': 'a', 'bundle': 'b', 'varbc': {'timescale_days': 5}},
        'iasi': {'enabled': True, 'path': 'a', 'bundle': 'b', 'varbc': False}})
    assert exp['beta1'] == 0.9 and exp['beta2'] == 0.5 and exp['psobs_quality_mark_max'] == 2
    assert exp['weak_constraint'] == {'every_hours': 12, 'learn_rate_factor': 3.0}
    assert exp['raobs_bg_check'] == {**utils.RAOBS_BG_CHECK, 't': {'threshold': 5.0}}
    assert exp['atms_varbc'] == {**radiance_bias.DEFAULTS, 'timescale_days': 5} and exp['iasi_varbc'] is False


def test_defaults_that_depend_on_the_run_are_not_put_in_the_live_config(tmp_path):
    """They would hide the value the code computes; the written file has them in words."""
    exp, windows = _load(tmp_path, observations={
        'psobs': {'path': 'p'}, 'raobs': {'enabled': True}, 'atms': {'enabled': True, 'path': 'a', 'bundle': 'b'}})
    before = copy.deepcopy((exp, windows))
    out = rc.resolve(exp, windows)
    assert (exp, windows) == before
    for key in ('nobs_max', 'raobs_time_tolerance_hours', 'atms_capacity', 'loss_variables'):
        assert key not in exp and out['exp'][key].startswith('<')
    assert 'atms_varbc' not in exp and 'raw brightness' in out['exp']['atms_varbc']['enabled']
    assert out['windows']['1']['dt_obs'] == 6 and 'observations' not in out['exp']


def test_filling_does_not_share_the_module_tables(tmp_path):
    exp, _ = _load(tmp_path, observations={'psobs': {'path': 'p'}, 'raobs': {'enabled': True}})
    exp['raobs_bg_check']['t']['threshold'] = -1
    assert utils.RAOBS_BG_CHECK['t']['threshold'] > 0


def test_written_file_reads_back(tmp_path):
    exp, windows = _load(tmp_path)
    path = tmp_path / 'resolved.yml'
    rc.write(exp, windows, path)
    assert yaml.safe_load(path.read_text()) == rc.resolve(exp, windows)
