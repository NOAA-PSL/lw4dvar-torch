"""The T1-TEND2Z golden test (tests/gpu/aifs_t1tend2z_golden.py): two 6-h
cycles of the full solver with the real 37-level AIFS model on a GPU, for
surface pressure alone (`ps`), for every observation type (`all`) and for
both with weak-constraint 4D-Var (`wc_ps`, `wc`), compared with
the golden files of the GPU it runs on: tests/data/golden/
aifs_t1tend2z_{ps,all,wc,wc_ps}.json (H100, GH200) or ..._mi300x.json.

Marked `gpu`: never run by `make check` or CI. Run it on an Ursa H100,
GH200 or MI300X:
  sbatch slurm/run_golden_aifs_t1tend2z.sh check
or with pytest in an env that has it: pytest -m gpu tests/gpu.

The CPU tests below (in `make check`) check that all variants' configs pass
the solver's config validation, that the tracked reference-run configs
(configs/config_golden_aifs_t1tend2z_{ps,all,wc,wc_ps}.yml) match the harness,
and that the aircraft variants (`acft`, `acft_varbc`, no golden files) differ
from `all` only by the aircraft block.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'golden')]
import aifs_t1tend2z_golden as golden  # noqa: E402
from golden_compare import compare, report  # noqa: E402


@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_configs_load(tmp_path, variant):
    import long_window_4dvar_utils as utils
    path, exp, windows = golden.config(tmp_path, variant, '/nonexistent/t1-tend2z.ckpt')
    loaded, loaded_windows = utils.load_config(path)
    assert loaded['hydrostatic_rebuild_z'] and loaded['reset_sp_from_z']
    assert loaded.get('raobs_enabled', False) == (variant in ('all', 'wc'))
    assert bool(loaded.get('weak_constraint')) == (variant in ('wc', 'wc_ps'))
    for name in loaded_windows:
        utils.get_window(dict(loaded), name, loaded_windows)


@pytest.mark.parametrize('case, sdate', [('jan2015', '2015-01-01T00'), ('may2015', '2015-05-01T00')])
@pytest.mark.parametrize('variant', golden.variants('jan2015'))
def test_2015_configs_load(tmp_path, variant, case, sdate):
    """The 2015 cases: the same settings as the golden runs, 2015 inputs, and
    `rad` = `all` + the three radiance sensors."""
    import long_window_4dvar_utils as utils
    path, exp, windows = golden.config(tmp_path, variant, '/nonexistent/t1-tend2z.ckpt', case=case)
    loaded, _ = utils.load_config(path)
    assert exp['sdate'] == sdate and golden.cycle_dates(case)[0] == sdate and 'aifs_zarr_paths' not in exp
    base = 'all' if variant in (*golden.RAD_VARIANTS, *golden.ACFT_VARIANTS) else variant
    _, exp_g, windows_g = golden.config(tmp_path, base, '/nonexistent/t1-tend2z.ckpt')
    differ = {k for k in exp.keys() | exp_g.keys() if exp.get(k) != exp_g.get(k)}
    assert differ == {'sdate', 'exp_name', 'aifs_zarr_paths', 'observations'} and windows == windows_g
    sensors = set(golden.RAD_SENSORS) if variant in golden.RAD_VARIANTS else set()
    added = {'aircraft'} if variant in golden.ACFT_VARIANTS else sensors
    assert set(exp['observations']) - set(exp_g['observations']) == added
    import radiance_obs
    assert set(radiance_obs.enabled_sensors(loaded)) == sensors


def test_rad_varbc_differs_from_rad_only_in_the_bias_correction(tmp_path):
    """`rad_varbc` = `rad` with raw-Tb obs files, decoders and error tables, and
    `varbc` in place of `scene_bc`: same channels, QC and held-out AMSU-A."""
    rad, new = (golden.config(tmp_path, v, '/nonexistent/t1-tend2z.ckpt', case='jan2015')[1]['observations']
                for v in ('rad', 'rad_varbc'))
    differ = {name: {k for k in rad[name].keys() | new[name].keys() if rad[name].get(k) != new[name].get(k)}
              for name in rad}
    assert differ == {'psobs': set(), 'raobs': set(), 'amsua': set(),
                      'atms': {'path', 'bundle', 'oberr_table', 'corr_r', 'scene_bc', 'varbc'},
                      'iasi': {'path', 'bundle', 'corr_r', 'varbc'}}
    assert not any({'scene_bc', 'extra_bc'} & set(new[s]) for s in golden.RAD_SENSORS)


@pytest.mark.parametrize('case', golden.CASES)
@pytest.mark.parametrize('variant', golden.ACFT_VARIANTS)
def test_acft_configs_load(tmp_path, variant, case):
    """acft / acft_varbc in every case: aircraft on at its defaults (below-surface
    check on, density_control off), VarBC only in acft_varbc with the overlap's
    hessian_factor (6 h / 120 h)."""
    import long_window_4dvar_utils as utils
    path, exp, _ = golden.config(tmp_path, variant, '/nonexistent/t1-tend2z.ckpt', case=case)
    loaded, _ = utils.load_config(path)
    assert loaded['aircraft_enabled'] and loaded['raobs_enabled']
    assert loaded['aircraft_path'] == os.environ.get('LW4DVAR_ACFT_PARQUET', golden.ACFT_PARQUET)
    assert loaded['aircraft_density_control'] is None and loaded['aircraft_below_surface'] is not None
    bc = loaded['aircraft_bias_correction']
    assert bc['enabled'] == (variant == 'acft_varbc')
    if bc['enabled']:
        assert bc['hessian_factor'] == pytest.approx(6 / 120)


@pytest.mark.parametrize('case', golden.CASES)
def test_acft_differs_from_all_only_by_the_aircraft_block(tmp_path, case):
    cfg = {v: golden.config(tmp_path / v, v, '/nonexistent/t1-tend2z.ckpt', case=case)
           for v in ('all', 'acft', 'acft_varbc')}
    _, all_exp, all_windows = cfg['all']
    _, acft_exp, acft_windows = cfg['acft']
    assert acft_windows == all_windows
    assert {k for k in all_exp.keys() | acft_exp.keys()
            if all_exp.get(k) != acft_exp.get(k)} == {'exp_name', 'observations', 'path_output', 'rpath'}
    observations = dict(acft_exp['observations'])
    assert observations.pop('aircraft') == golden.aircraft_block('acft')
    assert observations == all_exp['observations']


@pytest.mark.parametrize('case', golden.CASES)
def test_acft_varbc_differs_from_acft_only_in_the_bias_correction(tmp_path, case):
    (_, acft, acft_w), (_, varbc, varbc_w) = (
        golden.config(tmp_path / v, v, '/nonexistent/t1-tend2z.ckpt', case=case) for v in ('acft', 'acft_varbc'))
    assert varbc_w == acft_w
    assert {k for k in acft.keys() | varbc.keys()
            if acft.get(k) != varbc.get(k)} == {'exp_name', 'observations', 'path_output', 'rpath'}
    a, v = acft['observations'], varbc['observations']
    assert {k for k in a if a[k] != v[k]} == {'aircraft'} and set(a) == set(v)
    assert {k for k in a['aircraft'].keys() | v['aircraft'].keys()
            if a['aircraft'].get(k) != v['aircraft'].get(k)} == {'bias_correction'}
    assert v['aircraft']['bias_correction'] == {'enabled': True}


def test_aircraft_config_is_the_all_reference_plus_aircraft():
    """configs/config_test_aifs_t1tend2z_aircraft.yml (the acft block's source and a
    runnable experiment) stays the `all` reference config plus observations.aircraft."""
    import yaml
    import long_window_4dvar_utils as utils
    with open(golden.ACFT_CONFIG) as f:
        acft = yaml.safe_load(f)
    exp, windows = golden.tracked_config('all')
    assert acft['windows'] == windows
    aircraft = acft['exp']['observations'].pop('aircraft')
    assert aircraft == {'enabled': True, 'path': golden.ACFT_PARQUET}
    for key in ('exp_name', 'rpath'):
        assert acft['exp'].pop(key) != exp.pop(key)
    assert acft['exp'] == exp
    loaded, _ = utils.load_config(golden.ACFT_CONFIG)
    assert loaded['aircraft_enabled'] and not loaded['aircraft_bias_correction']['enabled']


@pytest.mark.parametrize('mode', ['check', 'regen'])
def test_check_and_regen_refuse_the_variants_without_golden_files(mode):
    with pytest.raises(SystemExit) as e:
        golden.main([mode, 'acft_varbc'])
    assert e.value.code == 2


def test_aircraft_summaries(tmp_path):
    """_aircraft (per variable and slot, bias-corrected t with VarBC) and
    _aircraft_bias (tails carried and updated this cycle)."""
    import json
    import numpy as np
    import xarray as xr
    dims = ('time', 'obs_slot')
    ds = xr.Dataset({
        't_available': (dims, [[1, 1, 0], [1, 0, 0]]), 't_used': (dims, [[1, 0, 0], [1, 0, 0]]),
        't_analysis_used': (dims, [[0, 0, 0], [1, 0, 0]]),
        't_omb': (dims, [[1., 5., np.nan], [-2., np.nan, np.nan]]),
        't_oma': (dims, [[np.nan] * 3, [-1., np.nan, np.nan]]),
        't_omb_bc': (dims, [[0.5, 4., np.nan], [-1., np.nan, np.nan]]),
        't_oma_bc': (dims, [[np.nan] * 3, [-0.5, np.nan, np.nan]]),
    })
    ds.to_netcdf(tmp_path / 'a.nc')
    t = golden._aircraft(str(tmp_path / 'a.nc'))['t']
    assert t['available'] == [2, 1] and t['background']['used'] == [1, 1]
    assert t['background']['innov_mean'] == [1., -2.] and t['analysis']['innov_mean'] == [None, -1.]
    assert t['background_bc']['innov_rms'] == [0.5, 1.] and t['analysis_bc']['used'] == [0, 1]
    state = {'predictors': ['constant', 'rate', 'rate2'], 'tails': {
        'A': {'coef': [1., 0., 0.], 'last_update': '2015-01-01T06'},
        'B': {'coef': [-3., 0., 0.], 'last_update': '2015-01-01T06'},
        'C': {'coef': [9., 9., 9.], 'last_update': '2015-01-01T00'}}}
    (tmp_path / 'b.json').write_text(json.dumps(state))
    b = golden._aircraft_bias(str(tmp_path / 'b.json'), '2015-01-01T06')
    assert b['n_tails'] == 3 and b['n_updated'] == 2
    assert b['coef_mean'] == [-1., 0., 0.] and b['coef_rms'] == [np.sqrt(5.), 0., 0.]


def test_candidate_config_matches_harness():
    """configs/candidate.yml (docs/candidate.md) is what the harness builds, so
    `run` and `ref` test the candidate itself; and it loads."""
    import yaml
    import long_window_4dvar_utils as utils
    with open(golden.CANDIDATE_PATH) as f:
        tracked = yaml.safe_load(f)
    exp, windows = golden.candidate_config()
    assert tracked == {'exp': exp, 'windows': windows}, (
        'configs/candidate.yml differs from the harness; rewrite it: python tests/gpu/aifs_t1tend2z_golden.py configs')
    loaded, loaded_windows = utils.load_config(golden.CANDIDATE_PATH)
    for name in loaded_windows:
        utils.get_window(dict(loaded), name, loaded_windows)
    assert loaded['raobs_enabled'] and loaded['atms_enabled'] and loaded['iasi_enabled']
    assert loaded['amsua_monitor_only'] and not loaded['aircraft_enabled'] and loaded['weak_constraint'] is None


@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_tracked_configs_match_harness(variant):
    """configs/config_golden_aifs_t1tend2z_*.yml are the `ref` run's configs as
    the harness builds them; rewrite them with
    `python tests/gpu/aifs_t1tend2z_golden.py configs` after changing it."""
    import yaml
    import long_window_4dvar_utils as utils
    path = golden.tracked_config_path(variant)
    with open(path) as f:
        tracked = yaml.safe_load(f)
    exp, windows = golden.tracked_config(variant)
    assert tracked == {'exp': exp, 'windows': windows}, (
        f'{path} differs from the harness; rewrite it: python tests/gpu/aifs_t1tend2z_golden.py configs')
    loaded, loaded_windows = utils.load_config(path)
    assert loaded['n_init'] == golden.REF_CYCLES
    for name in loaded_windows:
        utils.get_window(dict(loaded), name, loaded_windows)


@pytest.mark.parametrize('name, family', [('NVIDIA H100 NVL', 'h100'), ('NVIDIA GH200 480GB', 'h100'),
                                          ('AMD Instinct MI300X', 'mi300x'), ('NVIDIA A100-SXM4-80GB', None), ('', None)])
def test_gpu_family(name, family):
    assert golden.gpu_family(name) == family


@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_sets_are_the_same_case(variant):
    """The H100 and MI300X golden files hold the same run: config, checkpoint and layout."""
    h100, mi300x = golden.load_golden(variant, 'h100'), golden.load_golden(variant, 'mi300x')
    assert set(h100) == set(mi300x)
    assert h100['config'] == mi300x['config'] and h100['checkpoint_sha256'] == mi300x['checkpoint_sha256']


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_aifs_t1tend2z(tmp_path, variant):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    family = golden.gpu_family(golden.gpu_name())
    if family is None:
        pytest.skip(f'no golden files for {golden.gpu_name()!r}')
    try:
        ckpt = golden.checkpoint_path()
    except FileNotFoundError as e:
        pytest.skip(f'T1-TEND2Z checkpoint not found: {e}')
    rc, log, exp, windows, out = golden.run(tmp_path, variant, ckpt)
    assert rc == 0, log[-4000:]
    mismatches = compare(golden.load_golden(variant, family), golden.summarize(exp, windows, out, log), golden.tolerance)
    assert not mismatches, report(mismatches)
