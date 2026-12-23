"""radiance_obs: config parsing, the obs reader (slots, scenes, satellite
alias, bias tables), the model-side QC and the observation-error model, on
synthetic obs files (radiance_toy.write_obs_files) and the toy model."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import long_window_4dvar_utils as utils
import radiance_obs
from rad_problem import CYCLES, DATE, LOGGER, RadProblem, flat_exp, make_files  # puts tests/math on the path
from radiance_toy import rad_toy_model  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'unit'))
from test_config import write_config  # noqa: E402


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_config_flattened_and_defaults(tmp_path):
    exp, _ = utils.load_config(write_config(tmp_path, observations={
        'psobs': {'path': './psobs'},
        'atms': {'enabled': True, 'path': '/obs/atms', 'bundle': 'atms.pt', 'emis_control': 'per_obs'},
        'iasi': {'enabled': False, 'path': '/obs/iasi'},
    }))
    assert exp['atms_enabled'] is True and exp['iasi_enabled'] is False and exp['amsua_enabled'] is False
    assert exp['atms_path'] == '/obs/atms' and exp['atms_emis_control'] == 'per_obs'
    assert 'iasi_path' not in exp   # a disabled block sets nothing else
    assert radiance_obs.enabled_sensors(exp) == ['atms']


@pytest.mark.parametrize('block, match', [
    ({'atms': {'enabled': True, 'path': 'x', 'bundle': 'b', 'bogus': 1}}, r'observations.atms has unknown keys'),
    ({'amsua': {'enabled': True, 'path': 'x'}}, r'observations.amsua.bundle is required'),
    ({'iasi': {'enabled': True, 'bundle': 'b'}}, r'observations.iasi.path is required'),
    ({'atms': {'enabled': True, 'path': 'x', 'bundle': 'b', 'si_screen': {}}}, r'unknown keys \[.si_screen.\]'),
])
def test_config_rejected(tmp_path, block, match):
    with pytest.raises(ValueError, match=match):
        utils.load_config(write_config(tmp_path, observations={'psobs': {'path': './psobs'}, **block}))


def test_backend_guard(tmp_path):
    with pytest.raises(ValueError, match=r"radiances\) is only supported for model_backend in .*got 'fcn3'"):
        utils.load_config(write_config(tmp_path, model_backend='fcn3', observations={
            'psobs': {'path': './psobs'}, 'atms': {'enabled': True, 'path': 'x', 'bundle': 'b'}}))


def test_template_documents_every_key():
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'config.yml.template')
    with open(path) as fh:
        obs = yaml.safe_load(fh)['exp']['observations']
    for sensor in radiance_obs.SENSORS:
        assert sensor in obs, f'config.yml.template has no observations.{sensor} block'
    documented = set(obs['atms']) - {'enabled'}
    text = open(path).read()
    missing = [k for k in radiance_obs.CONFIG_KEYS if k not in documented and f'# {k}:' not in text]
    assert not missing, f'config.yml.template does not document {missing}'


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------

def _read(tmp_path, model=None, sensor='atms', **cfg):
    obs_dir, bundle = make_files(tmp_path, sensor=sensor)
    p = RadProblem.__mro__[1](model=model or rad_toy_model())   # the ps problem, for its slot grid
    exp = {**p.exp, 'date': DATE, **flat_exp(obs_dir, bundle, sensor=sensor, **cfg)}
    radiance_obs._OPERATORS.clear()
    return radiance_obs.read_sensor(exp, p.model, LOGGER, p.grid_interp, p.psobs_traj, sensor), obs_dir, p


def _all_obs(obs_dir):
    frames = []
    for c in CYCLES:
        d = pd.read_parquet(os.path.join(obs_dir, f'{c}.parquet'))
        cyc = pd.Timestamp(f'{c[:4]}-{c[4:6]}-{c[6:8]}T{c[8:]}')
        d['time'] = cyc + pd.to_timedelta(d['dt_hours'], unit='h')
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def test_slots_take_obs_within_the_tolerance(tmp_path):
    traj, obs_dir, p = _read(tmp_path)
    allobs = _all_obs(obs_dir)
    start = pd.Timestamp(DATE)
    for j in range(len(p.psobs_traj['step_lo'])):
        t = start + pd.Timedelta(hours=3 * j)
        sel = allobs[(allobs['time'] >= t - pd.Timedelta(hours=1.5)) & (allobs['time'] < t + pd.Timedelta(hours=1.5))]
        n = int(traj['n_valid'][j])
        assert n == len(sel)
        assert np.allclose(np.sort(traj['lat'][j, :n].numpy()), np.sort(sel['lat'].to_numpy(np.float32)))
    assert not traj['valid'][traj['scene'] < 0].any()


def test_default_scene_is_clear_ocean(tmp_path):
    traj, _, _ = _read(tmp_path, scenes=None)
    assert set(traj['scene'][traj['valid']].tolist()) == {0}


def test_sat_alias_and_withheld(tmp_path):
    traj, obs_dir, _ = _read(tmp_path, sat_alias={1: 0})
    assert int(traj['obs_sat_id'][traj['valid']].max()) == 0
    assert traj['withheld'].any() and not traj['withheld'][~traj['valid']].any()


def test_missing_files_and_capacity(tmp_path):
    with pytest.raises(ValueError, match='exceeds configured atms capacity'):
        _read(tmp_path, capacity=2)
    obs_dir, bundle = make_files(tmp_path / 'b')
    p = RadProblem.__mro__[1](model=rad_toy_model())
    exp = {**p.exp, 'date': '2016-06-01T00', **flat_exp(obs_dir, bundle)}
    with pytest.raises(FileNotFoundError, match='no atms obs files'):
        radiance_obs.read_sensor(exp, p.model, LOGGER, p.grid_interp, p.psobs_traj, 'atms')


@pytest.mark.parametrize('cfg, bundle_kw, match', [
    ({'emis_control': 'per_obs', 'emis_channels': [3]}, {}, 'overlap assimilate_channels'),
    ({'assimilate_channels': []}, {}, 'assimilate_channels is empty'),
    ({'emis_control': 'yes'}, {}, "emis_control must be 'none' or 'per_obs'"),
    ({'window_state_scenes': ['land']}, {}, "needs emis_control: 'per_obs'"),
    ({'channel_scenes': {3: ['beach']}}, {}, r'unknown scenes \[.beach.\]'),
    ({}, {'sensor': 'amsua'}, "is a 'amsua' decoder"),
    ({}, {'surface': ('skt', 'sp', 'msl')}, r"needs model fields \['msl'\]"),
    ({}, {'t_levels': (300.0, 850.0, 1000.0)}, r'needs t on \[300.0\] hPa'),
    ({'corr_r_masked': True}, {}, 'need corr_r'),
])
def test_reader_rejects(tmp_path, cfg, bundle_kw, match):
    obs_dir, bundle = make_files(tmp_path, **bundle_kw)
    p = RadProblem.__mro__[1](model=rad_toy_model())
    exp = {**p.exp, 'date': DATE, **flat_exp(obs_dir, bundle, **cfg)}
    radiance_obs._OPERATORS.clear()
    with pytest.raises(ValueError, match=match):
        radiance_obs.read_sensor(exp, p.model, LOGGER, p.grid_interp, p.psobs_traj, 'atms')


def test_extra_bc_subtracts_the_band_bias(tmp_path):
    base, _, _ = _read(tmp_path / 'a')
    table = {'channels': [3, 5], 'bands': [[-90, 0], [0, 90]], 'days': ['20141231', '20150101', '20150102'],
             'bc': [[[9.0, 9.0], [9.0, 9.0]], [[1.0, -2.0], [0.5, 0.25]], [[9.0, 9.0], [9.0, 9.0]]]}
    path = tmp_path / 'xbc.json'
    path.write_text(json.dumps(table))
    traj, _, _ = _read(tmp_path / 'a', extra_bc=str(path))
    v = base['valid']
    south = (base['lat'] < 0) & v
    d = base['y'] - traj['y']
    # slots 0-7 are on 2015-01-01; slot 8 (t+24 h) is on 2015-01-02, nearest day '20150102'
    s, n = south[:8], (~south & v)[:8]
    assert torch.allclose(d[:8][s][:, [2, 4]], torch.tensor([1.0, -2.0]).expand(int(s.sum()), 2))
    assert torch.allclose(d[:8][n][:, [2, 4]], torch.tensor([0.5, 0.25]).expand(int(n.sum()), 2))
    assert torch.count_nonzero(d[..., [0, 1, 3]]) == 0
    assert torch.allclose(d[8][v[8]][:, [2, 4]], torch.tensor(9.0))


def test_extra_bc_rejects_a_date_its_table_does_not_cover(tmp_path):
    table = {'channels': [3], 'bands': [[-90, 90]], 'days': ['20141201', '20141220'], 'bc': [[[1.0]], [[1.0]]]}
    path = tmp_path / 'xbc.json'
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match='covers 20141201 to 20141220: no day within 7 days'):
        _read(tmp_path / 'a', extra_bc=str(path))


def test_scene_bc_subtracts_the_fitted_bias(tmp_path):
    import scene_bc as sbc
    base, _, _ = _read(tmp_path / 'a', sensor='amsua')
    npred = len(sbc.predictor_names('amsua'))
    beta = np.zeros((len(sbc.SCENES), 5, npred))
    beta[sbc.SCENES.index('land'), 3, 0] = 1.25   # intercept, land, channel 4
    path = tmp_path / 'sbc.json'
    path.write_text(json.dumps({'sensor': 'amsua', 'target': 'obsbc', 'predictors': sbc.predictor_names('amsua'),
                                'scenes': list(sbc.SCENES), 'beta': beta.tolist()}))
    traj, _, _ = _read(tmp_path / 'a', sensor='amsua', scene_bc=str(path))
    d = base['y'] - traj['y']
    land = (base['scene'] == 1) & base['valid']
    assert land.any()
    assert torch.allclose(d[land][:, 3], torch.tensor(1.25))
    assert torch.count_nonzero(d[~land]) == 0 and torch.count_nonzero(d[land][:, [0, 1, 2, 4]]) == 0


def test_cycle_offsets():
    assert radiance_obs._cycle_offsets('2015-01-01T00', 3.0) == [-6, 0, 6]
    assert radiance_obs._cycle_offsets('2015-01-01T03', 1.5) == [-3, 3]
    assert radiance_obs._cycle_offsets('2015-01-01T18', 3.0) == [-6, 0, 6]


# ---------------------------------------------------------------------------
# QC and observation errors
# ---------------------------------------------------------------------------

def _hx(p, j=0):
    with torch.no_grad():
        return radiance_obs.hx_at_time(p.model, p.model.decode_state(p.state), p.traj, p.grid_interp, j)


def test_ocean_obs_need_all_ocean_neighbours(tmp_path):
    p = RadProblem(tmp_path)
    _, _, screened, _ = _hx(p)
    ocean = (p.traj['scene'][0] == 0) | (p.traj['scene'][0] == 4)
    assert screened[ocean & p.traj['valid'][0]].all()
    p.traj['lsm_max'] = -1.0   # every grid point counts as land
    _, _, screened, _ = _hx(p)
    assert not screened[ocean].any() and screened[~ocean & p.traj['valid'][0]].all()


def test_background_check_withheld_and_channel_scenes(tmp_path):
    p = RadProblem(tmp_path, bg_check=4.0, channel_scenes={4: ['ocean_clear']})
    j = int(torch.nonzero(p.traj['withheld'].any(-1))[0])
    i = int(torch.nonzero(p.traj['withheld'][j])[0])
    p.traj['y'][j, 0, 2] += 50 * float(p.traj['sigma_o'][2])
    innov, _, screened, used = _hx(p, j)
    v = p.traj['valid'][j]
    assert not used[0, 2] and used[0, 3] == (p.traj['scene'][j, 0] == 0)
    assert not used[i].any()
    other = v & (p.traj['scene'][j] != 0)
    assert not used[other][:, 3].any()
    expect = screened[:, None] & (innov.abs() <= 4.0 * p.traj['sigma_o']) & ~p.traj['withheld'][j][:, None]
    expect[:, 3] &= p.traj['scene'][j] == 0
    assert torch.equal(used, expect)


def test_sigma_inflation_leaves_the_background_check_alone(tmp_path):
    plain, infl = (RadProblem(tmp_path / k, bg_check=1.0, **cfg)
                   for k, cfg in (('a', {}), ('b', {'sigma_inflation': {3: 4.0}})))
    factor = torch.tensor([1.0, 1.0, 4.0, 1.0, 1.0])
    assert torch.allclose(infl.traj['sigma_o'], plain.traj['sigma_o'] * factor)
    infl.traj['y'] = plain.traj['y'].clone()   # the toy obs noise scales with sigma_o: use the same obs
    for p in (plain, infl):
        # one ob between the plain limit (1 sigma) and the inflated one (4 sigma)
        innov, _, screened, _ = _hx(p)
        i = int(torch.nonzero(screened & ~p.traj['withheld'][0])[0])
        p.traj['y'][0, i, 2] += 2 * float(plain.traj['sigma_o'][2]) - innov[i, 2]
    used = [_hx(p)[3] for p in (plain, infl)]
    assert torch.equal(*used) and not used[1][i, 2] and used[1].any()


@pytest.mark.parametrize('value, match', [({3: 0.5}, 'must be >= 1'), ({1: 2.0}, 'not in assimilate_channels')])
def test_sigma_inflation_rejects(tmp_path, value, match):
    with pytest.raises(ValueError, match=match):
        RadProblem(tmp_path, sigma_inflation=value)


def test_scene_cloud_errors(tmp_path):
    table = {str(c): {'land': 1.5, 'snow': 2.0, 'seaice': 0.5, 'c0': 0.05, 'c1': 0.45, 'ramp_ratio': 3.0}
             for c in (3, 4)}
    path = tmp_path / 'oberr.json'
    path.write_text(json.dumps({'channels': table}))
    p = RadProblem(tmp_path, oberr_model='scene_cloud', oberr_table=str(path), cloud_max=0.3)
    t = p.traj
    so = t['sigma_o']
    for j in range(len(t['sigma_set'])):
        if not t['sigma_set'][j]:
            continue
        sig, sc, v = t['sigma_obs'][j], t['scene'][j], t['valid'][j]
        for scene, r in ((1, 1.5), (2, 2.0), (3, 1.0)):   # sea-ice ratio clamped to >= 1
            m = (sc == scene) & v
            assert torch.allclose(sig[m][:, [2, 3]], (r * so[[2, 3]]).expand(int(m.sum()), 2))
            assert torch.allclose(sig[m][:, [0, 1, 4]], so[[0, 1, 4]].expand(int(m.sum()), 3))
        ocean = ((sc == 0) | (sc == 4)) & v
        C = t['cloud_sym'][j][ocean]
        f = ((C - 0.05) / 0.4).clamp(0, 1)
        assert torch.allclose(sig[ocean][:, 2], so[2] * (1 + 2 * f))
        assert torch.equal(t['cloud_ok'][j][ocean], C <= 0.3)


def test_corr_r_reconditioned(tmp_path):
    a = torch.randn(5, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    c = a @ a.T
    d = c.diagonal().sqrt()
    corr = (c / d[:, None] / d[None])
    corr = 0.999 * corr + 0.001 * torch.eye(5, dtype=torch.float64)
    path = tmp_path / 'corr.json'
    path.write_text(json.dumps({'channels': [1, 2, 3, 4, 5], 'scenes': {'land': {'corr': corr.tolist()}}}))
    p = RadProblem(tmp_path, corr_r=str(path), corr_cond_max=20.0)
    W = p.traj['corr_whiten'].double()
    Cr = torch.linalg.inv(W[1].T @ W[1])   # (L^-1)^T L^-1 = C'^-1
    assert torch.allclose(Cr.diagonal(), torch.ones(3, dtype=torch.float64), atol=1e-5)
    assert float(torch.linalg.cond(Cr)) <= 20.0 * (1 + 1e-4)
    assert torch.equal(W[0], torch.eye(3, dtype=torch.float64))   # scenes the file lacks: identity


def test_huber():
    r = torch.tensor([-3.0, -1.0, 0.5, 2.0])
    assert torch.equal(radiance_obs.rho(r), r ** 2)
    assert torch.allclose(radiance_obs.rho(r, 1.0), torch.tensor([5.0, 1.0, 0.25, 3.0]))
