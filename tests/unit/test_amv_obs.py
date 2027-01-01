"""src/amv_obs.py: each check against hand-computed values, the cost and its
gradient, `get_amv`, and a solver run on the toy problem
(tests/math/problem.py) with winds derived from its z and t."""

import copy
import json
import logging
import math
import os
import sys

import numpy as np
import pytest
import torch
import xarray as xr

import amv_obs
import amv_parquet
import long_window_4dvar_utils as utils

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'math'))

from gates import gradient_error  # noqa: E402
from problem import Problem  # noqa: E402
from test_config import write_config  # noqa: E402
from toy_model import ALIASES, ToyModel  # noqa: E402

F64 = torch.float64
LOG = logging.getLogger('test')


class WindToyModel(ToyModel):
    """The toy model with diagnostic winds: u from t, v from z (nonlinear),
    and a land mask (land in the eastern hemisphere)."""

    def pressure_levels(self, base):
        return super().pressure_levels('t' if base in ('u', 'v') else base)

    def resolve_columns(self, name):
        source = {'u': 't', 'v': 'z', 'lsm': 'sp'}.get(name, name)
        return super().resolve_columns(source)

    def decode_state(self, state, time_index=-1, only=None):
        out = super().decode_state(state)
        t0 = torch.tensor([288., 280., 255.], dtype=out['t'].dtype)[:, None]
        z0 = torch.tensor([1100., 14500., 56000.], dtype=out['t'].dtype)[:, None]
        out['u'] = 20. + 2. * (out['t'] - t0)
        out['v'] = 10. * torch.tanh((out['z'] - z0) / 800.)
        out['lsm'] = torch.as_tensor(self._lons < 180., dtype=out['t'].dtype)
        names = None if only is None else set(only) | {ALIASES.get(k) for k in only}
        return out if names is None else {k: v for k, v in out.items() if k in names}


def slot(u, v, t, pressure=500., error=5., water=True, cgross=None, lnvd=amv_obs.LNVD_OBS_TYPES):
    """A slot of winds on a one-point, one-level field."""
    u, v, t, pressure, error, water = (np.atleast_1d(x) for x in np.broadcast_arrays(u, v, t, pressure, error, water))
    n = u.size
    zeros = np.zeros(n, dtype=np.int64)
    return amv_obs.make_slot(
        torch.zeros((n, 1), dtype=torch.long), torch.ones((n, 1)), zeros, zeros, np.zeros(n), u, v, error, pressure,
        t, water, cgross or amv_obs.CGROSS, lnvd, torch.device('cpu'), dtype=F64)


def passes(hu, hv, *args, **kw):
    s = slot(*args, **kw)
    full = torch.ones_like(s['u'])
    return amv_obs.model_checks(s, hu * full, hv * full).tolist()


@pytest.mark.parametrize('obs_type, error, limit', [
    (252, 5., 12.5),      # 2.5 x 5
    (253, 5., 7.5),       # 1.5
    (246, 5., 6.5),       # 1.3
    (252, 1., 3.5),       # error raised to 1.4
    (252, 50., 50.),      # lowered to 20
    (243, 50., 22.5),     # 1.5 x 15
    (255, 50., 50.25),    # 2.5 x 20.1
])
def test_gross_check_limits(obs_type, error, limit):
    # faster than the model: never tightened
    assert passes(100. - limit + 0.01, 0., 100., 0., obs_type, error=error) == [True]
    assert passes(100. - limit - 0.01, 0., 100., 0., obs_type, error=error) == [False]


@pytest.mark.parametrize('obs_type, pressure, tightened', [
    (245, 350., True), (246, 350., True), (245, 300., False), (245, 400., False), (245, 250., False),
    (253, 250., True), (254, 399., True), (253, 200., False), (252, 350., False),
])
def test_gross_check_is_tighter_for_winds_slower_than_the_model(obs_type, pressure, tightened):
    limit = amv_obs.CGROSS[obs_type] * 5.
    assert passes(50. + 0.8 * limit, 0., 50., 0., obs_type, pressure=pressure) == [not tightened]
    assert passes(50. + 0.69 * limit, 0., 50., 0., obs_type, pressure=pressure) == [True]
    assert passes(50. - 0.8 * limit, 0., 50., 0., obs_type, pressure=pressure) == [True]


def test_lnvd_check():
    limit = 3. * math.log(10.)          # 6.9 m/s for a 10 m/s wind; the gross limit is far larger
    for t, checked in ((244, True), (257, True), (260, True), (255, False), (247, False), (252, False)):
        assert passes(10. - limit - 0.01, 0., 10., 0., t, error=9.) == [not checked]
        assert passes(10. - limit + 0.01, 0., 10., 0., t, error=9.) == [True]
    # below ~1 m/s the vector difference itself is tested
    assert passes(3.4, 0., 0.5, 0., 244, error=9.) == [True]
    assert passes(3.6, 0., 0.5, 0., 244, error=9.) == [False]
    # GSI's option
    assert passes(10. - limit - 0.01, 0., 10., 0., 247, error=9., lnvd=(247,)) == [False]


def test_direction_check():
    def turned(deg, t=247, speed=5.):
        a = math.radians(deg)
        return passes(speed * math.cos(a), speed * math.sin(a), speed, 0., t, error=9.)[0]
    assert turned(49.) and not turned(51.) and turned(-49.) and not turned(-51.)
    assert turned(51., t=252)
    # across the +-180 deg cut: observed 170, model -170
    a = math.radians(170.)
    assert passes(-5. * math.sin(a), -5. * math.cos(-a), 5. * math.sin(a), -5. * math.cos(a), 247, error=9.) == [True]
    # calm winds are not checked (both components below 0.5 m/s)
    assert turned(180., speed=0.49) and not turned(180., speed=0.51)


class OnePoint:
    def interp(self, idx, wts, field):
        return (field[..., idx] * wts).sum(-1)


def surface(s, sp_lo, sp_hi=None, alpha=0.):
    traj = {'slots': [s], 'has_surface_pressure': True, 'frozen_qc': False}
    sp_hi = sp_lo if sp_hi is None else sp_hi
    amv_obs.resolve_surface(traj, 0, {'surface_pressure': torch.tensor([sp_lo * 100.], dtype=F64)},
                            {'surface_pressure': torch.tensor([sp_hi * 100.], dtype=F64)}, alpha, OnePoint())
    return s


def test_near_surface_winds_rejected_over_non_water_only():
    types = [247, 247, 244, 257, 258, 259, 260, 255, 252]
    pressure = [889., 891., 801., 801., 801., 799., 801., 900., 900.]
    ones = np.ones(len(types))
    land = surface(slot(ones, ones, types, pressure=pressure, water=False), 1000.)
    assert land['mask'].tolist() == [True, False, False, False, False, True, False, True, True]
    water = surface(slot(ones, ones, types, pressure=pressure, water=True), 1000.)
    assert water['mask'].all()
    torch.testing.assert_close(land['error'], torch.full_like(land['error'], 5.))


def test_error_grows_below_the_model_surface():
    s = surface(slot([1., 1.], [1., 1.], 252, pressure=[1000., 990.]), 985., 1005., alpha=0.5)     # sp 995
    expected = 5. + 4. * math.log(1000. / 995.) / 0.002553
    assert s['error'].tolist() == pytest.approx([expected, 5.])
    assert s['mask'].all()


def test_surface_pressure_units_are_checked():
    with pytest.raises(ValueError, match='not in Pa'):
        surface(slot(1., 1., 252), 10.)


def test_non_finite_surface_pressure_skips_only_its_own_winds():
    def resolve(sp):
        s = slot(np.ones(3), np.ones(3), 247, pressure=1000., water=False)
        s['idx'] = torch.arange(3)[:, None]
        sp = {'surface_pressure': torch.tensor(sp, dtype=F64) * 100.}
        amv_obs.resolve_surface({'slots': [s], 'has_surface_pressure': True}, 0, sp, sp, 0., OnePoint())
        return s
    nan = float('nan')
    s = resolve([nan, 1000., 990.])
    assert s['mask'].tolist() == [True, False, False]
    assert s['error'].tolist() == pytest.approx([5., 5., 5. + 4. * math.log(1000. / 990.) / 0.002553])
    assert resolve([nan, nan, nan])['mask'].all()
    with pytest.raises(ValueError, match='not in Pa'):
        resolve([nan, 10., 10.])


def test_operator_is_log_linear_and_cost_by_hand():
    levels, pressure = np.array([1000., 850., 500.]), np.array([700., 400.])
    level = utils._nearest_level_index(levels, pressure)
    neighbor, alpha = utils._vertical_interp_weights(levels, level, pressure)
    idx, wts = torch.tensor([[0, 1], [0, 1]]), torch.tensor([[0.25, 0.75]] * 2)
    s = amv_obs.make_slot(idx, wts, level, neighbor, alpha, [12., 21.], [0., 1.], [2., 4.], pressure, [252, 252],
                          [True, True], amv_obs.CGROSS, (), torch.device('cpu'), dtype=F64)
    u = torch.tensor([[0., 0.], [8., 12.], [20., 20.]], dtype=F64)
    traj = {'slots': [s]}
    hu, hv, used = amv_obs.hx_at_time({'u': u, 'v': 0. * u}, traj, 0)
    w = math.log(700. / 850.) / math.log(500. / 850.)
    assert hu.tolist() == pytest.approx([(1 - w) * 11. + w * 20., 20.])    # 400 hPa: clamped to the top level
    assert used.all()
    J = amv_obs.cost_at_time({'u': u, 'v': 0. * u}, traj, 0)
    assert float(J) == pytest.approx(((12. - hu[0]) / 2.) ** 2 + (1. + 1.) / 16.)


def test_non_finite_model_wind_is_dropped_without_nan_gradient():
    s = slot([5., 5.], [0., 0.], 252)
    s['idx'] = torch.tensor([[0], [1]])
    u = torch.tensor([[4., float('nan')]], dtype=F64, requires_grad=True)
    J = amv_obs.cost_at_time({'u': u, 'v': torch.zeros((1, 2), dtype=F64)}, {'slots': [s]}, 0)
    J.backward()
    assert float(J) == pytest.approx(1. / 25.) and torch.isfinite(u.grad).all()


def test_non_finite_model_wind_is_nan_in_the_diagnostics():
    s = slot([5., 5.], [1., 1.], 252)
    s['idx'] = torch.tensor([[0], [1]])
    traj = {'slots': [s], 'data': {'obs_type': [np.array([252, 252])], 'pressure': [np.array([500., 500.])],
                                   'values_u': [np.array([5., 5.])], 'values_v': [np.array([1., 1.])]}}

    def recorded(u):
        out = [None]
        amv_obs.record(traj, out, 0, {'u': torch.tensor([u], dtype=F64), 'v': torch.zeros((1, 2), dtype=F64)})
        return out
    background, analysis = recorded([4., 4.]), recorded([3., float('nan')])
    hu, hv, used = analysis[0]
    np.testing.assert_array_equal(hu, [3., np.nan])
    np.testing.assert_array_equal(hv, [0., np.nan])
    assert used.tolist() == [True, False]
    _, sums = amv_obs._statistics(traj, background, analysis)
    assert sums['n_used'].sum() == 2 and sums['omb_u'].sum() == 2.
    assert sums['n_analysis'].sum() == sums['n_analysis_used'].sum() == 1     # only the finite one in O-A
    assert sums['oma_u'].sum() == 2. and sums['oma_vector2'].sum() == 5.


# --- the solver on the toy problem -------------------------------------------

def toy(monkeypatch, tmp_path, frozen_qc=False, noise=1., exp=None, **options):
    """(problem, amv trajectory from get_amv): 40 winds per slot, the
    background's own H(x) plus noise. get_amv itself is run; only the archive
    reader is replaced."""
    p = Problem(model=WindToyModel(), **(exp or {}))
    p.exp['amv_enabled'] = True
    p.exp.update({f'amv_{k}': v for k, v in {'path': 'x', 'frozen_qc': frozen_qc, 'save_obs': True, **options}.items()})
    amv_obs.validate_config(p.exp, 'aifs', ('aifs',))
    p.exp['date'] = '2015-01-01T00'
    p.interp_specs = utils._resolve_loss_interp_specs(p.model, p.exp)
    rng = np.random.default_rng(3)
    n_slots, n = len(p.psobs_traj['step_lo']), 40
    seen = {}

    def reader(directory, times, tolerance, land_fraction=None, **kw):
        seen.update(kw, times=times, tolerance=tolerance, land_fraction=land_fraction)
        out = {'lat': rng.uniform(-60., 60., (n_slots, n)), 'lon': rng.uniform(0., 360., (n_slots, n)),
               'pressure': rng.uniform(300., 960., (n_slots, n)), 'values_u': np.zeros((n_slots, n)),
               'values_v': np.zeros((n_slots, n)), 'error': np.full((n_slots, n), 4.),
               'obs_type': rng.choice([245, 247, 252, 257], (n_slots, n)), 'satellite_id': np.full((n_slots, n), 272),
               'time_offset_hours': np.zeros((n_slots, n)), 'quality_indicator': np.full((n_slots, n), 90.),
               'land_sea': np.full((n_slots, n), -1)}
        return {**{k: list(x) for k, x in out.items()}, 'counts': {}}

    monkeypatch.setattr(amv_parquet, 'load_amv_parquet', reader)
    traj = amv_obs.get_amv(p.exp, p.model, LOG, p.grid_interp, p.psobs_traj, p.state)
    for s in traj['slots']:          # the toy model is float64
        s.update({k: x.to(F64) for k, x in s.items() if x.is_floating_point()})
    clear = copy.deepcopy(traj)
    clear['has_surface_pressure'] = False
    background = background_pass(p, clear)
    for j, s in enumerate(traj['slots']):
        for k, name in enumerate(('u', 'v')):
            values = background[j][k] + rng.normal(0., noise, n)
            traj['data']['values_'+name][j] = values
            s[name] = torch.as_tensor(values)
    return p, traj, seen


def background_pass(p, traj, step_start=0):
    *_, amv, _ = utils.compute_ps_observation_hx(p.model, p.state, p.verif_ic, p.psobs_traj, p.exp, p.grid_interp,
                                                 p.interp_specs, step_start=step_start, amv_traj=traj)
    return amv


def test_get_amv_land_and_reader_arguments(monkeypatch, tmp_path):
    p, traj, seen = toy(monkeypatch, tmp_path, exclude_obs_types=[260])
    assert seen['times'][:2] == ['2015-01-01T00', '2015-01-01T03'] and seen['tolerance'] == 1.5
    assert seen['exclude_obs_types'] == (260,) and seen['thinning'] == 'gdasapp'
    np.testing.assert_allclose(seen['land_fraction'](np.zeros(2), np.array([90., 270.])), [1., 0.])
    lon, t = traj['data']['lon'][0], traj['data']['obs_type'][0]
    near = traj['slots'][0]['near_surface'].numpy()
    land = lon < 157.                      # clear of the coast (grid spacing 22.5 deg)
    np.testing.assert_array_equal(near[land & (t == 247)], 110.)
    np.testing.assert_array_equal(near[land & (t == 257)], 200.)
    assert np.isnan(near[(lon > 181.) & (lon < 337.)]).all() and np.isnan(near[t == 252]).all()


def test_surface_checks_resolved_once_from_the_background(monkeypatch, tmp_path):
    p, traj, _ = toy(monkeypatch, tmp_path)
    before = [s['error'].clone() for s in traj['slots']]
    background_pass(p, traj, step_start=1)            # an analysis pass never resolves them
    assert 'surface_resolved' not in traj
    background_pass(p, traj)
    assert traj['surface_resolved']
    once = [s['error'].clone() for s in traj['slots']]
    assert not all(s['mask'].all() for s in traj['slots'])
    background_pass(p, traj)
    for a, s in zip(once, traj['slots']):
        torch.testing.assert_close(a, s['error'])
    assert all((a >= b).all() for a, b in zip(once, before))


@pytest.mark.parametrize('frozen_qc', [False, True])
@pytest.mark.parametrize('stride', [0, 2])
def test_gradient_matches_finite_differences(monkeypatch, tmp_path, frozen_qc, stride):
    p, traj, _ = toy(monkeypatch, tmp_path, frozen_qc=frozen_qc, exp={'checkpoint_stride': stride})
    amv_obs.install_background(traj, background_pass(p, traj), 'cpu')
    assert ('bg_used' in traj) == frozen_qc

    def cost(x, amv=traj):
        return utils.compute_loss_4dvar(p.model, x, 1.0, p.state, p.verif_ic, p.psobs_traj, 1, p.exp, p.grid_interp,
                                        -1, p.interp_specs, amv_traj=amv)

    def cost_and_grad(x):
        x = x.detach().clone().requires_grad_(True)
        J = cost(x)[0]
        return J.detach(), torch.autograd.grad(J, x)[0]

    x0 = 0.1 * p.random_increment(seed=7)
    J, jo_amv = cost(x0)[0], cost(x0)[4]
    assert jo_amv.shape == (len(traj['slots']),) and jo_amv.sum() > 0
    without = cost(x0, None)
    assert without[4] is None
    assert float(J - without[0]) == pytest.approx(jo_amv.sum())
    assert gradient_error(cost_and_grad, lambda x: cost(x)[0], x0) < 1e-6


@pytest.mark.parametrize('frozen_qc', [False, True])
def test_solver_run_and_diagnostics(monkeypatch, tmp_path, frozen_qc):
    monkeypatch.setattr(utils, 'save_xr_trajectory', lambda *a, **k: None)
    # the folder and suffix repeat the token that names the files
    folder = tmp_path / 'my_amv_diagnostics_run'
    folder.mkdir()
    settings = {'learn_rate': 0.05, 'weight_decay': 1e-3, 'max_epoch': 6, 'warmup_steps': 3, 'start_factor': 0.1,
                'end_factor': 0.1, 'print_every': -1, 'latent_scale': 1.0, 'window_name': '1',
                'suffix': '_amv_diagnostics_x', 'path_output': str(folder) + '/'}
    p, traj, _ = toy(monkeypatch, tmp_path, frozen_qc=frozen_qc, exp=settings)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    try:
        analysis, _ = utils.compute_optimal(p.exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, LOG,
                                            amv_traj=traj)
        utils.save_trajectory_diagnostics(p.exp, p.model, p.state, analysis, p.verif_ic, p.psobs_traj, 'all',
                                          p.grid_interp, LOG, amv_traj=traj)
    finally:
        torch.set_default_dtype(dtype)
    assert ('bg_used' in traj) == frozen_qc
    stem = str(folder) + '/2015-01-01T00_%s_1h_amv_diagnostics_x_6it'
    with open(stem % 'loss_latent' + '.json') as f:
        history = json.load(f)
    background = traj['background_hx']
    used = np.concatenate([b[2] for b in background])
    assert len(history[0]['all_loss_amv']) == len(background)

    with xr.open_dataset(stem % 'amv_obs' + '.nc') as ds:
        u, bg = ds['u_observation'].values, ds['u_background'].values
        np.testing.assert_allclose(bg, np.concatenate([b[0] for b in background]), rtol=1e-6)
        np.testing.assert_array_equal(ds['used'].values.astype(bool), used)
        slots = ds['slot'].values
        # the analysis starts one dt_verif into the window
        assert np.isnan(ds['u_analysis'].values[slots < 2]).all()
        assert np.isfinite(ds['u_analysis'].values[slots >= 2]).all()
        per_obs = {k: ds[k].values for k in ('obs_type', 'pressure', 'error_std', 'v_observation', 'v_background')}
    with xr.open_dataset(stem % 'amv_diagnostics' + '.nc') as ds:
        assert int(ds['n_used'].sum()) == used.sum() and int(ds['n_read'].sum()) == used.size
        i, k = list(ds['obs_type'].values).index(252), 5          # 700-850 hPa
        rows = (used & (per_obs['obs_type'] == 252) & (per_obs['pressure'] >= 700.) & (per_obs['pressure'] < 850.)
                & (slots == 4))
        assert rows.any() and int(ds['n_used'][4, i, k]) == rows.sum()
        assert float(ds['omb_u_mean'][4, i, k]) == pytest.approx((u - bg)[rows].mean(), rel=1e-4)
        jo = (((u - bg) ** 2 + (per_obs['v_observation'] - per_obs['v_background']) ** 2) / per_obs['error_std'] ** 2)
        # epoch 1 starts from a zero increment: the logged Jo is the background's
        assert float(ds['omb_jo'].sum()) == pytest.approx(jo[used].sum(), rel=1e-4)
        assert sum(history[0]['all_loss_amv']) == pytest.approx(jo[used].sum(), rel=1e-4)
        assert (ds['n_analysis_used'].values[:2] == 0).all() and np.isnan(ds['oma_jo'].values[:2]).all()


# --- config ------------------------------------------------------------------

def load(tmp_path, backend='aifs', **amv):
    return utils.load_config(write_config(tmp_path, model_backend=backend, observations={
        'psobs': {'path': './psobs'}, 'amv': {'enabled': True, 'path': './amv', **amv}}))[0]


def test_config_defaults_and_overrides(tmp_path):
    assert utils.load_config(write_config(tmp_path))[0]['amv_enabled'] is False
    exp = load(tmp_path)
    assert exp['amv_enabled'] and exp['amv_path'] == './amv' and exp['amv_thinning'] == 'gdasapp'
    assert exp['amv_frozen_qc'] is False and exp['amv_save_obs'] is False
    assert exp['amv_cgross'] == amv_obs.CGROSS and exp['amv_lnvd_obs_types'] == amv_obs.LNVD_OBS_TYPES
    exp = load(tmp_path, cgross={245: 2.}, exclude_satellite_ids=[226], lnvd_obs_types=[244, 247], frozen_qc=True)
    assert exp['amv_cgross'][245] == 2. and exp['amv_cgross'][246] == 1.3
    assert exp['amv_exclude_satellite_ids'] == (226,) and exp['amv_lnvd_obs_types'] == (244, 247)


@pytest.mark.parametrize('block, match', [
    ({'bogus': 1}, 'unknown keys'), ({'path': None}, 'amv.path is required'), ({'thinning': 'x'}, 'amv.thinning'),
    ({'time_tolerance_hours': 0}, 'time_tolerance_hours'), ({'exclude_obs_types': [999]}, 'not used AMV ObsTypes'),
    ({'exclude_satellite_ids': 226}, 'list of integers'), ({'cgross': {245: 0}}, 'amv.cgross'),
    ({'frozen_qc': 'yes'}, 'true or false'), ({'backend': 'fcn3'}, 'only supported for model_backend'),
])
def test_config_errors(tmp_path, block, match):
    with pytest.raises(ValueError, match=match):
        load(tmp_path, **block)
