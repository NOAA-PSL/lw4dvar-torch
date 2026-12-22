"""compute_optimal + save_trajectory_diagnostics with an aircraft
trajectory on the toy problem (tests/math/problem.py): the aircraft Jo is
part of the minimized cost and logged per slot, frozen QC is installed when
configured, and the aircraft diagnostics netCDF is consistent with the
trajectory it was written from."""

import copy
import json
import logging
import math
import os
import tempfile

import numpy as np
import pytest
import torch
import xarray as xr

import toy_golden


@pytest.fixture
def float64_default():
    # compute_optimal makes its control in the default dtype; the toy
    # model is float64 (same as toy_golden.run)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


@pytest.mark.parametrize('frozen_qc', [False, True])
def test_aircraft_solver_run_and_diagnostics(monkeypatch, float64_default, frozen_qc):
    monkeypatch.setattr(toy_golden.utils, 'save_xr_trajectory', lambda *a, **k: None)
    p = toy_golden.Problem(**toy_golden.BASE, aircraft=True, aircraft_bg_check=4.0,
                           install_aircraft_bg_used=False)
    exp = copy.deepcopy(p.exp)
    exp['max_epoch'] = 6  # > warmup_steps (3), so the cosine schedule has a length
    exp['date'] = '2015-01-01T00'
    exp['aircraft_frozen_qc'] = frozen_qc
    traj = p.aircraft_traj
    log = logging.getLogger('test')
    with tempfile.TemporaryDirectory() as tmp:
        exp['path_output'] = tmp + '/'
        analysis, _ = toy_golden.utils.compute_optimal(
            exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, log, None, traj)
        assert ('bg_used' in traj) == frozen_qc
        assert 'background_hx' in traj
        stem = tmp + '/' + exp['date'] + '_%s_' + exp['window_name'] + 'h_' + str(exp['max_epoch']) + 'it'
        with open(stem % 'loss_latent' + '.json') as f:
            history = json.load(f)
        per_slot = history[0]['all_loss_aircraft']
        assert len(per_slot) == len(p.psobs_traj['step_lo'])
        assert all(math.isfinite(v) for v in per_slot) and sum(per_slot) > 0

        toy_golden.utils.save_trajectory_diagnostics(
            exp, p.model, p.state, analysis, p.verif_ic, p.psobs_traj, 'all', p.grid_interp, log, None, traj)
        files = [f for f in os.listdir(tmp) if '_aircraft_diagnostics_' in f]
        assert len(files) == 1, os.listdir(tmp)
        with xr.open_dataset(os.path.join(tmp, files[0])) as ds:
            for base in ('t', 'q'):
                obs = ds[base + '_observation'].values
                bkg = ds[base + '_background'].values
                np.testing.assert_allclose(ds[base + '_omb'].values, obs - bkg, rtol=1e-6)
                np.testing.assert_array_equal(
                    ds[base + '_used'].values.astype(bool), traj['background_hx'][base]['used'])
                assert not ds[base + '_used'].values[:, 0].any()  # masked at read time
                assert ds[base + '_used'].values.sum() > 0
                # the analysis exists only from window start + dt_verif on
                assert np.isnan(ds[base + '_analysis'].values[0]).all()
                assert np.isfinite(ds[base + '_analysis'].values[-1, 1:]).all()
            assert (ds['station_id'].values == 'TOY').all()


def test_aircraft_bias_correction_solver_run(monkeypatch, float64_default):
    """VarBC on the toy problem: t obs of tail A carry +1 K and tail B -1 K
    on top of the background's own H(x) + noise. The per-tail constant
    coefficients must move toward those signs, be written to the
    coefficient file and carried state, appear in the diagnostics, and seed
    the next cycle's prior (UFO: mean = the coefficients, variance = 1.1 x
    the analysis variance)."""
    import aircraft_bias
    monkeypatch.setattr(toy_golden.utils, 'save_xr_trajectory', lambda *a, **k: None)
    p = toy_golden.Problem(**toy_golden.BASE, aircraft=True, aircraft_bg_check=None,
                           install_aircraft_bg_used=False)
    exp = copy.deepcopy(p.exp)
    exp['max_epoch'] = 6
    exp['date'] = '2015-01-01T00'
    bias_cfg = aircraft_bias.validate_config(
        {'enabled': True, 'learn_rate': 0.1, 'minimal_required_obs_number': 0})
    exp['aircraft_bias_correction'] = bias_cfg
    traj = p.aircraft_traj
    n_slots, capacity = traj['values_t'].shape
    tail = np.where(np.arange(capacity)[None, :] % 2 == 0, 'A', 'B').astype(object).repeat(n_slots, axis=0)
    rate = np.zeros((n_slots, capacity))
    error_before = traj['error_t'].clone()
    log = logging.getLogger('test')
    toy_golden.utils._setup_aircraft_bias(exp, traj, bias_cfg, tail, rate, log)
    assert exp['_aircraft_bias_state'] == {}
    torch.testing.assert_close(traj['error_t'], error_before)  # rate 0: no inflation
    truth = torch.as_tensor(np.where(tail == 'A', 1.0, -1.0))
    traj['values_t'] = traj['values_t'] + truth

    with tempfile.TemporaryDirectory() as tmp:
        exp['path_output'] = tmp + '/'
        analysis, _ = toy_golden.utils.compute_optimal(
            exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, log, None, traj)
        stem = tmp + '/' + exp['date'] + '_%s_' + exp['window_name'] + 'h_' + str(exp['max_epoch']) + 'it'
        with open(stem % 'loss_latent' + '.json') as f:
            history = json.load(f)
        assert all('J_aircraft_bias' in h for h in history)
        state = aircraft_bias.load_state(stem % 'aircraft_bias' + '.json', bias_cfg)
        assert state == exp['_aircraft_bias_state']
        assert state['A']['coef'][0] > 0.05 and state['B']['coef'][0] < -0.05
        assert state['A']['n_updates'] == 1 and state['A']['last_update'] == exp['date']
        beta = traj['bias_t']['beta'].numpy() / traj['bias_t']['scales']  # raw units
        tails = traj['bias_t']['window']['tails']
        # constant: A = 1 / (1/10 + sum 1/error^2) < 10; rate predictors are 0 -> H = 0
        av = np.array(state['A']['analysis_variance'])
        assert 0 < av[0] < 10. and av[1] == av[2] == bias_cfg['largest_analysis_variance']
        np.testing.assert_allclose(beta[tails.index('A')], state['A']['coef'])

        toy_golden.utils.save_trajectory_diagnostics(
            exp, p.model, p.state, analysis, p.verif_ic, p.psobs_traj, 'all', p.grid_interp, log, None, traj)
        files = [f for f in os.listdir(tmp) if '_aircraft_diagnostics_' in f]
        with xr.open_dataset(os.path.join(tmp, files[0])) as ds:
            assert 'bias_correction' in ds.attrs
            np.testing.assert_allclose(ds['t_bias_background'].values, 0.)  # cold start: prior 0
            last = ds['t_bias_analysis'].values[-1]
            expected = np.where(tail[-1] == 'A', state['A']['coef'][0], state['B']['coef'][0])
            np.testing.assert_allclose(last, expected, rtol=1e-6)
            # float32 storage of ~270 K values: compare to 1e-4 K
            np.testing.assert_allclose(
                ds['t_omb_bc'].values, ds['t_observation'].values - ds['t_background'].values, atol=1e-4)
            np.testing.assert_allclose(
                ds['t_oma_bc'].values[1:],
                (ds['t_observation'] - ds['t_analysis'] - ds['t_bias_analysis']).values[1:], atol=1e-4)
            assert set(ds['bias_tail'].values.ravel()) == {'A', 'B'}

    # next cycle: the carried coefficients are the prior mean, 1.1 x A + 1e-6 the variance
    p2 = toy_golden.Problem(**toy_golden.BASE, aircraft=True, aircraft_bg_check=None,
                            install_aircraft_bg_used=False)
    traj2 = p2.aircraft_traj
    error2 = traj2['error_t'].clone()
    toy_golden.utils._setup_aircraft_bias(exp, traj2, bias_cfg, tail, rate, log)
    torch.testing.assert_close(traj2['error_t'], error2)
    np.testing.assert_allclose(traj2['bias_t']['window']['beta_prior'], beta)
    w2 = traj2['bias_t']['window']
    np.testing.assert_allclose(w2['prior_variance'][w2['tails'].index('A'), 0], 1.1 * av[0] + 1e-6)


def test_aircraft_density_control_solver_run(monkeypatch, float64_default):
    """observations.aircraft.density_control on the toy problem: the first
    epoch's aircraft Jo (at the background) is the uncapped one with each
    used ob weighted min(1, cap/n) -- never larger, smaller where cells are
    crowded -- and the diagnostics carry the weights."""
    monkeypatch.setattr(toy_golden.utils, 'save_xr_trajectory', lambda *a, **k: None)
    log = logging.getLogger('test')
    per_slot = {}
    for capped in (False, True):
        p = toy_golden.Problem(**toy_golden.BASE, aircraft=True, aircraft_bg_check=4.0,
                               install_aircraft_bg_used=False)
        exp = copy.deepcopy(p.exp)
        exp['max_epoch'] = 6
        exp['date'] = '2015-01-01T00'
        exp['aircraft_frozen_qc'] = True   # the same used obs in both runs
        traj = p.aircraft_traj
        # one 180-degree box: every used ob of a level and slot shares a cell
        traj['density_control'] = ({'box_deg': 180.0, 'cap': 1.0, 'variables': ['t', 'q'], 'time_hours': None}
                                   if capped else None)
        with tempfile.TemporaryDirectory() as tmp:
            exp['path_output'] = tmp + '/'
            analysis, _ = toy_golden.utils.compute_optimal(
                exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, log, None, traj)
            stem = tmp + '/' + exp['date'] + '_%s_' + exp['window_name'] + 'h_' + str(exp['max_epoch']) + 'it'
            with open(stem % 'loss_latent' + '.json') as f:
                per_slot[capped] = np.array(json.load(f)[0]['all_loss_aircraft'])
            if not capped:
                continue
            toy_golden.utils.save_trajectory_diagnostics(
                exp, p.model, p.state, analysis, p.verif_ic, p.psobs_traj, 'all', p.grid_interp, log, None, traj)
            files = [f for f in os.listdir(tmp) if '_aircraft_diagnostics_' in f]
            with xr.open_dataset(os.path.join(tmp, files[0])) as ds:
                assert 'density_control' in ds.attrs and 'cap 1' in ds.attrs['density_control']
                for base in ('t', 'q'):
                    used = ds[base + '_used'].values.astype(bool)
                    w = ds[base + '_density_weight'].values
                    assert np.isnan(w[~used]).all()
                    assert ((w[used] > 0) & (w[used] <= 1)).all()
                    # cap 1: each cell (level, and 180-degree longitude half) sums to 1
                    cell = (traj['level_idx_' + base].cpu().numpy() * 2
                            + (np.mod(traj['lon'].cpu().numpy(), 360.0) >= 180.0))
                    for j in range(used.shape[0]):
                        for c in np.unique(cell[j][used[j]]):
                            np.testing.assert_allclose(w[j][used[j] & (cell[j] == c)].sum(), 1.0, rtol=1e-6)
    assert np.all(per_slot[True] <= per_slot[False] * (1 + 1e-9))
    assert per_slot[True].sum() < per_slot[False].sum()
