"""The solver end to end with radiances on the toy problem: compute_optimal
(emissivity control as its own optimizer group, monitor_only sensors out of
the cost) and save_trajectory_diagnostics (the per-sensor netCDF, the
background pass reused, the analysis evaluated with the fitted zeta)."""

import copy
import logging

import numpy as np
import pytest
import torch
import xarray as xr

import long_window_4dvar_utils as utils
import radiance_obs
from rad_problem import RadProblem

LOG = logging.getLogger('test')


@pytest.fixture(autouse=True)
def float64():
    """compute_optimal makes its control (and AdamW's state) in the default
    dtype: float64 here, like the toy model (as tests/golden does)."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)
SOLVER = {
    'learn_rate': 0.05, 'weight_decay': 1e-3, 'max_epoch': 12, 'warmup_steps': 1, 'start_factor': 0.5,
    'end_factor': 0.1, 'print_every': -1, 'latent_scale': 1.0, 'window_name': '1', 'suffix': '',
}


def _run(p, tmp_path, monkeypatch):
    calls = [0]
    real = utils.compute_ps_observation_hx

    def counting(*a, **k):
        calls[0] += 1
        return real(*a, **k)
    monkeypatch.setattr(utils, 'compute_ps_observation_hx', counting)
    monkeypatch.setattr(utils, 'save_xr_trajectory', lambda *a, **k: None)   # the toy model has no xr layout
    exp = {**copy.deepcopy(p.exp), **SOLVER, 'path_output': str(tmp_path) + '/'}
    analysis, lsave = utils.compute_optimal(exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, LOG,
                                            rad_trajs=p.rad_trajs)
    assert calls[0] == 1
    ofile, _, _ = utils.save_trajectory_diagnostics(exp, p.model, p.state, analysis, p.verif_ic, p.psobs_traj,
                                                    'all', p.grid_interp, LOG, rad_trajs=p.rad_trajs)
    assert calls[0] == 2   # background reused, one analysis pass
    return exp, lsave


def test_solver_with_emissivity_control(tmp_path, monkeypatch):
    p = RadProblem(tmp_path, emis_control='per_obs', bg_check=4.0, truth_shift=0.3)
    exp, lsave = _run(p, tmp_path, monkeypatch)
    t = p.traj
    assert lsave[-1] < lsave[0]
    assert t['zeta'] is None and t['zeta_best'] is not None
    assert torch.count_nonzero(t['zeta_best'][~t['z_active']]) == 0
    assert torch.count_nonzero(t['zeta_best'][t['z_active']]) > 0
    f = f"{tmp_path}/{exp['date']}_atms_diagnostics_1h_{exp['max_epoch']}it.nc"
    with xr.open_dataset(f) as ds:
        assert list(ds['channel'].values) == [3, 4, 5, 1, 2]
        assert ds['omb'].dims == ('time', 'obs_slot', 'channel')
        v = ds['latitude'].notnull().values
        assert np.isfinite(ds['omb'].values[v]).all()
        # the analysis (evaluated with the fitted zeta) fits the window
        # channels better than the background over land / snow / sea ice
        za = t['z_active'].numpy()
        omb, oma = ds['omb'].values[:, :, 3:][za], ds['oma'].values[:, :, 3:][za]
        ok = np.isfinite(oma).all(-1)
        assert ok.sum() > 10 and np.mean(oma[ok] ** 2) < 0.97 * np.mean(omb[ok] ** 2)
        assert 'zeta' in ds and ds.attrs['emis_control'] == 'per_obs'
        assert set(np.unique(ds['sat_id'].values[v])) <= {0, 1}
        # the background columns are compute_optimal's own pass
        assert np.array_equal(ds['used'].values, t['background_hx']['used'][:, :, [2, 3, 4, 0, 1]])


def test_monitor_only_sensor_stays_out_of_the_cost(tmp_path, monkeypatch):
    p = RadProblem(tmp_path, emis_control='per_obs', monitor_only=True)
    ref = RadProblem(tmp_path / 'ref')
    ref.rad_trajs = None   # the same window with no radiances at all
    exp, lsave = _run(p, tmp_path, monkeypatch)
    exp_r = {**copy.deepcopy(ref.exp), **SOLVER, 'path_output': str(tmp_path / 'ref') + '/'}
    _, lsave_r = utils.compute_optimal(exp_r, ref.model, ref.state, ref.verif_ic, ref.psobs_traj, ref.grid_interp,
                                       LOG)
    assert lsave == pytest.approx(lsave_r, rel=1e-12)
    assert p.traj['zeta_best'] is None   # no emissivity control for a sensor not in the cost
    f = f"{tmp_path}/{exp['date']}_atms_diagnostics_1h_{exp['max_epoch']}it.nc"
    with xr.open_dataset(f) as ds:
        assert ds.attrs['monitor_only'] == 1 and 'zeta' not in ds


def test_radiance_fields_join_the_time_interpolation(tmp_path):
    p = RadProblem(tmp_path)
    bases = {b for b, _ in p.interp_specs}
    assert {'t', 'q', 'skt', 'lsm', 'sp'} <= bases
    exp = {k: v for k, v in p.exp.items() if not k.startswith('atms_')}
    assert 'skt' not in {b for b, _ in utils._resolve_loss_interp_specs(p.model, exp)}
    assert radiance_obs.model_fields(exp) == set()
