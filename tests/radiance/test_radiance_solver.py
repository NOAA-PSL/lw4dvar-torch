"""The solver end to end with radiances on the toy problem: compute_optimal
(emissivity control as its own optimizer group, monitor_only sensors out of
the cost) and save_trajectory_diagnostics (the per-sensor netCDF, the
background pass reused, the analysis evaluated with the fitted zeta)."""

import copy
import json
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


def test_only_zeta_keeps_a_constant_rate(tmp_path, monkeypatch):
    """The emissivity control's group steps at its initial rate every epoch,
    the first included (building the warmup scheduler scales every group);
    the control (and any other group, e.g. weak-constraint corrections)
    follows the warmup/cosine schedule down to lr * end_factor."""
    made = []
    zeta_lrs = []
    real = torch.optim.AdamW

    class Recording(real):
        def __init__(self, groups, **kw):
            groups = list(groups)
            groups.append({'params': [torch.zeros(1, requires_grad=True)], 'lr': 0.02})   # a third, scheduled group
            super().__init__(groups, **kw)
            made.append(self)

        def step(self, *a, **k):
            zeta_lrs.append(self.param_groups[1]['lr'])
            return super().step(*a, **k)
    monkeypatch.setattr(torch.optim, 'AdamW', Recording)
    p = RadProblem(tmp_path, emis_control='per_obs', bg_check=4.0, truth_shift=0.3)
    _run(p, tmp_path, monkeypatch)
    control, zeta, other = made[0].param_groups
    assert zeta.get('zeta') and zeta['initial_lr'] == p.traj['z_learn_rate']
    assert len(zeta_lrs) > 1 and all(lr == p.traj['z_learn_rate'] for lr in zeta_lrs)
    assert control['lr'] < 0.2 * control['initial_lr']
    assert not other.get('zeta') and other['lr'] < 0.5 * other['initial_lr']   # main's cosine: one absolute floor


def test_weak_constraint_with_radiances(tmp_path, monkeypatch):
    """Weak constraint and radiances together: three optimizer groups (control,
    corrections, zeta), each on its own rate; the analysis diagnostics take the
    corrections and the fitted zeta."""
    made = []
    real = torch.optim.AdamW

    class Recording(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(torch.optim, 'AdamW', Recording)
    wc = {'every_hours': 12, 'learn_rate_factor': 0.5, 'weight_decay': 1e-3}
    p = RadProblem(tmp_path, emis_control='per_obs', bg_check=4.0, truth_shift=0.3)
    p.exp['weak_constraint'] = wc
    exp, lsave = _run(p, tmp_path, monkeypatch)
    assert lsave[-1] < lsave[0]
    control, eta, zeta = made[0].param_groups
    assert not eta.get('zeta') and eta['initial_lr'] == pytest.approx(0.5 * control['initial_lr'])
    assert eta['weight_decay'] == 1e-3 and zeta['weight_decay'] == 0.0
    assert zeta.get('zeta') and zeta['initial_lr'] == p.traj['z_learn_rate']
    # control and corrections decay to their own initial rate * end_factor
    for g in (control, eta):
        assert g['lr'] == pytest.approx(g['initial_lr'] * SOLVER['end_factor'], rel=1e-6)
    saved = torch.load(utils._wc_file(exp, exp['date']), weights_only=False)
    assert all(float(c.norm()) > 0 for c in saved['corrections'])
    assert torch.count_nonzero(p.traj['zeta_best']) > 0


def test_radiance_background_takes_the_carried_corrections(tmp_path, monkeypatch):
    """The radiance O-B comes from the trajectory the minimization starts
    from: with the previous cycle's weak-constraint corrections (#47)."""
    p = RadProblem(tmp_path, bg_check=4.0)
    p.exp['weak_constraint'] = {'every_hours': 12, 'learn_rate_factor': 0.5, 'weight_decay': 1e-3}
    exp = {**copy.deepcopy(p.exp), **SOLVER, 'max_epoch': 1, 'path_output': str(tmp_path) + '/',
           'cycle': True, 'dt_init': 12}
    seen = []
    real = utils.compute_ps_observation_hx

    def spy(*a, **k):
        seen.append(k.get('wc_state'))
        return real(*a, **k)
    monkeypatch.setattr(utils, 'compute_ps_observation_hx', spy)

    def background(e):
        utils.compute_optimal(e, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, LOG,
                              rad_trajs=p.rad_trajs)
        return p.traj['background_hx']['model_equivalent'].copy(), e['wc_state']
    plain, left = background(exp)
    assert seen[0] is None
    prev = {**left, 'date': utils.add_hours(exp['date'], -12), 'hours': [12, 24],
            'corrections': 0.3 * torch.ones((2,) + tuple(left['corrections'].shape[1:]))}
    carried, _ = background({**exp, 'wc_state': prev})
    assert seen[1] is not None and not np.array_equal(plain, carried)


def test_loss_history_has_the_radiance_cost_per_slot(tmp_path, monkeypatch):
    """The history JSON lists each sensor's Jo per obs slot next to the ps
    one, and with no other term in the cost they add up to the total."""
    p = RadProblem(tmp_path, bg_check=4.0, truth_shift=0.3)
    exp, _ = _run(p, tmp_path, monkeypatch)
    with open(f"{tmp_path}/{exp['date']}_loss_latent_1h_{exp['max_epoch']}it.json") as f:
        history = json.load(f)
    for h in history:
        assert list(h['all_loss_rad']) == ['atms'] and len(h['all_loss_rad']['atms']) == len(h['all_loss'])
        assert sum(h['all_loss_rad']['atms']) > 0
        assert sum(h['all_loss']) + sum(h['all_loss_rad']['atms']) == pytest.approx(h['loss'], rel=1e-10)


def test_loss_history_has_no_radiance_cost_without_radiances(tmp_path, monkeypatch):
    p = RadProblem(tmp_path, monitor_only=True)
    exp, _ = _run(p, tmp_path, monkeypatch)
    with open(f"{tmp_path}/{exp['date']}_loss_latent_1h_{exp['max_epoch']}it.json") as f:
        assert all(h['all_loss_rad'] is None for h in json.load(f))
