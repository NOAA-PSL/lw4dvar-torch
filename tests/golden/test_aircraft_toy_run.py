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
