"""_compute_aircraft_observation_diagnostics_at_time: the aircraft forward
operator's QC (UFO aircraft_gfs_qc.yaml's Background Check and
WindDirAngleDiff; GDASApp's QM-3 thresholds and WindsSPDBCheck), frozen QC,
and the gradient of the aircraft Jo term -- on hand-built single-level
trajectories, so every O-B is known exactly."""

import math

import numpy as np
import pytest
import torch

import long_window_4dvar_utils as utils


def _traj(obs, error, n_points=None, bases=('t',), **extra):
    """One slot, one model level (so H(x) = the field at the point's grid
    column), point i sampled at grid point i."""
    n = len(next(iter(obs.values()))) if n_points is None else n_points
    traj = {
        'variables': list(bases),
        'interp_idx': torch.arange(n)[None, :, None].repeat(1, 1, 4),
        'interp_wts': torch.tensor([1., 0., 0., 0.]).repeat(1, n, 1),
    }
    for base in bases:
        traj['level_idx_'+base] = torch.zeros(1, n, dtype=torch.int64)
        traj['vert_neighbor_idx_'+base] = torch.zeros(1, n, dtype=torch.int64)
        traj['vert_alpha_'+base] = torch.zeros(1, n)
        traj['values_'+base] = torch.as_tensor([obs[base]], dtype=torch.float64)
        traj['mask_'+base] = torch.ones(1, n, dtype=torch.bool)
        traj['error_'+base] = torch.full((1, n), float(error[base]), dtype=torch.float64)
    traj.update(extra)
    return traj


def _run(traj, decoded, frozen_qc=False):
    return utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0, frozen_qc=frozen_qc)


def test_background_check_uses_min_of_absolute_and_relative_limit():
    # error 4 -> 6-sigma limit 24, capped by the 19 m/s absolute limit
    traj = _traj({'u': [18.9, 19.1, -19.1]}, {'u': 4.}, bases=('u',),
                 bg_check_threshold_u=6.0, bg_check_absolute_u=19.0)
    used = _run(traj, {'u': torch.zeros(1, 3, dtype=torch.float64)})['u'][3]
    assert used.tolist() == [True, False, False]
    # error 1 -> limit 6 (relative binds)
    traj = _traj({'u': [5.9, 6.1]}, {'u': 1.}, bases=('u',), bg_check_threshold_u=6.0, bg_check_absolute_u=19.0)
    assert _run(traj, {'u': torch.zeros(1, 2, dtype=torch.float64)})['u'][3].tolist() == [True, False]


def test_temperature_check_has_no_absolute_limit():
    traj = _traj({'t': [6.9, 7.1]}, {'t': 1.}, bg_check_threshold_t=7.0)
    assert _run(traj, {'t': torch.zeros(1, 2, dtype=torch.float64)})['t'][3].tolist() == [True, False]


def test_wind_direction_difference_matches_ufo_formula():
    deg = 180. / math.pi
    u_o, v_o, u_m, v_m = 3., -4., -1., 2.
    expected = abs(math.atan2(-u_o, -v_o) * deg - math.atan2(-u_m, -v_m) * deg)
    expected = min(expected, abs(expected - 360.), abs(expected + 360.))
    got = utils._wind_direction_difference_deg(*(torch.tensor([x]) for x in (u_o, v_o, u_m, v_m)), 3.5)
    assert got.item() == pytest.approx(expected, abs=1e-4)
    # 170 deg apart either way round the circle -> 20 deg
    a, b = math.radians(170.), math.radians(-170.)
    got = utils._wind_direction_difference_deg(
        torch.tensor([-10. * math.sin(a)]), torch.tensor([-10. * math.cos(a)]),
        torch.tensor([-10. * math.sin(b)]), torch.tensor([-10. * math.cos(b)]), 3.5)
    assert got.item() == pytest.approx(20., abs=1e-3)


def test_wind_direction_check_rejects_both_components_and_spares_calm_winds():
    # point 0: obs from the south, model from the north (180 deg) -> both rejected
    # point 1: same directions but both observed components < 3.5 -> difference 0, kept
    # point 2: 30 deg apart -> kept
    rot = math.radians(30.)
    obs = {'u': [0., 3., 10. * math.sin(rot)], 'v': [10., -3., 10. * math.cos(rot)]}
    traj = _traj(obs, {'u': 3., 'v': 3.}, bases=('u', 'v'),
                 wind_direction_check={'max_angle_deg': 50.0, 'minimum_uv': 3.5})
    decoded = {'u': torch.tensor([[0., 3., 0.]], dtype=torch.float64),
               'v': torch.tensor([[-10., 3., 10.]], dtype=torch.float64)}
    results = _run(traj, decoded)
    assert results['u'][3].tolist() == [False, True, True]
    assert results['v'][3].tolist() == [False, True, True]


def test_background_check_scale_tightens_per_point():
    # GDASApp: t threshold 7 x0.7 = 4.9 for quality mark 3
    traj = _traj({'t': [5.0, 5.0]}, {'t': 1.}, bg_check_threshold_t=7.0,
                 bg_check_scale_t=torch.tensor([[1.0, 0.7]]))
    assert _run(traj, {'t': torch.zeros(1, 2, dtype=torch.float64)})['t'][3].tolist() == [True, False]


def _winds_spdb_reference(u_o, v_o, u_b, v_b, err, cgross, emin=1.4, emax=6.1):
    """UFO WindsSPDBCheck.cc + BackgroundCheck (function absolute
    threshold), transcribed: (u rejected, v rejected)."""
    udiff, vdiff = u_o - u_b, v_o - v_b
    residual = math.sqrt(udiff ** 2 + vdiff ** 2)
    obserr = max(emin, min(err, emax))
    out = []
    for diff in (udiff, vdiff):
        zz = cgross * obserr * (abs(diff) / residual) if residual > 0 else float('nan')
        out.append(abs(diff) > zz)  # NaN (0/0) -> never rejected, as in the C++ comparison
    return out


@pytest.mark.parametrize('u_o, v_o, err, cgross', [
    (10., 0., 1.0, 7.5),     # |O-B| 10 > 7.5 x max(1.0, 1.4) = 10.5? no -> kept
    (11., 0., 1.0, 7.5),     # 11 > 10.5: u rejected, v (O-B 0) kept
    (8., 8., 2.0, 6.0),      # vector 11.3 < 12: both kept
    (9., 9., 2.0, 6.0),      # vector 12.7 > 12: both rejected
    (20., 5., 8.0, 6.5),     # error clamped to 6.1: 20.6 < 39.65: kept
    (30., 30., 8.0, 4.2),    # QM-3 cgross 4.2 x 6.1 = 25.6 < 42.4: both rejected
])
def test_winds_spdb_check_matches_ufo(u_o, v_o, err, cgross):
    traj = _traj({'u': [u_o], 'v': [v_o]}, {'u': err, 'v': err}, bases=('u', 'v'),
                 wind_gross_check={'error_min': 1.4, 'error_max': 6.1},
                 wind_gross_cgross_u=torch.tensor([[cgross]]), wind_gross_cgross_v=torch.tensor([[cgross]]))
    results = _run(traj, {'u': torch.zeros(1, 1, dtype=torch.float64), 'v': torch.zeros(1, 1, dtype=torch.float64)})
    expected = _winds_spdb_reference(u_o, v_o, 0., 0., err, cgross)
    assert [not results['u'][3].item(), not results['v'][3].item()] == expected


def test_winds_spdb_check_skips_types_without_cgross():
    nan = float('nan')
    traj = _traj({'u': [50.], 'v': [50.]}, {'u': 1., 'v': 1.}, bases=('u', 'v'),
                 wind_gross_check={'error_min': 1.4, 'error_max': 6.1},
                 wind_gross_cgross_u=torch.tensor([[nan]]), wind_gross_cgross_v=torch.tensor([[nan]]))
    results = _run(traj, {'u': torch.zeros(1, 1, dtype=torch.float64), 'v': torch.zeros(1, 1, dtype=torch.float64)})
    assert results['u'][3].item() and results['v'][3].item()


def test_frozen_qc_uses_the_background_verdict():
    traj = _traj({'t': [0., 12.]}, {'t': 1.}, bg_check_threshold_t=8.0)
    background = torch.full((1, 2), 6., dtype=torch.float64)
    traj['bg_used'] = {'t': _run(traj, {'t': background})['t'][3][None]}
    assert traj['bg_used']['t'][0].tolist() == [True, True]
    moved = torch.full((1, 2), 12., dtype=torch.float64)
    assert _run(traj, {'t': moved})['t'][3].tolist() == [False, True]          # live
    assert _run(traj, {'t': moved}, frozen_qc=True)['t'][3].tolist() == [True, True]


def test_nonpositive_or_missing_error_is_never_used():
    traj = _traj({'t': [1., 1.]}, {'t': 1.})
    traj['error_t'][0, 1] = float('nan')
    assert _run(traj, {'t': torch.zeros(1, 2, dtype=torch.float64)})['t'][3].tolist() == [True, False]


def test_vertical_blend_uses_neighbor_level_at_the_same_column():
    # 2 levels x 2 columns; point 0 at column 1 blended 25% toward level 1
    traj = _traj({'t': [0.]}, {'t': 1.})
    traj['interp_idx'] = torch.tensor([[[1, 1, 1, 1]]])
    traj['vert_neighbor_idx_t'] = torch.tensor([[1]])
    traj['vert_alpha_t'] = torch.tensor([[0.25]])
    field = torch.tensor([[1., 2.], [10., 20.]], dtype=torch.float64)
    hx = _run(traj, {'t': field})['t'][1]
    assert hx.item() == pytest.approx(0.75 * 2. + 0.25 * 20.)


def test_vertical_interp_weights_match_log_linear_by_hand():
    levels = np.array([1000., 850., 700., 500.])
    pressure = np.array([925., 700., 1050., 400.])
    level = utils._nearest_level_index(levels, pressure)
    neighbor, alpha = utils._vertical_interp_weights(levels, level, pressure)
    assert level.tolist() == [0, 2, 0, 3]
    # 925 hPa: nearest level 0 (1000, tie -> first), blended toward 850 in ln p
    assert neighbor[0] == 1
    assert alpha[0] == pytest.approx(math.log(1000. / 925.) / math.log(1000. / 850.), rel=1e-6)
    # exactly on a level, and outside the column: no blend (clamped)
    assert alpha[1] == 0. and alpha[2] == 0. and alpha[3] == 0.


def test_aircraft_jo_gradient_matches_finite_difference():
    background = torch.tensor([[280., 282., 284.]], dtype=torch.float64, requires_grad=True)
    traj = _traj({'t': [279., 283.5, 290.]}, {'t': 1.5})
    traj['mask_t'][0, 2] = False

    def cost(b):
        _, _, err, used = results = _run(traj, {'t': b})['t']
        innov = torch.where(used, results[0], torch.zeros_like(results[0]))
        err = torch.where(used, err, torch.full_like(err, 1.e10))
        return ((innov / err) ** 2).sum()

    assert torch.autograd.gradcheck(cost, (background,))
    cost(background).backward()
    assert background.grad[0, 2].item() == 0.0
