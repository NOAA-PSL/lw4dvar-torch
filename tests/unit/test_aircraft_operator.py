"""_compute_aircraft_observation_diagnostics_at_time: the aircraft forward
operator's QC (GDASApp's Background Check with its QM-3 thresholds and
WindsSPDBCheck), frozen QC, and the gradient of the aircraft Jo term -- on
hand-built single-level trajectories, so every O-B is known exactly."""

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


@pytest.mark.parametrize('missing', ['mask', 'interpolation'])
def test_winds_spdb_check_skips_incomplete_pairs(missing):
    # u O-B 3 m/s; v missing (the reader stores it as 0) against a model v of
    # 30 m/s. Counting that made-up 30 m/s departure in |V_o - V_b| would
    # reject u (limit 7.5 x 1.4 x 3 / 30.1 = 1.0 < 3); with the pair
    # incomplete there is no check, as for a missing component in UFO.
    traj = _traj({'u': [13.], 'v': [0.]}, {'u': 1., 'v': 1.}, bases=('u', 'v'),
                 wind_gross_check={'error_min': 1.4, 'error_max': 6.1},
                 wind_gross_cgross_u=torch.tensor([[7.5]]), wind_gross_cgross_v=torch.tensor([[7.5]]))
    model_v = torch.full((1, 1), 30., dtype=torch.float64)
    if missing == 'mask':
        traj['mask_v'] = torch.zeros(1, 1, dtype=torch.bool)
    else:
        model_v = torch.full((1, 1), float('nan'), dtype=torch.float64)
    results = _run(traj, {'u': torch.full((1, 1), 10., dtype=torch.float64), 'v': model_v})
    assert results['u'][3].item()
    assert not results['v'][3].item()
    # the same u with v present (O-B -30): the vector check applies and rejects u
    traj['mask_v'] = torch.ones(1, 1, dtype=torch.bool)
    results = _run(traj, {'u': torch.full((1, 1), 10., dtype=torch.float64),
                          'v': torch.full((1, 1), 30., dtype=torch.float64)})
    assert not results['u'][3].item()


def test_winds_spdb_pair_ignores_background_check_verdicts():
    # v fails its own background check (|O-B| 20 > 19 m/s), but it is present
    # and interpolated, so it still enters |V_o - V_b| for u: with the vector
    # departure 22.8, u's limit is 7.5 x 2 x 11/22.8 = 7.2 < 11, so u is rejected.
    traj = _traj({'u': [11.], 'v': [20.]}, {'u': 2., 'v': 2.}, bases=('u', 'v'),
                 bg_check_threshold_v=6.0, bg_check_absolute_v=19.0,
                 wind_gross_check={'error_min': 1.4, 'error_max': 6.1},
                 wind_gross_cgross_u=torch.tensor([[7.5]]), wind_gross_cgross_v=torch.tensor([[7.5]]))
    results = _run(traj, {'u': torch.zeros(1, 1, dtype=torch.float64), 'v': torch.zeros(1, 1, dtype=torch.float64)})
    expected = _winds_spdb_reference(11., 20., 0., 0., 2., 7.5)
    assert expected == [True, True]
    assert not results['u'][3].item() and not results['v'][3].item()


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


# ---------------------------------------------------------------------------
# observations.aircraft.below_surface: GDASApp's ObsErrorFactorPressureCheck
# on GFS L127 levels (+ the optional max_depth_hpa rejection)
# ---------------------------------------------------------------------------

BELOW_SURFACE = {'level_dlnp': 0.002553, 'inflation_per_level': {'t': 8.0, 'u': 4.0, 'v': 4.0, 'q': 8.0},
                 'max_depth_hpa': 10.0}


def test_below_surface_depth_counts_gfs_levels_in_ln_p():
    p = torch.tensor([990., 1000., 1005., 1012., float('nan')], dtype=torch.float64)
    sp = torch.full((5,), 1000., dtype=torch.float64)
    depth, rlow, reject = utils._aircraft_below_surface_depth(p, sp, BELOW_SURFACE)
    assert depth[:4].tolist() == [-10., 0., 5., 12.]
    # above or at the surface: no levels; below: ln(p/sp) / 0.002553 (UFO's grdcrd1 extrapolation)
    assert rlow[0] == 0. and rlow[1] == 0.
    assert float(rlow[2]) == pytest.approx(math.log(1.005) / 0.002553)
    assert float(rlow[3]) == pytest.approx(math.log(1.012) / 0.002553)
    assert reject.tolist() == [False, False, False, True, False]
    assert rlow[4] == 0.                                                    # NaN pressure (padding)
    _, _, reject = utils._aircraft_below_surface_depth(p, sp, {**BELOW_SURFACE, 'max_depth_hpa': None})
    assert not reject.any()


def _below_surface_traj(pressure, n_valid, bases=('t', 'u', 'v', 'q'), error=None):
    n = len(pressure)
    error = error or {'t': 1.5, 'u': 2.5, 'v': 2.5, 'q': 1.e-3}
    traj = _traj({b: [0.] * n for b in bases}, {b: error[b] for b in bases}, bases=bases)
    traj['pressure'] = torch.tensor([pressure], dtype=torch.float32)
    traj['n_valid'] = torch.tensor([n_valid], dtype=torch.int32)
    traj['below_surface'] = BELOW_SURFACE
    traj['meta'] = {'below_surface_hpa': np.full((1, n), np.nan, dtype=np.float32)}
    for b in bases:
        traj['meta']['available_'+b] = np.arange(n)[None] < n_valid
        traj['meta']['qc_flag_'+b] = np.zeros((1, n), dtype=np.int16)
    return traj


def test_resolve_below_surface_inflates_additively_and_rejects_deep_points():
    from aircraft_parquet import QC_BELOW_SURFACE
    # points: above ground, 5 hPa below, 20 hPa below, padding
    traj = _below_surface_traj([900., 1005., 1020., float('nan')], n_valid=3)
    utils._resolve_aircraft_below_surface(traj, 0, torch.tensor([1000., 1000., 1000., 1000.]))
    rlow5 = math.log(1.005) / 0.002553
    rlow20 = math.log(1.020) / 0.002553
    for base, error, c in (('t', 1.5, 8.), ('u', 2.5, 4.), ('q', 1.e-3, 8.)):
        got = traj['error_'+base][0].tolist()
        assert got[0] == pytest.approx(error)                               # above ground: untouched
        assert got[1] == pytest.approx(error + c * rlow5, rel=1e-6)          # UFO: error + factor x rlow
        assert got[2] == pytest.approx(error + c * rlow20, rel=1e-6)
        assert got[3] == pytest.approx(error)                               # padding: untouched
        assert traj['mask_'+base][0].tolist() == [True, True, False, True]
        assert traj['meta']['qc_flag_'+base][0].tolist() == [0, 0, QC_BELOW_SURFACE, 0]
    np.testing.assert_allclose(traj['meta']['below_surface_hpa'][0, :3], [-100., 5., 20.])
    assert np.isnan(traj['meta']['below_surface_hpa'][0, 3])


def test_resolve_below_surface_inflation_loosens_the_background_check():
    # t O-B 10 K at 5 hPa below: rejected by the 7-sigma check at error 1.4, kept once inflated
    traj = _below_surface_traj([1005.], n_valid=1, bases=('t',), error={'t': 1.4})
    traj['values_t'] = torch.tensor([[10.]], dtype=torch.float64)
    traj['bg_check_threshold_t'] = 7.0
    background = {'t': torch.zeros(1, 1, dtype=torch.float64)}
    assert _run(traj, background)['t'][3].tolist() == [False]
    utils._resolve_aircraft_below_surface(traj, 0, torch.tensor([1000.]))
    assert _run(traj, background)['t'][3].tolist() == [True]


class _GridInterp:
    def interp(self, idx, wts, field):
        return (field[..., idx] * wts).sum(dim=-1)


def test_slot_surface_pressure_is_time_interpolated_and_in_hpa():
    traj = _traj({'t': [0., 0.]}, {'t': 1.})
    lo = {'surface_pressure': torch.tensor([100000., 90000.])}
    hi = {'surface_pressure': torch.tensor([101000., 91000.])}
    sp = utils._aircraft_slot_surface_pressure_hpa(traj, 0, lo, hi, 0.25, _GridInterp())
    torch.testing.assert_close(sp, torch.tensor([1002.5, 902.5]))
    with pytest.raises(ValueError, match='not in Pa'):
        utils._aircraft_slot_surface_pressure_hpa(
            traj, 0, {'surface_pressure': torch.tensor([1000., 900.])}, hi, 0.0, _GridInterp())
    with pytest.raises(KeyError, match='surface_pressure'):
        utils._aircraft_slot_surface_pressure_hpa(traj, 0, {}, {}, 0.0, _GridInterp())


class _FakeModel:
    """decode_state gives a uniform surface pressure (Pa) that rises 1000 Pa per 6 h step."""
    def decode_state(self, state):
        return {'surface_pressure': torch.full((2,), 100000. + 1000. * state)}

    def advance(self, state, steps=1, use_checkpoint=False):
        return state + steps


def test_below_surface_is_resolved_once_from_the_background_pass(monkeypatch):
    # stub the per-slot operators: only the below-surface bookkeeping is under test
    monkeypatch.setattr(utils, '_compute_ps_observation_diagnostics_at_time',
                        lambda *a, **k: tuple(torch.zeros(1) for _ in range(6)))
    monkeypatch.setattr(utils, '_compute_aircraft_observation_diagnostics_at_time',
                        lambda model, decoded, traj, gi, j, **k: {
                            'u': (torch.zeros(2), torch.zeros(2), traj['error_u'][j], traj['mask_u'][j])})
    traj = _below_surface_traj([1005., 1015.], n_valid=2, bases=('u',))
    traj['below_surface_resolved'] = False
    psobs = {'n_steps': 1, 'step_lo': torch.tensor([0]), 'alpha': torch.tensor([0.5])}
    run = lambda step_start: utils.compute_ps_observation_hx(  # noqa: E731
        _FakeModel(), 0, None, psobs, {'nobs_max': 1}, _GridInterp(), [], step_start=step_start, aircraft_traj=traj)
    # an analysis pass (step_start > 0) never resolves it
    run(1)
    assert traj['error_u'][0].tolist() == [2.5, 2.5] and not traj['below_surface_resolved']
    # the background pass: sp = 1005 hPa at alpha 0.5 -> point 0 at the surface, point 1 10 hPa below
    run(0)
    expected = 2.5 + 4. * math.log(1015. / 1005.) / 0.002553
    assert traj['error_u'][0].tolist() == pytest.approx([2.5, expected], rel=1e-6)
    assert traj['below_surface_resolved']
    np.testing.assert_allclose(traj['meta']['below_surface_hpa'][0], [0., 10.], atol=1e-3)
    # a second background pass does not inflate again
    run(0)
    assert traj['error_u'][0].tolist() == pytest.approx([2.5, expected], rel=1e-6)


# ---------------------------------------------------------------------------
# observations.aircraft.density_control


def test_density_cap_weights_count_used_obs_per_box_and_level():
    #                 3 in one cell      other level  other box  unused, crowded cell
    lat = torch.tensor([10.2, 10.5, 10.9, 10.3, 12.5, 10.4])
    lon = torch.tensor([20.1, 20.6, 20.9, 20.2, 20.5, 20.5])
    level = torch.tensor([3, 3, 3, 4, 3, 3])
    used = torch.tensor([True, True, True, True, True, False])
    w = utils._density_cap_weights(used, lat, lon, level, 37, 1.0, 2.0)
    np.testing.assert_allclose(w.numpy(), [2 / 3, 2 / 3, 2 / 3, 1, 1, 0], rtol=1e-6)
    # a cap at or above the crowding leaves every used ob at 1; caps need not be whole
    np.testing.assert_allclose(utils._density_cap_weights(used, lat, lon, level, 37, 1.0, 3.0).numpy(),
                               [1, 1, 1, 1, 1, 0])
    np.testing.assert_allclose(utils._density_cap_weights(used, lat, lon, level, 37, 1.0, 1.5).numpy()[:3],
                               [0.5, 0.5, 0.5], rtol=1e-6)
    # a 5-degree box also merges the box-2 ob (12.5N) into the crowded cell: n = 4
    np.testing.assert_allclose(utils._density_cap_weights(used, lat, lon, level, 37, 5.0, 2.0).numpy(),
                               [0.5, 0.5, 0.5, 1, 0.5, 0], rtol=1e-6)
    # every weight is 0 with nothing used
    assert not utils._density_cap_weights(torch.zeros(6, dtype=torch.bool), lat, lon, level, 37, 1.0, 2.0).any()


def test_density_cap_weights_wrap_in_longitude_and_split_by_time_bin():
    lat = torch.tensor([0.5, 0.5, 0.5, 0.5])
    lon = torch.tensor([-0.5, 359.5, 359.7, 359.9])     # -0.5 E is 359.5 E: one box
    level = torch.zeros(4, dtype=torch.int64)
    used = torch.ones(4, dtype=torch.bool)
    np.testing.assert_allclose(utils._density_cap_weights(used, lat, lon, level, 37, 1.0, 1.0).numpy(),
                               [0.25] * 4, rtol=1e-6)
    time_bin = torch.tensor([0, 0, 1, 1])
    np.testing.assert_allclose(utils._density_cap_weights(used, lat, lon, level, 37, 1.0, 1.0, time_bin).numpy(),
                               [0.5] * 4, rtol=1e-6)


def test_density_time_bins_split_the_slot_into_equal_bins():
    cfg = {'box_deg': 1.0, 'cap': 2.0, 'variables': ['t'], 'time_hours': 1.0}
    offsets = np.array([[-2.9, -2.0, -1.5, 0.0, 2.99, 3.0, np.nan, -3.5, 4.0]], dtype=np.float32)
    traj = {'meta': {'time_offset_hours': offsets}}
    assert utils._setup_aircraft_density_time_bins(cfg, 6.0, traj, 'cpu') is cfg
    # bins (-3,-2], (-2,-1], ..., (2,3]; outside the slot -> the end bins
    np.testing.assert_array_equal(traj['density_time_bin'].numpy(), [[0, 0, 1, 2, 5, 5, 2, 0, 5]])
    # one bin per slot: no per-point bins
    for time_hours in (None, 6.0):
        traj = {'meta': {'time_offset_hours': offsets}}
        utils._setup_aircraft_density_time_bins({**cfg, 'time_hours': time_hours}, 6.0, traj, 'cpu')
        assert 'density_time_bin' not in traj
    for time_hours in (4.0, 12.0):
        with pytest.raises(ValueError, match='whole number of bins'):
            utils._setup_aircraft_density_time_bins({**cfg, 'time_hours': time_hours}, 6.0, traj, 'cpu')
    assert utils._setup_aircraft_density_time_bins(None, 6.0, traj, 'cpu') is None


def test_aircraft_density_weights_only_for_configured_variables():
    traj = {'lat': torch.tensor([[10.2, 10.5]]), 'lon': torch.tensor([[20.1, 20.6]]),
            'level_idx_t': torch.tensor([[3, 3]]), 'level_idx_u': torch.tensor([[3, 3]]),
            'levels_hpa': {'t': torch.zeros(37), 'u': torch.zeros(37)},
            'density_control': {'box_deg': 1.0, 'cap': 1.0, 'variables': ['t'], 'time_hours': None}}
    used = torch.tensor([True, True])
    np.testing.assert_allclose(utils._aircraft_density_weights(traj, 0, 't', used).numpy(), [0.5, 0.5])
    assert utils._aircraft_density_weights(traj, 0, 'u', used) is None
    assert utils._aircraft_density_weights({**traj, 'density_control': None}, 0, 't', used) is None
