"""diagnostics/forecast_verif.py: lead times, run-independent samples, sums and checks."""

import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'diagnostics'))
import forecast_verif as fv  # noqa: E402


def test_window_end_step():
    # 5-day window cycled every 6 h: the background of C starts 114 h before the previous window's end
    assert fv.step_of_window_end(120, 6) == 19
    assert fv.step_of_window_end(120, 12) == 18
    for bad in ((120, 3), (120, 0), (120, 126)):
        with pytest.raises(ValueError):
            fv.step_of_window_end(*bad)


def test_region_masks_partition_the_globe():
    m = fv.region_masks(np.array([90., 20., 19.9, 0., -19.9, -20., -90.]))
    assert (m['NH'].astype(int) + m['TR'] + m['SH'] == 1).all() and m['GL'].all()


def test_departure_sums_match_brute_force():
    rng = np.random.default_rng(0)
    dep, used, lat = rng.normal(size=(3, 50)), rng.random((3, 50)) > 0.4, rng.uniform(-90, 90, 50)
    s = fv.departure_sums(np.where(used, dep, np.nan), used, lat)   # an unused NaN must not leak in
    for i, r in enumerate(fv.REGIONS):
        for lev in range(3):
            d = dep[lev][used[lev] & fv.region_masks(lat)[r]]
            np.testing.assert_allclose(s[i, lev], [d.size, d.sum(), (d ** 2).sum()])
    np.testing.assert_allclose(s[:3].sum(0), s[3])


def test_departure_sums_take_each_levels_own_latitude():
    # a balloon crossing 20N between two levels counts in TR below and NH above
    dep, used = np.array([[1.], [2.]]), np.ones((2, 1), bool)
    s = fv.departure_sums(dep, used, np.array([[19.9], [20.1]]))
    nh, tr = fv.REGIONS.index('NH'), fv.REGIONS.index('TR')
    np.testing.assert_allclose(s[tr], [[1, 1, 1], [0, 0, 0]])
    np.testing.assert_allclose(s[nh], [[0, 0, 0], [1, 2, 4]])


def test_field_scores_leave_out_points_below_the_surface():
    lat, w = np.array([50., 40., 0., -50.]), np.array([1., 3., 2., 2.])
    fc, truth, sp = np.array([2., 100., 1., -1.]), np.zeros(4), np.array([1000., 700., 1000., 1000.])
    s = fv.field_scores(fc, truth, sp, 850, w, lat)
    np.testing.assert_allclose(s, [[2, 4], [1, 1], [-1, 1], [2 / 5, 8 / 5]])
    assert fv.field_scores(fc, truth, sp, None, w, lat)[0, 0] == pytest.approx((2 + 300) / 4)
    for bad in (np.nan, np.inf):                            # at the point left out: no effect
        fc[1] = bad
        np.testing.assert_allclose(fv.field_scores(fc, truth, sp, 850, w, lat), s)
    fc[1], fc[2] = 100., np.nan                             # at a scored point: its regions only
    np.testing.assert_array_equal(np.isnan(fv.field_scores(fc, truth, sp, 850, w, lat)[:, 0]),
                                  [False, True, False, True])
    assert np.isnan(fv.field_scores(fc, truth, np.full(4, 700.), 850, w, lat)).all()


def test_without_gross_check_keeps_the_original():
    t = {'bg_check_threshold_t': 3., 'bg_check_absolute_t': 9., 'mask_t': 1}
    assert fv.without_gross_check(t) == {'mask_t': 1}
    assert 'bg_check_threshold_t' in t


def test_same_obs_difference():
    o = np.array([[1., np.nan, 3.]])
    saved_o, saved_h = np.array([[1., np.nan, 3., np.nan]]), np.array([[1., 0., 3., 0.]])
    assert fv.same_obs_difference(o, o + .5, saved_o, saved_h) == (2, .5)
    n, d = fv.same_obs_difference(o, o, np.array([[1., 2., 4.]]), o)   # other obs: no comparison, not a pass
    assert n == 0 and np.isnan(d)


class ToyModel:
    lats, area_weights = np.array([60., 0., -60.]), np.ones(3)

    def advance(self, state, steps=1, use_checkpoint=True):
        assert steps == 1 and not torch.is_grad_enabled()
        return state + 1.

    def decode_state(self, state):
        out = {v: state * torch.ones(3, 3) for v in 'ztuvq'}
        out['sp'] = state * torch.ones(3)
        return out

    def pressure_levels(self, base):
        return np.array([850., 500., 250.]) if base != 't' else np.array([850., 250., 50.])


class ToyVerification:
    """ERA5 = 0; obs = 0; the ERA5 check rejects station 0."""
    bases = ['t']

    def __init__(self, n):
        self.ps_ob, self.ps_lat = np.zeros((n, 3)), np.tile([60., 0., -60.], (n, 1))
        self.raob_ob, self.raob_lat = {'t': np.zeros((n, 3, 3))}, {'t': np.repeat(self.ps_lat[:, None], 3, 1)}
        self.dates = []

    def truth(self, date):
        self.dates.append(date)
        return {f[0]: np.zeros(3) for f in fv.FIELDS}, np.full(3, 1000.)

    def hx(self, decoded, j, read_only=True):
        return {'ps': (decoded['sp'].numpy(), np.ones(3, bool)), 't': (decoded['t'].numpy(), np.ones((3, 3), bool))}

    def reference(self, j, date):
        ok = np.array([False, True, True])
        return {'ps': (np.zeros(3), {'read': np.ones(3, bool), 'era5': ok}),
                't': (np.zeros((3, 3)), {'read': np.ones((3, 3), bool), 'era5': np.tile(ok, (3, 1))})}


def test_leads_are_counted_from_the_window_end():
    fmt = '%Y-%m-%dT%H'
    utils = SimpleNamespace(add_hours=lambda d, h: (datetime.strptime(d, fmt) + timedelta(hours=h)).strftime(fmt))
    ver = ToyVerification(5)
    res, kept, at_init = fv.score_forecast(utils, ToyModel(), torch.zeros(()), ver, '2025-12-09T06', 120, 6, 24)
    # the toy state counts 6-h steps from cycle start: 19 at the window end (lead 0), 23 at lead 24 h
    ps, gl = res['sums']['ps'], fv.REGIONS.index('GL')
    assert ps.shape == (2, 2, 5, 4, 3)
    np.testing.assert_allclose(-ps[0, 0, :, gl, 1] / ps[0, 0, :, gl, 0], [19, 20, 21, 22, 23])
    np.testing.assert_allclose(ps[0, 0, :, gl, 0], 3)      # read-time QC
    np.testing.assert_allclose(ps[1, 0, :, gl, 0], 2)      # and the ERA5 check
    np.testing.assert_allclose(ps[:, 1, ..., 1:], 0)       # ERA5's own departures
    assert res['sums']['t'].shape == (2, 2, 5, 4, 3, 3)
    assert ver.dates[19] == '2025-12-14T00' and ver.dates[-1] == '2025-12-15T00' and len(ver.dates) == 24
    i = [f[0] for f in fv.FIELDS].index('t850')
    np.testing.assert_allclose(res['era5'][:, i, gl, 0], np.arange(24))
    assert max(s for s, _ in kept) == 20                   # kept to the end of the cycle's own window
    np.testing.assert_allclose(at_init['ps'], 20)          # lead dt_init


def test_invalid_forecast_gives_nan_on_the_same_obs():
    class Invalid(ToyVerification):
        def hx(self, decoded, j, read_only=True):
            out = super().hx(decoded, j, read_only)
            if j == 1:                                     # lead 6 h: no valid H(x) at the tropical station
                for h, used in out.values():
                    h[..., 1], used[..., 1] = 0., False
            return out

    utils = SimpleNamespace(add_hours=lambda d, h: d)

    def sums(ver):
        return fv.score_forecast(utils, ToyModel(), torch.zeros(()), ver, 'C', 120, 6, 24)[0]['sums']
    good, bad = sums(ToyVerification(5)), sums(Invalid(5))
    for k in ('ps', 't'):
        np.testing.assert_array_equal(bad[k][..., 0], good[k][..., 0])       # counts
        np.testing.assert_array_equal(bad[k][:, 1], good[k][:, 1])           # ERA5 reference
        nan = np.isnan(bad[k][:, 0, ..., 1])
        hit = np.zeros_like(nan)
        hit[:, 1, [fv.REGIONS.index('TR'), fv.REGIONS.index('GL')]] = True
        np.testing.assert_array_equal(nan, hit)


def test_missing_input_state_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        fv.main(['c.yml', str(tmp_path / 'o'), '--runs', f'a={tmp_path}', '--cycles', '2025-12-09T06'])


class LevelModel:
    def pressure_levels(self, base):
        return np.array([1000., 850., 700., 500., 250., 50.])


def verification(ps_operator='ps_native', without=(), drift=True):
    """A Verification on made-up readers."""
    raobs = {'variables': ('t', 'u'), 'lat': torch.tensor([[19.]]), 'values_t': torch.zeros(1, 2, 1),
             'values_u': torch.zeros(1, 2, 1)}
    if drift:
        raobs['lat_t'] = torch.tensor([[[19.5], [20.5]]])
    utils = SimpleNamespace(
        get_verif=lambda *a, **k: {v: torch.zeros(1) for v in ('z', 't', 'q', 'u', 'v', 'sp') if v not in without},
        get_psobs=lambda *a: {'lat': torch.zeros(1, 1), 'ob': torch.zeros(1, 1)}, get_raobs=lambda *a: raobs)
    return fv.Verification(utils, {'model_backend': 'toy', 'ps_operator': ps_operator}, LevelModel(), None, None,
                           '2025-12-14T00', 24)


def test_raob_latitude_is_the_drifted_one_when_available():
    lat = verification().raob_lat
    np.testing.assert_allclose(lat['t'][0], [[19.5], [20.5]])
    np.testing.assert_allclose(lat['u'][0], [19.])         # no drift position: the station's


def test_700_hpa_index_for_the_ps_operator():
    assert verification('ps').exp['nlev700'] == 2
    assert 'nlev700' not in verification().exp


def test_backend_without_the_scored_fields_is_rejected():
    with pytest.raises(ValueError, match="'toy' is not supported.* no t850, t250, t50, sp"):
        verification(without=('t', 'sp'))


def test_checks_skip_what_the_run_did_not_save(tmp_path, capsys):
    ob = np.array([[1., 2.]])
    ver = SimpleNamespace(bases=['t', 'u'], ps={'n_valid': [0, 2]}, ps_ob=np.array([[0., 0.], [1000., 1001.]]),
                          raobs={'mask_' + b: torch.ones((2, 1, 2), dtype=torch.bool) for b in 'tu'},
                          raob_ob={b: np.stack([ob, ob]) for b in 'tu'})
    at_init = {'ps': np.array([999., 1001.]), 't': ob, 'u': ob}

    def check():
        return fv.check_against_saved(str(tmp_path), 'C', 'S', {}, at_init, ver, 6)

    def save(kind, **values):
        xr.Dataset({k: (tuple(f'{k}{i}' for i in range(np.ndim(v))), v) for k, v in values.items()}).to_netcdf(
            tmp_path / f'C_{kind}_S.nc')

    out = check()                                          # nothing saved
    assert out['check_ps_n'] == out['check_raob_t_n'] == out['check_raob_u_n'] == 0
    assert np.isnan(out['check_raob_t_max_diff']) and capsys.readouterr().out.count('not checked') == 3
    save('observation_diagnostics', surface_pressure_observation=ver.ps_ob, surface_pressure_background=ver.ps_ob)
    save('raobs_diagnostics', t_observation=np.stack([ob, ob]), t_background=np.stack([ob, ob + .5]))   # no u
    out = check()
    assert (out['check_ps_n'], out['check_ps_max_diff']) == (2, 1.)
    assert (out['check_raob_t_n'], out['check_raob_t_max_diff']) == (2, .5) and out['check_raob_u_n'] == 0


def test_horizon_shorter_than_the_cycle_step_is_an_error(tmp_path, monkeypatch, capsys):
    import long_window_4dvar_utils as utils

    class ModelLoaded(Exception):
        pass

    def get_model(exp):
        raise ModelLoaded

    exp = {'n_verif': 20, 'dt_verif': 6, 'dt_init': 12, 'raobs_enabled': True}
    monkeypatch.setattr(utils, 'load_config', lambda path: (dict(exp), {'5': {}}))
    monkeypatch.setattr(utils, 'get_window', lambda e, name, windows: e)
    monkeypatch.setattr(utils, 'get_model', get_model)
    (tmp_path / '2025-12-09T06_control_inputs_120h_50it.pkl').touch()
    args = ['c.yml', str(tmp_path / 'o'), '--runs', f'a={tmp_path}', '--cycles', '2025-12-09T06', '--hours']
    with pytest.raises(SystemExit):
        fv.main(args + ['6'])
    assert 'at least dt_init (12)' in capsys.readouterr().err
    with pytest.raises(ModelLoaded):
        fv.main(args + ['12'])
    exp['raobs_enabled'] = False                           # a ps-only config: nothing to score the profiles with
    with pytest.raises(SystemExit):
        fv.main(args + ['12'])
    assert 'observations.raobs.enabled must be true' in capsys.readouterr().err
