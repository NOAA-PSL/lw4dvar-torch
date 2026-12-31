"""diagnostics/forecast_verif.py: lead times, run-independent samples, sums and checks."""

import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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


def test_field_scores_leave_out_points_below_the_surface():
    lat, w = np.array([50., 40., 0., -50.]), np.array([1., 3., 2., 2.])
    fc, truth, sp = np.array([2., 100., 1., -1.]), np.zeros(4), np.array([1000., 700., 1000., 1000.])
    s = fv.field_scores(fc, truth, sp, 850, w, lat)
    np.testing.assert_allclose(s, [[2, 4], [1, 1], [-1, 1], [2 / 5, 8 / 5]])
    assert fv.field_scores(fc, truth, sp, None, w, lat)[0, 0] == pytest.approx((2 + 300) / 4)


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
        self.raob_ob, self.raob_lat = {'t': np.zeros((n, 3, 3))}, self.ps_lat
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


def test_missing_input_state_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        fv.main(['c.yml', str(tmp_path / 'o'), '--runs', f'a={tmp_path}', '--cycles', '2025-12-09T06'])
