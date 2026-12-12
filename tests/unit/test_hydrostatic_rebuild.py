"""hydrostatic_rebuild.py and exp.z_rebuild (long_window_4dvar_utils.
rebuild_hydrostatic_state): the hydrostatic rebuild of a background's
geopotential and its surface pressure.

The reference columns are exact: isothermal (or with Tv linear in ln p, which
the PCHIP integral reproduces exactly), so the expected answers do not depend
on the implementation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import hydrostatic_rebuild as hr
import long_window_4dvar_utils as utils

RD, G = hr.RD, hr.GRAV
LEVS = np.array([1000., 925., 850., 700., 500., 300., 250., 100., 50., 10.])
SP = np.array([1013., 920., 760.]) * 100.          # Pa: all levels above ground; 1000 below; 1000-850 below
T0 = np.array([280., 250., 230.])
ORO = np.array([0., 7000., 21000.])                 # surface geopotential, m2 s-2


def iso_columns():
    """Exact isothermal dry columns, (n_lev, 3): phi(p) = oro + Rd T ln(sp / p), also below ground."""
    t = np.repeat(T0[None], len(LEVS), 0)
    phi = ORO[None] + RD * T0[None] * np.log(SP[None] / (LEVS[:, None] * 100.))
    return t, phi


def test_rebuild_reproduces_an_isothermal_column_from_a_wrong_one():
    t, phi = iso_columns()
    above = LEVS[:, None] * 100. < SP[None]
    bad = phi + np.where(above, 0.0, 0.0) + 50.0 * np.sin(np.arange(len(LEVS)))[:, None] * above
    ka = np.argmax(phi > ORO[None], 0)
    bad[ka, np.arange(3)] = phi[ka, np.arange(3)]     # the anchor (lowest level above ground) is kept
    out = hr.rebuild_z(t, None, bad, ORO, LEVS)
    np.testing.assert_allclose(out[above], phi[above], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(out[~above], bad[~above])   # below ground: the input's own values


def test_rebuild_of_a_hydrostatic_state_is_the_identity_and_level_order_is_free():
    """Tv linear in ln p (PCHIP is exact for it), moist, in a shuffled level order."""
    x = -np.log(LEVS * 100.)
    q = np.where(LEVS >= 500, 5e-3, 0.0)
    tv = 290. + 20. * (x - x[0])                      # K, linear in ln p
    t = (tv / (1 + 0.608 * q))[:, None].repeat(3, 1)
    phi = (RD * (20. / 2 * (x - x[0]) ** 2 + 290. * (x - x[0])))[:, None] + np.array([[-500., 0., 100.]])
    orog = np.array([-1000., -1000., -1000.])         # every level above ground
    o = np.random.default_rng(0).permutation(len(LEVS))
    out = hr.rebuild_z(t[o], q[o, None].repeat(3, 1), phi[o], orog, LEVS[o])
    np.testing.assert_allclose(out, phi[o], rtol=0, atol=1e-6)


def test_top_hpa_keeps_the_model_thicknesses_above():
    t, phi = iso_columns()
    bad = phi.copy()
    up = LEVS < 100.
    bad[up] += np.array([[30., -20., 5.], [80., 10., -40.]])
    out = hr.rebuild_z(t, None, bad, ORO, LEVS, top_hpa=100.)
    k100 = int(np.where(LEVS == 100.)[0][0])
    shift = out[k100] - bad[k100]
    np.testing.assert_allclose(out[up], bad[up] + shift[None], rtol=0, atol=1e-9)


def test_sp_from_z_inverts_the_log_p_interpolation():
    _, phi = iso_columns()
    np.testing.assert_allclose(hr.sp_from_z(phi, ORO, LEVS), SP, rtol=1e-12)


def test_correction_table_is_subtracted_by_level_and_latitude_band(tmp_path):
    t, phi = iso_columns()
    tab = {'meta': {}, 'levels': [float(p) for p in LEVS], 'lat_edges': [-90., 0., 90.],
           'dz_m': [[float(i), float(10 + i)] for i in range(len(LEVS))]}
    f = tmp_path / 'corr.json'
    f.write_text(json.dumps(tab))
    corr = hr.ZCorrection(str(f))
    lat = np.array([-45., 10., 60.])
    out = hr.rebuild_z(t, None, phi, ORO, LEVS, correction=corr, lat=lat, below='none')
    expect = phi - G * np.array([[i, 10 + i, 10 + i] for i in range(len(LEVS))])
    np.testing.assert_allclose(out, expect, rtol=0, atol=1e-6)


def test_shipped_table_is_the_2016_era5_fit():
    corr = hr.ZCorrection('data/zrebuild/zrebuild_corr_era5_2016.json')
    assert corr.meta['fit_period'] == '2016' and corr.dz_m.shape == (len(corr.levels), len(corr.edges) - 1)
    assert len(corr.levels) == 37 and corr.edges[0] == -90. and corr.edges[-1] == 90.
    assert np.isfinite(corr.dz_m).all() and np.abs(corr.dz_m).max() < 200.


# --- exp.z_rebuild on a packed AIFS-like state ----------------------------------

QLEVS = LEVS[LEVS >= 500]
NAMES = ([f'z_{int(p)}' for p in LEVS] + [f't_{int(p)}' for p in LEVS] + [f'q_{int(p)}' for p in QLEVS]
         + ['sp', 'z', 'msl'])                         # 'z' alone: the orography input


class FakeAIFS:
    state_layout = 'channels_last'
    lats = np.array([-45., 10., 60.])

    def resolve_columns(self, name):
        if name in ('z', 't', 'q'):
            return [NAMES.index(f'{name}_{int(p)}') for p in (QLEVS if name == 'q' else LEVS)]
        if name == 'geopotential_at_surface':
            return [NAMES.index('z')]
        return [NAMES.index(name)]

    def pressure_levels(self, name):
        return (QLEVS if name == 'q' else LEVS).astype(np.float32)

    def wrap_state(self, state, date):
        return SimpleNamespace(state=state, date=date)


def packed(perturb=0.0):
    t, phi = iso_columns()
    x = np.zeros((3, len(NAMES)))
    for k, p in enumerate(LEVS):
        x[:, NAMES.index(f'z_{int(p)}')] = phi[k] + perturb * (k % 3) * (LEVS[k] * 100. < SP) * (k > 2)
        x[:, NAMES.index(f't_{int(p)}')] = t[k]
    x[:, NAMES.index('sp')] = SP + 900. * perturb
    x[:, NAMES.index('z')] = ORO
    x[:, NAMES.index('msl')] = 101000.
    return x


def test_z_rebuild_restores_z_and_sp_on_every_time_level():
    good = packed()
    s = torch.as_tensor(np.stack([packed(40.), packed(70.)]))[None]
    out = utils.rebuild_hydrostatic_state(FakeAIFS(), SimpleNamespace(state=s, date=None),
                                          {'correction': None, 'top_hpa': None, 'sp': True})
    for tl in range(2):
        np.testing.assert_allclose(out.state[0, tl].numpy(), good, rtol=0, atol=1e-5)
    assert torch.equal(s, torch.as_tensor(np.stack([packed(40.), packed(70.)]))[None])   # input untouched


def test_z_rebuild_keeps_sp_when_asked():
    s = torch.as_tensor(packed(40.))[None, None]
    out = utils.rebuild_hydrostatic_state(FakeAIFS(), SimpleNamespace(state=s, date=None),
                                          {'sp': False, 'top_hpa': None})
    i = NAMES.index('sp')
    assert torch.equal(out.state[..., i], s[..., i])


@pytest.mark.parametrize('exp, match', [
    ({'model_backend': 'fcn3', 'z_rebuild': {'top_hpa': 100}}, 'z_rebuild is supported for model_backend: aifs'),
    ({'z_rebuild': {'bogus': 1}}, 'z_rebuild must be a mapping'),
    ({'z_rebuild': True}, 'z_rebuild must be a mapping'),
    ({'model_backend': 'fcn3', 'hydrostatic_z': True}, 'hydrostatic_z is supported for model_backend: aifs'),
])
def test_invalid_hydrostatic_configs_rejected(tmp_path, exp, match):
    from test_config import write_config
    with pytest.raises(ValueError, match=match):
        utils.load_config(write_config(tmp_path, **exp))


def test_missing_correction_table_rejected(tmp_path):
    from test_config import write_config
    with pytest.raises(FileNotFoundError, match='z_rebuild.correction'):
        utils.load_config(write_config(tmp_path, z_rebuild={'correction': str(tmp_path / 'nope.json')}))
