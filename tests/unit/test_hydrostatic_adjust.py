"""long_window_4dvar_utils.hydrostatic_adjust (exp.hydrostatic_rebuild_z /
exp.reset_sp_from_z): the hydrostatic reset of an AIFS analysis.

The reference columns are isothermal and dry, so the hypsometric equation is
exact for them, z(p) = z_s + R_d T ln(p_s / p), and so is the log-p
interpolation of the ps diagnosis. The expected answers therefore do not
depend on the implementation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import long_window_4dvar_utils as utils

RD = 287.05
LEVS = [1000., 850., 700., 500., 250., 100., 50.]  # z and t; q only up to 500 hPa
QLEVS = [1000., 850., 700., 500.]
NAMES = ([f'z_{int(p)}' for p in LEVS] + [f't_{int(p)}' for p in LEVS] + [f'q_{int(p)}' for p in QLEVS]
         + ['sp', 'z'])  # 'z' alone: the orography input (geopotential_at_surface)


class FakeAIFS:
    state_layout = 'channels_last'

    def resolve_columns(self, name):
        if name in ('z', 't', 'q'):
            return [NAMES.index(f'{name}_{int(p)}') for p in (QLEVS if name == 'q' else LEVS)]
        if name == 'geopotential_at_surface':
            return [NAMES.index('z')]
        return [NAMES.index(name)]

    def pressure_levels(self, name):
        return np.array(QLEVS if name == 'q' else LEVS, dtype=np.float32)

    def wrap_state(self, state, date):
        return SimpleNamespace(state=state, date=date)


# three columns: surface pressure 1013 hPa (every level above ground, ps
# below the lowest level), 920 hPa (1000 below ground) and 760 hPa (1000 and
# 850 below ground); the isothermal temperature differs per column
SP = torch.tensor([1013., 920., 760.], dtype=torch.float64)
T0 = torch.tensor([280., 250., 230.], dtype=torch.float64)
ORO = torch.tensor([0., 7000., 21000.], dtype=torch.float64)  # surface geopotential, m^2/s^2


def column_state():
    """(1, 2 time levels, 3 points, n_vars) float64 state of the exact
    isothermal columns; the older time level is a copy plus 1."""
    x = torch.zeros(3, len(NAMES), dtype=torch.float64)
    for p in LEVS:
        z_s = ORO + RD * T0 * torch.log(SP / p)  # also extrapolated below ground, as ERA5 does
        x[:, NAMES.index(f'z_{int(p)}')] = z_s
        x[:, NAMES.index(f't_{int(p)}')] = T0
    x[:, NAMES.index('sp')] = SP * 100.
    x[:, NAMES.index('z')] = ORO
    return torch.stack([x + 1., x])[None]


def run(state, **kw):
    return utils.hydrostatic_adjust(FakeAIFS(), SimpleNamespace(state=state, date='d'), **kw).state


def zcols():
    return [NAMES.index(f'z_{int(p)}') for p in LEVS]


def test_consistent_column_is_unchanged_and_sp_recovered():
    state = column_state()
    out = run(state, rebuild_z=True, reset_sp=True)
    torch.testing.assert_close(out, state, rtol=1e-10, atol=1e-8)


def test_rebuild_restores_noisy_z_and_keeps_thickness_above_p_top():
    state = column_state()
    noisy = state.clone()
    g = torch.Generator().manual_seed(0)
    noisy[0, -1, :, zcols()] += 50. * torch.randn(3, len(LEVS), generator=g, dtype=torch.float64)
    out = run(noisy, rebuild_z=True, p_top=100.)
    new, old, true = out[0, -1][:, zcols()], noisy[0, -1][:, zcols()], state[0, -1][:, zcols()]
    k0 = [0, 1, 2]  # anchor (lowest above-ground level) of each column
    for i in range(3):
        a = k0[i]
        assert torch.equal(new[i, :a + 1], old[i, :a + 1])  # anchor and below ground: unchanged
        # above the anchor up to 100 hPa: the exact column, offset by the anchor's noise
        torch.testing.assert_close(new[i, a + 1:6] - new[i, a], true[i, a + 1:6] - true[i, a], rtol=0, atol=1e-6)
    # 50 hPa (above p_top) keeps its own thickness above 100 hPa
    torch.testing.assert_close(new[:, 6] - new[:, 5], old[:, 6] - old[:, 5], rtol=0, atol=1e-9)
    assert torch.equal(out[0, 0], noisy[0, 0])  # older time level untouched
    assert not torch.equal(noisy, out) and torch.equal(noisy[0, 0], state[0, 0])  # input not modified in place


def test_reset_sp_from_z():
    """sp from the (consistent) z, including ps below the lowest level
    (1013 hPa, extrapolated) and above the lowest levels (760 hPa)."""
    state = column_state()
    wrong = state.clone()
    wrong[0, -1, :, NAMES.index('sp')] += 300.  # 3 hPa off
    out = run(wrong, reset_sp=True)
    torch.testing.assert_close(out[0, -1, :, NAMES.index('sp')], SP * 100., rtol=0, atol=1e-6)
    other = [c for c in range(len(NAMES)) if c != NAMES.index('sp')]
    assert torch.equal(out[0, -1][:, other], wrong[0, -1][:, other])


def test_moist_virtual_temperature_thickens_layers():
    state = column_state()
    for p in QLEVS:
        state[0, -1, :, NAMES.index(f'q_{int(p)}')] = 0.01
    out = run(state, rebuild_z=True)
    i500, i700 = NAMES.index('z_500'), NAMES.index('z_700')
    dz = out[0, -1, 0, i500] - out[0, -1, 0, i700]
    assert float(dz) == pytest.approx(RD * 280. * 1.00608 * np.log(700. / 500.), rel=1e-12)


def test_off_and_unsupported_layout():
    ms = SimpleNamespace(state=column_state(), date='d')
    assert utils.hydrostatic_adjust(FakeAIFS(), ms) is ms
    fcn = FakeAIFS()
    fcn.state_layout = 'channels_first'
    with pytest.raises(NotImplementedError, match='channels_last'):
        utils.hydrostatic_adjust(fcn, ms, reset_sp=True)
