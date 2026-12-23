"""src/gpsro_operator.py: the Abel integral against the closed form for an
exponential atmosphere, the refractivity and NBAM/GDASApp formulas against
hand transcriptions of the UFO source, the NBAM level and super-refraction
checks on hand-built columns, and finite gradients through masked garbage."""

import math

import numpy as np
import pytest
import torch

import gpsro_operator as op
import gpsro_parquet


def test_abel_integral_is_exact_for_an_exponential_profile():
    # N = N0 exp(-x / H): alpha(a) = 1e-6 N(a) sqrt(2 pi (R + a) / H), exactly,
    # for the exponential layers plus the top extrapolation
    n0, scale, radius = 300., 7000., 6.371e6
    x = torch.linspace(0., 60000., 61, dtype=torch.float64)
    n = n0 * torch.exp(-x / scale)
    impact = torch.tensor([500., 5000., 20000., 45000., 58000.], dtype=torch.float64)
    alpha = op.abel_bending_angle(impact, torch.full_like(impact, radius), x.expand(5, -1), n.expand(5, -1))
    expected = 1.e-6 * n0 * torch.exp(-impact / scale) * torch.sqrt(2. * math.pi * (radius + impact) / scale)
    np.testing.assert_allclose(alpha.numpy(), expected.numpy(), rtol=1e-9)


def test_refractivity_is_nbams_compute_refractivity():
    # gnssro_mod_transform.F90 with use_compress 1, P in Pa
    t, q, p_pa = 280., 0.008, 85000.
    rd_over_rv = op.RD_OVER_RV
    tfact = (1. - rd_over_rv) * q + rd_over_rv
    n_a, n_b, n_c = 0.776890, 3.75463e3, 0.712952 - 0.776890
    expected = n_a * p_pa / t + n_b * q * p_pa / (t ** 2 * tfact) + n_c * q * p_pa / (t * tfact)
    got = op.neutral_refractivity(torch.tensor(t, dtype=torch.float64), torch.tensor(q, dtype=torch.float64),
                                  torch.tensor(p_pa / 100., dtype=torch.float64))
    assert float(got) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('said, lat, h_km, poly', [
    (3, 50., 20., (0.19032, 0.287535, -0.00260813)),        # EUMETSAT, polar, > 12 km
    (66, -10., 10., (-2.41024, 0.806594, -0.027257)),       # EUMETSAT, tropics, <= 18 km
    (750, 10., 2., (0.7285212, -1.1138755, 0.2311123)),     # COSMIC-2, tropics, <= 4 km
    (267, 60., 10., (2.1750271, 0.0431177, -0.0008567)),    # commercial, polar, 8-12 km
    (803, -45., 10., (-3.27737, 1.20003, -0.0558024)),      # other, polar, <= 12 km
    (768, 0., 30., (-2.73867, 0.447663, -0.00475603)),      # other, tropics, > 18 km
])
def test_nbam_error(said, lat, h_km, poly):
    a, b, c = poly
    expected = 0.001 / abs(math.exp(a + b * h_km + c * h_km ** 2))
    assert float(gpsro_parquet.nbam_error_rad(h_km * 1000., lat, said)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('imp, lat, tv, said, expected', [
    (20., 0., 220., 750, 0.02 * 2.5),                                   # cutoff2 = 1.5 + cos 0
    (40., 0., 220., 3, 0.03 * (-4.725 + 0.045 * 40 + 0.005 * 1600) * 2 / 3),
    (5., 60., 250., 267, 0.02 * (0.5 * (4. + 8. * 0.5) / 2 + 0.5 * (0.005 * 250 ** 2 - 2.3 * 250 + 266.) / 2)),
    (2., 30., 280., 44, 0.03 * (4. + 8. * math.cos(math.radians(30.))) * 2 / 3),
])
def test_ronbam_cutoff(imp, lat, tv, said, expected):
    got = op.ronbam_relative_cutoff(torch.tensor([imp], dtype=torch.float64), torch.tensor([lat], dtype=torch.float64),
                                    torch.tensor([tv], dtype=torch.float64), torch.tensor([said]))
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_layer_inflation_counts_used_obs_per_profile_and_layer():
    used = torch.tensor([True, True, True, True, False])
    record = torch.tensor([0, 0, 0, 1, 1])
    layer = torch.tensor([2, 2, 3, 2, 2])
    factor = op.layer_inflation_factor(used, record, layer, n_levels=5)
    np.testing.assert_allclose(factor.numpy(), [math.sqrt(2.), math.sqrt(2.), 1., 1., 1.])


def test_fractional_level_index_extrapolates_like_nbam():
    x = torch.tensor([[0., 100., 300., 600.]], dtype=torch.float64).expand(4, -1)
    values = torch.tensor([50., 300., 700., -50.], dtype=torch.float64)
    np.testing.assert_allclose(op.fractional_level_index(values, x).numpy(), [1.5, 3.0, 4. + 100. / 300., 0.5])


def test_surface_height_and_levels_below_surface():
    p = torch.tensor([1000., 900., 800.], dtype=torch.float64)
    z = torch.tensor([[100., 1000., 2000.], [100., 1000., 2000.]], dtype=torch.float64) * op.STANDARD_GRAVITY_M_S2
    sp = torch.tensor([950., 1010.], dtype=torch.float64)
    assert op.levels_below_surface(p, sp).tolist() == [1, 0]
    zs = op.surface_geopotential_height_m(z, p, sp)
    w = math.log(950. / 1000.) / math.log(900. / 1000.)
    assert float(zs[0]) == pytest.approx(100. + w * 900.)
    w = math.log(1010. / 1000.) / math.log(900. / 1000.)   # extrapolated below the lowest level
    assert float(zs[1]) == pytest.approx(100. + w * 900.)


def _screen_columns(n_obs, n_levels=12, duct_layer=None):
    """Columns 500 m apart, N decaying slowly; optionally one layer with a
    super-refractive gradient (-200 N/km)."""
    h = torch.arange(n_levels, dtype=torch.float64) * 500.
    n = 300. - 0.03 * h
    if duct_layer is not None:
        n[duct_layer + 1:] -= 100.
    x = h + 1.e-6 * n * (6.371e6 + h)
    return n.expand(n_obs, -1).clone(), h.expand(n_obs, -1).clone(), x.expand(n_obs, -1).clone()


def _screen(n, h, x, impact, ba, record=None, n_below=None, **kwargs):
    m = impact.shape[0]
    return op.nbam_screen(n, h, x, impact, ba, torch.zeros(m, dtype=torch.int64) if record is None else record,
                          torch.zeros(m, dtype=torch.int64) if n_below is None else n_below,
                          torch.zeros(m, dtype=torch.float64), torch.full_like(n, 250.), **kwargs)


def test_model_level_check_counts_levels_from_the_surface():
    n, h, x = _screen_columns(3)
    impact = x[:, 1] + 1.   # just above the 2nd level: below the 3rd
    out = _screen(n, h, x, impact.clone(), torch.full((3,), 0.01, dtype=torch.float64),
                  n_below=torch.tensor([0, 0, 0]))
    assert out['below_model_levels'].tolist() == [True] * 3
    out = _screen(n, h, x, (x[:, 2] + 1.).clone(), torch.full((3,), 0.01, dtype=torch.float64),
                  n_below=torch.tensor([0, 1, 2]))
    # 3rd level above the surface: level index 3, 4, 5 (1-based)
    assert out['below_model_levels'].tolist() == [False, True, True]
    assert out['layer'].tolist() == [3, 3, 3]


def test_super_refraction_step1_rejects_up_to_five_levels_above_the_duct():
    n, h, x = _screen_columns(3, duct_layer=1)          # critical layer between levels 1 and 2 (0-based)
    impact = torch.stack([x[0, 6] - 1., x[1, 6] + 1., x[2, 3]])   # close layer: 1 + 5 = level 6
    out = _screen(n, h, x, impact, torch.full((3,), 0.01, dtype=torch.float64), sr_steps=1)
    assert out['super_refraction'].tolist() == [True, False, True]
    # above 5 km (above the model surface) nothing is checked
    n, h, x = _screen_columns(1, n_levels=40, duct_layer=12)
    out = _screen(n, h, x, (x[:, 14] - 1.).clone(), torch.full((1,), 0.01, dtype=torch.float64), sr_steps=1)
    assert not out['super_refraction'].any()


def test_super_refraction_step2_rejects_at_and_below_the_largest_flagged_bending_angle():
    # a half-critical layer only (-80 N/km, between 0.5 and 0.75 x 157): no step-1 rejection
    h = torch.arange(12, dtype=torch.float64) * 500.
    n = 300. - 0.03 * h
    n[3:] -= 25.
    x = h + 1.e-6 * n * (6.371e6 + h)
    n, h, x = (v.expand(5, -1).clone() for v in (n, h, x))
    impact = torch.stack([x[0, 2] + 50., x[0, 3] + 50., x[0, 4] + 50., x[0, 9] + 50., x[0, 2] + 60.])
    ba = torch.tensor([0.02, 0.04, 0.035, 0.01, 0.05], dtype=torch.float64)
    record = torch.tensor([0, 0, 0, 0, 1])
    out = _screen(n, h, x, impact, ba, record=record)
    assert not out['super_refraction'].any()
    # profile 0: candidates are obs 1, 2 (ba >= 0.03); max 0.04 at obs 1 -> obs 0, 1 (at or below it) tossed,
    # not obs 2 (above) or 3; profile 1: its only obs is the max
    assert out['super_refraction_step2'].tolist() == [True, True, False, False, True]


def test_masked_garbage_columns_give_zero_and_finite_gradients():
    levels = torch.tensor([1000., 850., 700., 500., 300., 200., 100., 50., 10., 1.], dtype=torch.float64)
    height = torch.tensor([100., 1500., 3000., 5600., 9200., 11800., 16200., 20600., 31000., 48000.],
                          dtype=torch.float64)
    t = torch.tensor([288., 280., 270., 252., 228., 218., 210., 215., 230., 270.], dtype=torch.float64)
    t = t.expand(3, -1).clone()
    t[1] = float('nan')                       # a broken column, masked
    t.requires_grad_(True)
    q = torch.zeros(3, 10, dtype=torch.float64)
    z = (height * op.STANDARD_GRAVITY_M_S2).expand(3, -1).clone().requires_grad_(True)
    mask = torch.tensor([True, False, True])
    impact = torch.tensor([8000., 8000., 30000.], dtype=torch.float64)
    alpha = op.simulate_bending_angles(t, q, z, levels, torch.zeros(3, dtype=torch.float64),
                                       torch.full((3,), 6.371e6, dtype=torch.float64), impact, mask)
    assert alpha[1] == 0 and (alpha[[0, 2]] > 0).all()
    alpha.sum().backward()
    assert torch.isfinite(t.grad).all() and torch.isfinite(z.grad).all()
    assert (t.grad[1] == 0).all()


def test_a_duct_rejects_only_the_rays_below_it():
    # a boundary-layer duct (x decreasing across layer 1-2, as found in ~11% of tropical T1 columns): the
    # column stays valid, rays at or above the running maximum of x up to the duct top are simulated exactly
    # as on the column cut at the duct's upper level, and the level search counts from the real bottom
    n, h, x = _screen_columns(1, n_levels=12, duct_layer=1)   # N stays positive to the top
    assert x[0, 2] < x[0, 1]                          # the duct
    t = torch.full_like(n, 250.)
    ok = op.column_validity(t, torch.zeros_like(n), h * op.STANDARD_GRAVITY_M_S2, n, x,
                            torch.full((1,), 6.371e6, dtype=torch.float64), torch.zeros(1, dtype=torch.int64))
    assert ok.all()
    floor = op.duct_floor_m(x, torch.zeros(1, dtype=torch.int64))
    assert float(floor) == float(x[0, 1])             # max of x[0..2]
    clean_n, clean_h, clean_x = _screen_columns(1, n_levels=12)
    assert float(op.duct_floor_m(clean_x, torch.zeros(1, dtype=torch.int64))) == -float('inf')
    # a duct below the model surface is not checked
    assert float(op.duct_floor_m(x, torch.tensor([3]))) == -float('inf')

    radius = torch.full((3,), 6.371e6, dtype=torch.float64)
    impact = torch.stack([floor[0] + 1., x[0, 5] + 7., x[0, 10]])
    full = op.abel_bending_angle(impact, radius, x.expand(3, -1), n.expand(3, -1))
    first = 2   # the duct's upper level: rays above the floor meet only the column from here up
    cut = op.abel_bending_angle(impact, radius, x[:, first:].expand(3, -1), n[:, first:].expand(3, -1))
    np.testing.assert_allclose(full.numpy(), cut.numpy(), rtol=1e-12)
    out = _screen(n.expand(3, -1), h.expand(3, -1), x.expand(3, -1), impact,
                  torch.full((3,), 0.001, dtype=torch.float64))
    expected = op.fractional_level_index(impact, x[:, first:].expand(3, -1)) + first
    np.testing.assert_allclose(out['layer'].numpy(), torch.floor(expected).numpy())
