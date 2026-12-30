"""src/aircraft_bias.py: the aircraft-temperature VarBC tables. Expected
values follow JEDI UFO's VarBC as GDASApp configures it for aircraft
(aircraft.yaml.j2; UFO ObsBiasCovariance.cc), worked out by hand: record
key = SID, raw uncapped predictors [1, r, r^2], the x1.5 error for climbs
>= 30 m/s, and the per-tail prior/analysis variances."""

import numpy as np
import pytest

import aircraft_bias as ab


def cfg(**kw):
    return ab.validate_config({'enabled': True, **kw})


def test_tail_keys_are_the_station_id():
    sid = np.array(['N123', 'ACARS', ' N456 ', '', None], dtype=object)
    assert ab.tail_keys(sid).tolist() == ['N123', 'ACARS', 'N456', '', '']


def test_predictors_raw_uncapped_and_missing_rate():
    rate = np.array([np.nan, 5., -12., 45.])
    pred = ab.predictors(rate, cfg())
    r = np.array([0., 5., -12., 45.])
    np.testing.assert_allclose(pred, np.stack([np.ones(4), r, r * r], axis=-1))


def test_predictor_subset_keeps_canonical_order_and_scales():
    c = cfg(predictors=['rate2', 'constant'])
    assert c['predictors'] == ['constant', 'rate2']
    np.testing.assert_allclose(ab.predictors(np.array([20.]), c), [[1., 400.]])
    np.testing.assert_allclose(ab.rate_scales(c), [1., 100.])


def test_prior_variances_follow_ufo():
    c = cfg()
    state = {
        'big': {'coef': [0., 0., 0.], 'analysis_variance': [0.01, 1e-4, 1e-6], 'n_obs': 50},
        'small': {'coef': [0., 0., 0.], 'analysis_variance': [0.01, 1e-4, 1e-6], 'n_obs': 20},
        'huge': {'coef': [0., 0., 0.], 'analysis_variance': [100., 100., 100.], 'n_obs': 50},
    }
    V, A = ab.prior_variances(state, ['big', 'small', 'huge', 'new'], c)
    # > 20 obs last time: V = 1.1 A + 1e-6, A unchanged
    np.testing.assert_allclose(V[0], [0.011001, 1.11e-4, 2.1e-6])
    np.testing.assert_allclose(A[0], [0.01, 1e-4, 1e-6])
    # <= 20: A = 2 A + 1e-6 and V = A
    np.testing.assert_allclose(V[1], [0.020001, 2.01e-4, 3e-6])
    np.testing.assert_allclose(A[1], V[1])
    # V capped at 10
    np.testing.assert_allclose(V[2], [10., 10., 10.])
    # new: A = 1e4 -> x2 -> capped 1e4; V capped 10
    np.testing.assert_allclose(V[3], [10., 10., 10.])
    np.testing.assert_allclose(A[3], [1e4, 1e4, 1e4])


def test_build_window_tables():
    c = cfg(minimal_required_obs_number=2)
    # one slot, 6 points: tail A x3 (one climbing at 35 m/s), tail B x1, a
    # point with no tail, and an unusable A point
    tail = np.array([['A', 'A', 'A', 'B', '', 'A']], dtype=object)
    rate = np.array([[0., 10., 35., 0., 0., 0.]])
    usable = np.array([[True, True, True, True, True, False]])
    # errors as the reader hands them over: 2 K, already x1.5 for the climb
    error = np.array([[2., 2., 3., 2., 2., 2.]])
    state = {'A': {'coef': [0.5, 0.01, 0.0], 'analysis_variance': [0.1, 0.1, 0.1], 'n_obs': 30, 'n_updates': 3}}
    w = ab.build_window(state, c, tail, rate, usable, error)
    assert w['tails'] == ['A', 'B']
    assert w['tail_idx'].tolist() == [[0, 0, 0, 1, -1, 0]]
    assert w['n_obs'].tolist() == [3, 1]
    assert w['update'].tolist() == [True, False]  # B: 1 <= 2 obs
    np.testing.assert_allclose(w['beta_prior'], [[0.5, 0.01, 0.0], [0., 0., 0.]])
    # A's Hessian uses the errors as given (not inflated again): 2, 2, 3;
    # predictors [1,0,0], [1,10,100], [1,35,1225]
    h = np.array([1 / 4 + 1 / 4 + 1 / 9, 100 / 4 + 35 ** 2 / 9, 100 ** 2 / 4 + 1225 ** 2 / 9])
    np.testing.assert_allclose(w['hessian'][0], h)
    np.testing.assert_allclose(w['hessian'][1], [1 / 4, 0., 0.])
    v_a = 1.1 * 0.1 + 1e-6
    np.testing.assert_allclose(w['prior_variance'][0], v_a)
    np.testing.assert_allclose(w['analysis_variance'][0], 1. / (1. / v_a + h))
    # B (new, not updated): carries A = 1e4, prior variance 10
    np.testing.assert_allclose(w['prior_variance'][1], 10.)
    np.testing.assert_allclose(w['analysis_variance'][1], 1e4)


def test_hessian_factor_scales_the_data_term():
    c1, c05 = cfg(minimal_required_obs_number=0), cfg(minimal_required_obs_number=0, hessian_factor=0.5)
    args = (np.array([['A', 'A']], dtype=object), np.zeros((1, 2)), np.ones((1, 2), bool), np.ones((1, 2)))
    w1, w05 = ab.build_window({}, c1, *args), ab.build_window({}, c05, *args)
    np.testing.assert_allclose(w05['hessian'], 0.5 * w1['hessian'])
    np.testing.assert_allclose(w05['analysis_variance'][0, 0], 1. / (1. / 10. + 1.))
    # rate predictors are 0 here: H = 0 -> the largest analysis variance
    np.testing.assert_allclose(w05['analysis_variance'][0, 1:], 1e4)


def test_unusable_points_do_not_create_or_count_tails():
    c = cfg(minimal_required_obs_number=0)
    w = ab.build_window({}, c, np.array([['A', 'B']], dtype=object), np.zeros((1, 2)),
                        np.array([[True, False]]), np.ones((1, 2)))
    assert w['tails'] == ['A']
    assert w['tail_idx'].tolist() == [[0, -1]]


def test_refresh_window_counts_only_the_obs_still_usable():
    # Jeff's review of #49: the counts and Hessian must leave out obs the
    # below-surface check rejects, and use the errors after its inflation.
    c = cfg(minimal_required_obs_number=2)
    tail = np.array([['A', 'A', 'A', 'B']], dtype=object)
    rate = np.array([[0., 10., 0., 0.]])
    w = ab.build_window({}, c, tail, rate, np.ones((1, 4), bool), np.full((1, 4), 2.))
    assert w['n_obs'].tolist() == [3, 1] and w['update'].tolist() == [True, False]
    # A's third ob rejected, its second inflated to 4 K; B's only ob rejected
    usable = np.array([[True, True, False, False]])
    error = np.array([[2., 4., 2., 2.]])
    ab.refresh_window(w, c, usable, error)
    assert w['tails'] == ['A', 'B'] and w['tail_idx'].tolist() == [[0, 0, 0, 1]]   # kept
    assert w['n_obs'].tolist() == [2, 0]
    assert w['update'].tolist() == [False, False]       # A: 2 <= 2 now
    f = c['hessian_factor'] if c['hessian_factor'] is not None else 1.0
    np.testing.assert_allclose(w['hessian'][0], f * np.array([1 / 4 + 1 / 16, 100 / 16, 100 ** 2 / 16]))
    np.testing.assert_allclose(w['hessian'][1], 0.)
    np.testing.assert_allclose(w['analysis_variance'], w['carried_variance'])   # none updated
    # nothing rejected or inflated: the same tables as build_window's
    w2 = ab.build_window({}, c, tail, rate, np.ones((1, 4), bool), np.full((1, 4), 2.))
    ref = {k: np.copy(w2[k]) for k in ('n_obs', 'update', 'hessian', 'analysis_variance')}
    ab.refresh_window(w2, c, np.ones((1, 4), bool), np.full((1, 4), 2.))
    for k, v in ref.items():
        np.testing.assert_array_equal(w2[k], v)


def test_update_state_skips_a_tail_left_without_obs():
    window = {'tails': ['A', 'B'], 'n_obs': np.array([5, 0]), 'update': np.array([True, False]),
              'analysis_variance': np.array([[0.1, 0.2, 0.3], [9., 9., 9.]])}
    state = {'B': {'coef': [0.2, 0., 0.], 'analysis_variance': [1., 1., 1.], 'n_updates': 1,
                   'last_update': '2015-01-01T00', 'n_obs': 9}}
    new = ab.update_state(state, window, np.zeros((2, 3)), '2015-01-01T06')
    assert new['B'] == state['B']          # as if absent from the window
    new = ab.update_state({}, window, np.zeros((2, 3)), '2015-01-01T06')
    assert set(new) == {'A'}


def test_solver_recount_after_the_below_surface_check():
    import torch
    import long_window_4dvar_utils as utils
    c = cfg(minimal_required_obs_number=1)
    tail = np.array([['A', 'A']], dtype=object)
    window = ab.build_window({}, c, tail, np.zeros((1, 2)), np.ones((1, 2), bool), np.ones((1, 2)))
    traj = {'bias_t': {'window': window, 'update': torch.tensor([True])},
            'mask_t': torch.tensor([[True, False]]), 'error_t': torch.tensor([[1.5, 1.]])}
    utils._refresh_aircraft_bias({'aircraft_bias_correction': c}, traj, utils.get_logger())
    assert window['n_obs'].tolist() == [1]
    assert traj['bias_t']['update'].tolist() == [False]
    f = c['hessian_factor'] if c['hessian_factor'] is not None else 1.0
    np.testing.assert_allclose(window['hessian'][0, 0], f / 1.5 ** 2)


def test_update_state_and_roundtrip(tmp_path):
    c = cfg(minimal_required_obs_number=2)
    window = {'tails': ['A', 'B'], 'n_obs': np.array([5, 1]), 'update': np.array([True, False]),
              'analysis_variance': np.array([[0.1, 0.2, 0.3], [9., 9., 9.]])}
    state = {'B': {'coef': [0.2, 0., 0.], 'analysis_variance': [1., 1., 1.], 'n_updates': 1,
                   'last_update': '2015-01-01T00', 'n_obs': 9}}
    new = ab.update_state(state, window, np.array([[0.3, -0.1, 0.05], [7., 7., 7.]]), '2015-01-01T06')
    assert new['A'] == {'coef': [0.3, -0.1, 0.05], 'analysis_variance': [0.1, 0.2, 0.3], 'n_updates': 1,
                        'last_update': '2015-01-01T06', 'n_obs': 5}
    # B was not updated: keeps its coefficients and update count, takes the
    # carried (inflated) variance and this window's count
    assert new['B']['coef'] == [0.2, 0., 0.] and new['B']['n_updates'] == 1
    assert new['B']['analysis_variance'] == [9., 9., 9.] and new['B']['n_obs'] == 1
    assert state['B']['n_obs'] == 9  # input not mutated
    path = str(tmp_path / 'bias.json')
    ab.save_state(path, new, c, '2015-01-01T06')
    assert ab.load_state(path, c) == new
    with pytest.raises(ValueError, match='predictors'):
        ab.load_state(path, cfg(predictors=['constant']))


def test_load_state_rejects_other_formats(tmp_path):
    path = tmp_path / 'old.json'
    path.write_text('{"predictors": ["constant", "rate", "rate2"], "tails": {}}')
    with pytest.raises(ValueError, match='format'):
        ab.load_state(str(path), cfg())


def test_initial_state_order(tmp_path):
    c = cfg()
    restart = str(tmp_path / 'restart.json')
    init = str(tmp_path / 'init.json')
    entry = {'coef': [1., 0., 0.], 'analysis_variance': [1., 1., 1.], 'n_updates': 1}
    ab.save_state(restart, {'R': entry}, c, 'x')
    ab.save_state(init, {'I': entry}, c, 'x')
    assert set(ab.initial_state(cfg(init_file=init), restart)) == {'R'}
    assert set(ab.initial_state(cfg(init_file=init), None)) == {'I'}
    assert ab.initial_state(c, None) == {}
    # a restart's file must exist: no silent fall back to init_file or zeros
    for c_restart in (c, cfg(init_file=init)):
        with pytest.raises(FileNotFoundError, match='restart'):
            ab.initial_state(c_restart, str(tmp_path / 'missing.json'))
    with pytest.raises(FileNotFoundError):
        ab.initial_state(cfg(init_file=str(tmp_path / 'missing.json')), None)


def test_validate_config_defaults_match_gdasapp():
    c = ab.validate_config(None)
    assert c['enabled'] is False
    assert c['minimal_required_obs_number'] == 20 and c['variance_range'] == [1e-6, 10.]
    assert c['inflation_ratio'] == 1.1 and c['inflation_ratio_small'] == 2.0
    assert c['new_record_variance'] == c['largest_analysis_variance'] == 1e4
    assert c['hessian_factor'] is None  # resolved by load_config (overlap correction)
    with pytest.raises(ValueError, match='unknown keys'):
        ab.validate_config({'prior_std': 1.})


@pytest.mark.parametrize('hours, dt_init, cycling, expected', [
    ([120.], 6., True, 0.05),
    ([72.], 6., True, 1 / 12),
    ([72.], 12., True, 1 / 6),
    ([6.], 6., True, 1.),           # no overlap
    ([6.], 12., True, 1.),          # gaps between windows: capped at 1
    ([24., 120.], 6., True, 1 / 24),  # two windows per cycle: 4 + 20
    ([120.], 6., False, 1.),
    ([24., 120.], 6., False, 0.5),
])
def test_overlap_hessian_factor(hours, dt_init, cycling, expected):
    assert ab.overlap_hessian_factor(hours, dt_init, cycling) == pytest.approx(expected)


def test_overlap_hessian_factor_rejects_bad_input():
    with pytest.raises(ValueError, match='window lengths'):
        ab.overlap_hessian_factor([0.], 6., True)
    with pytest.raises(ValueError, match='dt_init'):
        ab.overlap_hessian_factor([120.], 0., True)


def test_prior_penalty_is_divided_by_the_hessian_factor():
    # J. Whitaker's review of #49: J_beta must carry the overlap factor f that the
    # carried variance's H carries, or each window fits beta ~1/f times too tightly.
    beta = np.array([[0.5, 0.1, 0.0], [2.0, 0.0, 0.0]])
    prior = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    V = np.array([[10., 1., 0.1], [2., 2., 2.]])
    update = np.array([[True], [False]])          # B frozen: not in J_beta
    plain = (0.5 ** 2 / 10. + 0.1 ** 2 / 1.)
    np.testing.assert_allclose(ab.prior_penalty(beta, prior, V, update, None), plain)
    np.testing.assert_allclose(ab.prior_penalty(beta, prior, V, update, 1.0), plain)
    np.testing.assert_allclose(ab.prior_penalty(beta, prior, V, update, 0.05), plain / 0.05)


def test_penalty_and_hessian_give_the_bookkeeping_minimizer():
    # one tail, one predictor: minimizing (b - b0)^2 / (f V) + H (b - y)^2 must land on the
    # posterior mean of precision 1/V + f H, the one A = 1 / (1/V + f H) describes
    b0, V, H, y, f = 0.2, 4.0, 50.0, 1.0, 0.05
    b = np.linspace(0., 1.5, 15001)
    J = np.array([ab.prior_penalty(np.array([bi]), b0, V, True, f) for bi in b]) + H * (b - y) ** 2
    expected = (b0 / V + f * H * y) / (1. / V + f * H)
    assert abs(b[np.argmin(J)] - expected) < 2e-4


def test_refresh_window_weights_h_by_the_density_weights():
    # the smaller point of the same review: H must carry the density_control Jo weights
    c = cfg(minimal_required_obs_number=1)
    tail = np.array([['A', 'A', 'B']], dtype=object)
    rate = np.zeros((1, 3))
    usable, error = np.ones((1, 3), bool), np.full((1, 3), 2.)
    w = ab.build_window({}, c, tail, rate, usable, error)
    plain = w['hessian'].copy()
    ab.refresh_window(w, c, usable, error, np.array([[0.5, 0.5, 1.0]]))
    np.testing.assert_allclose(w['hessian'][0], 0.5 * plain[0])
    np.testing.assert_allclose(w['hessian'][1], plain[1])
    assert w['n_obs'].tolist() == [2, 1]          # still counts obs


def test_solver_recount_takes_the_density_control_weights():
    import torch
    import long_window_4dvar_utils as utils
    c = cfg(minimal_required_obs_number=0)
    tail = np.array([['A', 'A']], dtype=object)
    window = ab.build_window({}, c, tail, np.zeros((1, 2)), np.ones((1, 2), bool), np.ones((1, 2)))
    traj = {'bias_t': {'window': window, 'update': torch.tensor([True])},
            'mask_t': torch.tensor([[True, True]]), 'error_t': torch.tensor([[1., 1.]]),
            # both obs in one (1 deg box, level) cell: weight min(1, 1/2) each
            'density_control': {'box_deg': 1.0, 'cap': 1.0, 'variables': ['t'], 'time_hours': None},
            'lat': torch.tensor([[10.2, 10.4]]), 'lon': torch.tensor([[20.2, 20.3]]),
            'level_idx_t': torch.tensor([[3, 3]]), 'levels_hpa': {'t': torch.arange(10.)}}
    utils._refresh_aircraft_bias({'aircraft_bias_correction': c}, traj, utils.get_logger())
    f = c['hessian_factor'] if c['hessian_factor'] is not None else 1.0
    np.testing.assert_allclose(window['hessian'][0, 0], f * (0.5 + 0.5))
    assert window['n_obs'].tolist() == [2]
