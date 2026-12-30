"""Online radiance bias correction (radiance_bias.py, `varbc`): the solve
against a written-out least squares, planted biases and a planted model drift,
anchors, how overlapping windows count an ob, cycling and restart."""

import copy
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

import long_window_4dvar_utils as utils
import radiance_bias
from rad_problem import RadProblem

LOG = logging.getLogger('test')
SOLVER = {
    'learn_rate': 0.05, 'weight_decay': 1e-3, 'max_epoch': 12, 'warmup_steps': 1, 'start_factor': 0.5,
    'end_factor': 0.1, 'print_every': -1, 'latent_scale': 1.0, 'window_name': '1', 'suffix': '',
}
VARBC = {'predictors': ['1', 'scan', 'scan2'], 'by_scene': False, 'ridge_obs': 1e-6}


@pytest.fixture(autouse=True)
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def _problem(tmp_path, varbc=VARBC, noise=0.0, cycle_h=None, **cfg):
    p = RadProblem(tmp_path, noise=noise, varbc=varbc, **cfg)
    if cycle_h:
        p.exp.update(cycle=True, dt_init=cycle_h)
    return p


def _plant(p, offset=0.0, scan=0.0, drift=0.0, channels=(3, 4, 5)):
    """Add offset + scan * s + drift * (lead / window) K to the obs, in units of sigma_o."""
    t = p.traj
    lead = torch.linspace(0, 1, t['y'].shape[0])[:, None]
    for c in channels:
        b = offset + scan * t['obs_Scan_Angle'] / 60.0 + drift * lead
        t['y'][..., c - 1] += (t['sigma_o'][c - 1] * b * t['valid']).to(t['y'].dtype)


def _evaluate(p):
    """One evaluation of the cost at the background: fills the normal equations."""
    p.cost(torch.zeros(p.model.latent_shape))


def _solve(p, tmp_path, **over):
    exp = {**copy.deepcopy(p.exp), **SOLVER, 'path_output': str(tmp_path) + '/', **over}
    analysis, lsave = utils.compute_optimal(exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, LOG,
                                            rad_trajs=p.rad_trajs)
    return exp, analysis, lsave


def _sigma(p, channels=(3, 4, 5)):
    return p.traj['sigma_o'].double()[[c - 1 for c in channels]]


def test_aliased_satellites_keep_their_own_bias(tmp_path):
    """`sat_alias` changes which satellite the decoder reads, not whose bias it is: 1 is read as 0, but a bias planted
    on 1 alone ends up in 1's coefficients and leaves 0's at zero."""
    p = _problem(tmp_path, sat_alias={1: 0})
    t, vb = p.traj, p.traj['varbc']
    assert int(t['obs_sat_id'][t['valid']].max()) == 0 and int(t['sat_id_file'][t['valid']].max()) == 1
    for c in (3, 4, 5):
        t['y'][..., c - 1] += (2.0 * t['sigma_o'][c - 1] * (t['sat_id_file'] == 1) * t['valid']).to(t['y'].dtype)
    _evaluate(p)
    vb.update()
    offset = vb.beta[:, :, 0].double() / _sigma(p)
    np.testing.assert_allclose(offset[1].numpy(), 2.0, atol=1e-3)
    np.testing.assert_allclose(offset[0].numpy(), 0.0, atol=1e-3)


@pytest.mark.parametrize('huber_c', [None, 1.5])
def test_solve_matches_written_out_least_squares(tmp_path, huber_c):
    p = _problem(tmp_path, noise=1.0, huber_c=huber_c, varbc={**VARBC, 'by_scene': True, 'ridge_obs': 10.0})
    vb, t = p.traj['varbc'], p.traj
    _plant(p, offset=1.0, scan=0.5)
    _evaluate(p)
    vb.update()
    with torch.no_grad():
        _, _, _, rad = utils.compute_ps_observation_hx(
            p.model, p.state, p.verif_ic, p.psobs_traj, p.exp, p.grid_interp, p.interp_specs, rad_trajs=p.rad_trajs)
    hx = rad[0]['model_equivalent']
    used = t['valid'].numpy() & ~t['withheld'].numpy() & rad[0]['screened'].astype(bool)
    s = t['obs_Scan_Angle'].double().numpy() / 60.0
    group = (t['obs_sat_id'].long() * 5 + t['scene'].long()).numpy()
    checked = 0
    for g in range(vb.n_groups):
        for jc, c in enumerate(vb.channels):
            m = used & (group == g)
            sig = float(t['sigma_o'][c - 1])
            d = (t['y'].double().numpy() - hx)[..., c - 1][m]
            P = np.stack([np.ones(m.sum()), s[m], s[m] ** 2], axis=1)
            w = np.ones(m.sum()) / sig ** 2
            if huber_c:
                w = w * np.minimum(1.0, huber_c * sig / np.maximum(np.abs(d), 1e-30))
            want = np.linalg.solve(P.T @ (w[:, None] * P) + 10.0 / sig ** 2 * np.eye(3), P.T @ (w * d))
            np.testing.assert_allclose(vb.beta[g, jc].numpy(), want, rtol=1e-4, atol=1e-6)
            checked += m.sum() > 0
    assert checked >= 6


def _misfit(p, state, step_start, y_unbiased):
    """rms of H(state's trajectory) minus the unbiased obs, in sigma_o."""
    with torch.no_grad():
        rad = utils.compute_ps_observation_hx(p.model, state, p.verif_ic, p.psobs_traj, p.exp, p.grid_interp,
                                              p.interp_specs, step_start=step_start, rad_trajs=p.rad_trajs)[3]
    h = rad[0]['model_equivalent']
    n = len(h)
    e = ((h - y_unbiased[-n:]) / p.traj['sigma_o'].double().numpy())[..., 2:][p.traj['valid'].numpy()[-n:]]
    return float(np.sqrt(np.nanmean(e ** 2)))


def test_planted_bias_is_separated_from_a_state_error(tmp_path):
    """The background is wrong by ~0.5 sigma_o in the radiances and the obs are
    biased by 2 sigma_o: with varbc the analysis fits the unbiased obs nearly
    as well as if there were no bias; without it, clearly worse."""
    fit = {}
    for name, varbc, bias in (('clean', None, False), ('off', None, True), ('on', VARBC, True)):
        # y_scale: radiances that respond to the state (at 1 the state moves them by 0.005 sigma_o)
        p = _problem(tmp_path / name, varbc=varbc, truth_shift=0.3, bundle_kw={'y_scale': 100.0})
        y0 = p.traj['y'].double().numpy().copy()
        background = _misfit(p, p.state, 0, y0)
        if bias:
            _plant(p, offset=2.0, scan=0.8)
        _, analysis, _ = _solve(p, tmp_path / name, learn_rate=0.02, max_epoch=30)
        fit[name] = _misfit(p, analysis, 1, y0)
    assert 0.3 < background < 0.7
    assert fit['clean'] < 0.7 * background                             # the state does have something to fix
    assert fit['on'] - fit['clean'] < 0.25 * (fit['off'] - fit['clean'])
    vb = p.traj['varbc']
    seen = vb.best[1][:, 0, 0, 0] > 0
    assert seen.sum() == 2                                             # both satellites
    beta = vb.beta[seen] / _sigma(p)[None, :, None]
    assert (beta[..., 0] - 2.0).abs().max() < 0.3
    assert (beta[..., 1] - 0.8).abs().max() < 0.3


def test_lead_term_keeps_model_drift_out_of_the_bias(tmp_path):
    """A departure growing with lead is the model's: with `lead_term` the
    offset stays the planted one, without it half the drift leaks in."""
    beta = {}
    for lead_term in (False, True):
        p = _problem(tmp_path / str(lead_term), varbc={**VARBC, 'predictors': ['1'], 'lead_term': lead_term})
        _plant(p, offset=1.0, drift=2.0)
        _evaluate(p)
        p.traj['varbc'].update()
        beta[lead_term] = (p.traj['varbc'].beta[..., 0] / _sigma(p)).mean().item()
    assert beta[True] == pytest.approx(1.0, abs=1e-3)
    assert beta[False] > 1.5


def test_anchor_channels_are_never_corrected(tmp_path):
    p = _problem(tmp_path, varbc={**VARBC, 'anchor_channels': [4]})
    _plant(p, offset=2.0)
    _evaluate(p)
    vb = p.traj['varbc']
    vb.update()
    assert vb.channels == [3, 5]
    for j in range(p.traj['y'].shape[0]):
        b = vb.bias(j)
        assert torch.count_nonzero(b[:, [0, 1, 3]]) == 0
        assert torch.count_nonzero(b[p.traj['valid'][j]][:, [2, 4]]) > 0


def test_an_ob_counts_once_over_the_windows_that_read_it(tmp_path):
    """24-h windows every 6 h read each ob 4 times: four windows with the same
    obs carry the information of one, with no fading."""
    one = _problem(tmp_path / 'one')
    four = _problem(tmp_path / 'four', cycle_h=6)
    four.traj['varbc'] = None
    import radiance_obs
    four.rad_trajs = radiance_obs.get_radobs(four.exp, four.model, LOG, four.grid_interp, four.psobs_traj)
    four.traj = four.rad_trajs[0]
    four.traj['op'].double()
    four._set_obs(0.0, 0, 0.0)
    a, b = one.traj['varbc'], four.traj['varbc']
    assert a.weight == 1.0 and b.weight == 0.25
    b.fade = 1.0
    _evaluate(one)
    a.mark_best()
    for _ in range(4):
        _evaluate(four)
        b.mark_best()
        state = b.state()
        b.start(state)
    torch.testing.assert_close(b.info, a.best[1], rtol=1e-6, atol=1e-9)


def test_gradient_with_a_bias_matches_finite_differences(tmp_path):
    p = _problem(tmp_path, noise=1.0, emis_control='per_obs', window_state_scenes=['ocean_clear'],
                 varbc={**VARBC, 'channels': [1, 2, 3, 4, 5]})
    vb = p.traj['varbc']
    vb.beta = 0.5 * torch.ones_like(vb.beta)
    g = torch.Generator().manual_seed(1)
    x = 0.05 * torch.randn(p.model.latent_shape, generator=g)
    v = torch.randn(p.model.latent_shape, generator=g)
    zeta = p.zeta0(0.3)
    J, grad, _ = p.cost_and_grads(x, zeta)
    eps = 1e-5
    with torch.no_grad():
        # z sees the window channels and the state the sounding ones, so the
        # split cost has no single gradient: compare the values at fixed beta
        J0 = p.cost(x, zeta)
        vb.beta = torch.zeros_like(vb.beta)
        shifted = p.cost(x, zeta)
    assert J0 == pytest.approx(J.item(), rel=1e-12) and abs(shifted - J0) > 1e-3 * abs(J0)
    q = _problem(tmp_path / 'plain', noise=1.0)
    q.traj['varbc'].beta = 0.5 * torch.ones_like(q.traj['varbc'].beta)
    _, grad, _ = q.cost_and_grads(x)
    with torch.no_grad():
        fd = (q.cost(x + eps * v) - q.cost(x - eps * v)) / (2 * eps)
    assert (grad * v).sum().item() == pytest.approx(fd.item(), rel=1e-5)


def test_cycling_restart_and_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, 'save_xr_trajectory', lambda *a, **k: None)
    p = _problem(tmp_path, cycle_h=6, noise=0.5, bg_check=6.0)
    _plant(p, offset=1.5)
    exp, analysis, _ = _solve(p, tmp_path, max_epoch=4)
    vb = p.traj['varbc']
    ofile, _, _ = utils.save_trajectory_diagnostics(exp, p.model, p.state, analysis, p.verif_ic, p.psobs_traj,
                                                    'all', p.grid_interp, LOG, rad_trajs=p.rad_trajs)
    f = f"{tmp_path}/{exp['date']}_atms_diagnostics_1h_4it.nc"
    with xr.open_dataset(f) as ds:
        v = ds['latitude'].notnull().values
        for dep, h, b in (('omb', 'background', 'bias_background'), ('oma', 'analysis', 'bias_analysis')):
            want = (ds['observation'] - ds[b] - ds[h]).values[v]
            np.testing.assert_allclose(ds[dep].values[v], want, atol=1e-4)
        assert np.all(ds['bias_background'].values[v] == 0) and np.abs(ds['bias_analysis'].values[v]).max() > 0
    carried = exp['varbc_state']
    assert carried['date'] == exp['date']
    nxt = utils.add_hours(exp['date'], 6)

    def first_beta(e):
        radiance_bias.start_cycle(e, p.rad_trajs, LOG)
        return vb.beta_background.clone()
    live = first_beta({**exp, 'date': nxt})
    assert live.abs().max() > 0
    # restart, as the driver does it: the state is read at the restart analysis' date; `restart` is already
    # False when the next cycle's solve starts
    again = {**exp, 'varbc_state': None, 'restart': False, 'restart_window': False, 'rpath': str(tmp_path) + '/',
             'ic_suffix': '1h_4it', 'atms_enabled': True, 'atms_varbc': VARBC}
    state = radiance_bias.load_state(again, exp['date'], LOG)
    torch.testing.assert_close(first_beta({**again, 'date': nxt, 'varbc_state': state}), live, rtol=0, atol=0)
    with pytest.raises(FileNotFoundError, match='no bias state'):
        radiance_bias.load_state(again, nxt, LOG)
    assert radiance_bias.load_state({**again, 'atms_varbc': None}, nxt, LOG) is None


def test_held_out_sensor_gets_a_bias_but_never_touches_the_analysis(tmp_path, monkeypatch):
    """A monitor_only sensor with a bias beyond the background check: beta is fitted after the analysis and starts the
    next cycle; the cost has no radiance term, this cycle's departures are not corrected, and the withheld obs are out."""
    monkeypatch.setattr(utils, 'save_xr_trajectory', lambda *a, **k: None)
    p = _problem(tmp_path, cycle_h=6, noise=0.3, bg_check=4.0, huber_c=1.5, monitor_only=True)
    _plant(p, offset=-6.0, scan=1.0)
    t, vb = p.traj, p.traj['varbc']
    t['y'][t['withheld']] += 50.0
    exp, analysis, _ = _solve(p, tmp_path, max_epoch=3)
    assert vb.beta.abs().max() == 0 and exp['varbc_state']['sensors']['atms']['vec'].abs().max() == 0
    other = tmp_path / 'other'
    other.mkdir()
    q = _problem(other, cycle_h=6, noise=0.3, bg_check=4.0, huber_c=1.5, monitor_only=True, varbc=False)
    _, reference, _ = _solve(q, other, max_epoch=3)
    torch.testing.assert_close(analysis.state, reference.state, rtol=0, atol=0)

    def diagnostics(e):
        utils.save_trajectory_diagnostics(e, p.model, p.state, analysis, p.verif_ic, p.psobs_traj, 'all',
                                          p.grid_interp, LOG, rad_trajs=p.rad_trajs)
        with xr.open_dataset(f"{tmp_path}/{e['date']}_atms_diagnostics_1h_3it.nc") as ds:
            return ds.load()
    ds = diagnostics(exp)
    v = ds['latitude'].notnull().values
    assert np.all(ds['bias_analysis'].values[v] == 0) and not ds['used'].values.any()
    got = exp['varbc_state']['sensors']['atms']['beta'] / _sigma(p)[None, :, None]
    seen = exp['varbc_state']['sensors']['atms']['info'][:, 0, 0, 0] > 0
    assert seen.any()
    np.testing.assert_allclose(got[seen][:, :, 0].numpy(), -6.0, atol=0.5)
    on_disk = torch.load(radiance_bias.state_file(exp, exp['date']), weights_only=False)
    torch.testing.assert_close(on_disk['sensors']['atms']['beta'], exp['varbc_state']['sensors']['atms']['beta'])
    radiance_bias.start_cycle({**exp, 'date': utils.add_hours(exp['date'], 6)}, p.rad_trajs, LOG)
    assert vb.beta_background.abs().max() > 0


def test_driver_restart_loads_the_bias_state():
    """The driver reads the state before it moves `date` on to the next cycle."""
    with open(Path(utils.__file__).parent / 'long_window_4dvar.py') as f:
        src = f.read()
    branch = src[src.index("if exp_config['restart']:"):src.index("exp_config['restart'] = False")]
    load = branch.index("exp_config['varbc_state'] = radiance_bias.load_state(exp_config, date, logger)")
    assert load < branch.index("date = utils.add_hours(date, exp_config['dt_init'])")


@pytest.mark.parametrize('varbc, extra, match', [
    ({'nope': 1}, {}, 'unknown keys'),
    ({'predictors': ['lat']}, {}, 'predictors'),
    ({'anchor_channels': [9]}, {}, 'not read'),
    ({'anchor_channels': [3], 'channels': [3, 4]}, {}, 'both anchors'),
    ({'anchor_channels': [3, 4, 5]}, {}, 'corrects no channel'),
    ({'timescale_days': 0}, {}, 'must be > 0'),
    ({'predictors': ['1', 'si']}, {}, 'channels 16 and 17'),
])
def test_bad_settings_are_errors(tmp_path, varbc, extra, match):
    with pytest.raises(ValueError, match=match):
        _problem(tmp_path, varbc=varbc, **extra)


def test_scattering_and_cloud_predictors(tmp_path):
    """`si` is Tb(89) - Tb(165) in 10 K, 0 where negative; `clw` the obs' own; both 0 off the ocean."""
    p = _problem(tmp_path)
    t = p.traj
    y = torch.full(t['y'].shape[:2] + (22,), 250.0, dtype=t['y'].dtype)
    y[..., 16] = 230.0
    y[:, ::2, 16] = 260.0
    clw = torch.full_like(t['lat'], 0.3)
    vb = radiance_bias.RadianceBias({**t, 'y': y, 'sigma_o': torch.ones(22)}, {'predictors': ['clw', 'si']}, 2, clw,
                                    list(range(len(y))), 24, 1, 24)
    ocean = t['valid'] & ((t['scene'] == 0) | (t['scene'] == 4))
    want = torch.where(ocean, torch.full_like(vb.P[..., 1], 2.0), torch.zeros_like(vb.P[..., 1]))
    want[:, ::2] = 0.0
    torch.testing.assert_close(vb.P[..., 1], want)
    torch.testing.assert_close(vb.P[..., 0], 0.3 * ocean.double(), rtol=1e-6, atol=1e-7)
    assert ocean.any() and (t['valid'] & ~ocean).any()


# -- on by default for a decoder trained on raw Tb --------------------------------

def _mark_raw(path):
    b = torch.load(path, weights_only=True)
    torch.save({**b, 'target': 'raw'}, path)


@pytest.mark.parametrize('raw, varbc, monitor_only, on', [
    (True, None, False, True), (True, False, False, False), (True, True, False, True), (True, None, True, False),
    (False, None, False, False), (False, True, False, True), (True, True, True, True), (False, {'ridge_obs': 5.0}, False, True),
])
def test_varbc_follows_the_bundle_unless_the_config_sets_it(tmp_path, caplog, monkeypatch, raw, varbc, monitor_only, on):
    import rad_problem
    make_files = rad_problem.make_files

    def files(*a, **k):
        obs_dir, bundle = make_files(*a, **k)
        if raw:
            _mark_raw(bundle)
        return obs_dir, bundle
    monkeypatch.setattr(rad_problem, 'make_files', files)
    with caplog.at_level(logging.INFO):
        p = _problem(tmp_path, varbc=varbc, monitor_only=monitor_only)
    vb = p.traj['varbc']
    assert (vb is not None) == on
    if on:
        assert vb.predictors == ['1', 'scan', 'scan2', 'scan3']   # the toy decoder has none of the air-mass layers
        assert vb.ridge_obs == (5.0 if isinstance(varbc, dict) else 1000.0)
    assert ('varbc is off' in caplog.text) == (raw and not on)
    # a restart asks for the saved state exactly when the solve will use it
    exp = {**p.exp, 'rpath': str(tmp_path) + '/', 'ic_suffix': 'none'}
    if on:
        with pytest.raises(FileNotFoundError, match='no bias state'):
            radiance_bias.load_state(exp, exp['date'], LOG)
    else:
        assert radiance_bias.load_state(exp, exp['date'], LOG) is None


def test_unknown_bundle_target_is_an_error(tmp_path):
    p = _problem(tmp_path, varbc=None)
    f = p.traj['bundle']
    torch.save({**torch.load(f, weights_only=True), 'target': 'cooked'}, f)
    with pytest.raises(ValueError, match="target 'cooked'"):
        radiance_bias.settings(p.exp, 'atms')


def test_default_predictors():
    """Air mass by default, with the layers the decoder has."""
    levels = [1.0, 5.0, 10.0, 50.0, 200.0, 300.0, 1000.0]
    scan, layers = ['1', 'scan', 'scan2', 'scan3'], ['thick_1000_300', 'thick_200_50', 'thick_50_5', 'thick_10_1']
    assert radiance_bias.default_predictors('atms', 22, levels) == scan + layers + ['clw', 'si']
    assert radiance_bias.default_predictors('iasi', 175, levels) == scan + layers
    assert radiance_bias.default_predictors('iasi', 175, levels[2:]) == scan + layers[:2]   # top at 10 hPa


def test_default_air_mass_predictors_reach_the_solve(tmp_path, monkeypatch):
    """`varbc: True` takes the air-mass layers of the decoder and fills them from the background."""
    monkeypatch.setitem(radiance_bias.THICKNESS, 'thick_1000_500', (1000.0, 500.0, 5500.0, 200.0))
    p = _problem(tmp_path, varbc=True)
    vb = p.traj['varbc']
    assert vb.predictors == ['1', 'scan', 'scan2', 'scan3', 'thick_1000_500'] and vb.thickness == ['thick_1000_500']
    _evaluate(p)
    assert all(vb.background_set) and vb.P[..., -1][p.traj['valid']].std() > 0


# -- air-mass predictors ------------------------------------------------------------

def test_layer_thickness_matches_the_hypsometric_equation():
    levels, q_levels = [100.0, 200.0, 300.0, 500.0, 1000.0], [500.0, 1000.0]
    t = torch.full((5, 2), 250.0)
    z = radiance_bias.layer_thickness(t, levels, torch.zeros(2, 2), q_levels, 1000.0, 300.0)
    np.testing.assert_allclose(z, 287.05 * 250.0 / 9.80665 * np.log(1000.0 / 300.0), rtol=1e-12)
    # moist, and T linear in ln p: exact with the mean Tv of each sublayer
    t = torch.tensor([210.0, 220.0, 230.0, 255.0, 290.0])[:, None]
    q = torch.tensor([2e-3, 1e-2])[:, None]
    tv = [230.0, 255.0 * (1 + 0.608 * 2e-3), 290.0 * (1 + 0.608 * 1e-2)]
    want = 287.05 / 9.80665 * (0.5 * (tv[0] + tv[1]) * np.log(500 / 300) + 0.5 * (tv[1] + tv[2]) * np.log(2.0))
    np.testing.assert_allclose(radiance_bias.layer_thickness(t, levels, q, q_levels, 1000.0, 300.0), want, rtol=1e-12)


def test_ifs_layers_are_on_the_release_decoders_levels():
    levels = {1, 5, 10, 50, 200, 300, 1000}
    assert {p for v in radiance_bias.THICKNESS.values() for p in v[:2]} == levels
    assert len(radiance_bias.THICKNESS) == 4


@pytest.fixture
def toy_layer(monkeypatch):
    """A layer on the toy decoder's levels (500, 850, 1000 hPa)."""
    monkeypatch.setitem(radiance_bias.THICKNESS, 'thick_1000_500', (1000.0, 500.0, 5500.0, 200.0))
    return {**VARBC, 'predictors': ['1', 'thick_1000_500']}


def test_thickness_is_the_backgrounds_and_stays_fixed(tmp_path, toy_layer):
    p = _problem(tmp_path, varbc=toy_layer)
    vb = p.traj['varbc']
    before = vb.P.clone()
    assert all(vb.background_set) and before[..., 1][p.traj['valid']].std() > 0
    assert torch.count_nonzero(before[..., 1][~p.traj['valid']]) == 0
    p.cost(0.3 * torch.ones(p.model.latent_shape))                     # another state
    torch.testing.assert_close(vb.P, before, rtol=0, atol=0)
    vb.background_set[0] = False
    with pytest.raises(RuntimeError, match='before its thickness'):
        vb.bias(0)


def test_planted_air_mass_bias_is_recovered(tmp_path, toy_layer):
    p = _problem(tmp_path, varbc=toy_layer)
    vb, t = p.traj['varbc'], p.traj
    for c in (3, 4, 5):
        b = t['sigma_o'][c - 1] * (1.0 + 0.7 * vb.P[..., 1])
        t['y'][..., c - 1] += (b * t['valid']).to(t['y'].dtype)
    _evaluate(p)
    vb.update()
    seen = vb._posterior()[0][:, 0, 0, 0] > 0
    beta = vb.beta[seen] / _sigma(p)[None, :, None]
    torch.testing.assert_close(beta[..., 0], torch.ones_like(beta[..., 0]), rtol=0, atol=1e-3)
    torch.testing.assert_close(beta[..., 1], torch.full_like(beta[..., 1], 0.7), rtol=0, atol=1e-3)


def test_gradient_ignores_the_thickness_predictors(tmp_path, toy_layer):
    """The predictors are constants of the window: no gradient path to the state."""
    p = _problem(tmp_path, noise=1.0, varbc=toy_layer)
    vb = p.traj['varbc']
    vb.beta = 0.5 * torch.ones_like(vb.beta)
    g = torch.Generator().manual_seed(1)
    x, v = (0.05 * torch.randn(p.model.latent_shape, generator=g) for _ in range(2))
    _, grad, _ = p.cost_and_grads(x)
    eps = 1e-4
    with torch.no_grad():
        fd = (p.cost(x + eps * v) - p.cost(x - eps * v)) / (2 * eps)
    assert (grad * v).sum().item() == pytest.approx(fd.item(), rel=1e-5)


def test_a_layer_the_decoder_does_not_have_is_an_error(tmp_path):
    with pytest.raises(ValueError, match='temperature levels'):
        _problem(tmp_path, varbc={**VARBC, 'predictors': ['1', 'thick_50_5']})
