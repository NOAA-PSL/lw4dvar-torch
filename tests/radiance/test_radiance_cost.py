"""Math gates for the radiance cost term, through the solver's own
compute_loss_4dvar on the toy problem (rad_problem.RadProblem): the
gradient w.r.t. the latent increment against central finite differences for
every option that changes the radiance cost's code path, a planted bug the
gate must catch, and the emissivity control's split gradient.

The emissivity control is deliberately not the gradient of one scalar cost:
the sounding (assimilated) channels see z detached and the window channels
see the state detached, so z is fitted by the window channels and the state
by the sounding channels (docs/radiances.md). The tests check exactly that
split: the z gradient is the finite-difference gradient of the window
channels' Jo plus Jz alone, the sounding channels add nothing to it, and the
window channels add nothing to the state gradient unless
`window_state_scenes` attaches them.
"""

import pytest
import torch

import radiance_obs
from rad_problem import RadProblem  # puts tests/math on the path
from gates import gradient_error  # noqa: E402

GRAD_TOL = 1e-6
ALL_EMIS = ['land', 'snow', 'seaice']

VARIANTS = {
    'plain': {},
    'clear_ocean_only': {'scenes': ['ocean_clear']},
    'huber': {'huber_c': 0.5},
    'corr_r': {'corr_r': 'CORR'},
    'corr_r_masked': {'corr_r': 'CORR', 'corr_r_masked': True},
    'scene_cloud': {'oberr_model': 'scene_cloud', 'oberr_table': 'OBERR', 'cloud_max': 3.0},
    'channel_scenes': {'channel_scenes': {4: ['ocean_clear', 'land']}},
    'sigma_o': {'sigma_o': {3: 0.7}, 'sigma_o_scale': 1.3},
    'sigma_inflation': {'sigma_inflation': {3: 4.0}, 'huber_c': 0.5},
    # emissivity control at zeta = 0 with every z-active ob also acting on the
    # state: the window channels then see x and z both attached, z = 0
    # whatever sigma_k is, so the cost is a plain function of the increment
    'emis_window_state': {'emis_control': 'per_obs', 'window_state_scenes': ALL_EMIS},
    'emis_window_state_corr': {'emis_control': 'per_obs', 'window_state_scenes': ALL_EMIS,
                               'corr_r': 'CORR', 'corr_r_window': True},
}


def write_tables(tmp_path):
    """A correlation file for channels 1-5 (per scene) and an oberr table."""
    import json
    g = torch.Generator().manual_seed(3)
    corr = {}
    for sc in ('ocean_clear', 'land', 'snow'):
        a = torch.randn(5, 8, generator=g, dtype=torch.float64)
        c = a @ a.T
        d = c.diagonal().sqrt()
        corr[sc] = {'corr': (c / d[:, None] / d[None]).tolist()}
    cpath = tmp_path / 'corr.json'
    cpath.write_text(json.dumps({'channels': [1, 2, 3, 4, 5], 'scenes': corr}))
    opath = tmp_path / 'oberr.json'
    opath.write_text(json.dumps({'channels': {
        str(c): {'land': 1.5, 'snow': 2.0, 'seaice': 1.8, 'c0': 0.05, 'c1': 0.4, 'ramp_ratio': 3.0}
        for c in (3, 4, 5)}}))
    return str(cpath), str(opath)


def make_problem(tmp_path, cfg, **kw):
    cpath, opath = write_tables(tmp_path)
    cfg = {k: (cpath if v == 'CORR' else opath if v == 'OBERR' else v) for k, v in cfg.items()}
    return RadProblem(tmp_path, **cfg, **kw)


@pytest.mark.parametrize('variant', VARIANTS)
def test_gradient_matches_finite_differences(variant, tmp_path):
    p = make_problem(tmp_path, VARIANTS[variant])
    x0 = p.random_increment(seed=7)
    zeta = p.zeta0()

    def cost(x):
        return p.cost(x, zeta)

    def cost_and_grad(x):
        J, g, _ = p.cost_and_grads(x, zeta)
        return J, g
    # the radiance term is in the cost
    assert float(cost(x0)) > float(RadProblem.__mro__[1].cost(p, x0)) + 1.0
    assert gradient_error(cost_and_grad, cost, x0) < GRAD_TOL


def test_planted_bug_lost_radiance_gradient_is_caught(tmp_path, monkeypatch):
    """The gate catches a radiance term whose gradient is lost (H(x)
    detached: the cost is unchanged, its gradient is the ps term's alone)."""
    p = make_problem(tmp_path, {})
    x0 = p.random_increment(seed=7)
    real = radiance_obs.hx_at_time

    def broken(*a, **k):
        innovation, me, screened, used = real(*a, **k)
        return innovation.detach(), me, screened, used
    monkeypatch.setattr(radiance_obs, 'hx_at_time', broken)
    assert gradient_error(p.cost_and_grad, p.cost, x0) > 0.1


def test_qc_rejections_leave_a_consistent_gradient(tmp_path):
    """With the real background check (4 sigma) some obs are rejected; away
    from the threshold the cost is still smooth and the gradient right."""
    p = make_problem(tmp_path, {'bg_check': 4.0}, noise=2.5)
    x0 = p.random_increment(seed=7)
    with torch.no_grad():
        n_rej = 0
        for j in range(len(p.psobs_traj['step_lo'])):
            _, _, screened, used = radiance_obs.hx_at_time(p.model, p.model.decode_state(p.state), p.traj,
                                                          p.grid_interp, j)
            n_rej += int((screened[:, None] & ~used & ~p.traj['withheld'][j][:, None]).sum())
    assert n_rej > 0
    assert gradient_error(p.cost_and_grad, p.cost, x0, eps=1e-5) < GRAD_TOL


def test_emissivity_control_split_gradient(tmp_path):
    """z is moved only by the window channels (+ Jz), the state only by the
    sounding channels (no window_state_scenes)."""
    p = make_problem(tmp_path, {'emis_control': 'per_obs'})
    x0 = p.random_increment(seed=7)
    zeta = p.zeta0(scale=0.5)
    _, g_x, g_z = p.cost_and_grads(x0, zeta)
    # 1. the sounding channels add nothing to the z gradient; the window
    #    channels nothing to the state gradient
    a_idx = p.traj['assimilate_idx']
    p.traj['assimilate_idx'] = []
    _, _, g_z_window = p.cost_and_grads(x0, zeta)
    p.traj['assimilate_idx'] = a_idx
    assert torch.equal(g_z, g_z_window)
    emis_idx = p.traj['emis_idx']
    p.traj['emis_idx'] = []
    _, g_x_sounding, _ = p.cost_and_grads(x0, zeta)
    p.traj['emis_idx'] = emis_idx
    assert torch.allclose(g_x, g_x_sounding, rtol=1e-12, atol=0)
    # 2. the z gradient is the finite-difference gradient of window Jo + Jz
    #    (the sounding channels off, so the cost depends on zeta only there)
    p.traj['assimilate_idx'] = []

    def cost(z):
        return p.cost(x0, z)

    def cost_and_grad(z):
        _, _, g = p.cost_and_grads(x0, z)
        return cost(z).detach(), g
    assert gradient_error(cost_and_grad, cost, zeta) < GRAD_TOL
    # 3. z acts only on land / snow / sea-ice obs
    inactive = ~p.traj['z_active']
    assert inactive.any() and torch.count_nonzero(g_z[inactive]) == 0


def test_monitor_only_and_withheld_obs_never_enter_the_cost(tmp_path):
    p = make_problem(tmp_path, {})
    x0 = p.random_increment(seed=7)
    J_with = float(p.cost(x0))
    J_ps = float(RadProblem.__mro__[1].cost(p, x0))
    # a withheld ob moved far off changes nothing
    j, i = torch.nonzero(p.traj['withheld'])[0].tolist()
    p.traj['y'][j, i] += 50.0
    assert float(p.cost(x0)) == pytest.approx(J_with, rel=1e-14)
    # monitor_only sensors are dropped by compute_optimal; the cost without the
    # sensor is the ps cost
    rad = p.rad_trajs
    p.rad_trajs = None
    assert float(p.cost(x0)) == pytest.approx(J_ps, rel=1e-14)
    p.rad_trajs = rad


def test_detach_q_channels(tmp_path):
    """detach_q_channels: same values, no gradient through q on those channels."""
    p = make_problem(tmp_path, {'detach_q_channels': [3]})
    d = {k: v.detach().clone().requires_grad_(k == 'q') if torch.is_tensor(v) else v
         for k, v in p.model.decode_state(p.state).items()}
    me = radiance_obs.hx_at_time(p.model, d, p.traj, p.grid_interp, 0)[1]
    (gq3,) = torch.autograd.grad(me[:, 2].sum(), d['q'], retain_graph=True)
    (gq4,) = torch.autograd.grad(me[:, 3].sum(), d['q'])
    assert torch.count_nonzero(gq3) == 0 and torch.count_nonzero(gq4) > 0
    p.traj['detach_q_ch'] = None
    me_ref = radiance_obs.hx_at_time(p.model, d, p.traj, p.grid_interp, 0)[1]
    assert torch.equal(me.detach(), me_ref.detach())


def test_withheld_obs_stay_out_of_the_emissivity_fit(tmp_path):
    """With the emissivity control and window_state_scenes, a withheld ob's
    window channels fit neither z nor the state (they are scored only)."""
    p = make_problem(tmp_path, {'emis_control': 'per_obs', 'window_state_scenes': ALL_EMIS})
    x0 = p.random_increment(seed=7)
    zeta = p.zeta0(scale=0.5)
    # the toy's withheld rows are clear ocean: withhold the first z-active ob of every slot
    z_act = p.traj['z_active']
    first = z_act & (z_act.long().cumsum(-1) == 1)
    p.traj['withheld'] = p.traj['withheld'] | first
    wh = p.traj['withheld'] & z_act
    assert wh.any()
    J, g_x, g_z = p.cost_and_grads(x0, zeta)
    for j, i in torch.nonzero(wh).tolist():
        p.traj['y'][j, i, p.traj['emis_idx']] += 3.0
    J2, g_x2, g_z2 = p.cost_and_grads(x0, zeta)
    assert float(J2) == pytest.approx(float(J), rel=1e-14)
    assert torch.equal(g_x, g_x2) and torch.equal(g_z, g_z2)


def test_detach_q_channels_on_window_state_obs(tmp_path):
    """A window channel in detach_q_channels keeps its T-only gradient on the
    obs whose window channels act on the state (window_state_scenes)."""
    def q_grad(detach):
        p = make_problem(tmp_path, {'emis_control': 'per_obs', 'window_state_scenes': ALL_EMIS,
                                    'detach_q_channels': detach})
        p.traj['zeta'] = p.zeta0(scale=0.5)
        p.traj['assimilate_idx'] = []   # window channels only
        d = {k: v.detach().clone().requires_grad_(k == 'q') if torch.is_tensor(v) else v
             for k, v in p.model.decode_state(p.state).items()}
        J = sum(radiance_obs.cost_at_time(p.model, d, p.traj, p.grid_interp, j)
                for j in range(len(p.psobs_traj['step_lo'])))
        (gq,) = torch.autograd.grad(J, d['q'])
        return gq
    assert torch.count_nonzero(q_grad([])) > 0
    assert torch.count_nonzero(q_grad([1, 2])) == 0
