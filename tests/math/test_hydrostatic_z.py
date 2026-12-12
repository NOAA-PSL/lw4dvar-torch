"""exp.hydrostatic_z on the toy model: the increment's (and every
weak-constraint correction's) z above the lowest level is diagnosed from its t
and q. Where it acts, that it leaves a hydrostatic increment, the gradient of
the cost through it (with a planted bug the gate must catch), and the
analysis compute_optimal materializes."""

import logging

import pytest
import torch

import long_window_4dvar_utils as utils
from gates import gradient_error
from problem import Problem
from toy_model import FAMILIES, LEVELS

GRAD_TOL = 1e-6
LOG = logging.getLogger('hydrostatic_z_test')
WC_WINDOW = {'n_verif': 8}
WC_STEPS = [2, 4, 6]
RD = utils.RD


def _problem(**exp):
    p = Problem(hydrostatic_z=True, **exp)
    if p.ref_state1 is None:              # as compute_optimal builds it under hydrostatic_z
        with torch.no_grad():
            p.ref_state1 = p.model.advance(p.state, steps=1, use_checkpoint=False)
    return p


def _residual(new, ref):
    """Per-layer hydrostatic residual (m2 s-2) of new - ref, the toy's channels-first layout."""
    z, t, q = (FAMILIES[v] for v in 'ztq')
    d = new.state[0] - ref.state[0]
    tv = lambda s: s[t] * (1 + 0.608 * s[q])  # noqa: E731
    dtv = tv(new.state[0]) - tv(ref.state[0])
    lnr = torch.log(torch.as_tensor(LEVELS[:-1] / LEVELS[1:]))[:, None, None]
    return (d[z][1:] - d[z][:-1]) - RD * 0.5 * (dtv[1:] + dtv[:-1]) * lnr


def test_increment_becomes_hydrostatic_and_only_upper_z_changes():
    p = _problem()
    m = p.model
    with torch.no_grad():
        new = m.advance(p.state, steps=1, use_checkpoint=False, latent_increment=p.random_increment(seed=4))
    assert _residual(new, p.ref_state1).abs().max() > 1.0          # the model's own increment is not
    out = utils._hydrostatic_z(m, new, p.ref_state1)
    assert _residual(out, p.ref_state1).abs().max() < 1e-9
    assert utils.hydrostatic_residual_rms(m, out, p.ref_state1) < 1e-10
    keep = [c for c in range(new.state.shape[1]) if c not in FAMILIES['z'][1:]]
    assert torch.equal(out.state[:, keep], new.state[:, keep])     # t, q, sp and the lowest z untouched
    assert not torch.equal(out.state[:, FAMILIES['z'][1:]], new.state[:, FAMILIES['z'][1:]])
    same = utils._hydrostatic_z(m, p.ref_state1, p.ref_state1)      # no increment: no change
    assert torch.equal(same.state, p.ref_state1.state)


def test_hydrostatic_z_changes_the_cost():
    p = _problem()
    x = p.random_increment(seed=7)
    with_hz = float(p.cost(x))
    p.exp['hydrostatic_z'] = False
    assert float(p.cost(x)) != with_hz


@pytest.mark.parametrize('variant', [{}, {'checkpoint_stride': 2}, {'checkpoint_stride': 0},
                                     {'control_variables': ['z', 't', 'q']}])
def test_gradient_through_hydrostatic_z_matches_finite_differences(variant):
    p = _problem(**variant)
    assert gradient_error(p.cost_and_grad, p.cost, p.random_increment(seed=7)) < GRAD_TOL


def test_planted_bug_z_without_the_t_q_gradient(monkeypatch):
    """The same forward with the t, q -> z path detached (z moves with t and q
    in the cost but not in its gradient) must fail the gate."""
    orig = utils._hydrostatic_z

    def detached(model, state, ref):
        out = orig(model, state, ref)
        z = FAMILIES['z'][1:]
        x = state.state.clone()
        x[:, z] = out.state[:, z].detach()
        return model.wrap_state(x, state.date)

    monkeypatch.setattr(utils, '_hydrostatic_z', detached)
    p = _problem()
    assert gradient_error(p.cost_and_grad, p.cost, p.random_increment(seed=7)) > 0.1   # real: ~2e-9


# --- with weak-constraint corrections ----------------------------------------------

def _wc(p, scaled, hz=True):
    return {'step_index': {s: k for k, s in enumerate(WC_STEPS)}, 'scaled': scaled, 'keep_mask': p.keep_mask,
            'hydrostatic_z': hz}


def _corrections(p, seed):
    return torch.stack([p.random_increment(seed + k) for k in range(len(WC_STEPS))])


def test_each_correction_is_hydrostatic():
    p = _problem(**WC_WINDOW)
    eta = _corrections(p, 3)
    with torch.no_grad():
        s1 = p.model.advance(p.state, steps=1, use_checkpoint=False)
        got = utils._wc_step(p.model, s1, 2, _wc(p, eta))
        ref = p.model.advance(s1, steps=1, use_checkpoint=False)
    assert _residual(got, ref).abs().max() < 1e-9
    plain = utils._wc_step(p.model, s1, 2, _wc(p, eta, hz=False))
    assert _residual(plain, ref).abs().max() > 1.0


@pytest.mark.parametrize('variant', [{}, {'control_variables': ['z', 't', 'q']}])
def test_gradient_wrt_corrections_with_hydrostatic_z(variant):
    p = _problem(**WC_WINDOW, **variant)
    x = p.random_increment(seed=7)

    def cost(eta):
        J, _, _ = utils.compute_loss_4dvar(
            p.model, x, 1.0, p.state, p.verif_ic, p.psobs_traj, 1, p.exp, p.grid_interp, -1, p.interp_specs,
            p.keep_mask, p.ref_state1, p.jc_ref, p.jcz_ref, p.raobs_traj, wc=_wc(p, eta))
        return J

    def cost_and_grad(eta):
        e = eta.detach().clone().requires_grad_(True)
        J = cost(e)
        (g,) = torch.autograd.grad(J, e)
        return J.detach(), g
    assert gradient_error(cost_and_grad, cost, _corrections(p, 3)) < GRAD_TOL


# --- compute_optimal --------------------------------------------------------------

OPT = {'bg_check': 4.0, 'zthresh': 500.0, 'zconst': 3e-3, 'learn_rate': 0.05, 'weight_decay': 1e-3,
       'max_epoch': 6, 'warmup_steps': 2, 'start_factor': 0.1, 'end_factor': 0.1, 'print_every': -1,
       'latent_scale': 1.0, 'window_name': '48', 'suffix': '', 'date': '2015-01-01T00', 'dt_init': 12}


@pytest.fixture
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


@pytest.mark.parametrize('wc', [None, {'every_hours': 12, 'learn_rate_factor': 0.5}])
def test_compute_optimal_analysis_is_hydrostatic(tmp_path, float64, wc):
    p = Problem(**WC_WINDOW)
    exp = {**p.exp, **OPT, 'hydrostatic_z': True, 'path_output': str(tmp_path) + '/'}
    if wc:
        exp['weak_constraint'] = wc
    analysis, lsave = utils.compute_optimal(exp, p.model, p.state, p.verif_ic, p.psobs_traj, p.grid_interp, LOG)
    with torch.no_grad():
        ref = p.model.advance(p.state, steps=1, use_checkpoint=False)
    assert lsave[-1] < lsave[0]
    assert _residual(analysis, ref).abs().max() < 1e-8              # dt_verif 6 h: the analysis is step 1
    assert _residual(analysis, ref).abs().max() < _residual(
        p.model.advance(p.state, steps=1, use_checkpoint=False,
                        latent_increment=torch.ones(p.model.latent_shape)), ref).abs().max()
    if wc:
        assert exp['wc_state']['hydrostatic_z'] is True
