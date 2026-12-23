"""Weak-constraint 4D-Var (exp.weak_constraint, docs/weak_constraint.md) on the
toy model: where the model-error corrections enter the rollout, the gradient
of the cost with respect to them (with a planted bug the gate must catch),
and one cycling run -- hand-off, carry, and a restart that reproduces the
uninterrupted run bit for bit."""

import copy
import logging
import os

import numpy as np
import pytest
import torch

import long_window_4dvar_utils as utils
from gates import gradient_error
from problem import Problem
from toy_model import ToyModel, ToyState

GRAD_TOL = 1e-6
STEP_H = 6
WINDOW = {'n_verif': 8}                              # 48 h, 8 model steps
WC = {'every_hours': 12, 'learn_rate_factor': 0.5, 'weight_decay': 1e-3}
HOURS, STEPS = [12, 24, 36], [2, 4, 6]               # where WC puts the corrections in that window
LOG = logging.getLogger('weak_constraint_test')


class NoisyToyModel(ToyModel):
    """The toy model with a stochastic input, as FCN3: one draw per step from a
    private generator, reset to a fixed seed by `_prime_noise`, skipped by
    `skip_noise`. The draw does not depend on the state."""

    def __init__(self):
        super().__init__()
        self._prime_noise()

    def _prime_noise(self):
        self._g = torch.Generator().manual_seed(333)

    def _draw(self, x):
        return 0.05 * self.spread * torch.randn(x.shape, generator=self._g, dtype=x.dtype)

    def skip_noise(self, state, steps):
        for _ in range(steps):
            self._draw(state.state)

    def advance(self, state, steps=1, use_checkpoint=True, latent_increment=None):
        x = state.state
        for s in range(steps):
            noise = self._draw(x)                  # outside any checkpoint, as FCN3
            inc = latent_increment if s == 0 else None
            if use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(self._step, x, inc, use_reentrant=False) + noise
            else:
                x = self._step(x, inc) + noise
        return ToyState(x, state.date + steps * self.timestep)


def _wc(p, scaled):
    return {'step_index': {s: k for k, s in enumerate(STEPS)}, 'scaled': scaled, 'keep_mask': p.keep_mask}


def _cost(p, x, eta):
    p.model._prime_noise()            # as compute_optimal, every epoch
    J, _, _ = utils.compute_loss_4dvar(
        p.model, x, 1.0, p.state, p.verif_ic, p.psobs_traj, 1, p.exp, p.grid_interp, -1, p.interp_specs,
        p.keep_mask, p.ref_state1, p.jc_ref, p.jcz_ref, p.raobs_traj, wc=_wc(p, eta))
    return J


def _random_corrections(p, seed, scale=0.3):
    return torch.stack([p.random_increment(seed + k, scale) for k in range(len(STEPS))])


# --- where the corrections sit ----------------------------------------------------

def test_correction_hours_and_rejected_settings():
    exp = {'weak_constraint': WC}
    assert utils._resolve_weak_constraint(exp, 8, STEP_H) == HOURS
    assert utils._wc_steps(HOURS, STEP_H) == STEPS
    assert utils._resolve_weak_constraint({'weak_constraint': {'every_hours': 24}}, 8, STEP_H) == [24]  # none at 48 h
    assert utils._resolve_weak_constraint({}, 8, STEP_H) == []
    with pytest.raises(ValueError, match='multiple'):
        utils._resolve_weak_constraint({'weak_constraint': {'every_hours': 9}}, 8, STEP_H)
    with pytest.raises(ValueError, match='two model steps'):
        utils._resolve_weak_constraint({'weak_constraint': {'every_hours': 6}}, 8, STEP_H)
    with pytest.raises(ValueError, match='no correction'):     # no file to restart or carry from
        utils._resolve_weak_constraint({'weak_constraint': {'every_hours': 48}}, 8, STEP_H)


def test_correction_is_added_on_the_step_arriving_at_its_hour():
    p = Problem(**WINDOW)
    eta = _random_corrections(p, seed=3)
    got = utils.advance_with_corrections(p.model, p.state, 0, 4, _wc(p, eta))      # to 24 h
    with torch.no_grad():
        s = p.model.advance(p.state, steps=1, use_checkpoint=False)
        s = p.model.advance(s, steps=1, use_checkpoint=False, latent_increment=eta[0])   # 6-12 h: eta_1
        s = p.model.advance(s, steps=1, use_checkpoint=False)
        s = p.model.advance(s, steps=1, use_checkpoint=False, latent_increment=eta[1])   # 18-24 h: eta_2
    torch.testing.assert_close(got.state, s.state, rtol=0, atol=0)


@pytest.mark.parametrize('variant', [{}, {'control_variables': ['z', 'sp']}])
def test_replay_from_mid_window_sees_the_noise_of_the_rollout(variant):
    """A stochastic model's replay from a state at window step k (the analysis,
    the hand-off, a restart) gets the same noise as the rollout from the window
    start, whatever the noise did in between."""
    p = Problem(model=NoisyToyModel(), **WINDOW, **variant)
    wc = _wc(p, _random_corrections(p, seed=3))
    full = utils.advance_with_corrections(p.model, p.state, 0, 8, wc)
    mid = utils.advance_with_corrections(p.model, p.state, 0, 3, wc)
    with torch.no_grad():
        p.model.advance(p.state, steps=5, use_checkpoint=False)      # other work moves the noise on
    rest = utils.advance_with_corrections(p.model, mid, 3, 5, wc)
    torch.testing.assert_close(rest.state, full.state, rtol=0, atol=0)


def test_carried_corrections_are_moved_to_the_same_valid_times():
    a, b, c = (torch.full((2,), v, dtype=torch.float64) for v in (1., 2., 4.))
    prev = torch.stack([a, b, c])
    # a cycle every_hours later: a plain shift, and the new last one starts at 0
    torch.testing.assert_close(utils._shift_wc_controls(prev, HOURS, HOURS, 12), torch.stack([b, c, 0 * a]))
    # half a spacing later: midway between neighbours, and between the last and 0
    torch.testing.assert_close(utils._shift_wc_controls(prev, HOURS, HOURS, 6),
                               torch.stack([(a + b) / 2, (b + c) / 2, c / 2]))


# --- the cost and its gradient ----------------------------------------------------

@pytest.mark.parametrize('noisy', [False, True], ids=['toy', 'noisy'])
@pytest.mark.parametrize('variant', [{}, {'control_variables': ['z', 'sp']}])
def test_zero_corrections_give_the_strong_constraint_cost(variant, noisy):
    """With a stochastic model (FCN3) and control_variables, the masked step's
    uncorrected advance must re-use the corrected advance's noise draw."""
    p = Problem(model=NoisyToyModel() if noisy else None, **WINDOW, **variant)
    x = p.random_increment(seed=7)
    zero = torch.zeros((len(STEPS),) + tuple(p.model.latent_shape), dtype=torch.float64)
    p.model._prime_noise()
    strong = float(p.cost(x))
    assert float(_cost(p, x, zero)) == strong
    assert float(_cost(p, x, _random_corrections(p, seed=3))) != strong


def _gradient_error(p, x, eta0):
    def cost_and_grad(eta):
        e = eta.detach().clone().requires_grad_(True)
        J = _cost(p, x, e)
        if not J.requires_grad:          # nothing in the cost depends on the corrections (the planted bug)
            return J.detach(), torch.zeros_like(e)
        (g,) = torch.autograd.grad(J, e, allow_unused=True)
        return J.detach(), torch.zeros_like(e) if g is None else g
    return gradient_error(cost_and_grad, lambda eta: _cost(p, x, eta), eta0)


@pytest.mark.parametrize('variant', [{}, {'checkpoint_stride': 2}, {'checkpoint_stride': 0},
                                     {'control_variables': ['z', 'sp']}, {'noisy': True},
                                     {'noisy': True, 'control_variables': ['z', 'sp']}])
def test_gradient_wrt_corrections_matches_finite_differences(variant):
    variant = dict(variant)
    p = Problem(model=NoisyToyModel() if variant.pop('noisy', False) else None, **WINDOW, **variant)
    assert _gradient_error(p, p.random_increment(seed=7), _random_corrections(p, seed=3)) < GRAD_TOL


def test_planted_bug_detached_correction(monkeypatch):
    """A correction that does not pass its gradient back (as a .detach() in
    _wc_step would do) must fail the gate."""
    orig = utils._wc_step

    def detached(model, state, s, wc, use_checkpoint=False):
        wc = None if wc is None else {**wc, 'scaled': wc['scaled'].detach()}
        return orig(model, state, s, wc, use_checkpoint)

    monkeypatch.setattr(utils, '_wc_step', detached)
    p = Problem(**WINDOW)
    assert _gradient_error(p, p.random_increment(seed=7), _random_corrections(p, seed=3)) > 0.5


def test_learning_rate_schedule_is_relative_per_group():
    """Each parameter group warms up from, and decays to, its own initial lr
    times start_factor/end_factor: the corrections' group keeps its
    learn_rate_factor all the way (with one shared eta_min it would rise
    toward lr * end_factor when learn_rate_factor < end_factor)."""
    lr, factor = 0.1, 0.01
    a, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.AdamW([{'params': [a]}, {'params': [b], 'lr': lr * factor}], lr=lr)
    sched = utils._lr_scheduler(opt, {'max_epoch': 10, 'warmup_steps': 2, 'start_factor': 0.1, 'end_factor': 0.1})
    ratios, lrs = [], []
    for _ in range(10):
        lrs.append(opt.param_groups[0]['lr'])
        ratios.append(opt.param_groups[1]['lr'] / opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(lr * 0.1) and lrs[2] == pytest.approx(lr)
    assert opt.param_groups[0]['lr'] == pytest.approx(lr * 0.1)               # end of the decay
    assert ratios == pytest.approx([factor] * 10)
    # one group (strong constraint): the scheduler main had, unchanged
    c = torch.zeros(1, requires_grad=True)
    one = torch.optim.AdamW([c], lr=lr)
    assert isinstance(utils._lr_scheduler(one, {'max_epoch': 10, 'warmup_steps': 2, 'start_factor': 0.1,
                                                'end_factor': 0.1})._schedulers[1],
                      torch.optim.lr_scheduler.CosineAnnealingLR)


# --- cycling: hand-off, carry, restart -----------------------------------------------

OPT = {'bg_check': 4.0, 'zthresh': 500.0, 'zconst': 3e-3, 'learn_rate': 0.05, 'weight_decay': 1e-3,
       'max_epoch': 8, 'warmup_steps': 2, 'start_factor': 0.1, 'end_factor': 0.1, 'print_every': -1,
       'latent_scale': 1.0, 'window_name': '48', 'suffix': ''}
DT_INIT = 12
T0, T1 = '2015-01-01T00', '2015-01-01T12'


@pytest.fixture
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)        # compute_optimal's controls follow the default dtype
    yield
    torch.set_default_dtype(dtype)


def _cycle(exp, state, date, **change):
    """compute_optimal for the cycle at `date` from background `state`, on a
    fresh toy problem (the same obs every cycle). Returns the analysis and the
    corrections it saved."""
    exp.update(date=date, **change)
    p = Problem(**WINDOW)
    analysis, _ = utils.compute_optimal(exp, p.model, state, p.verif_ic, p.psobs_traj, p.grid_interp, LOG)
    saved = torch.load(utils._wc_file(exp, date), weights_only=False)
    assert saved['hours'] == HOURS and saved['steps'] == STEPS
    return analysis, saved['corrections']


def _hand_off(model, analysis, wc_state):
    """The driver's cycling step: the analysis (valid at +6 h, step 1) on to +dt_init, with the corrections."""
    return utils.advance_with_corrections(model, analysis, 1, DT_INIT // STEP_H - 1, wc_state)


def test_cycling_hand_off_carry_and_restart(tmp_path, float64):
    p = Problem(**WINDOW)
    model = p.model
    base = {**copy.deepcopy(p.exp), **OPT, 'weak_constraint': WC, 'cycle': True, 'dt_init': DT_INIT,
            'path_output': str(tmp_path) + os.sep}

    # cycle 0: corrections from zero
    exp = copy.deepcopy(base)
    a0, eta0 = _cycle(exp, p.state, T0)
    assert all(float(e.norm()) > 0 for e in eta0)
    wc0 = exp['wc_state']

    # hand-off: the next background is the analysis advanced to +12 h WITH eta_1 (on the 6-12 h step)
    bg1 = _hand_off(model, a0, wc0)
    with torch.no_grad():
        expected = model.advance(a0, steps=1, use_checkpoint=False, latent_increment=eta0[0])
        plain = model.advance(a0, steps=1, use_checkpoint=False)
    torch.testing.assert_close(bg1.state, expected.state, rtol=0, atol=0)
    assert not torch.equal(bg1.state, plain.state)

    # carry: cycle 1's first guess is cycle 0's corrections 12 h on -- with learn_rate 0 it stays there
    os.makedirs(tmp_path / 'frozen')
    _, eta_fg = _cycle(copy.deepcopy(exp), bg1, T1, learn_rate=0.0, path_output=str(tmp_path / 'frozen') + os.sep)
    torch.testing.assert_close(eta_fg, torch.stack([eta0[1], eta0[2], torch.zeros_like(eta0[0])]), rtol=0, atol=0)

    # cycle 1, uninterrupted
    a1, eta1 = _cycle(exp, bg1, T1)

    # cycle 1 after a restart from cycle 0's saved files (no in-process state)
    restart = {**copy.deepcopy(base), 'date': T0, 'rpath': base['path_output'], 'ic_suffix': '48h_8it',
               'path_output': str(tmp_path / 'restarted') + os.sep}       # restarted into a new directory
    os.makedirs(tmp_path / 'restarted')
    restart['wc_state'] = utils.load_wc_state(restart, model, T0, a0, LOG)      # as the driver does
    bg1_r = _hand_off(model, a0, restart['wc_state'])
    torch.testing.assert_close(bg1_r.state, bg1.state, rtol=0, atol=0)
    a1_r, eta1_r = _cycle(restart, bg1_r, T1)
    torch.testing.assert_close(a1_r.state, a1.state, rtol=0, atol=0)
    torch.testing.assert_close(eta1_r, eta1, rtol=0, atol=0)


@pytest.mark.parametrize('variant', [{}, {'control_variables': ['z', 'sp']}, {'noisy': True},
                                     {'noisy': True, 'control_variables': ['z', 'sp']}])
def test_background_carries_the_first_guess_corrections(tmp_path, float64, variant):
    """The background pass (saved trajectory and O-B, frozen QC) is the
    trajectory the minimization starts from: with the previous cycle's
    corrections at the same valid times, and a plain advance in the first cycle."""
    variant = dict(variant)
    make = NoisyToyModel if variant.pop('noisy', False) else ToyModel
    p = Problem(model=make(), **WINDOW, **variant)
    prev = _random_corrections(p, seed=3)
    carried = torch.stack([prev[1], prev[2], torch.zeros_like(prev[0])])     # a cycle every_hours later
    exp = {**copy.deepcopy(p.exp), **OPT, 'weak_constraint': WC, 'cycle': True, 'dt_init': DT_INIT, 'max_epoch': 1,
           'psobs_frozen_qc': True, 'date': T1, 'path_output': str(tmp_path) + os.sep}

    def background(wc_state):
        q = Problem(model=make(), **WINDOW, **variant)
        utils.compute_optimal({**exp, 'wc_state': wc_state}, q.model, q.state, q.verif_ic, q.psobs_traj,
                              q.grid_interp, LOG)
        return q.psobs_traj

    def rollout(eta):
        return utils.compute_ps_observation_hx(p.model, p.state, p.verif_ic, p.psobs_traj, exp, p.grid_interp,
                                               p.interp_specs, wc_state=None if eta is None else _wc(p, eta))

    p.model._prime_noise()
    plain_hx, plain_traj, *_ = rollout(None)
    p.model._prime_noise()
    want_hx, want_traj, *_ = rollout(carried)
    got = background({**_wc(p, prev), 'date': T0, 'hours': HOURS, 'corrections': prev})
    first = background(None)
    for name in want_traj:
        for have, want in ((got, want_traj), (first, plain_traj)):
            torch.testing.assert_close(torch.as_tensor(np.stack(have['background_model_trajectory'][name])),
                                       torch.as_tensor(np.stack(want[name])), rtol=0, atol=0)
    for have, want in ((got, want_hx), (first, plain_hx)):
        torch.testing.assert_close(torch.as_tensor(have['background_hx']['model_equivalent']),
                                   torch.as_tensor(want['model_equivalent']), rtol=0, atol=0)
        torch.testing.assert_close(have['bg_used'], torch.as_tensor((want['qc_flag'].astype(np.int64) & 8) == 0))
    assert not np.array_equal(want_hx['model_equivalent'], plain_hx['model_equivalent'])


def test_restart_without_corrections_file_is_an_error(tmp_path):
    p = Problem(**WINDOW)
    exp = {**p.exp, **OPT, 'weak_constraint': WC, 'rpath': str(tmp_path) + os.sep, 'ic_suffix': '48h_8it'}
    with pytest.raises(FileNotFoundError, match='no corrections file'):
        utils.load_wc_state(exp, p.model, T0, p.state, LOG)


@pytest.mark.parametrize('weak', [True, False], ids=['weak', 'strong'])
def test_long_forecast_takes_the_corrections(monkeypatch, weak):
    """The driver's long forecast (dt_forecast, n_forecast) starts from the
    analysis at +6 h (step 1): it takes the corrections on their steps and runs
    free past the window end. Strong constraint: a plain advance."""
    p = Problem(**WINDOW)
    m = p.model
    eta = _random_corrections(p, seed=3)
    with torch.no_grad():
        analysis = m.advance(p.state, steps=1, use_checkpoint=False)
        state, expected = analysis, []
        for s in range(2, 12):                            # steps 2..11: 12 h to 66 h, the window ends at 48 h
            inc = eta[STEPS.index(s)] if weak and s in STEPS else None
            state = m.advance(state, steps=1, use_checkpoint=False, latent_increment=inc)
            if s % 2:                                     # every 12 h from the analysis: steps 3, 5, ..., 11
                expected.append(m.decode_state(state))
    saved = {}
    monkeypatch.setattr(utils, 'save_xr_trajectory', lambda model, outputs, *a, **k: saved.update(outputs))
    exp = {**p.exp, **OPT, 'date': T0, 'path_output': '', 'dt_forecast': 12, 'n_forecast': 5,
           'wc_state': _wc(p, eta) if weak else None}
    utils.make_forecasts(exp, m, p.state, analysis, 'all', LOG)
    assert saved
    for name, got in saved.items():
        want = torch.stack([d[name] for d in expected])
        torch.testing.assert_close(torch.as_tensor(got), want, rtol=0, atol=0)
