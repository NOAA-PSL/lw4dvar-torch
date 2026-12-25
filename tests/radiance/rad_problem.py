"""A one-window toy problem with radiances: tests/math/problem.py's ps-obs
problem on the toy model with surface fields (radiance_toy.rad_toy_model),
plus one radiance sensor read by the solver's own reader
(radiance_obs.get_radobs) from synthetic obs files, with a synthetic
decoder bundle. The obs values are replaced by the background's H(x) plus
noise, so innovations are O(sigma_o).

Float64 throughout the cost (the operator is cast to float64 after
loading), so finite differences are meaningful.
"""

import copy
import logging
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'math'))

import long_window_4dvar_utils as utils  # noqa: E402
import radiance_obs  # noqa: E402
from problem import Problem  # noqa: E402
from radiance_toy import TOY_LEVELS, TOY_SURFACE, make_bundle, rad_toy_model, write_obs_files  # noqa: E402

LOGGER = logging.getLogger('rad_problem')
DATE = '2015-01-01T00'
CYCLES = ['2014123118', '2015010100', '2015010106', '2015010112', '2015010118', '2015010200', '2015010206']
NCH = 5
# assimilated 3-5, window (emissivity) channels 1-2, as ATMS's sounding / window split
SENSOR = {
    'assimilate_channels': [3, 4, 5], 'monitor_channels': [], 'emis_channels': [1, 2],
    'scenes': ['ocean_clear', 'ocean_cloudy', 'land', 'snow', 'seaice'],
    'bg_check': 1.0e6,   # no QC rejections, so the cost is smooth for finite differences
}


def make_files(tmp_path, sensor='atms', seed=0, **bundle_kw):
    obs_dir = os.path.join(str(tmp_path), 'obs')
    write_obs_files(obs_dir, CYCLES, nch=NCH, seed=seed)
    bundle = os.path.join(str(tmp_path), f'{sensor}_bundle.pt')
    kw = dict(sensor=sensor, nch=NCH, t_levels=TOY_LEVELS, q_levels=TOY_LEVELS, surface=TOY_SURFACE, y_scale=1.0)
    kw.update(bundle_kw)
    torch.save(make_bundle(**kw), bundle)
    return obs_dir, bundle


def flat_exp(obs_dir, bundle, sensor='atms', **sensor_cfg):
    """`<sensor>_*` keys as _resolve_observations_config makes them."""
    exp = {}
    block = {'enabled': True, 'path': obs_dir, 'bundle': bundle, **copy.deepcopy(SENSOR), **sensor_cfg}
    radiance_obs.resolve_config(exp, {sensor: {k: v for k, v in block.items() if v is not None}})
    return exp


class RadProblem(Problem):
    def __init__(self, tmp_path, sensor='atms', seed=0, noise=1.0, truth_shift=0.0, bundle_kw=None, **sensor_cfg):
        obs_dir, bundle = make_files(tmp_path, sensor=sensor, seed=seed, **(bundle_kw or {}))
        exp = flat_exp(obs_dir, bundle, sensor=sensor, **sensor_cfg)
        exp['date'] = DATE
        radiance_obs._OPERATORS.clear()   # a fresh float64 operator per problem
        super().__init__(model=rad_toy_model(), seed=seed, **exp)
        # ps obs errors x100, so the radiance term dominates the cost and its
        # gradient (the gates' error is relative to the whole gradient)
        real = self.psobs_traj['oberr'] < 1e9
        for key in ('oberr', 'oberr_qc'):
            self.psobs_traj[key] = torch.where(real, 100.0 * self.psobs_traj[key], self.psobs_traj[key])
        self.rad_trajs = radiance_obs.get_radobs(self.exp, self.model, LOGGER, self.grid_interp, self.psobs_traj)
        self.traj = self.rad_trajs[0]
        self.traj['op'].double()
        self._set_obs(noise, seed, truth_shift)

    def _set_obs(self, noise, seed, truth_shift):
        """Radiance obs = H(truth) + noise, truth the background state moved
        `truth_shift` of the way to another toy state (0: the background)."""
        t = self.traj
        g = torch.Generator().manual_seed(seed + 11)
        truth = self.state
        if truth_shift:
            other = self.model.initial_state(seed=seed + 2)
            truth = self.model.wrap_state(self.state.state + truth_shift * (other.state - self.state.state),
                                          self.state.date)
        with torch.no_grad():
            _, _, _, rad = utils.compute_ps_observation_hx(
                self.model, truth, self.verif_ic, self.psobs_traj, self.exp, self.grid_interp,
                self.interp_specs, rad_trajs=self.rad_trajs)
        hb = torch.as_tensor(rad[0]['model_equivalent'], dtype=torch.float32)
        y = hb + noise * t['sigma_o'] * torch.randn(hb.shape, generator=g)
        t['y'] = torch.where(t['valid'][..., None], y, torch.zeros_like(y))
        # re-derive what was set from the file's y
        if t['oberr_model'] != 'none':
            t['clw_obs_tb'] = radiance_obs.clw_from_tb(t['y'][..., 0], t['y'][..., 1], t['obs_Sat_Zenith_Angle'])
            t['sigma_set'] = [False] * len(t['sigma_set'])
            with torch.no_grad():   # the background evaluation fixes sigma, as compute_optimal's does
                utils.compute_ps_observation_hx(
                    self.model, self.state, self.verif_ic, self.psobs_traj, self.exp, self.grid_interp,
                    self.interp_specs, rad_trajs=self.rad_trajs)

    def zeta0(self, scale=0.0, seed=5):
        z = radiance_obs.init_zeta(self.traj, 'cpu', dtype=torch.float64)
        if z is None:
            return None
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            z += scale * torch.randn(z.shape, generator=g, dtype=torch.float64)
        return z.detach()

    def cost(self, increment, zeta=None):
        self.traj['zeta'] = zeta
        J, *_ = utils.compute_loss_4dvar(
            self.model, increment, 1.0, self.state, self.verif_ic, self.psobs_traj, 1, self.exp,
            self.grid_interp, -1, self.interp_specs, self.keep_mask, self.ref_state1, self.jc_ref,
            self.jcz_ref, raobs_traj=self.raobs_traj, rad_trajs=self.rad_trajs)
        return J

    def cost_and_grads(self, increment, zeta=None):
        x = increment.detach().clone().requires_grad_(True)
        zz = None if zeta is None else zeta.detach().clone().requires_grad_(True)
        J = self.cost(x, zz)
        grads = torch.autograd.grad(J, [x] if zz is None else [x, zz])
        return J.detach(), grads[0], (grads[1] if zz is not None else None)

    def cost_and_grad(self, increment):
        J, g, _ = self.cost_and_grads(increment)
        return J, g
