"""Online radiance bias correction for the long window (`observations.<sensor>.varbc`,
docs/radiances.md).

The observation the cost sees is y - b, with b a linear model per satellite,
scene and channel,

    b(ob) = sum_k beta[group, channel, k] * p_k(ob),

whose predictors p_k come from the observation file and from the background
(layer thicknesses: the air mass). beta is constant over the window and is
estimated together with the state:

- **In the window.** Each epoch's cost uses the current beta and stores, per
  obs slot, the least-squares normal equations of y - H(x) on the predictors
  (weights 1 / sigma^2, times the Huber weight; the same obs the cost uses).
  Between epochs beta is re-solved from them, so it needs no learning rate. It
  lags the trajectory by one epoch. The solve ignores inter-channel
  correlations (`corr_r`), so with those it is a consistent estimate, not the
  exact minimizer of the cost.
- **Across cycles.** Overlapping windows read each ob window / dt_init times.
  The normal equations are therefore scaled by dt_init / window, so an ob
  counts once over the windows that see it. They are carried as an information
  matrix and vector that fade with `timescale_days`.
- **Model drift.** With `lead_term`, a slope in window lead time is fitted with
  beta and dropped (never subtracted): error that grows with lead is the
  model's, not the instrument's.
- **Anchors.** `anchor_channels` are never corrected.
- **Held-out sensors.** A `monitor_only` sensor is not in the cost, so its beta
  is fitted once per cycle, after the minimization, to y - H(x_a)
  (`fit_held_out`). It is applied from the next cycle on and never acts on
  the analysis, which stays independent of the sensor.

A broad, steady model bias looks the same as an obs bias. Only the anchors and
the other observations can tell the two apart.

A decoder trained on raw brightness temperatures needs this correction, and its
bundle says so (`target: raw`): `varbc` is then on unless the config says
`varbc: False` (`settings`).
"""

import math
import os
from datetime import datetime, timedelta

import torch

# Air-mass predictors: thickness of a layer of the background, (z - mean) / std.
# name: (bottom hPa, top hPa, mean m, std m), the four layers the IFS uses; mean
# and std from ERA5 at ATMS obs in January, April, July and October 2016.
THICKNESS = {
    'thick_1000_300': (1000.0, 300.0, 9192.0, 411.0),
    'thick_200_50': (200.0, 50.0, 8536.0, 359.0),
    'thick_50_5': (50.0, 5.0, 15060.0, 589.0),
    'thick_10_1': (10.0, 1.0, 16632.0, 735.0),
}
OBS_PREDICTORS = ('1', 'scan', 'scan2', 'scan3', 'clw', 'si')
R_OVER_G = 287.05 / 9.80665
TARGETS = ('obsbc', 'raw')   # what a decoder was trained on: y_o - BC (GSI's correction), or y_o
KEYS = ('anchor_channels', 'channels', 'predictors', 'by_scene', 'timescale_days', 'ridge_obs', 'lead_term', 'init')
N_SCENES = 5                 # radiance_obs.SCENES
OCEAN_SCENES = (0, 4)
_DATE_FMT = '%Y-%m-%dT%H'


def bundle_target(path):
    """What the decoder in bundle `path` was trained on; bundles without the
    entry are GSI-corrected ones."""
    target = str(torch.load(path, map_location='cpu', weights_only=True).get('target', 'obsbc'))
    if target not in TARGETS:
        raise ValueError(f"bundle {path}: target {target!r}, expected one of {TARGETS}")
    return target


def settings(exp, sensor):
    """The sensor's `varbc` block, None if it is off. Not set in the config:
    on, with the defaults, for a sensor that is assimilated through a decoder
    trained on raw brightness temperatures; off otherwise."""
    block = exp.get(f'{sensor}_varbc')
    if block is None:
        on = not exp.get(f'{sensor}_monitor_only', False) and bundle_target(exp[f'{sensor}_bundle']) == 'raw'
        return {} if on else None
    if block is False:
        return None
    return {} if block is True else dict(block)


def default_predictors(sensor, nch, t_levels):
    """Offset, scan angle and air mass (the layers whose bottom and top are
    among the decoder's temperature levels `t_levels`); for ATMS also cloud
    and scattering."""
    layers = [p for p, layer in THICKNESS.items() if set(layer[:2]) <= set(t_levels)]
    return ['1', 'scan', 'scan2', 'scan3'] + layers + (['clw', 'si'] if sensor == 'atms' and nch >= 17 else [])


def layer_thickness(t, t_levels, q, q_levels, bottom, top):
    """Thickness (m) of the layer between pressure levels `bottom` and `top`
    (hPa) from T (K, levels x obs, top -> bottom) and q (kg/kg, on its own
    levels; 0 where it has none), with Tv linear in ln p between levels."""
    tv = t.clone()
    for k, p in enumerate(q_levels):
        if p in t_levels:
            tv[t_levels.index(p)] *= 1.0 + 0.608 * q[k]
    i, j = t_levels.index(top), t_levels.index(bottom)
    dlnp = torch.log(torch.as_tensor(t_levels[i:j + 1], dtype=t.dtype, device=t.device)).diff()
    return R_OVER_G * (0.5 * (tv[i:j] + tv[i + 1:j + 1]) * dlnp[:, None]).sum(0)


class RadianceBias:
    """One sensor's bias coefficients over one window (`traj['varbc']`)."""

    def __init__(self, traj, cfg, n_sat, clw, lead_hours, window_hours, overlap, dt_init):
        """`clw` (n_obs, capacity): the obs' own cloud liquid water;
        `lead_hours`: hours from the window start per obs slot; `overlap`: how
        many windows read each ob; `dt_init`: hours between cycles."""
        sensor = traj['sensor']
        cfg = dict(cfg or {})
        unknown = set(cfg) - set(KEYS)
        if unknown:
            raise ValueError(f"observations.{sensor}.varbc has unknown keys {sorted(unknown)}")
        self.held_out = bool(traj['monitor_only'])   # fitted after the analysis, not by the cost
        self.sensor, self.op = sensor, traj['op']
        self.predictors = list(cfg.get('predictors', default_predictors(sensor, traj['y'].shape[-1],
                                                                         traj['op'].t_levels_hpa)))
        known_predictors = OBS_PREDICTORS + tuple(THICKNESS)
        bad = [p for p in self.predictors if p not in known_predictors]
        if bad or len(set(self.predictors)) != len(self.predictors) or not self.predictors:
            raise ValueError(f"observations.{sensor}.varbc.predictors must be distinct names from {known_predictors}, "
                             f"got {self.predictors}")
        # background thicknesses: filled slot by slot by `set_background`
        self.thickness = [p for p in self.predictors if p in THICKNESS]
        absent = [p for p in self.thickness if not set(THICKNESS[p][:2]) <= set(traj['op'].t_levels_hpa)]
        if absent:
            raise ValueError(f"observations.{sensor}.varbc.predictors {absent}: the decoder's temperature levels "
                             f"do not include the layer's bottom and top")
        known = traj['assimilate_channels'] + traj['monitor_channels'] + traj['emis_channels']
        anchors = list(cfg.get('anchor_channels', []) or [])
        channels = cfg.get('channels')
        if channels is None:
            channels = [c for c in traj['assimilate_channels'] + traj['monitor_channels'] if c not in anchors]
        channels = sorted(channels)
        missing = [c for c in anchors + channels if c not in known]
        if missing:
            raise ValueError(f"observations.{sensor}.varbc: channels {missing} are not read "
                             f"(assimilated, monitored or window channels: {sorted(known)})")
        if set(anchors) & set(channels):
            raise ValueError(f"observations.{sensor}.varbc: channels {sorted(set(anchors) & set(channels))} "
                             f"are both anchors and corrected")
        if not channels:
            raise ValueError(f"observations.{sensor}.varbc corrects no channel")
        self.channels, self.anchors = channels, sorted(anchors)
        self.by_scene = bool(cfg.get('by_scene', True))
        self.timescale_days = float(cfg.get('timescale_days', 20.0))
        self.ridge_obs = float(cfg.get('ridge_obs', 1000.0))
        if self.timescale_days <= 0 or self.ridge_obs <= 0:
            raise ValueError(f"observations.{sensor}.varbc: timescale_days and ridge_obs must be > 0")
        self.lead_term = bool(cfg.get('lead_term', False))
        self.init = cfg.get('init')
        self.weight = 1.0 / max(float(overlap), 1.0)
        self.fade = math.exp(-float(dt_init) / 24.0 / self.timescale_days)

        device = traj['y'].device
        f64 = dict(dtype=torch.float64, device=device)
        self.idx = torch.as_tensor([c - 1 for c in channels], device=device)
        self.nch = traj['y'].shape[-1]
        n_obs = traj['y'].shape[0]
        scene = traj['scene'].long()
        sat = traj['sat_id_file']   # not obs_sat_id: `sat_alias` would give an aliased satellite its twin's bias
        if int(sat.max()) >= n_sat:
            raise ValueError(f"{sensor} varbc: satellite index {int(sat.max())}, expected < {n_sat}")
        # group per ob, -1: padding or a mixed scene
        self.n_groups = n_sat * (N_SCENES if self.by_scene else 1)
        group = sat * N_SCENES + scene if self.by_scene else sat
        self.group = torch.where(traj['valid'] & (scene >= 0), group, torch.full_like(group, -1))
        s = traj['obs_Scan_Angle'].double() / 60.0
        ocean = torch.isin(scene, torch.as_tensor(OCEAN_SCENES, device=device))
        clw = torch.nan_to_num(clw.double(), nan=0.0)
        # over ocean only (no retrieval elsewhere); 1000 = missing
        clw = torch.where(ocean & (clw < 100.0), clw.clamp(0.0, 3.0), torch.zeros_like(clw))
        # scattering index Tb(89) - Tb(165) of the obs / 10 K, ice cloud and precipitation where > 0; ocean only
        si = torch.zeros_like(s)
        if 'si' in self.predictors:
            if sensor != 'atms' or traj['y'].shape[-1] < 17:
                raise ValueError(f"observations.{sensor}.varbc: the 'si' predictor needs ATMS channels 16 and 17")
            si = torch.nan_to_num((traj['y'][..., 15] - traj['y'][..., 16]).double(), nan=0.0).clamp(0.0, 50.0) / 10.0
            si = torch.where(ocean, si, torch.zeros_like(si))
        cols = {'1': torch.ones_like(s), 'scan': s, 'scan2': s ** 2, 'scan3': s ** 3, 'clw': clw, 'si': si,
                **{p: torch.zeros_like(s) for p in self.thickness}}
        P = torch.stack([cols[p] for p in self.predictors], dim=-1)
        self.P = torch.where((self.group >= 0)[..., None], P, torch.zeros_like(P))
        self.background_set = [not self.thickness] * len(self.P)
        self.lead = torch.as_tensor(lead_hours, **f64) / float(window_hours)

        K, C, G = len(self.predictors), len(channels), self.n_groups
        self.ridge = self.ridge_obs / traj['sigma_o'].double()[self.idx] ** 2      # (C,)
        self.info = torch.zeros((G, C, K, K), **f64)                               # carried from earlier cycles
        self.vec = torch.zeros((G, C, K), **f64)
        self.beta = torch.zeros((G, C, K), **f64)
        self.beta_background = self.beta
        self.best = None                                                           # (beta, info, vec) of the best epoch
        Kn = K + int(self.lead_term)
        self._A = torch.zeros((n_obs, G, C, Kn, Kn), **f64)
        self._b = torch.zeros((n_obs, G, C, Kn), **f64)

    # -- the correction ----------------------------------------------------

    @torch.no_grad()
    def set_background(self, oind, t, q):
        """Thickness predictors of slot `oind` from T and q at the obs, on the
        decoder's levels. Set by the slot's first evaluation in a window (the
        background), then held fixed: the analysis cannot change the
        correction through its own temperature."""
        if self.background_set[oind]:
            return
        q_levels = self.op.q_levels_hpa[len(self.op.q_levels_hpa) - q.shape[0]:]   # the model may lack the top ones
        for p in self.thickness:
            bottom, top, mean, std = THICKNESS[p]
            z = layer_thickness(t.detach().double(), self.op.t_levels_hpa, q.detach().double(), q_levels, bottom, top)
            z = torch.nan_to_num((z - mean) / std, nan=0.0)   # no H(x) there either: the ob is not used
            self.P[oind, :, self.predictors.index(p)] = torch.where(self.group[oind] >= 0, z, torch.zeros_like(z))
        self.background_set[oind] = True

    def window_bias(self, beta):
        """b (n_obs, capacity, nch) with coefficients `beta`, as numpy (diagnostics)."""
        return torch.stack([self.bias(j, beta=beta) for j in range(len(self.group))]).cpu().numpy()

    def bias(self, oind, dtype=torch.float32, beta=None):
        """b (capacity, nch), K, at obs slot `oind`; 0 on uncorrected channels."""
        if not self.background_set[oind]:
            raise RuntimeError(f"{self.sensor} varbc: slot {oind} used before its thickness predictors were set")
        beta = self.beta if beta is None else beta
        g = self.group[oind]
        b = torch.einsum('nck,nk->nc', beta[g.clamp(min=0)], self.P[oind])
        b = torch.where((g >= 0)[:, None], b, torch.zeros_like(b))
        out = torch.zeros((len(g), self.nch), dtype=dtype, device=b.device)
        out[:, self.idx] = b.to(dtype)
        return out

    # -- the estimate --------------------------------------------------------

    @torch.no_grad()
    def accumulate(self, oind, innovation, used, sigma, huber_c=None):
        """Store slot `oind`'s normal equations. `innovation` (capacity, nch):
        y - H(x) - b with the current beta; `used`: the obs in the cost."""
        i = self.idx
        d = innovation.detach()[:, i].double()
        s = sigma.double()[..., i].expand_as(d)
        ok = used[:, i] & torch.isfinite(d) & (self.group[oind] >= 0)[:, None]
        d = torch.where(ok, d, torch.zeros_like(d))
        w = ok.double() / s ** 2
        if huber_c is not None:
            w = w * (huber_c / (d.abs() / s).clamp(min=huber_c))
        target = d + self.bias(oind, torch.float64)[:, i]
        P = self.P[oind]
        if self.lead_term:
            lead = torch.where(self.group[oind] >= 0, self.lead[oind], torch.zeros_like(self.lead[oind]))
            P = torch.cat([P, lead[:, None]], dim=-1)
        PP = (P[:, :, None] * P[:, None, :]).flatten(1)
        A, b = torch.zeros_like(self._A[oind]), torch.zeros_like(self._b[oind])
        for g in torch.unique(self.group[oind]).tolist():
            if g < 0:
                continue
            m = self.group[oind] == g
            A[g] = (w[m].T @ PP[m]).view(A[g].shape)
            b[g] = (w[m] * target[m]).T @ P[m]
        self._A[oind], self._b[oind] = A, b      # overwritten, so a repeated evaluation does not count twice

    def _posterior(self):
        """The carried information plus this window's (each ob at
        1 / overlap), with the lead slope eliminated."""
        A, b = self._A.sum(0), self._b.sum(0)
        if self.lead_term:
            K = len(self.predictors)
            c = A[..., K, K] + self.ridge
            r = A[..., :K, K]
            b = b[..., :K] - r * (b[..., K] / c)[..., None]
            A = A[..., :K, :K] - r[..., :, None] * r[..., None, :] / c[..., None, None]
        return self.info + self.weight * A, self.vec + self.weight * b

    def _solve(self, info, vec):
        # the ridge (towards 0, worth `ridge_obs` obs per coefficient) acts in
        # every solve but is not carried, so it does not build up
        eye = torch.eye(info.shape[-1], dtype=info.dtype, device=info.device)
        return torch.linalg.solve(info + self.ridge[None, :, None, None] * eye, vec[..., None])[..., 0]

    def update(self):
        """Re-solve beta from the last evaluated trajectory."""
        self.beta = self._solve(*self._posterior())

    def mark_best(self):
        """The epoch just evaluated is the best so far: keep the beta it used
        (for the analysis diagnostics) and the information it gives (carried)."""
        self.best = (self.beta.clone(), *self._posterior())

    @torch.no_grad()
    def fit_held_out(self, traj, analysis, sigma_at, n_iter=3):
        """The estimate of a sensor that is not in the cost, from its
        departures at the analysis (`analysis`: its `model_equivalent` and
        `screened`, numpy, all slots). beta itself stays the background's: a
        cycle's departures are never corrected with their own fit.

        A raw decoder can be off by more than the background check allows, so
        the check is made around the bias: first around the median departure
        of each group and channel, then around the last fit."""
        device = traj['y'].device
        d = traj['y'].double() - torch.as_tensor(analysis['model_equivalent'], device=device).double()
        ok = torch.as_tensor(analysis['screened'], device=device).bool() & ~traj['withheld'] & (self.group >= 0)
        ok = ok[..., None] & torch.isfinite(d)
        if traj.get('screen_ok') is not None:
            ok = ok & traj['screen_ok']
        first = torch.zeros((self.n_groups, self.nch), dtype=torch.float64, device=device)
        for g in torch.unique(self.group[self.group >= 0]).tolist():
            m = self.group == g
            dg = torch.where(ok[m], d[m], torch.full_like(d[m], float('nan')))
            first[g] = torch.nan_to_num(dg.nanmedian(dim=0).values, nan=0.0)
        for it in range(n_iter):
            for j in range(len(d)):
                sigma = sigma_at(traj, j).double()
                now = self.bias(j, torch.float64)
                centre = now if it else first[self.group[j].clamp(min=0)]
                used = ok[j] & ((d[j] - centre).abs() <= traj['bg_check'] * sigma)
                # the Huber weight in `accumulate` is about the current beta: leave it out until beta has been fitted
                self.accumulate(j, d[j] - now, used, sigma, traj['huber_c'] if it else None)
            self.update()
        self.mark_best()
        state = self.state()
        self.beta = self.beta_background
        self._A, self._b = None, None
        return state

    def finish(self):
        """After the minimization: beta is the best epoch's (the
        background's if no epoch improved on it)."""
        self.beta = self.best[0] if self.best is not None else self.beta_background
        self._A, self._b = None, None

    # -- cycling ---------------------------------------------------------------

    def layout(self):
        return {'channels': self.channels, 'predictors': self.predictors, 'n_groups': self.n_groups,
                'by_scene': self.by_scene}

    def state(self):
        """What the next cycle starts from."""
        _, info, vec = self.best if self.best is not None else (None, self.info, self.vec)
        return {**self.layout(), 'info': info.cpu(), 'vec': vec.cpu(), 'beta': self._solve(info, vec).cpu(),
                'beta_analysis': self.beta.cpu(), 'beta_background': self.beta_background.cpu()}

    def start(self, state=None):
        """Install the previous cycle's `state()`, faded by one cycle, as the
        prior; beta starts from it."""
        if state is not None:
            for k, v in self.layout().items():
                if state[k] != v:
                    raise ValueError(f"{self.sensor} varbc: the carried state has {k} {state[k]}, the config {v}")
            self.info = self.fade * state['info'].to(self.info)
            self.vec = self.fade * state['vec'].to(self.vec)
            self.beta = self._solve(self.info, self.vec)
        self.beta_background = self.beta

    def summary(self, beta=None):
        """Offset range over the groups that have obs, per channel (K)."""
        if '1' not in self.predictors:
            return 'no offset predictor'
        k = self.predictors.index('1')
        _, info, _ = self.best if self.best is not None else (None, self.info, None)
        seen = info[:, 0, k, k] > 0
        if not seen.any():
            return 'no obs yet'
        o = (self.beta if beta is None else beta)[seen][:, :, k]
        lo, hi = o.amin(0).tolist(), o.amax(0).tolist()
        return ', '.join(f'ch {c} {a:+.2f}..{b:+.2f}' for c, a, b in zip(self.channels, lo, hi))


# ---------------------------------------------------------------------------
# solver hooks (compute_optimal)
# ---------------------------------------------------------------------------

def _terms(rad_trajs):
    return [t['varbc'] for t in (rad_trajs or []) if t.get('varbc') is not None]


def state_file(exp, date):
    return (exp['path_output'] + date + '_radiance_varbc_' + exp['window_name'] + 'h' + exp['suffix']
            + '_' + str(exp['max_epoch']) + 'it.pt')


def load_state(exp, date, logger):
    """The `exp['varbc_state']` of the cycle at `date`, from its saved file, for
    a restart (the driver calls it with the restart analysis' date, before it
    moves on to the next cycle). None if no sensor uses `varbc`."""
    if not any(exp.get(f'{s}_enabled') and settings(exp, s) is not None for s in ('atms', 'amsua', 'iasi')):
        return None
    f = exp['rpath'] + date + '_radiance_varbc_' + exp['ic_suffix'] + '.pt'
    if not os.path.exists(f):
        raise FileNotFoundError(f'varbc restart: no bias state {f}')
    state = torch.load(f, map_location='cpu', weights_only=False)
    if state['date'] != date:
        raise ValueError(f"varbc restart: {f} is the state of {state['date']}, expected {date}")
    logger.info(f'varbc restart: bias state from {f}')
    return state


def start_cycle(exp, rad_trajs, logger):
    """Before the background pass: every sensor's beta starts from the previous
    cycle (`exp['varbc_state']`; on a restart the driver reads it with
    `load_state`), else from `init` (a state file of another run), else from 0."""
    terms = _terms(rad_trajs)
    if not terms:
        return
    prev, prev_date = None, None
    if exp.get('cycle', False):
        prev_date = (datetime.strptime(exp['date'], _DATE_FMT)
                     - timedelta(hours=int(exp['dt_init']))).strftime(_DATE_FMT)
        carried = exp.get('varbc_state')
        if carried and carried['date'] == prev_date:
            prev = carried
    for vb in terms:
        state = None
        if prev is not None:
            if vb.sensor not in prev['sensors']:
                raise ValueError(f"varbc: the state of {prev_date} has no {vb.sensor}")
            state, source = prev['sensors'][vb.sensor], prev_date
        elif vb.init:
            state = torch.load(vb.init, map_location='cpu', weights_only=False)['sensors'][vb.sensor]
            source = vb.init
        vb.start(state)
        logger.info(f"{vb.sensor} varbc: channels {vb.channels}, anchors {vb.anchors}, predictors {vb.predictors}"
                    f"{' per scene' if vb.by_scene else ''}, each ob counts {vb.weight:.3g} per window, "
                    + (f'beta from {source}' if state is not None else 'beta starts at 0'))


def end_epoch(rad_trajs, is_best):
    """After each epoch's cost: keep the best epoch's estimate, then re-solve."""
    for vb in _terms(rad_trajs):
        if is_best:
            vb.mark_best()
        vb.update()


def end_cycle(exp, rad_trajs, logger):
    """After the minimization: save the state and hand it to the next cycle."""
    terms = _terms(rad_trajs)
    if not terms:
        return
    for vb in terms:
        if vb.held_out:
            continue          # the state below is the carried one, until `fit_held_out`
        vb.finish()
        logger.info(f'{vb.sensor} varbc offsets (K, range over satellites and scenes): {vb.summary()}')
    exp['varbc_state'] = {'date': exp['date'], 'sensors': {vb.sensor: vb.state() for vb in terms}}
    _save_state(exp, logger)


def _save_state(exp, logger):
    f = state_file(exp, exp['date'])
    torch.save(exp['varbc_state'], f + '.tmp')
    os.replace(f + '.tmp', f)
    logger.info(f'saved the radiance bias state to {f}')


def end_diagnostics(exp, rad_trajs, rad_analysis, sigma_at, logger):
    """After the analysis departures are saved: fit the bias of the held-out
    sensors to them and add it to the saved state."""
    held_out = [(t, a) for t, a in zip(rad_trajs or [], rad_analysis or [])
                if t.get('varbc') is not None and t['varbc'].held_out]
    if not held_out:
        return
    for traj, analysis in held_out:
        vb = traj['varbc']
        exp['varbc_state']['sensors'][vb.sensor] = state = vb.fit_held_out(traj, analysis, sigma_at)
        logger.info(f'{vb.sensor} varbc offsets, held out (K, range over satellites and scenes): '
                    f"{vb.summary(state['beta'].to(vb.beta))}")
    _save_state(exp, logger)
