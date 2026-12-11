"""Synthetic pieces for the radiance tests, built at test time (no decoder
files, CPU only): a random two-head decoder bundle in the "twohead/2" layout
radianced exports, and the toy forecast model with the surface fields such a
decoder reads.

The bundle is random weights, not a trained decoder: the tests check the
plumbing and the math (forward against a written-out reference, gradients
against finite differences), not radiances.
"""

import numpy as np
import torch

from obs_radiance_operator import _MLP, BUNDLE_VERSION

OBS = ["land_frac", "water_frac", "ice_frac", "snow_frac", "Sat_Zenith_Angle", "Scan_Angle", "Sat_Azimuth_Angle",
       "Obs_Time", "sat_id"]


def make_bundle(seed=0, sensor='test', nch=5, K=2, nsat=2, t_levels=(100.0, 500.0, 1000.0),
                q_levels=(100.0, 500.0, 1000.0), surface=('skt', 'sp'), clw=True, version=BUNDLE_VERSION,
                hidden=(16, 8)):
    """A random two-head decoder in bundle form. `surface` are decoder input
    names (`skt`, `sp`, `lsm`, `zsfc`, ...; see obs_radiance_operator._MODEL_SURFACE)."""
    g = torch.Generator().manual_seed(seed)
    feats = ([f"tmp-{k}" for k in range(len(t_levels))] + [f"above-{k}" for k in range(len(t_levels))]
             + [f"spfh-{k}" for k in range(len(q_levels))] + list(surface) + OBS
             + [f"sat-{k}" for k in range(nsat)])
    if clw:
        feats.append("clw_obs")
    n_in, hidden = len(feats), list(hidden)
    P, D = _MLP(n_in, nch + K, hidden), _MLP(n_in + nch, nch, hidden)
    for m in (P, D):
        for name, p in m.state_dict().items():
            if name.endswith("running_var"):
                p.copy_(0.5 + torch.rand(p.shape, generator=g))
            elif name.endswith("num_batches_tracked"):
                continue
            else:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
    x_mean = torch.randn(n_in, generator=g)
    x_std = 0.5 + torch.rand(n_in, generator=g)
    # physical scales, so a toy-model state lands in the decoder's normalized range
    for k in range(len(t_levels)):
        x_mean[feats.index(f"tmp-{k}")], x_std[feats.index(f"tmp-{k}")] = 270.0, 15.0
    for k in range(len(q_levels)):
        x_mean[feats.index(f"spfh-{k}")], x_std[feats.index(f"spfh-{k}")] = 1e-3 * (k + 1), 2e-3
    scales = {'skt': (285.0, 10.0), 'sp': (1.0e5, 1.2e3), 'lsm': (0.3, 0.4), 'zsfc': (4000.0, 3000.0)}
    for name in surface:
        if name in scales:
            x_mean[feats.index(name)], x_std[feats.index(name)] = scales[name]
    return {"version": version, "sensor": sensor, "nch": nch, "input_features": feats,
            "t_levels_hpa": list(t_levels), "q_levels_hpa": list(q_levels),
            "channel_sets": {"assimilate": [1, 2]},
            "K": K, "hidden": hidden, "P": P.state_dict(), "D": D.state_dict(),
            "x_mean": x_mean, "x_std": x_std,
            "y_mean": 250 + torch.rand(nch, generator=g), "y_std": 1 + torch.rand(nch, generator=g),
            "e_mu": 0.6 + 0.1 * torch.rand(nch, generator=g), "e_sd": 0.05 + 0.05 * torch.rand(nch, generator=g),
            "U": torch.randn(nch, K, generator=g), "sigma_o": 0.2 + torch.rand(nch, generator=g)}


def reference(b, x, z=None):
    """The two-head model written out with plain tensor ops, from the bundle
    dict alone (float64): (Tb, log sigma_k)."""
    from obs_radiance_operator import LOGS_RANGE

    def mlp(sd, h, nlayers):
        for i in range(nlayers):
            j = 3 * i
            h = h @ sd[f"layers.{j}.weight"].double().T + sd[f"layers.{j}.bias"].double()
            mu, var = sd[f"layers.{j + 1}.running_mean"].double(), sd[f"layers.{j + 1}.running_var"].double()
            h = (h - mu) / torch.sqrt(var + 1e-5) * sd[f"layers.{j + 1}.weight"].double() + sd[f"layers.{j + 1}.bias"].double()
            h = h * torch.sigmoid(h)
        j = 3 * nlayers
        return h @ sd[f"layers.{j}.weight"].double().T + sd[f"layers.{j}.bias"].double()
    f = b["input_features"]
    nch = b["nch"]
    if "clw_obs" in f:
        x = x.clone()
        x[:, f.index("clw_obs")] = x[:, f.index("clw_obs")].clamp(0, 3)
    xn = (x - b["x_mean"].double()) / b["x_std"].double()
    o = mlp(b["P"], xn, len(b["hidden"]))
    e_hat = o[:, :nch] * b["e_sd"].double() + b["e_mu"].double()
    e = e_hat if z is None else e_hat + z @ b["U"].double().T
    tb = mlp(b["D"], torch.cat([xn, (e - b["e_mu"].double()) / b["e_sd"].double()], 1), len(b["hidden"]))
    return tb * b["y_std"].double() + b["y_mean"].double(), o[:, nch:].clamp(*LOGS_RANGE)


def operator_inputs(n=6, seed=1, t_levels=3, q_levels=3, nsat=2, clw=True):
    g = torch.Generator().manual_seed(seed)
    fields = {"t": 220 + 60 * torch.rand(t_levels, n, generator=g, dtype=torch.float64),
              "q": 1e-3 * torch.rand(q_levels, n, generator=g, dtype=torch.float64),
              "sp": torch.full((n,), 101000.0, dtype=torch.float64),
              "skt": 280 + torch.rand(n, generator=g, dtype=torch.float64)}
    obs = {k: torch.rand(n, generator=g) for k in OBS if k not in ("Obs_Time", "sat_id")}
    obs["sat_id"] = torch.tensor([k % nsat for k in range(n)], dtype=torch.float64)
    if clw:
        obs["clw_obs"] = 0.5 * torch.rand(n, generator=g)
    return fields, obs


def land_sea_mask(lats, lons):
    """A fixed toy land-sea mask: one block of land (lsm 1) east of 180E,
    north of the equator, ocean (lsm 0) elsewhere."""
    lats, lons = np.asarray(lats), np.asarray(lons)
    return ((lons >= 180.0) & (lats > 0.0)).astype(np.float64)
