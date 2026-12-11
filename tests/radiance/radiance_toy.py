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
                hidden=(16, 8), y_scale=1.0):
    """A random two-head decoder in bundle form. `surface` are decoder input
    names (`skt`, `sp`, `lsm`, `zsfc`, ...; see obs_radiance_operator._MODEL_SURFACE). `y_scale`
    scales the output spread: the random heads are nearly flat, and a larger
    spread makes Tb respond to the state by more than sigma_o."""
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
    scales = {'skt': (285.0, 10.0), 'sp': (1.0e5, 1.2e3), 'lsm': (0.3, 0.4), 'zsfc': (4000.0, 3000.0),
              'Sat_Zenith_Angle': (25.0, 15.0), 'Scan_Angle': (0.0, 30.0), 'Sat_Azimuth_Angle': (180.0, 100.0)}
    for name in feats:
        if name in scales:
            x_mean[feats.index(name)], x_std[feats.index(name)] = scales[name]
    return {"version": version, "sensor": sensor, "nch": nch, "input_features": feats,
            "t_levels_hpa": list(t_levels), "q_levels_hpa": list(q_levels),
            "channel_sets": {"assimilate": [1, 2]},
            "K": K, "hidden": hidden, "P": P.state_dict(), "D": D.state_dict(),
            "x_mean": x_mean, "x_std": x_std,
            "y_mean": 250 + torch.rand(nch, generator=g), "y_std": y_scale * (1 + torch.rand(nch, generator=g)),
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


# ---------------------------------------------------------------------------
# toy model with surface fields, and toy obs files
# ---------------------------------------------------------------------------

def _toy_model_class():
    import sys
    import os
    here = os.path.join(os.path.dirname(__file__), '..', 'math')
    if here not in sys.path:
        sys.path.insert(0, here)
    from toy_model import FAMILIES, ToyModel

    class RadToyModel(ToyModel):
        """The math gates' toy model plus the single-level fields a decoder
        reads: skin temperature (= the 1000 hPa temperature, so it carries
        the state's gradient), a fixed land-sea mask and surface geopotential."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._lsm = torch.as_tensor(land_sea_mask(self.lats, self.lons), dtype=self.dtype)
            self._zsfc = 9.81 * 500.0 * self._lsm

        def resolve_columns(self, name):
            if name == 'skt':
                return FAMILIES['t'][:1]
            if name in ('lsm', 'geopotential_at_surface'):
                return FAMILIES['sp']   # constants; any column makes them known variables
            return super().resolve_columns(name)

        def decode_state(self, state, time_index=-1, only=None):
            want = None if only is None else set(only)
            out = super().decode_state(state, time_index, only=None if want is None else want | {'t'})
            if want is None or 'skt' in want:
                out['skt'] = out['t'][0]
            if want is None or 'lsm' in want:
                out['lsm'] = self._lsm
            if want is None or 'geopotential_at_surface' in want:
                out['geopotential_at_surface'] = self._zsfc
            return out

    return RadToyModel


def rad_toy_model(**kwargs):
    return _toy_model_class()(**kwargs)


# the toy model's levels, top -> bottom, as a decoder lists them
TOY_LEVELS = (500.0, 850.0, 1000.0)
TOY_SURFACE = ('skt', 'sp', 'lsm')


def write_obs_files(path, cycles, nch=5, n_per_cycle=16, seed=0, nsat=2):
    """One radianced-schema parquet per cycle (YYYYMMDDHH strings): obs
    spread over [-3, 3) h of the cycle, half of them over the toy ocean
    (clear or cloudy), the rest over the toy land block (bare, snow) or sea
    ice; y = 250 K plus noise (tests overwrite it from H(x_b))."""
    import os
    import pandas as pd
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    for c in cycles:
        n = n_per_cycle
        kind = np.arange(n) % 8   # 0-2 clear ocean, 3 cloudy ocean, 4-5 land, 6 snow, 7 sea ice
        lat = np.where(kind < 4, rng.uniform(-60, -10, n), rng.uniform(15, 60, n))
        lon = np.where(kind < 4, rng.uniform(20, 160, n), rng.uniform(200, 330, n))
        lat = np.where(kind == 7, rng.uniform(-75, -65, n), lat)
        water = np.where(kind < 4, 1.0, 0.0)
        water = np.where(kind == 7, 1.0, water)
        d = {
            'lat': lat, 'lon': lon, 'dt_hours': rng.uniform(-3, 3, n),
            'sat_id': (np.arange(n) % nsat).astype(np.float64),
            'land_frac': 1.0 - water, 'water_frac': water,
            'ice_frac': np.where(kind == 7, 0.9, 0.0), 'snow_frac': np.where(kind == 6, 0.8, 0.0),
            'Sat_Zenith_Angle': rng.uniform(0, 50, n), 'Scan_Angle': rng.uniform(-45, 45, n),
            'Sat_Azimuth_Angle': rng.uniform(0, 360, n),
            'clw_obs': np.where(kind == 3, 0.3, 0.01),
            'withheld': (np.arange(n) % 11 == 10),
        }
        for k in range(1, nch + 1):
            d[f'yobc_{k:02d}'] = 250.0 + rng.normal(0, 1, n)
        pd.DataFrame(d).to_parquet(os.path.join(path, f'{c}.parquet'))
