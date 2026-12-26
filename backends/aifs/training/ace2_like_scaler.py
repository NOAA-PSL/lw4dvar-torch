"""ACE2-like per-variable loss weights for AIFS T1-recipe runs (2026-11-30).

ACE2 (fme) divides each prognostic's error by its 6-h residual (tendency)
std, then applies config weights: 0.25 on the T/u/v layers above ~144 hPa
and 0.5 below; humidity 0.071 / 0.25 / 0.5 (above 144, 144-253, below);
surface pressure, surface temperature, 2-m T, 10-m wind 1; 2-m q 0.5.
Diagnostics (precipitation, fluxes) are normalized by their full-field std
(precipitation weight 0.5).

AIFS's MSE is on mean-std normalized fields, so an error e costs
(e / s_full)^2. Multiplying by (s_full / s_tend)^2 turns that into ACE2's
(e / s_tend)^2. This scaler returns, per output variable,

  w = band_or_surface_weight * (s_full / s_tend)^2   prognostic
  w = band_or_surface_weight                         diagnostic or excluded

and then rescales all weights so they sum to `total` (set to the T1 recipe's
total, so the loss and gradient magnitudes stay comparable; T1 clips
gradients by value at 32). It REPLACES T1's pressure_level
(ThicknessVariableLevelScaler) and general_variable scalers.

s_full is the normalizer's: the dataset stdev, raised to `stdev_min` (T1:
q_* 1e-5), or 1 for variables the normalizer leaves unscaled (`none`).
s_tend is from aifs_runs/tendency_stats_6h_t1_37lev.yaml
(compute_tendency_stats_t1.py).
"""

import logging
import math
import re

import torch
import yaml

from anemoi.training.losses.scalers.base_scaler import BaseScaler
from anemoi.training.utils.enums import TensorDim

LOGGER = logging.getLogger(__name__)
PL = re.compile(r"^([a-z][a-z0-9]*)_(\d+)$")  # [a-z0-9]: o3_<p> (2026-12-13; was [a-z]+, o3 fell through to surface)


def band_weight(bands, p):
  """bands: [[p_max, w], ...] ascending; weight of the first band with p < p_max."""
  for p_max, w in bands:
    if p < float(p_max):
      return float(w)
  return float(bands[-1][1])


def ace2_like_weights(names, prognostic, stats, level_bands, surface, unscaled=(),
                      tendency_exclude=(), stdev_min=None, total=None):
  """Weights (list, in `names` order) and a per-variable log dict."""
  stdev_min = stdev_min or {}
  out, info = [], {}
  for name in names:
    m = PL.match(name)
    if m and m.group(1) not in surface:
      ref, p = m.group(1), float(m.group(2))
      base = band_weight(level_bands.get(ref, level_bands["default"]), p)
    else:
      ref = name
      base = float(surface.get(name, surface.get("default", 1.0)))
    tend = 1.0
    if name in prognostic and name not in tendency_exclude and ref not in tendency_exclude:
      s = stats[name]
      s_full = 1.0 if (name in unscaled or ref in unscaled) else max(s["stdev"], float(stdev_min.get(ref, 0.0)))
      tend = (s_full / s["tendency_stdev"]) ** 2
    out.append(base * tend)
    info[name] = (base, tend)
  if total is not None:
    k = float(total) / math.fsum(out)
    out = [w * k for w in out]
  return out, info


class Ace2LikeScaler(BaseScaler):
  scale_dims: TensorDim = TensorDim.VARIABLE

  def __init__(self, data_indices, path, level_bands, surface, unscaled=(), tendency_exclude=(),
               stdev_min=None, total=None, norm=None, **kwargs):
    super().__init__(norm=norm)
    del kwargs
    self.data_indices = data_indices
    with open(path) as f:
      self.stats = yaml.safe_load(f)["variables"]
    self.cfg = dict(level_bands={k: [list(b) for b in v] for k, v in dict(level_bands).items()},
                    surface=dict(surface), unscaled=list(unscaled), tendency_exclude=list(tendency_exclude),
                    stdev_min=dict(stdev_min or {}), total=total)

  def get_scaling_values(self, **_kwargs):
    n2i = self.data_indices.model.output.name_to_index
    prognostic = {int(i) for i in self.data_indices.model.output.prognostic}
    names = list(n2i)
    progn = {n for n in names if n2i[n] in prognostic}
    w, info = ace2_like_weights(names, progn, self.stats, **self.cfg)
    out = torch.ones((len(self.data_indices.model.output.full),), dtype=torch.float32)
    for n, v in zip(names, w):
      out[n2i[n]] = v
    LOGGER.info("Ace2LikeScaler (sum %.4g): %s", float(sum(w)),
                ", ".join(f"{n}={v:.3g}" for n, v in zip(names, w)))
    return out
