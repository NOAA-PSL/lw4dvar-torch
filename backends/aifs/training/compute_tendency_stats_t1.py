"""6-h tendency statistics of T1's 37-level training dataset (2026-11-29).

Same method and YAML layout as aifs-single-mse-2.0-1deg/scripts/training/
compute_tendency_stats.py (exp3's FileTendencyScaler input), but the dataset
is opened from the `dataloader.dataset` spec of a T1 training.yaml, so the
join/select is exactly T1's. Samples N_PAIRS (t, t+6h) pairs evenly over
the training period (1979-2021) and writes per variable:
  stdev           the joined dataset's full-field stdev (the normalizer's)
  tendency_stdev  stdev of x(t+6h) - x(t) over all grid points and pairs
  tendency_mean
Grid points are equally weighted (O96 is close to equal-area), as anemoi does.
Usage (anemoi-rocm env): python compute_tendency_stats_t1.py TRAINING_YAML OUT.yaml [--n_pairs 1500]
"""
import argparse
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument('training_yaml'); ap.add_argument('out')
ap.add_argument('--n_pairs', type=int, default=1500)
ap.add_argument('--start', default=1979); ap.add_argument('--end', default=2021)
a = ap.parse_args()

from anemoi.datasets import open_dataset
spec = yaml.safe_load(open(a.training_yaml))['dataloader']['dataset']
ds = open_dataset(spec, start=a.start, end=a.end)
names = list(ds.variables)
print(len(names), 'variables,', len(ds), 'dates', ds.dates[0], ds.dates[-1], flush=True)
idx = np.linspace(0, len(ds) - 2, a.n_pairs).astype(int)
s1 = np.zeros(len(names)); s2 = np.zeros(len(names)); n = 0
for k, i in enumerate(idx):
  d = (np.asarray(ds[i + 1], np.float64) - np.asarray(ds[i], np.float64))[:, 0, :]
  s1 += d.sum(1); s2 += (d ** 2).sum(1); n += d.shape[1]
  if k % 100 == 0:
    print(k, ds.dates[i], flush=True)
mean = s1 / n
std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
full = ds.statistics['stdev']
out = {'description': f'6h tendency statistics of the T1 37-level training dataset ({a.training_yaml}), '
                      f'{a.n_pairs} evenly spaced pairs, {a.start}-{a.end}',
       'variables': {v: {'stdev': float(full[j]), 'tendency_stdev': float(std[j]),
                         'tendency_mean': float(mean[j])} for j, v in enumerate(names)}}
with open(a.out, 'w') as f:
  yaml.safe_dump(out, f, sort_keys=True)
print('wrote', a.out)
for v in ['sp', 'msl', '2t', 'z_50', 'z_500', 't_50', 't_250', 't_850', 'u_50', 'u_250', 'v_500', 'q_850']:
  if v in out['variables']:
    s = out['variables'][v]; print(f"{v:6s} s_full {s['stdev']:10.4g} s_tend {s['tendency_stdev']:10.4g} ratio {s['tendency_stdev']/s['stdev']:.4f}")
