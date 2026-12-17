"""Scores of a cycled DA run: the reference numbers that science PRs report
against the T1-TEND2Z golden baseline (docs/golden_t1tend2z.md).

For every cycle in RUNDIR (files <date>_*_<suffix>):
  * the analysis (<date>_optimal_inputs_<suffix>.nc, valid at its
    `valid_date` attribute) against ERA5: area-weighted bias and mean square
    error of z500 (m), t850, t250, t50 (K), q850 (g/kg), u250, v250 (m/s)
    and sp (hPa), by region (NH 20-90N, TR 20S-20N, SH 20-90S, GL).
    Points where the level is below the ERA5 surface (sp < p) are excluded.
    The analysis is mapped to the ERA5 O96 points by nearest neighbour
    (exact for AIFS O96).
  * the fit to the observations at the analysis time (the obs slot with
    lead time dt_verif, 6 h): mean and rms O-B (the 6-h forecast from the
    previous cycle's analysis) and O-A of the used surface-pressure obs, and
    of the used radiosonde obs per variable and level when the run
    assimilated them.

The period scores are the mean bias and the square root of the mean square
error over cycles (obs: over all used obs of all cycles).

usage: python diagnostics/score_cycling.py RUNDIR OUT.json [--suffix 120h_50it]
           [--era5 ZARR] [--era5-sfc ZARR]
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from forecast_model import area_weights_from_lats  # noqa: E402

ERA5 = '/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr'
ERA5_SFC = '/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/aifs-single-mse-2.0-1deg/data/training/era5-o96-1979-2023-6h-v8.zarr'
G = 9.80665
# (name, analysis variable, level or None, ERA5 variable, scale to the reported unit)
FIELDS = [('z500', 'z', 500, 'z_500', 1 / G), ('t850', 't', 850, 't_850', 1.0), ('t250', 't', 250, 't_250', 1.0),
          ('t50', 't', 50, 't_50', 1.0), ('q850', 'q', 850, 'q_850', 1e3), ('u250', 'u', 250, 'u_250', 1.0),
          ('v250', 'v', 250, 'v_250', 1.0), ('sp', 'sp', None, 'sp', 0.01)]
REGIONS = ('NH', 'TR', 'SH', 'GL')


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


class Era5:
    def __init__(self, path, sfc_path):
        import zarr
        from scipy.spatial import cKDTree
        self.pl, self.sfc = zarr.open(path, mode='r'), zarr.open(sfc_path, mode='r')
        self.pl_names, self.sfc_names = list(self.pl.attrs['variables']), list(self.sfc.attrs['variables'])
        self.pl_dates, self.sfc_dates = [np.asarray(z['dates'][:]).astype('datetime64[s]') for z in (self.pl, self.sfc)]
        self.lat = np.asarray(self.pl['latitudes'][:])
        self.lon = np.asarray(self.pl['longitudes'][:]) % 360
        _, self.sfc_perm = cKDTree(_xyz(np.asarray(self.sfc['latitudes'][:]),
                                        np.asarray(self.sfc['longitudes'][:]) % 360)).query(_xyz(self.lat, self.lon))
        w = area_weights_from_lats(self.lat)
        self.w = w / w.sum()
        self.masks = {'NH': self.lat >= 20, 'TR': np.abs(self.lat) < 20, 'SH': self.lat <= -20,
                      'GL': np.ones_like(self.lat, bool)}

    def fields(self, valid):
        k = np.where(self.pl_dates == valid)[0]
        ks = np.where(self.sfc_dates == valid)[0]
        if not len(k) or not len(ks):
            raise KeyError(f'{valid} not in the ERA5 zarrs')
        x = self.pl['data'][int(k[0]), :, 0, :]
        s = self.sfc['data'][int(ks[0]), :, 0, :][:, self.sfc_perm]
        out = {}
        for name, _, _, ev, scale in FIELDS:
            out[name] = (s[self.sfc_names.index(ev)] if ev == 'sp' else x[self.pl_names.index(ev)]) * scale
        return out


def score_analysis(era5, path, mapper_cache):
    with xr.open_dataset(path) as ds:
        if 'mapper' not in mapper_cache:
            from scipy.spatial import cKDTree
            dist, perm = cKDTree(_xyz(ds.latitude.values, ds.longitude.values % 360)).query(_xyz(era5.lat, era5.lon))
            if dist.max() > 1e-6:
                raise ValueError('the analysis grid does not contain the ERA5 O96 points (only AIFS O96 is supported)')
            mapper_cache['mapper'] = perm
        perm = mapper_cache['mapper']
        valid = np.datetime64(datetime.fromisoformat(ds.attrs['valid_date']))
        ana = {}
        for name, var, level, _, scale in FIELDS:
            da = ds[var] if level is None else ds[var].sel({ds[var].dims[0]: level})
            ana[name] = da.values.astype(np.float64)[perm] * scale
    truth = era5.fields(valid)
    sp = truth['sp']
    out = {}
    for name, _, level, _, _ in FIELDS:
        e = ana[name] - truth[name]
        above = np.ones_like(sp, bool) if level is None else sp >= level
        out[name] = {}
        for r in REGIONS:
            ww = era5.w * era5.masks[r] * above
            out[name][r] = [float((e * ww).sum() / ww.sum()), float((e ** 2 * ww).sum() / ww.sum())]
    return str(valid), out


def _lead_slot(ds, lead):
    k = np.where(ds['lead_time_hours'].values == lead)[0]
    return int(k[0]) if len(k) else None


def obs_fit(stem, lead):
    """Sums (n, sum, sum of squares) of O-B and O-A of the used obs at the obs slot `lead` hours into the window."""
    out = {}
    with xr.open_dataset(stem % 'observation_diagnostics' + '.nc') as ds:
        j = _lead_slot(ds, lead)
        ob = ds['surface_pressure_observation'].values[j].astype(np.float64)
        out['ps'] = {}
        for kind, used in (('background', 'surface_pressure_used'), ('analysis', 'surface_pressure_analysis_used')):
            u = ds[used].values[j].astype(bool)
            d = (ob - ds[f'surface_pressure_{kind}'].values[j].astype(np.float64))[u]
            out['ps'][kind] = [int(d.size), float(d.sum()), float((d ** 2).sum())]
    rpath = stem % 'raobs_diagnostics' + '.nc'
    if os.path.exists(rpath):
        with xr.open_dataset(rpath) as ds:
            j = _lead_slot(ds, lead)
            for base in sorted({v[:-len('_omb')] for v in ds.data_vars if v.endswith('_omb')}):
                levels = ds[f'level_{base}'].values
                out[f'raobs_{base}'] = {'levels': [float(p) for p in levels]}
                for kind, used, dep in (('background', f'{base}_used', f'{base}_omb'),
                                        ('analysis', f'{base}_analysis_used', f'{base}_oma')):
                    u = ds[used].values[j].astype(bool)
                    d = ds[dep].values[j].astype(np.float64)
                    out[f'raobs_{base}'][kind] = [[int(u[i].sum()), float(d[i][u[i]].sum()), float((d[i][u[i]] ** 2).sum())]
                                                  for i in range(len(levels))]
    return out


def _accumulate(total, cyc):
    for key, val in cyc.items():
        if key == 'levels':
            total.setdefault(key, val)
        elif isinstance(val, dict):
            _accumulate(total.setdefault(key, {}), val)
        elif val and isinstance(val[0], list):
            t = total.setdefault(key, [[0, 0.0, 0.0] for _ in val])
            for a, b in zip(t, val):
                for i in range(3):
                    a[i] += b[i]
        else:
            t = total.setdefault(key, [0, 0.0, 0.0])
            for i in range(3):
                t[i] += val[i]


def _finish(sums):
    if isinstance(sums, dict):
        return {k: (v if k == 'levels' else _finish(v)) for k, v in sums.items()}
    if sums and isinstance(sums[0], list):
        return [_finish(s) for s in sums]
    n, s, ss = sums
    return {'n': n, 'mean': s / n if n else None, 'rms': float(np.sqrt(ss / n)) if n else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rundir')
    ap.add_argument('out')
    ap.add_argument('--suffix', default='120h_50it')
    ap.add_argument('--lead', type=int, default=6, help='obs slot (hours into the window) for the obs fit')
    ap.add_argument('--era5', default=ERA5)
    ap.add_argument('--era5-sfc', default=ERA5_SFC)
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.rundir, f'*_optimal_inputs_{a.suffix}.nc')))
    if not files:
        sys.exit(f'no *_optimal_inputs_{a.suffix}.nc in {a.rundir}')
    era5, cache = Era5(a.era5, a.era5_sfc), {}
    cycles, obs_total = [], {}
    for f in files:
        date = os.path.basename(f).split('_')[0]
        valid, ana = score_analysis(era5, f, cache)
        fit = obs_fit(os.path.join(a.rundir, f'{date}_%s_{a.suffix}'), a.lead)
        _accumulate(obs_total, fit)
        cycles.append({'date': date, 'valid': valid, 'analysis': ana, 'obs': _finish(fit)})
    period = {}
    for name, *_ in FIELDS:
        period[name] = {}
        for r in REGIONS:
            v = np.array([c['analysis'][name][r] for c in cycles])
            period[name][r] = {'bias': float(v[:, 0].mean()), 'rmse': float(np.sqrt(v[:, 1].mean()))}
    result = {'rundir': os.path.abspath(a.rundir), 'n_cycles': len(cycles),
              'first': cycles[0]['date'], 'last': cycles[-1]['date'],
              'analysis_vs_era5': period, 'obs_fit': _finish(obs_total), 'cycles': cycles}
    with open(a.out, 'w') as f:
        json.dump(result, f, indent=1)

    print(f'{len(cycles)} cycles {cycles[0]["date"]} .. {cycles[-1]["date"]}: analysis minus ERA5, bias / rmse')
    print(f'{"":8s}' + ''.join(f'{r:>16s}' for r in REGIONS))
    for name, *_ in FIELDS:
        print(f'{name:8s}' + ''.join(f'{period[name][r]["bias"]:+7.3f} /{period[name][r]["rmse"]:6.3f}'.rjust(16)
                                     for r in REGIONS))
    ps = result['obs_fit']['ps']
    print(f'ps obs at +{a.lead} h (hPa): O-B mean {ps["background"]["mean"]:+.3f} rms {ps["background"]["rms"]:.3f}; '
          f'O-A mean {ps["analysis"]["mean"]:+.3f} rms {ps["analysis"]["rms"]:.3f} (n {ps["background"]["n"]})')
    for key, v in result['obs_fit'].items():
        if key.startswith('raobs_'):
            print(f'{key} at +{a.lead} h, O-B / O-A rms by level:')
            for p, b, an in zip(v['levels'], v['background'], v['analysis']):
                if b['n']:
                    print(f'  {p:6.0f} hPa  {b["rms"]:7.3f} / {an["rms"]:7.3f}  (n {b["n"]})')


if __name__ == '__main__':
    main()
