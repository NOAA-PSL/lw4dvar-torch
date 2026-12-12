"""Fit / check the static correction table for hydrostatic_rebuild.rebuild_z on ERA5 (exp.z_rebuild.correction).

  fit  : mean (rebuilt - ERA5) z per level x 5-deg latitude band over FIT dates (default 2016, 00/12 UTC on the
         1st, 8th, 15th, 22nd of each month), written as JSON for z_rebuild.correction.
  eval : method error on other dates (default 2015, 1st and 15th, 00 UTC): z bias / rms at 850..1 hPa with and without
         the table, and sp from the rebuilt z vs ERA5 sp.
Usage (any env with numpy, scipy, zarr; from the repo root):
  python tools/zrebuild/fit_zrebuild_correction.py fit  --year 2016 --out data/zrebuild/zrebuild_corr_era5_2016.json
  python tools/zrebuild/fit_zrebuild_correction.py eval --year 2015 --table data/zrebuild/zrebuild_corr_era5_2016.json
"""
import argparse
import json
import os
import sys

import numpy as np
import zarr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
import hydrostatic_rebuild as hr  # noqa: E402

Z37 = '/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr'
V8Z = '/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/aifs-single-mse-2.0-1deg/data/training/era5-o96-1979-2023-6h-v8.zarr'
EDGES = np.arange(-90, 91, 5.0)


def open_era5():
    Z = zarr.open(Z37, 'r'); S8 = zarr.open(V8Z, 'r')
    V = list(Z.attrs['variables']); V8 = list(S8.attrs['variables'])
    ZD = np.asarray(Z['dates'][:]).astype('datetime64[s]'); D8 = np.asarray(S8['dates'][:]).astype('datetime64[s]')
    lev = np.array(sorted({int(v.split('_')[1]) for v in V if v.startswith('t_')}, reverse=True), np.float64)
    lat = np.asarray(Z['latitudes'][:])

    def get(t0):
        d = np.asarray(Z['data'][int(np.where(ZD == t0)[0][0]), :, 0, :], np.float64)
        k8 = int(np.where(D8 == t0)[0][0])
        e8 = lambda v: np.asarray(S8['data'][k8, V8.index(v), 0, :], np.float64)  # noqa: E731
        T = np.stack([d[V.index(f't_{int(p)}')] for p in lev]); PHI = np.stack([d[V.index(f'z_{int(p)}')] for p in lev])
        Q = np.stack([d[V.index(f'q_{int(p)}')] if f'q_{int(p)}' in V else np.zeros(d.shape[1]) for p in lev])
        return T, Q, PHI, e8('z'), e8('sp')
    return get, lev, lat


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['fit', 'eval'])
    ap.add_argument('--year', type=int, required=True); ap.add_argument('--out'); ap.add_argument('--table')
    a = ap.parse_args()
    get, lev, lat = open_era5(); w = np.cos(np.deg2rad(lat))
    bi = np.clip(np.searchsorted(EDGES, lat, side='right') - 1, 0, len(EDGES) - 2)
    if a.mode == 'fit':
        dates = [np.datetime64(f'{a.year}-{m:02d}-{d:02d}T{h:02d}') for m in range(1, 13) for d in (1, 8, 15, 22) for h in (0, 12)]
        s = np.zeros((len(lev), len(EDGES) - 1)); n = 0
        for t0 in dates:
            T, Q, PHI, orog, sp = get(t0)
            above = (lev[:, None] * 100.) < sp[None]
            err = (hr.rebuild_z(T, Q, PHI, orog, lev) - PHI) / hr.GRAV
            for b in range(len(EDGES) - 1):
                m = bi == b
                # below-ground values are extrapolations on both sides: fit above-ground points only (fallback all)
                for i in range(len(lev)):
                    mm = m & above[i]
                    s[i, b] += np.average(err[i][mm], weights=w[mm]) if mm.any() else np.average(err[i][m], weights=w[m])
            n += 1
            print('fit', t0, flush=True)
        tab = {'meta': {'fit_period': str(a.year), 'n_dates': n, 'method': 'rebuild_z lowest-above-orography anchor, PCHIP Tv',
                        'source': 'ERA5 37 pressure levels O96'},
               'levels': [float(p) for p in lev], 'lat_edges': [float(e) for e in EDGES], 'dz_m': (s / n).round(3).tolist()}
        json.dump(tab, open(a.out, 'w'))
        print('wrote', a.out)
        for p in (500, 250, 100, 70, 50, 10):
            i = int(np.where(lev == p)[0][0]); print(f'  {p} hPa: band dz range {s[i].min() / n:+.2f} .. {s[i].max() / n:+.2f} m')
        return
    corr = hr.ZCorrection(a.table) if a.table else None
    dates = [np.datetime64(f'{a.year}-{m:02d}-{d:02d}T00') for m in range(1, 13) for d in (1, 15)]
    P = [850, 500, 250, 150, 100, 70, 50, 30, 10, 1]; acc = {k: [] for k in ('raw', 'corr')}; spe = []
    for t0 in dates:
        T, Q, PHI, orog, sp = get(t0)
        above = (lev[:, None] * 100.) < sp[None]
        for k, c in (('raw', None), ('corr', corr)):
            if c is None and k == 'corr':
                continue
            zr = hr.rebuild_z(T, Q, PHI, orog, lev, correction=c, lat=lat)
            err = (zr - PHI) / hr.GRAV
            row = []
            for p in P:
                i = int(np.where(lev == p)[0][0]); m = above[i]
                row.append((np.average(err[i][m], weights=w[m]), np.average(err[i][m] ** 2, weights=w[m])))
            acc[k].append(row)
            if k == ('corr' if corr else 'raw'):
                e = (hr.sp_from_z(zr, orog, lev) - sp) / 100.
                spe.append((np.average(e, weights=w), np.average(e ** 2, weights=w)))
        print('eval', t0, flush=True)
    for k, v in acc.items():
        if not v:
            continue
        v = np.array(v)
        print(f'\n{k}: z error vs ERA5 {a.year}, bias / rms (m), above ground')
        print('  ' + '  '.join(f'{p}: {v[:, j, 0].mean():+5.1f}/{np.sqrt(v[:, j, 1].mean()):4.1f}' for j, p in enumerate(P)))
    spe = np.array(spe); print(f'\nsp from rebuilt z vs ERA5 sp: bias {spe[:, 0].mean():+.3f} hPa, rms {np.sqrt(spe[:, 1].mean()):.3f} hPa')


if __name__ == '__main__':
    main()
