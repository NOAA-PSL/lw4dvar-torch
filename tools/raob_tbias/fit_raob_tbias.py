#!/usr/bin/env python
"""Fit or evaluate the static radiosonde temperature bias table read by
src/raob_tbias.py (`observations.raobs.t_bias_table`, issue #33).

O - ERA5 for every ADPUPA temperature at the mandatory levels, from the
normalized PREPBUFR parquet archive:
  * sensible temperature (first non-VIRTMP event, as src/raobs_parquet.py),
    PREPBUFR quality mark <= 3, level height not more than 100 m below the
    station, |O - ERA5| < 8 K;
  * ERA5: an anemoi-format zarr with t_<level> variables (e.g. the 37-level
    O96 training zarr) at the cycle time, nearest grid point (soundings are
    within +-3 h of it);
  * solar elevation at the launch position and time -> night / twilight / day.

fit:  aggregate by (station, level, class) and (latitude band, level, class)
      and write the table:
        band value    = band mean where n >= 50
        station value = (sum + K * band) / (n + K), K = 30 soundings, for
                        cells with n >= 10 (shrinks sparse stations toward
                        their band; a station with 300 soundings keeps about
                        90% of its own mean)
eval: O - ERA5 on another period, raw and corrected with a table: mean by
      region and level, and the rms over stations of the per-station mean
      (the station-to-station bias left).

Fit on a period other than the one being cycled. Usage (CPU, login node or a
compute node; reads the archive and the zarr directly):
  python tools/raob_tbias/fit_raob_tbias.py fit  --archive ARCHIVE --zarr ZARR \\
      --start 2016-01-01 --end 2016-12-31 --out raob_tbias_2016.json
  python tools/raob_tbias/fit_raob_tbias.py eval --archive ARCHIVE --zarr ZARR \\
      --start 2015-01-01 --end 2015-05-31 --table raob_tbias_2016.json
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
import prepbufr_parquet_common as common  # noqa: E402
from raob_tbias import RaobTBias, solar_class, solar_elevation  # noqa: E402

LEVELS = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10]
BANDS = [-90, -60, -30, -10, 10, 30, 60, 90]
K_SHRINK, N_STATION_MIN, N_BAND_MIN = 30., 10, 50
QM_MAX, BELOW_STATION_M, MAX_DEP = 3, 100., 8.
_ERA5 = {}


def _era5(zarr_path):
    """Open the zarr once per worker: dates, t_<level> indices, a KD-tree of the grid."""
    if not _ERA5:
        import zarr
        from scipy.spatial import cKDTree
        z = zarr.open(zarr_path, mode='r')
        names = list(z.attrs['variables'])
        lat = np.deg2rad(np.asarray(z['latitudes'][:]))
        lon = np.deg2rad(np.asarray(z['longitudes'][:]))
        _ERA5.update(
            z=z, dates=np.asarray(z['dates'][:]).astype('datetime64[s]'),
            vidx=[names.index(f't_{p}') for p in LEVELS],
            tree=cKDTree(np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]),
        )
    return _ERA5


def one_cycle(cycle_dir, zarr_path):
    """Rows (station_id, lat, level index, class, O - ERA5) for one cycle directory YYYY-MM-DD/HH."""
    era5 = _era5(zarr_path)
    t0 = np.datetime64(datetime.strptime(f'{cycle_dir.parent.name}T{cycle_dir.name}', '%Y-%m-%dT%H'), 's')
    k = np.where(era5['dates'] == t0)[0]
    try:
        reports = common.read_partition(
            common.class_file(cycle_dir, 'reports', 'ADPUPA'),
            ['report_id', 'observation_time', 'station_id', 'latitude', 'longitude', 'elevation_m'],
        )
        levels = common.read_partition(
            common.class_file(cycle_dir, 'levels', 'ADPUPA'),
            ['report_id', 'level_index', 'pressure_mb', 'height_m', 'temperature_c', 'temperature_quality'],
        )
    except Exception as e:  # noqa: BLE001  (a cycle with no ADPUPA files)
        return [], f'{cycle_dir}: {e}'
    if not len(k):
        return [], f'{cycle_dir}: no ERA5 at {t0}'

    report_ids = common.column(reports, 'report_id', np.int64)
    report_row = {int(r): i for i, r in enumerate(report_ids)}
    report_time = common.timestamps(reports)
    station = reports['station_id'].to_pylist()
    lat, lon, elev = (common.column(reports, c) for c in ('latitude', 'longitude', 'elevation_m'))
    level_report = common.column(levels, 'report_id', np.int64)
    p = common.column(levels, 'pressure_mb')
    h = common.column(levels, 'height_m')
    qm = common.column(levels, 'temperature_quality')
    t = common.sensible_temperature(
        cycle_dir, 'ADPUPA', level_report, common.column(levels, 'level_index', np.int64),
        common.column(levels, 'temperature_c'),
    ) + 273.15

    lev = np.asarray(LEVELS, dtype=np.float64)
    li = np.argmin(np.abs(p[:, None] - lev[None, :]), axis=1)
    ok = (np.isfinite(t) & np.isfinite(p) & (np.abs(p - lev[li]) <= 0.05)
          & np.array([common.quality_passes(q, QM_MAX) for q in qm], dtype=bool))
    ri = np.array([report_row.get(int(r), -1) for r in level_report])
    ok &= ri >= 0
    idx = np.where(ok)[0]
    if not len(idx):
        return [], None
    ri = ri[idx]
    la, lo = lat[ri], lon[ri]
    good = np.isfinite(la) & np.isfinite(lo) & ~np.isnat(report_time[ri])
    hh, ee = h[idx], elev[ri]
    good &= ~(np.isfinite(hh) & np.isfinite(ee) & (hh < ee - BELOW_STATION_M))
    idx, ri, la, lo = idx[good], ri[good], la[good], lo[good]

    field = np.asarray(era5['z']['data'].oindex[int(k[0]), era5['vidx'], 0, :])   # (n_level, n_grid)
    rla, rlo = np.deg2rad(la), np.deg2rad(lo)
    _, g = era5['tree'].query(np.c_[np.cos(rla) * np.cos(rlo), np.cos(rla) * np.sin(rlo), np.sin(rla)])
    dep = t[idx] - field[li[idx], g]
    cls = solar_class(np.array([solar_elevation(a, b, report_time[j]) for a, b, j in zip(la, lo, ri)]))
    keep = np.abs(dep) < MAX_DEP
    return [(str(station[j]).strip(), float(a), int(lv), int(c), float(d))
            for j, a, lv, c, d, kp in zip(ri, la, li[idx], cls, dep, keep) if kp], None


def collect(archive, zarr_path, start, end, workers):
    days = [(start + timedelta(days=i)).strftime('%Y-%m-%d') for i in range((end - start).days + 1)]
    cycles = [archive / d / c for d in days for c in ('00', '06', '12', '18') if (archive / d / c).is_dir()]
    print(f'{len(cycles)} cycle directories {start:%Y-%m-%d} .. {end:%Y-%m-%d}', flush=True)
    rows, notes = [], []
    with Pool(workers) as pool:
        for i, (r, note) in enumerate(pool.imap(partial(one_cycle, zarr_path=zarr_path), cycles, chunksize=4)):
            rows += r
            if note:
                notes.append(note)
            if i % 200 == 0:
                print(f'  {i}/{len(cycles)} cycles, {len(rows):,} values', flush=True)
    for n in notes[:10]:
        print('  note:', n)
    print(f'{len(rows):,} values, {len(notes)} cycle notes', flush=True)
    return rows


def band_of(lat):
    return int(np.clip(np.searchsorted(BANDS, lat, side='right') - 1, 0, len(BANDS) - 2))


def fit_table(rows, period, reference):
    """The table dict (see src/raob_tbias.py) from rows (station, lat, level index, class, O - ERA5)."""
    nb, nl = len(BANDS) - 1, len(LEVELS)
    band_sums = np.zeros((nb, nl, 3, 2))
    station_sums = {}
    station_lat = {}
    for s, la, li, c, d in rows:
        band_sums[band_of(la), li, c] += (1, d)
        station_sums.setdefault(s, np.zeros((nl, 3, 2)))[li, c] += (1, d)
        station_lat.setdefault(s, la)
    band = np.where(band_sums[..., 0] >= N_BAND_MIN,
                    band_sums[..., 1] / np.maximum(band_sums[..., 0], 1), np.nan)
    station = {}
    for s, a in station_sums.items():
        prior = np.nan_to_num(band[band_of(station_lat[s])])
        v = np.where(a[..., 0] >= N_STATION_MIN, (a[..., 1] + K_SHRINK * prior) / (a[..., 0] + K_SHRINK), np.nan)
        if np.isfinite(v).any():
            station[s] = _nan_to_none(np.round(v, 4).tolist())
    return {
        'meta': {
            'fit_period': period, 'written': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
            'n_values': len(rows), 'n_stations': len(station), 'k_shrink': K_SHRINK,
            'n_station_min': N_STATION_MIN, 'n_band_min': N_BAND_MIN,
            'reference': reference, 'qc': f'qm<={QM_MAX}, |O-ERA5|<{MAX_DEP} K',
        },
        'levels': LEVELS, 'classes': ['night', 'twilight', 'day'], 'bands': BANDS,
        'station': station, 'band': _nan_to_none(np.round(band, 4).tolist()),
    }


def _nan_to_none(values):
    """Nested lists with NaN -> None, so the table is strict JSON (null), which jq and other strict parsers read."""
    if isinstance(values, list):
        return [_nan_to_none(v) for v in values]
    return None if isinstance(values, float) and np.isnan(values) else values


def write_table(table, out):
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(table, f, allow_nan=False, separators=(',', ':'))
    band = np.asarray(table['band'], dtype=np.float64)
    print(f'wrote {out}: {len(table["station"])} stations')
    print('band means (K), night / twilight / day, at 850 / 500 / 250 / 100 hPa:')
    for b in range(len(BANDS) - 1):
        print(f'  {BANDS[b]:+4d}..{BANDS[b + 1]:+3d}: ' + '   '.join(
            '/'.join(f'{band[b, LEVELS.index(p), c]:+.2f}' for c in range(3)) for p in (850, 500, 250, 100)))


def evaluate(rows, table_path):
    tb = RaobTBias(table_path)
    if list(tb.levels) != LEVELS:
        raise ValueError(f'{table_path}: levels {list(tb.levels)} differ from this tool\'s {LEVELS}')
    regions = {'NH': lambda la: la >= 20, 'TR': lambda la: abs(la) < 20, 'SH': lambda la: la <= -20}
    raw = np.array([r[4] for r in rows])
    lat = np.array([r[1] for r in rows])
    li = np.array([r[2] for r in rows])
    # RaobTBias.__call__'s lookup, with the level and solar class the rows already carry
    corr = np.empty(len(rows))
    for i, (s, la, lv, c, _) in enumerate(rows):
        row = tb.station.get(s)
        v = row[lv, c] if row is not None else np.nan
        if not np.isfinite(v):
            band = int(np.clip(np.searchsorted(tb.bands, la, side='right') - 1, 0, len(tb.bands) - 2))
            v = tb.band[band, lv, c]
        corr[i] = v if np.isfinite(v) else 0.
    adj = raw - corr
    sid = np.array([r[0] for r in rows])
    print(f'\n{len(rows):,} values; table {tb.meta.get("fit_period")}; stations cover '
          f'{np.mean([s in tb.station for s in sid]) * 100:.0f}% of values')
    print('mean O - ERA5 (K) raw -> corrected, and rms over stations of the per-station mean (>= 20 values):')
    print('  level   ' + '   '.join(f'{rg + " mean":>16s}' for rg in regions)
          + '   ' + '   '.join(f'{rg + " stn rms":>16s}' for rg in regions))
    for p in (925, 850, 700, 500, 300, 250, 200, 100, 50):
        m = li == LEVELS.index(p)
        means, spreads = [], []
        for fn in regions.values():
            mm = m & fn(lat)
            means.append(f'{raw[mm].mean():+.3f} -> {adj[mm].mean():+.3f}')
            _, inv, cnt = np.unique(sid[mm], return_inverse=True, return_counts=True)
            mr, ma, ok = np.bincount(inv, raw[mm]) / cnt, np.bincount(inv, adj[mm]) / cnt, cnt >= 20
            spreads.append(f'{np.sqrt(np.mean(mr[ok] ** 2)):.3f} -> {np.sqrt(np.mean(ma[ok] ** 2)):.3f}')
        print(f'  {p:5d}   ' + '   '.join(f'{c:>16s}' for c in means + spreads))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['fit', 'eval'])
    ap.add_argument('--archive', required=True, type=Path, help='parquet archive root (YYYY-MM-DD/HH/...)')
    ap.add_argument('--zarr', required=True, help='ERA5 zarr with t_<level> variables')
    ap.add_argument('--start', required=True)
    ap.add_argument('--end', required=True)
    ap.add_argument('--out', help='fit: output table (JSON)')
    ap.add_argument('--table', help='eval: table to score')
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    if a.mode == 'fit' and not a.out:
        ap.error('fit needs --out')
    if a.mode == 'eval' and not a.table:
        ap.error('eval needs --table')
    start, end = datetime.strptime(a.start, '%Y-%m-%d'), datetime.strptime(a.end, '%Y-%m-%d')
    rows = collect(a.archive, a.zarr, start, end, a.workers)
    if a.mode == 'fit':
        write_table(fit_table(rows, f'{a.start}..{a.end}', f'{a.zarr}, nearest grid point, cycle time'), a.out)
    else:
        evaluate(rows, a.table)


if __name__ == '__main__':
    main()
