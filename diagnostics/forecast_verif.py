"""Forecasts beyond the assimilation window from a cycled DA run, scored
against radiosondes, surface pressure obs and ERA5.

Each forecast extends the saved background of cycle C
(`<C>_control_inputs_<suffix>.pkl`: the analysis of the cycle dt_init
earlier, after the driver's own start-of-cycle resets). That state has seen
observations up to the end of the previous window, E = C - dt_init +
window length, so lead times are counted from E and every ob after E is
independent of the forecast. Under strong constraint the trajectory from C to
E is the background already saved, which gives an exact check
(`check_*` attributes): fields against `<C>_control_forecast_*.nc` up to the
end of C's window (lead dt_init), and H(x) at lead dt_init against the saved
O-B files where the slot holds the same obs.

Every run is scored with the obs settings of ONE config (obs every 6 h), so
runs that assimilated with different dt_obs are compared on the same obs. No
QC decision depends on the forecast: `read` is the read-time QC alone (for ps
with the station-height check); `era5` also applies the run's gross check to
O - H(ERA5), which removes bad obs identically for every run. Where a
forecast has no valid H(x) for a selected ob, its sums are NaN; the ob is not
dropped.

Output, one netCDF per forecast, OUT/<run>/<C>.nc:
  raob_<t|u|v|q> (qc, source, lead, region, level, stat) and
  ps (qc, source, lead, region, stat): stat = n, sum and sum of squares of
      ob minus source, source = forecast or era5 (the reference: how well ERA5
      itself fits the same obs). t K, u/v m/s, q kg/kg, ps hPa.
  era5_<bias|mse> (lead_all, field, region): area-weighted forecast minus ERA5
      (z500 m, q850 g/kg, sp hPa), below-ground points left out.

usage: python diagnostics/forecast_verif.py CONFIG OUT --runs NAME=RUNDIR ...
           --cycles 2025-12-09T06 ... [--hours 240] [--suffix 120h_50it]
"""
import argparse
import copy
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

G = 9.80665
STEP_H = 6
REGIONS = ('NH', 'TR', 'SH', 'GL')
QC = ('read', 'era5')
SOURCES = ('forecast', 'era5')
# (name, model variable, level or None, scale to the reported unit)
FIELDS = (('z500', 'z', 500, 1 / G), ('t850', 't', 850, 1.0), ('t250', 't', 250, 1.0), ('t50', 't', 50, 1.0),
          ('q850', 'q', 850, 1e3), ('u850', 'u', 850, 1.0), ('v850', 'v', 850, 1.0), ('u250', 'u', 250, 1.0),
          ('v250', 'v', 250, 1.0), ('sp', 'sp', None, 0.01))
PS_GROSS_CHECK_BIT = 8


def region_masks(lat):
    """NH 20-90N, TR within 20 degrees, SH 20-90S, GL (as diagnostics/score_cycling.py)."""
    lat = np.asarray(lat)
    return {'NH': lat >= 20, 'TR': np.abs(lat) < 20, 'SH': lat <= -20, 'GL': np.isfinite(lat)}


def step_of_window_end(window_h, dt_init):
    """Model steps from cycle C's start to E, the end of the window before it."""
    if (window_h - dt_init) % STEP_H or not 0 < dt_init <= window_h:
        raise ValueError(f'window {window_h} h, dt_init {dt_init} h: E is not on a {STEP_H}-h step of the forecast')
    return (window_h - dt_init) // STEP_H


def departure_sums(dep, used, lat):
    """(region, ..., 3) n / sum / sum of squares of `dep` over the used obs. The last
    axis of dep, used and lat is the ob or station; any level axis is kept, and lat
    may have it too (drifting balloons)."""
    out = []
    masks = region_masks(lat)
    for r in REGIONS:
        m = used & masks[r]
        d = np.where(m, dep, 0.0).astype(np.float64)
        out.append(np.stack([m.sum(-1).astype(np.float64), d.sum(-1), (d ** 2).sum(-1)], -1))
    return np.stack(out)


def field_scores(fc, truth, sp_truth_hpa, level, w, lat):
    """(region, 2) area-weighted bias and mean square error, without the points
    where `level` (hPa) is below the ERA5 surface. Points left out may be
    non-finite; a non-finite value at a scored point gives a NaN score."""
    ok = np.ones_like(sp_truth_hpa, bool) if level is None else sp_truth_hpa >= level
    e = fc.astype(np.float64) - truth
    masks = region_masks(lat)
    out = []
    for r in REGIONS:
        m = masks[r] & ok
        ww, d = w[m], e[m]
        out.append([(d * ww).sum() / ww.sum(), (d ** 2 * ww).sum() / ww.sum()] if m.any() else [np.nan, np.nan])
    return np.array(out)


def without_gross_check(raobs_traj):
    """A view of raobs_traj whose `used` is the read-time QC only; the original is not changed."""
    return {k: v for k, v in raobs_traj.items() if not k.startswith('bg_check_')}


def rollout(model, state, n_steps, record):
    """record(step, decoded state) at steps 0..n_steps."""
    import torch
    with torch.no_grad():
        record(0, model.decode_state(state))
        for s in range(1, n_steps + 1):
            state = model.advance(state, steps=1, use_checkpoint=False)
            record(s, model.decode_state(state))
    return state


def same_obs_difference(obs, hx, saved_obs, saved_hx):
    """(number compared, largest |H(x) difference|) over the obs the two arrays share,
    which must be stored in the same order; (0, nan) when they are not."""
    n = min(obs.shape[-1], saved_obs.shape[-1])
    a, b = obs[..., :n], saved_obs[..., :n]
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any() or not np.array_equal(a[both], b[both]):
        return 0, float('nan')
    d = np.abs(hx[..., :n] - saved_hx[..., :n])[both]
    d = d[np.isfinite(d)]
    return int(d.size), (float(d.max()) if d.size else float('nan'))


def _np(x):
    return x.detach().cpu().numpy()


def pick(decoded, model, var, level):
    if level is None:
        return decoded[var]
    return decoded[var][[int(round(float(p))) for p in model.pressure_levels(var)].index(level)]


def missing_fields(verif, model):
    """The scored fields (FIELDS) the backend's verification state does not have."""
    return [name for name, var, lev, _ in FIELDS if var not in verif
            or (lev is not None and lev not in [int(round(float(p))) for p in model.pressure_levels(var)])]


class Verification:
    """The obs and ERA5 for one window end E: shared by all runs, so all are scored on the same data."""

    def __init__(self, utils, exp, model, grid_interp, logger, end, hours):
        self.utils, self.model, self.grid = utils, model, grid_interp
        e = copy.deepcopy(exp)
        e.update(date=end, dt_verif=STEP_H, dt_obs=STEP_H, n_verif=hours // STEP_H, window_name=f'fc{hours}')
        self.exp, self.logger = e, logger
        self.surface = utils.get_verif(e, model, logger)   # orography of the ps operator
        missing = missing_fields(self.surface, model)
        if missing:
            raise ValueError(f"model_backend {e.get('model_backend')!r} is not supported: its ERA5 verification "
                             f'state has no {", ".join(missing)}')
        if e.get('ps_operator') == 'ps':                   # set by the driver in a DA run
            e['nlev700'] = int(np.argwhere(np.asarray(model.pressure_levels('z')) == 700)[0].item())
        self.ps = utils.get_psobs(e, model, logger, grid_interp)
        self.raobs = utils.get_raobs(e, model, logger, grid_interp, self.ps)
        self.raobs_read = without_gross_check(self.raobs)
        self.bases = self.raobs['variables']
        self.ps_lat = _np(self.ps['lat'])
        # each level's own position with use_drift_position, else the station's
        self.raob_lat = {b: _np(self.raobs['lat_' + b] if 'lat_' + b in self.raobs else self.raobs['lat'])
                         for b in self.bases}
        self.ps_ob = _np(self.ps['ob']).astype(np.float64)
        self.raob_ob = {b: _np(self.raobs['values_' + b]).astype(np.float64) for b in self.bases}
        self._truth, self._ref = {}, {}

    def truth(self, date):
        """ERA5 scored fields and surface pressure (hPa) at `date`."""
        if date not in self._truth:
            v = self.utils.get_verif(self.exp, self.model, self.logger, date_override=date)
            self._truth[date] = ({n: _np(pick(v, self.model, var, lev)).astype(np.float64) * s
                                  for n, var, lev, s in FIELDS}, _np(v['sp']).astype(np.float64) / 100)
        return self._truth[date]

    def hx(self, decoded, j, read_only=True):
        """H(x) and used, {'ps': ..., base: ...}, at obs slot j."""
        u = self.utils
        _, ps, _, _, used, flag = u._compute_ps_observation_diagnostics_at_time(
            self.model, decoded, self.surface, self.ps, self.exp, j, self.grid)
        if read_only:
            used = (flag & ~PS_GROSS_CHECK_BIT) == 0
        out = {'ps': (_np(ps), _np(used).astype(bool))}
        traj = self.raobs_read if read_only else self.raobs
        for b, (_, h, _, use) in u._compute_raobs_observation_diagnostics_at_time(
                self.model, decoded, traj, self.grid, j).items():
            out[b] = (_np(h), _np(use).astype(bool))
        return out

    def reference(self, j, date):
        """H(ERA5) and the two run-independent QC masks at slot j."""
        if j not in self._ref:
            v = self.utils.get_verif(self.exp, self.model, self.logger, date_override=date)
            read, checked = self.hx(v, j), self.hx(v, j, read_only=False)
            self._ref[j] = {k: (read[k][0], {'read': read[k][1], 'era5': read[k][1] & checked[k][1]}) for k in read}
        return self._ref[j]


def score_forecast(utils, model, state, ver, cycle, window_h, dt_init, hours):
    """Run one forecast; returns (results dict, {(step, field): values}, H(x) at lead dt_init)."""
    n0 = step_of_window_end(window_h, dt_init)
    n_steps, n_slots = n0 + hours // STEP_H, hours // STEP_H + 1
    lat, w = np.asarray(model.lats), np.asarray(model.area_weights, dtype=np.float64)
    keys = ['ps'] + list(ver.bases)
    sums = {k: [[[] for _ in SOURCES] for _ in QC] for k in keys}
    era = np.empty((n_steps + 1, len(FIELDS), len(REGIONS), 2))
    kept, at_init = {}, {}

    def record(s, decoded):
        date = utils.add_hours(cycle, s * STEP_H)
        truth, sp = ver.truth(date)
        for i, (name, var, lev, scale) in enumerate(FIELDS):
            fc = _np(pick(decoded, model, var, lev)).astype(np.float64) * scale
            era[s, i] = field_scores(fc, truth[name], sp, lev, w, lat)
            if s * STEP_H <= window_h:
                kept[s, name] = fc
        j = s - n0
        if j < 0:
            return
        ref, fch = ver.reference(j, date), ver.hx(decoded, j)
        if j * STEP_H == dt_init:
            at_init.update({k: fch[k][0] for k in keys})
        for k in keys:
            ob = ver.ps_ob[j] if k == 'ps' else ver.raob_ob[k][j]
            la = ver.ps_lat[j] if k == 'ps' else ver.raob_lat[k][j]
            for a, qc in enumerate(QC):
                use = ref[k][1][qc]                         # the same obs for every run
                for b, h in enumerate((np.where(fch[k][1], fch[k][0], np.nan), ref[k][0])):
                    sums[k][a][b].append(departure_sums(ob - h, use, la))

    rollout(model, state, n_steps, record)
    assert all(len(x) == n_slots for q in sums.values() for a in q for x in a)
    return {'sums': {k: np.array(v) for k, v in sums.items()}, 'era5': era, 'n0': n0}, kept, at_init


def check_against_saved(rundir, cycle, suffix, kept, at_init, ver, dt_init):
    """Differences from the background the cycled run saved for this cycle. What
    the run did not save (raobs it did not assimilate) is not compared: n = 0."""
    import xarray as xr

    def saved(kind):
        path = os.path.join(rundir, f'{cycle}_{kind}_{suffix}.nc')
        if os.path.exists(path):
            return xr.open_dataset(path)
        print(f'   {path} does not exist: not checked', flush=True)
        return xr.Dataset()

    def against(ds, name, ob, hx):
        if name + '_observation' not in ds or name + '_background' not in ds:
            return 0, float('nan')
        return same_obs_difference(ob, hx, ds[name + '_observation'].values[-1], ds[name + '_background'].values[-1])

    out = {}
    with saved('control_forecast') as ds:
        for name, var, lev, scale in FIELDS:
            if var not in ds or (lev is not None and lev not in ds['level_' + var].values):
                continue
            x = (ds[var] if lev is None else ds[var].sel({'level_' + var: lev})).values.astype(np.float64) * scale
            out['check_max_rms_diff_' + name] = max(
                float(np.sqrt(((kept[s, name] - x[s]) ** 2).mean())) for s in range(x.shape[0]))
    j = dt_init // STEP_H
    with saved('observation_diagnostics') as ds:
        n = int(ver.ps['n_valid'][j])
        out['check_ps_n'], out['check_ps_max_diff'] = against(
            ds, 'surface_pressure', ver.ps_ob[j][:n].astype(np.float32), at_init['ps'][:n])
    with saved('raobs_diagnostics') as ds:
        for b in ver.bases:
            ob = np.where(_np(ver.raobs['mask_' + b][j]), ver.raob_ob[b][j], np.nan).astype(np.float32)
            out[f'check_raob_{b}_n'], out[f'check_raob_{b}_max_diff'] = against(ds, b, ob, at_init[b])
    return out


def write(path, res, ver, attrs):
    import xarray as xr
    n_lead, n_all = res['sums']['ps'].shape[2], res['era5'].shape[0]
    ds = xr.Dataset(coords={'qc': list(QC), 'source': list(SOURCES), 'region': list(REGIONS),
                            'stat': ['n', 'sum', 'sumsq'], 'lead': np.arange(n_lead) * STEP_H,
                            'lead_all': (np.arange(n_all) - res['n0']) * STEP_H,
                            'field': [f[0] for f in FIELDS]}, attrs=attrs)
    for k, v in res['sums'].items():
        if k == 'ps':
            ds['ps'] = (('qc', 'source', 'lead', 'region', 'stat'), v)
        else:
            ds = ds.assign_coords({'level_' + k: _np(ver.raobs['levels_hpa'][k])})
            ds['raob_' + k] = (('qc', 'source', 'lead', 'region', 'level_' + k, 'stat'), v)
    for i, n in enumerate(('bias', 'mse')):
        ds['era5_' + n] = (('lead_all', 'field', 'region'), res['era5'][..., i])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.to_netcdf(path + '.tmp')
    os.replace(path + '.tmp', path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('out')
    ap.add_argument('--runs', nargs='+', required=True, metavar='NAME=RUNDIR')
    ap.add_argument('--cycles', nargs='+', required=True)
    ap.add_argument('--hours', type=int, default=240)
    ap.add_argument('--suffix', default='120h_50it')
    a = ap.parse_args(argv)
    runs = dict(r.split('=', 1) for r in a.runs)
    if a.hours % STEP_H:
        ap.error(f'--hours must be a multiple of {STEP_H}')
    for c in a.cycles:
        for d in runs.values():
            f = os.path.join(d, f'{c}_control_inputs_{a.suffix}.pkl')
            if not os.path.exists(f):
                ap.error(f'missing {f}')

    import long_window_4dvar_utils as utils
    logger = utils.get_logger()
    exp, windows = utils.load_config(a.config)
    exp['date'] = a.cycles[0]
    exp = utils.get_window(exp, list(windows)[0], windows)
    if exp.get('weak_constraint'):
        sys.exit('weak-constraint runs need the saved corrections: not supported')
    if not exp.get('raobs_enabled'):
        ap.error(f'{a.config}: observations.raobs.enabled must be true (the forecasts are scored against raobs)')
    window_h, dt_init = exp['n_verif'] * exp['dt_verif'], exp['dt_init']
    n0 = step_of_window_end(window_h, dt_init)
    if a.hours < dt_init:       # the check against the saved background needs the whole window of each cycle
        ap.error(f'--hours must be at least dt_init ({dt_init})')
    model = utils.get_model(exp)
    grid = utils.get_grid_interpolator(model, exp)
    for cycle in a.cycles:
        todo = {n: d for n, d in runs.items() if not os.path.exists(os.path.join(a.out, n, cycle + '.nc'))}
        if not todo:
            logger.info(f'{cycle}: all runs done, skipped')
            continue
        end = utils.add_hours(cycle, n0 * STEP_H)
        t0 = time.time()
        ver = Verification(utils, exp, model, grid, logger, end, a.hours)
        print(f'{cycle}: obs for {end} + {a.hours} h read in {time.time() - t0:.0f} s', flush=True)
        for name, rundir in todo.items():
            t0 = time.time()
            with open(os.path.join(rundir, f'{cycle}_control_inputs_{a.suffix}.pkl'), 'rb') as f:
                state = model.prime_from_state(pickle.load(f))
            if state.date.strftime('%Y-%m-%dT%H') != cycle:
                sys.exit(f'{rundir}: state of {cycle} is valid at {state.date}')
            res, kept, at_init = score_forecast(utils, model, state, ver, cycle, window_h, dt_init, a.hours)
            checks = check_against_saved(rundir, cycle, a.suffix, kept, at_init, ver, dt_init)
            write(os.path.join(a.out, name, cycle + '.nc'), res, ver,
                  {'run': name, 'rundir': os.path.abspath(rundir), 'cycle': cycle, 'window_end': end, **checks})
            print(f'{cycle} {name}: done in {time.time() - t0:.0f} s', flush=True)
            for k, v in checks.items():
                print(f'   {k} {v:.6g}', flush=True)
    print('ALL FORECASTS DONE', flush=True)


if __name__ == '__main__':
    main()
