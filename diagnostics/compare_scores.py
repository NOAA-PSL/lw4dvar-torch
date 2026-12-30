"""Compare a cycled experiment with its baseline: the report numbers and
figures for a science PR against the T1-TEND2Z golden baseline
(docs/golden_t1tend2z.md).

Two modes:

  scores  BASE.json EXP.json [EXP2.json ...]  (diagnostics/score_cycling.py outputs)
      Over the cycles all runs share (by cycle date), recomputes each run's
      period scores from its per-cycle numbers and writes:
        * <out>.md: analysis minus ERA5 rmse by field and region, with the
          experiment's change in % and its 95% interval (a moving-block
          bootstrap over cycles of the paired difference in mean square
          error, blocks of --block cycles, so serially correlated cycles are
          not counted as independent); bias; the fit to the obs at +6 h
          (ps, and raobs per variable at a few levels);
        * <out>_fig1_rmse_change.png: % change in rmse, field x region;
        * <out>_fig2_timeseries.png: global rmse per cycle, smoothed daily;
        * <out>_fig3_raob_profiles.png: raob O-B rms % change by level
          (when the runs assimilated raobs);
        * with --wc-rundir: <out>_fig4_corrections.png, the rms of each
          saved weak-constraint correction per cycle (latent units).

  golden  A.json B.json   (two T1-TEND2Z golden summaries, e.g. all vs wc)
      The cost history, Jo, ps and raob O-B/O-A and the driver's z500
      errors of the two, side by side, as markdown on stdout.

usage:
  python diagnostics/compare_scores.py scores BASE.json EXP.json --labels SC WC --out DIR/report \\
      [--wc-rundir RUNDIR] [--suffix 120h_50it] [--block 16]
  python diagnostics/compare_scores.py golden tests/data/golden/aifs_t1tend2z_all.json \\
      tests/data/golden/aifs_t1tend2z_wc.json --labels all wc
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

REGIONS = ('NH', 'TR', 'SH', 'GL')
UNITS = {'z500': 'm', 't850': 'K', 't250': 'K', 't50': 'K', 'q850': 'g/kg', 'u250': 'm/s', 'v250': 'm/s',
         'sp': 'hPa'}
RAOB_UNITS = {'t': 'K', 'u': 'm/s', 'v': 'm/s', 'q': 'g/kg'}
RAOB_LEVELS = (850, 500, 250, 100)
COLORS = ('#4a4a4a', '#2a6fdb', '#d9822b', '#2e9e5b', '#a23b9e', '#c0392b')   # baseline first


# ---------------------------------------------------------------- scores mode

def load_scores(path):
    with open(path) as f:
        return json.load(f)


def common_dates(runs):
    dates = set(c['date'] for c in runs[0]['cycles'])
    for r in runs[1:]:
        dates &= set(c['date'] for c in r['cycles'])
    return sorted(dates)


def per_cycle(run, dates):
    """{field: {region: (bias[ncyc], mse[ncyc])}} over `dates`, and the obs
    sums {key: [n, sum, sumsq]} pooled over those cycles."""
    by_date = {c['date']: c for c in run['cycles']}
    cyc = [by_date[d] for d in dates]
    ana = {}
    for name in cyc[0]['analysis']:
        ana[name] = {r: (np.array([c['analysis'][name][r][0] for c in cyc]),
                         np.array([c['analysis'][name][r][1] for c in cyc])) for r in REGIONS}
    return ana, cyc


def _pool(stats):
    """Pool per-cycle {'n','mean','rms'} into one."""
    n = sum(s['n'] for s in stats if s['n'])
    if not n:
        return {'n': 0, 'mean': None, 'rms': None}
    s1 = sum(s['n'] * s['mean'] for s in stats if s['n'])
    s2 = sum(s['n'] * s['rms'] ** 2 for s in stats if s['n'])
    return {'n': n, 'mean': s1 / n, 'rms': float(np.sqrt(s2 / n))}


def obs_period(cyc):
    """Pooled obs fit over the cycles: ps, and raobs per variable and level."""
    out = {'ps': {k: _pool([c['obs']['ps'][k] for c in cyc]) for k in ('background', 'analysis')}}
    for key in cyc[0]['obs']:
        if key.startswith('raobs_'):
            levels = cyc[0]['obs'][key]['levels']
            out[key] = {'levels': levels}
            for k in ('background', 'analysis'):
                out[key][k] = [_pool([c['obs'][key][k][i] for c in cyc]) for i in range(len(levels))]
    return out


def block_bootstrap_ratio(mse_base, mse_exp, block, n_boot=2000, seed=0):
    """95% interval of 100*(sqrt(mean mse_exp)/sqrt(mean mse_base) - 1) by a
    circular block bootstrap over cycles (paired).

    Circular (indices wrap), so every cycle is drawn equally often: a plain moving-block
    resample under-draws the first and last cycles, and with few blocks its interval can
    miss the point estimate. The block is capped at n // 3 so a resample has >= 3 blocks."""
    rng = np.random.default_rng(seed)
    n = len(mse_base)
    block = max(1, min(block, n // 3))
    nb = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([(s + np.arange(block)) % n for s in rng.integers(0, n, nb)])[:n]
        vals[b] = 100 * (np.sqrt(mse_exp[idx].mean() / mse_base[idx].mean()) - 1)
    return np.percentile(vals, [2.5, 97.5])


def compare_scores(runs, labels, block):
    dates = common_dates(runs)
    if not dates:
        sys.exit('the runs share no cycles')
    parts = [per_cycle(r, dates) for r in runs]
    base_ana = parts[0][0]
    result = {'dates': dates, 'labels': labels, 'fields': {}, 'obs': [obs_period(p[1]) for p in parts]}
    for name in base_ana:
        result['fields'][name] = {}
        for r in REGIONS:
            mb = base_ana[name][r][1]
            row = {'rmse': [float(np.sqrt(p[0][name][r][1].mean())) for p in parts],
                   'bias': [float(p[0][name][r][0].mean()) for p in parts], 'change': [], 'ci': []}
            for p in parts[1:]:
                me = p[0][name][r][1]
                row['change'].append(float(100 * (np.sqrt(me.mean() / mb.mean()) - 1)))
                row['ci'].append([float(v) for v in block_bootstrap_ratio(mb, me, block)])
            result['fields'][name][r] = row
    return result, parts


def _fmt(v, nd=3):
    return '' if v is None else f'{v:.{nd}f}'


def write_markdown(res, path, block, sources):
    L, dates = res['labels'], res['dates']
    lines = [f'# {" vs ".join(L)}: {len(dates)} common cycles, {dates[0]} .. {dates[-1]}', '',
             'Sources: ' + ', '.join(f'`{L[i]}` = `{s}`' for i, s in enumerate(sources)), '',
             f'## Analysis minus ERA5: rmse, and the change from `{L[0]}` in % '
             f'(95% interval: circular block bootstrap over cycles, blocks of {block})', '']
    hdr = '| field | region | ' + ' | '.join(L) + ' | ' + ' | '.join(f'{x} change % [95%]' for x in L[1:]) + ' |'
    lines += [hdr, '|' + '---|' * (2 + len(L) + len(L) - 1)]
    for name, regs in res['fields'].items():
        for r, row in regs.items():
            ch = [f'{c:+.1f} [{lo:+.1f}, {hi:+.1f}]' + (' *' if lo * hi > 0 else '')
                  for c, (lo, hi) in zip(row['change'], row['ci'])]
            lines.append(f'| {name} ({UNITS.get(name, "")}) | {r} | ' + ' | '.join(_fmt(v) for v in row['rmse'])
                         + ' | ' + ' | '.join(ch) + ' |')
    lines += ['', '`*`: the interval excludes zero.', '', '## Analysis minus ERA5: bias', '',
              '| field | region | ' + ' | '.join(L) + ' |', '|' + '---|' * (2 + len(L))]
    for name, regs in res['fields'].items():
        for r, row in regs.items():
            lines.append(f'| {name} | {r} | ' + ' | '.join(f'{v:+.3f}' for v in row['bias']) + ' |')
    lines += ['', '## Fit to the obs at +6 h: rms O-B / O-A (n)', '',
              '| obs | level | ' + ' | '.join(L) + ' |', '|' + '---|' * (2 + len(L))]
    ps = [o['ps'] for o in res['obs']]
    lines.append('| ps (hPa) | sfc | ' + ' | '.join(
        f'{_fmt(p["background"]["rms"])} / {_fmt(p["analysis"]["rms"])} ({p["background"]["n"]})' for p in ps) + ' |')
    for key in res['obs'][0]:
        if not key.startswith('raobs_') or not all(key in o for o in res['obs']):
            continue
        var = key[len('raobs_'):]
        levels = res['obs'][0][key]['levels']
        for lev in RAOB_LEVELS:
            if lev not in levels:
                continue
            i = levels.index(lev)
            cells = [f'{_fmt(o[key]["background"][i]["rms"])} / {_fmt(o[key]["analysis"][i]["rms"])} '
                     f'({o[key]["background"][i]["n"]})' for o in res['obs']]
            if res['obs'][0][key]['background'][i]['n']:
                lines.append(f'| raob {var} ({RAOB_UNITS.get(var, "")}) | {lev:.0f} | ' + ' | '.join(cells) + ' |')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return '\n'.join(lines)


def fig_rmse_change(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(res['fields'])
    L = res['labels']
    fig, axes = plt.subplots(1, len(REGIONS), figsize=(3.2 * len(REGIONS), 0.45 * len(names) + 1.4), sharey=True)
    y = np.arange(len(names))
    nexp = len(L) - 1
    h = 0.7 / nexp
    for ax, r in zip(axes, REGIONS):
        for k in range(nexp):
            ch = np.array([res['fields'][n][r]['change'][k] for n in names])
            ci = np.array([res['fields'][n][r]['ci'][k] for n in names])
            yy = y + (k - (nexp - 1) / 2) * h
            ax.barh(yy, ch, height=h * 0.9, color=COLORS[1 + k], label=L[1 + k])
            ax.errorbar(ch, yy, xerr=[np.clip(ch - ci[:, 0], 0, None), np.clip(ci[:, 1] - ch, 0, None)], fmt='none', ecolor='k', lw=0.8, capsize=2)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_title(r)
        ax.set_xlabel(f'rmse change vs {L[0]} (%)')
        ax.grid(axis='x', alpha=0.3)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    if nexp > 1:
        axes[-1].legend(loc='lower right', fontsize=8)
    d = res['dates']
    fig.suptitle(f'Figure 1. Analysis minus ERA5 rmse, change from {L[0]} ({len(d)} cycles {d[0]}..{d[-1]}; '
                 'negative = better; bars: 95% block-bootstrap interval)', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_timeseries(res, parts, path, fields=('z500', 'u250', 't850', 'q850', 't50', 'sp'), region='GL'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    fields = [f for f in fields if f in res['fields']]
    t = [datetime.strptime(d, '%Y-%m-%dT%H') for d in res['dates']]
    fig, axes = plt.subplots(len(fields), 1, figsize=(9, 1.8 * len(fields)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), fields):
        for k, p in enumerate(parts):
            mse = p[0][name][region][1]
            w = min(4, len(mse))   # one day of 6-h cycles
            sm = np.sqrt(np.convolve(mse, np.ones(w) / w, mode='same'))
            ax.plot(t, sm, color=COLORS[k], lw=1.2, label=f'{res["labels"][k]} ({np.sqrt(mse.mean()):.3f})')
        ax.set_ylabel(f'{name} ({UNITS.get(name, "")})')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc='upper right', ncol=len(parts))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    fig.suptitle(f'Figure 2. {region} analysis minus ERA5 rmse per cycle (1-day running mean; legend: period rmse)',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_raob_profiles(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = [k for k in res['obs'][0] if k.startswith('raobs_') and all(k in o for o in res['obs'])]
    if not keys:
        return False
    fig, axes = plt.subplots(1, len(keys), figsize=(3 * len(keys), 4.2), sharey=True)
    for ax, key in zip(np.atleast_1d(axes), keys):
        levels = np.array(res['obs'][0][key]['levels'])
        base = np.array([s['rms'] if s['n'] >= 100 else np.nan for s in res['obs'][0][key]['background']], float)
        for k, o in enumerate(res['obs'][1:], start=1):
            exp = np.array([s['rms'] if s['n'] >= 100 else np.nan for s in o[key]['background']], float)
            ax.plot(100 * (exp / base - 1), levels, 'o-', ms=3, color=COLORS[k], label=res['labels'][k])
        ax.axvline(0, color='k', lw=0.8)
        ax.set_yscale('log')
        ax.set_ylim(1000, max(10, levels.min()))
        ax.set_yticks([1000, 850, 500, 250, 100, 50, 20, 10], ['1000', '850', '500', '250', '100', '50', '20', '10'])
        ax.set_title(f'raob {key[len("raobs_"):]}')
        ax.set_xlabel(f'O-B rms change vs {res["labels"][0]} (%)')
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel('hPa')
    fig.suptitle('Figure 3. Fit of the 6-h background to radiosondes (levels with >= 100 obs; negative = better)',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def wc_corrections(rundir, suffix):
    """{date: (hours, rms per correction)} from the run's saved corrections."""
    import torch
    out = {}
    for f in sorted(glob.glob(os.path.join(rundir, f'*_wc_correction_{suffix}.pt'))):
        wc = torch.load(f, map_location='cpu')
        c = wc['corrections'].double().reshape(len(wc['hours']), -1)
        out[os.path.basename(f).split('_')[0]] = (list(wc['hours']), c.pow(2).mean(1).sqrt().tolist())
    return out


def fig_corrections(corr, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    dates = sorted(corr)
    t = [datetime.strptime(d, '%Y-%m-%dT%H') for d in dates]
    hours = corr[dates[0]][0]
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for j, hr in enumerate(hours):
        ax.plot(t, [corr[d][1][j] for d in dates], lw=1.1, color=plt.cm.viridis(j / max(1, len(hours) - 1)),
                label=f'+{hr} h')
    ax.set_ylabel('rms (latent units)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=len(hours), title='correction at window hour', title_fontsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    fig.suptitle('Figure 4. Size of the weak-constraint corrections per cycle (saved, as optimized)', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- golden mode

def compare_golden(a, b, labels):
    L = labels
    lines = [f'# Golden summaries: `{L[0]}` vs `{L[1]}`', '']
    for ca, cb in zip(a['cycles'], b['cycles']):
        same = ca['date'] == cb['date']
        lines += [f'## Cycle {ca["date"]}' if same else
                  f'## Cycle {ca["date"]} (`{L[0]}`) / {cb["date"]} (`{L[1]}`): different cycle intervals, so the '
                  'backgrounds (O-B, first cost) of cycles after the first are forecasts of different lengths', '',
                  f'| | {L[0]} | {L[1]} |', '|---|---|---|',
                  f'| cost, first epoch | {ca["loss"][0]:.1f} | {cb["loss"][0]:.1f} |',
                  f'| cost, last epoch | {ca["loss"][-1]:.1f} | {cb["loss"][-1]:.1f} |',
                  f'| cost reduction | {100 * (1 - ca["loss"][-1] / ca["loss"][0]):.1f}% | '
                  f'{100 * (1 - cb["loss"][-1] / cb["loss"][0]):.1f}% |',
                  f'| Jo ps, last epoch, sum over slots | {sum(ca["jo_per_slot_last"]):.1f} | '
                  f'{sum(cb["jo_per_slot_last"]):.1f} |']
        if 'jo_raobs_per_slot_last' in ca and 'jo_raobs_per_slot_last' in cb:
            lines.append(f'| Jo raobs, last epoch, sum over slots | {sum(ca["jo_raobs_per_slot_last"]):.1f} | '
                         f'{sum(cb["jo_raobs_per_slot_last"]):.1f} |')
        for kind in ('background', 'analysis'):
            ra = _pool_slots(ca['obs']['psobs'][kind])
            rb = _pool_slots(cb['obs']['psobs'][kind])
            lines.append(f'| ps {"O-B" if kind == "background" else "O-A"} rms over the window (hPa) | '
                         f'{ra:.4f} | {rb:.4f} |')
        for var in sorted(set(ca['obs'].get('raobs', {})) & set(cb['obs'].get('raobs', {}))):
            for kind in ('background', 'analysis'):
                ra = _pool_slots(ca['obs']['raobs'][var][kind])
                rb = _pool_slots(cb['obs']['raobs'][var][kind])
                lines.append(f'| raob {var} {"O-B" if kind == "background" else "O-A"} rms, all levels | '
                             f'{ra:.4f} | {rb:.4f} |')
        for corr, lab in ((ca.get('corrections'), L[0]), (cb.get('corrections'), L[1])):
            if corr:
                lines.append(f'| {lab} corrections rms at ' + ', '.join(f'+{h} h' for h in corr['hours']) + ' | '
                             + ('' if lab == L[1] else ', '.join(f'{v:.3g}' for v in corr['rms'])) + ' | '
                             + (', '.join(f'{v:.3g}' for v in corr['rms']) if lab == L[1] else '') + ' |')
        lines.append('')
    za, zb = a['log']['z500err'], b['log']['z500err']
    lines += ['## z500 rms error vs ERA5 printed by the driver (m): NH, TR, SH, GL', '',
              f'| | cycle | {L[0]} | {L[1]} |', '|---|---|---|---|']
    for key in ('bg_t0', 'before', 'after'):
        for i, (ra, rb) in enumerate(zip(za.get(key, []), zb.get(key, []))):
            lines.append(f'| {key} | {i} | ' + ' '.join(f'{v:.2f}' for v in ra) + ' | '
                         + ' '.join(f'{v:.2f}' for v in rb) + ' |')
    return '\n'.join(lines)


def _pool_slots(d):
    """rms over all slots of a golden obs block {'used': [...], 'innov_rms': [...]}
    (per slot or per level)."""
    n = np.array(d['used'], float)
    r = np.array([np.nan if v is None else v for v in d['innov_rms']], float)
    ok = (n > 0) & np.isfinite(r)
    return float(np.sqrt((n[ok] * r[ok] ** 2).sum() / n[ok].sum())) if ok.any() else float('nan')


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['scores', 'golden'])
    ap.add_argument('files', nargs='+')
    ap.add_argument('--labels', nargs='+')
    ap.add_argument('--out', help='scores: output prefix (DIR/name) for the .md and the figures')
    ap.add_argument('--block', type=int, default=16, help='bootstrap block length in cycles (16 = 4 days)')
    ap.add_argument('--wc-rundir', help='scores: the weak-constraint run directory, for Figure 4')
    ap.add_argument('--suffix', default='120h_50it')
    a = ap.parse_args(argv)
    labels = a.labels or [os.path.splitext(os.path.basename(f))[0] for f in a.files]
    if len(labels) != len(a.files):
        ap.error('one label per file')
    if a.mode == 'golden':
        if len(a.files) != 2:
            ap.error('golden compares two summaries')
        with open(a.files[0]) as f, open(a.files[1]) as g:
            print(compare_golden(json.load(f), json.load(g), labels))
        return 0
    if not a.out or len(a.files) < 2:
        ap.error('scores needs --out and at least two files')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    runs = [load_scores(f) for f in a.files]
    res, parts = compare_scores(runs, labels, a.block)
    print(write_markdown(res, a.out + '.md', a.block, a.files))
    fig_rmse_change(res, a.out + '_fig1_rmse_change.png')
    fig_timeseries(res, parts, a.out + '_fig2_timeseries.png')
    fig_raob_profiles(res, a.out + '_fig3_raob_profiles.png')
    if a.wc_rundir:
        corr = wc_corrections(a.wc_rundir, a.suffix)
        if corr:
            fig_corrections(corr, a.out + '_fig4_corrections.png')
    with open(a.out + '.json', 'w') as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
