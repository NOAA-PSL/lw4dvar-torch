"""Draws docs/figures/weak_constraint_cycling.png (docs/weak_constraint.md):
where the weak-constraint corrections sit in a window, and how they are handed off
and carried from cycle to cycle. Numbers are those of a 96 h window cycled
every 24 h with weak_constraint.every_hours: 24.

    python docs/figures/plot_weak_constraint.py
"""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

WINDOW, DT_INIT, EVERY, STEP = 96, 24, 24, 6
CORRECTIONS = list(range(EVERY, WINDOW, EVERY))            # 24, 48, 72
N_CYCLES = 3
BLUE, ORANGE, GREY, GREEN = '#2f6db5', '#d9731a', '#8a8a8a', '#2e8b57'


def arrow(ax, xy0, xy1, color, style='-|>', ls='-', lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch(xy0, xy1, arrowstyle=style, mutation_scale=11, color=color,
                                 linestyle=ls, lw=lw, connectionstyle=f'arc3,rad={rad}'))


def timeline(ax):
    """Top: the cycles' windows on a common time axis."""
    for k in range(N_CYCLES):
        t0, y = k * DT_INIT, N_CYCLES - 1 - k
        ax.add_patch(plt.Rectangle((t0, y - 0.18), WINDOW, 0.36, fc='#eef2f8', ec=GREY, lw=0.8))
        for s in range(0, WINDOW + 1, STEP):           # model steps
            ax.plot([t0 + s] * 2, [y - 0.18, y - 0.10], color=GREY, lw=0.5)
        ax.text(t0 - 2, y, f'cycle {k}\n(start t$_0$+{t0} h)', ha='right', va='center', fontsize=8.5)
        # window-start increment on step 1 (0 -> 6 h); the analysis is valid at +6 h
        ax.annotate('', xy=(t0 + STEP, y + 0.05), xytext=(t0, y + 0.05),
                    arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2))
        ax.plot(t0 + STEP, y + 0.05, 'o', color=BLUE, ms=4)
        # corrections on the step arriving at each correction hour
        for i, h in enumerate(CORRECTIONS):
            ax.annotate('', xy=(t0 + h, y + 0.05), xytext=(t0 + h - STEP, y + 0.05),
                        arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=2))
            ax.text(t0 + h - STEP / 2, y + 0.22, rf'$\eta_{i + 1}$', color=ORANGE, ha='center', fontsize=9)
        ax.text(t0 + STEP / 2, y + 0.22, r'$\delta x_0$', color=BLUE, ha='center', fontsize=9)
        if k + 1 < N_CYCLES:
            # hand-off: the analysis advanced WITH eta_1 to +dt_init is the next background
            arrow(ax, (t0 + DT_INIT, y - 0.2), (t0 + DT_INIT, y - 0.8), GREEN, lw=1.8)
            # carry: eta_{i+1} of this cycle -> first guess of eta_i of the next (same valid time)
            for i, h in enumerate(CORRECTIONS[1:]):
                arrow(ax, (t0 + h - 1, y - 0.2), (t0 + h - 1, y - 0.8), ORANGE, ls='--', lw=1.0)
            ax.text(t0 + DT_INIT + 1.5, y - 0.5, 'hand-off', color=GREEN, fontsize=8, va='center')
            ax.text(t0 + CORRECTIONS[-1] + 1.5, y - 0.5, 'carry', color=ORANGE, fontsize=8, va='center')
            ax.text(t0 + DT_INIT + CORRECTIONS[-1] - STEP, y - 0.5, r'new $\eta_3$: first guess 0',
                    color=ORANGE, fontsize=8, va='center', ha='left')
    ax.set_xlim(-34, (N_CYCLES - 1) * DT_INIT + WINDOW + 4)
    ax.set_ylim(-0.6, N_CYCLES - 0.45)
    ax.set_yticks([])
    ax.set_xticks(range(0, (N_CYCLES - 1) * DT_INIT + WINDOW + 1, 24))
    ax.set_xlabel('time (h after cycle 0 start)')
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.set_title('Where the controls sit, and what passes to the next cycle', fontsize=10, loc='left')


def trajectory(ax):
    """Bottom: one variable along cycle 0's window. Between corrections the model
    runs freely (smooth); each correction is a step change on one model step."""
    import numpy as np
    drift = 0.03                                         # model error: the free model drifts away
    t = np.linspace(0, WINDOW, 193)
    truth = 0.5 * np.sin(2 * np.pi * (t + 10) / 110)
    x0 = truth[0] + 0.45                                 # background error at the window start
    bg = truth + 0.45 + drift * t
    ax.plot(t, truth, color='k', lw=1, label='truth (what the obs see)')
    ax.plot(t, bg, color=GREY, lw=1.2, ls='--', label='background: free model from the prior')
    # analysis: delta x_0 on step 1 removes the initial error; each correction removes
    # the drift accumulated since the previous one
    edges = [0, STEP] + CORRECTIONS + [WINDOW]
    label = 'analysis: increment + corrections'
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t <= b)
        if a == 0:                                       # step 1 ramps from the prior onto the analysis
            seg = truth[m] + 0.45 * (1 - t[m] / STEP) + drift * t[m]
        else:
            last = max(h for h in [STEP] + CORRECTIONS if h <= a)
            seg = truth[m] + drift * (t[m] - last + (STEP if last == STEP else 0))
            if b in CORRECTIONS:                               # the correction's own step
                w = np.clip((t[m] - (b - STEP)) / STEP, 0, 1)
                seg = seg - w * drift * (b - last + (STEP if last == STEP else 0))
        ax.plot(t[m], seg, color=BLUE, lw=1.8, label=label)
        label = None
    for i, h in enumerate(CORRECTIONS):
        y = np.interp(h - STEP, t, truth) + drift * (h - STEP - (0 if i == 0 else CORRECTIONS[i - 1]) + (STEP if i == 0 else 0))
        ax.annotate('', xy=(h, np.interp(h, t, truth)), xytext=(h - STEP, y),
                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.6))
        ax.text(h - STEP / 2, y + 0.12, rf'$\eta_{i + 1}$', color=ORANGE, fontsize=9, ha='center')
    ax.annotate('', xy=(STEP, np.interp(STEP, t, truth) + drift * STEP), xytext=(0, x0),
                arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.6))
    ax.text(1, x0 + 0.12, r'$\delta x_0$', color=BLUE, fontsize=9)
    ax.plot(STEP, np.interp(STEP, t, truth) + drift * STEP, 'o', color=BLUE, ms=5)
    ax.annotate('analysis valid at +6 h\n(optimal_inputs)', xy=(STEP, np.interp(STEP, t, truth) + drift * STEP),
                xytext=(STEP + 2, -1.05), color=BLUE, fontsize=8.5,
                arrowprops=dict(arrowstyle='-', color=BLUE, lw=0.8))
    yh = np.interp(DT_INIT, t, truth)
    ax.plot(DT_INIT, yh, 'o', color=GREEN, ms=8, mfc='none', mew=2)
    ax.annotate('cycle 1 background:\nthis state, after $\\eta_1$', xy=(DT_INIT, yh), xytext=(DT_INIT + 5, -1.05),
                color=GREEN, fontsize=8.5, arrowprops=dict(arrowstyle='-', color=GREEN, lw=0.8))
    ye = np.interp(WINDOW, t, truth) + drift * (WINDOW - CORRECTIONS[-1])
    ax.plot(WINDOW, ye, 's', color=BLUE, ms=5)
    ax.annotate('window end\n(wcend_inputs)', xy=(WINDOW, ye), xytext=(WINDOW - 14, -1.05), color=BLUE,
                fontsize=8.5, arrowprops=dict(arrowstyle='-', color=BLUE, lw=0.8))
    ax.set_xticks(range(0, WINDOW + 1, 24))
    ax.set_xlim(-2, WINDOW + 4)
    ax.set_ylim(-1.2, 3.8)
    ax.set_yticks([])
    ax.set_xlabel('hours into cycle 0 window')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.set_title('One cycle (schematic): the corrections remove the model drift as it accumulates', fontsize=10, loc='left')


def main():
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7.2), gridspec_kw={'height_ratios': [1.15, 1]})
    timeline(a)
    trajectory(b)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weak_constraint_cycling.png')
    fig.savefig(out, dpi=110)
    print(out, os.path.getsize(out), 'bytes')


if __name__ == '__main__':
    main()
