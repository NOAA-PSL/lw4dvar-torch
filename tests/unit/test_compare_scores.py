"""diagnostics/compare_scores.py: the paired block-bootstrap interval of the rmse change."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'diagnostics'))
from compare_scores import block_bootstrap_ratio  # noqa: E402


def _change(mb, me):
    return 100 * (np.sqrt(me.mean() / mb.mean()) - 1)


def test_interval_contains_estimate_with_few_cycles():
    # 31 cycles, block 16, the change only in the first and last 4 cycles: the old non-circular
    # resample under-drew the ends, and its interval [0, 6.6] missed the estimate +7.5%
    n = 31
    mb = np.ones(n)
    me = np.ones(n)
    me[:4] = me[-4:] = 1.6
    lo, hi = block_bootstrap_ratio(mb, me, 16)
    assert lo <= _change(mb, me) <= hi
    assert hi > lo


def test_identical_runs_give_zero_interval():
    mb = np.linspace(1, 2, 40)
    lo, hi = block_bootstrap_ratio(mb, mb.copy(), 8)
    assert abs(lo) < 1e-9 and abs(hi) < 1e-9


def test_constant_ratio_is_exact():
    mb = np.random.default_rng(0).random(50) + 0.5
    lo, hi = block_bootstrap_ratio(mb, 1.21 * mb, 16)
    assert np.allclose([lo, hi], 10.0)
