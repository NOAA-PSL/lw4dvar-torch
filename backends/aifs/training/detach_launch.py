"""anemoi-training launcher with an optional detached rollout (2026-11-28).

ANEMOI_DETACH_ROLLOUT=1: every input state built by the forecaster task's
advance_input (prediction of step N fed back as input of step N+1) is detached
from the autograd graph. The loss at step N+1 then trains the model to handle
its own outputs as inputs, but does not reach back into step N, so there is no
incentive to blur step N to lower the later loss. This mirrors fme/ACE2's
use_gradient_accumulation rollout. Unset/0: stock anemoi (full backprop).

Runs on every srun rank: python detach_launch.py train --config-name=training ...
"""
import logging
import os
import sys

from anemoi.training.tasks import forecaster

LOG = logging.getLogger('detach_launch')

if os.environ.get('ANEMOI_DETACH_ROLLOUT', '0') == '1':
  _orig = forecaster.BaseForecaster.advance_input

  def advance_input(self, *args, **kwargs):
    x = _orig(self, *args, **kwargs)
    return {name: t.detach() for name, t in x.items()}

  forecaster.BaseForecaster.advance_input = advance_input
  print('detach_launch: ROLLOUT DETACHED between steps', flush=True)
else:
  print('detach_launch: stock rollout (full backprop)', flush=True)

from anemoi.training.__main__ import main  # noqa: E402

sys.argv[0] = 'anemoi-training'
sys.exit(main())
