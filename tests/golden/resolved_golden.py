"""Every config default, frozen: the resolved config (src/resolved_config.py)
of a minimal config per backend, with every observation type it supports on.
tests/golden/test_resolved_defaults.py compares it with
tests/data/golden/resolved_defaults.yml. After an intended change:

    python tests/golden/resolved_golden.py
"""

import os
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))

import long_window_4dvar_utils as utils  # noqa: E402
import radiance_obs  # noqa: E402
import resolved_config  # noqa: E402

PATH = os.path.join(os.path.dirname(HERE), 'data', 'golden', 'resolved_defaults.yml')
WINDOW = {'n_verif': 4, 'dt_verif': 6, 'learn_rate': 1e-3, 'weight_decay': 0.0, 'max_epoch': 10,
          'warmup_steps': 0, 'start_factor': 1.0, 'end_factor': 1.0, 'suffix': ''}
# what load_config requires of each backend, and the switches that bring in more defaults
BACKENDS = {
    'aifs': {'weak_constraint': {'every_hours': 12}}, 'aurora': {}, 'fcn3': {}, 'sfno': {},
    'ace2': {'jb_samples': 'samples.pt'},
    'ngcm': {'ngcm_exp': 'exp', 'ngcm_step': 1, 'ngcm_data': 'data'},
    'neuralgcm': {'neuralgcm_checkpoint': 'ckpt', 'neuralgcm_input_dir': 'in'},
    'graphcast': {'graphcast_checkpoint': 'ckpt', 'graphcast_stats_dir': 'stats', 'graphcast_input_dir': 'in'},
}


def minimal_config(backend):
    observations = {'psobs': {'path': 'psobs'}}
    if backend in utils.RAOBS_SUPPORTED_BACKENDS:
        observations['raobs'] = {'enabled': True}
    if backend in utils.AIRCRAFT_SUPPORTED_BACKENDS:
        observations['aircraft'] = {'enabled': True, 'path': 'aircraft', 'bias_correction': {'enabled': True}}
    if backend in radiance_obs.SUPPORTED_BACKENDS:
        observations.update({s: {'enabled': True, 'path': s, 'bundle': s + '.pt'} for s in radiance_obs.SENSORS})
    return {'exp': {'model_backend': backend, 'exp_name': 'defaults', 'path_output': '', 'observations': observations,
                    **BACKENDS[backend]}, 'windows': {'1': dict(WINDOW)}}


def build():
    """{backend: resolved exp}: 'aifs' in full, the others where they differ
    from it (`only_in_aifs`: the keys they do not have, sensors aside)."""
    full = {}
    with tempfile.TemporaryDirectory() as tmp:
        for backend in BACKENDS:
            path = os.path.join(tmp, backend + '.yml')
            with open(path, 'w') as f:
                yaml.safe_dump(minimal_config(backend), f)
            full[backend] = resolved_config.resolve(*utils.load_config(path))['exp']
    aifs = full['aifs']
    out = {'aifs': aifs}
    for backend, exp in full.items():
        if backend != 'aifs':
            out[backend] = {k: v for k, v in exp.items() if k not in aifs or aifs[k] != v}
            out[backend]['only_in_aifs'] = sorted(
                k for k in aifs if k not in exp and not k.startswith(tuple(s + '_' for s in radiance_obs.SENSORS)))
    return out


def write():
    with open(PATH, 'w') as f:
        f.write('# config defaults per backend; written by tests/golden/resolved_golden.py\n')
        f.write(resolved_config.to_yaml(build()))
    return PATH


if __name__ == '__main__':
    print(f'wrote {write()}')
