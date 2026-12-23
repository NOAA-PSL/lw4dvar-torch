"""The T1-TEND2Z golden test (tests/gpu/aifs_t1tend2z_golden.py): two 6-h
cycles of the full solver with the real 37-level AIFS model on a GPU, for
surface pressure alone (`ps`), for every observation type (`all`) and for
both with weak-constraint 4D-Var (`wc_ps`, `wc`), compared with
tests/data/golden/aifs_t1tend2z_{ps,all,wc,wc_ps}.json.

Marked `gpu`: never run by `make check` or CI. Run it on an Ursa H100 (the
GPU the golden files come from), in the aifs3-r2t1 venv:
  sbatch slurm/run_golden_aifs_t1tend2z.sh check
or with pytest in an env that has it: pytest -m gpu tests/gpu.

The CPU tests below (in `make check`) check that all variants' configs pass
the solver's config validation, and that the tracked reference-run configs
(configs/config_golden_aifs_t1tend2z_{ps,all,wc,wc_ps}.yml) match the harness.
"""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'golden')]
import aifs_t1tend2z_golden as golden  # noqa: E402
from golden_compare import compare, report  # noqa: E402


@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_configs_load(tmp_path, variant):
    import long_window_4dvar_utils as utils
    path, exp, windows = golden.config(tmp_path, variant, '/nonexistent/t1-tend2z.ckpt')
    loaded, loaded_windows = utils.load_config(path)
    assert loaded['hydrostatic_rebuild_z'] and loaded['reset_sp_from_z']
    assert loaded.get('raobs_enabled', False) == (variant in ('all', 'wc'))
    assert bool(loaded.get('weak_constraint')) == (variant in ('wc', 'wc_ps'))
    for name in loaded_windows:
        utils.get_window(dict(loaded), name, loaded_windows)


@pytest.mark.parametrize('variant', golden.variants('jan2015'))
def test_jan2015_configs_load(tmp_path, variant):
    """The 2015 case: the same settings as the golden runs, 2015 inputs, and
    `rad` = `all` + the three radiance sensors."""
    import long_window_4dvar_utils as utils
    path, exp, windows = golden.config(tmp_path, variant, '/nonexistent/t1-tend2z.ckpt', case='jan2015')
    loaded, _ = utils.load_config(path)
    assert exp['sdate'] == '2015-01-01T00' and 'aifs_zarr_paths' not in exp
    base = 'all' if variant == golden.RAD_VARIANT else variant
    _, exp_g, windows_g = golden.config(tmp_path, base, '/nonexistent/t1-tend2z.ckpt')
    differ = {k for k in exp.keys() | exp_g.keys() if exp.get(k) != exp_g.get(k)}
    assert differ == {'sdate', 'exp_name', 'aifs_zarr_paths', 'observations'} and windows == windows_g
    sensors = set(golden.RAD_SENSORS) if variant == golden.RAD_VARIANT else set()
    assert set(exp['observations']) - set(exp_g['observations']) == sensors
    import radiance_obs
    assert set(radiance_obs.enabled_sensors(loaded)) == sensors


@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_tracked_configs_match_harness(variant):
    """configs/config_golden_aifs_t1tend2z_*.yml are the `ref` run's configs as
    the harness builds them; rewrite them with
    `python tests/gpu/aifs_t1tend2z_golden.py configs` after changing it."""
    import yaml
    import long_window_4dvar_utils as utils
    path = golden.tracked_config_path(variant)
    with open(path) as f:
        tracked = yaml.safe_load(f)
    exp, windows = golden.tracked_config(variant)
    assert tracked == {'exp': exp, 'windows': windows}, (
        f'{path} differs from the harness; rewrite it: python tests/gpu/aifs_t1tend2z_golden.py configs')
    loaded, loaded_windows = utils.load_config(path)
    assert loaded['n_init'] == golden.REF_CYCLES
    for name in loaded_windows:
        utils.get_window(dict(loaded), name, loaded_windows)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_aifs_t1tend2z(tmp_path, variant):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    try:
        ckpt = golden.checkpoint_path()
    except FileNotFoundError as e:
        pytest.skip(f'T1-TEND2Z checkpoint not found: {e}')
    rc, log, exp, windows, out = golden.run(tmp_path, variant, ckpt)
    assert rc == 0, log[-4000:]
    with open(golden.golden_path(variant)) as f:
        expected = json.load(f)
    mismatches = compare(expected, golden.summarize(exp, windows, out, log), golden.tolerance)
    assert not mismatches, report(mismatches)
