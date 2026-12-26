"""The T1-TEND2Z golden test (tests/gpu/aifs_t1tend2z_golden.py): two 6-h
cycles of the full solver with the real 37-level AIFS model on a GPU, for
surface pressure alone (`ps`), for every observation type (`all`) and for
both with weak-constraint 4D-Var (`wc_ps`, `wc`), compared with
the golden files of the GPU it runs on: tests/data/golden/
aifs_t1tend2z_{ps,all,wc,wc_ps}.json (H100, GH200) or ..._mi300x.json.

Marked `gpu`: never run by `make check` or CI. Run it on an Ursa H100,
GH200 or MI300X:
  sbatch slurm/run_golden_aifs_t1tend2z.sh check
or with pytest in an env that has it: pytest -m gpu tests/gpu.

The CPU tests below (in `make check`) check that all variants' configs pass
the solver's config validation, and that the tracked reference-run configs
(configs/config_golden_aifs_t1tend2z_{ps,all,wc,wc_ps}.yml) match the harness.
"""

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


@pytest.mark.parametrize('case, sdate', [('jan2015', '2015-01-01T00'), ('may2015', '2015-05-01T00')])
@pytest.mark.parametrize('variant', golden.variants('jan2015'))
def test_2015_configs_load(tmp_path, variant, case, sdate):
    """The 2015 cases: the same settings as the golden runs, 2015 inputs, and
    `rad` = `all` + the three radiance sensors."""
    import long_window_4dvar_utils as utils
    path, exp, windows = golden.config(tmp_path, variant, '/nonexistent/t1-tend2z.ckpt', case=case)
    loaded, _ = utils.load_config(path)
    assert exp['sdate'] == sdate and golden.cycle_dates(case)[0] == sdate and 'aifs_zarr_paths' not in exp
    base = 'all' if variant in golden.RAD_VARIANTS else variant
    _, exp_g, windows_g = golden.config(tmp_path, base, '/nonexistent/t1-tend2z.ckpt')
    differ = {k for k in exp.keys() | exp_g.keys() if exp.get(k) != exp_g.get(k)}
    assert differ == {'sdate', 'exp_name', 'aifs_zarr_paths', 'observations'} and windows == windows_g
    sensors = set(golden.RAD_SENSORS) if variant in golden.RAD_VARIANTS else set()
    assert set(exp['observations']) - set(exp_g['observations']) == sensors
    import radiance_obs
    assert set(radiance_obs.enabled_sensors(loaded)) == sensors


def test_rad_varbc_differs_from_rad_only_in_the_bias_correction(tmp_path):
    """`rad_varbc` = `rad` with raw-Tb obs files, decoders and error tables, and
    `varbc` in place of `scene_bc`: same channels, QC and held-out AMSU-A."""
    rad, new = (golden.config(tmp_path, v, '/nonexistent/t1-tend2z.ckpt', case='jan2015')[1]['observations']
                for v in ('rad', 'rad_varbc'))
    differ = {name: {k for k in rad[name].keys() | new[name].keys() if rad[name].get(k) != new[name].get(k)}
              for name in rad}
    assert differ == {'psobs': set(), 'raobs': set(), 'amsua': set(),
                      'atms': {'path', 'bundle', 'oberr_table', 'corr_r', 'scene_bc', 'varbc'},
                      'iasi': {'path', 'bundle', 'corr_r', 'varbc'}}
    assert not any({'scene_bc', 'extra_bc'} & set(new[s]) for s in golden.RAD_SENSORS)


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


@pytest.mark.parametrize('name, family', [('NVIDIA H100 NVL', 'h100'), ('NVIDIA GH200 480GB', 'h100'),
                                          ('AMD Instinct MI300X', 'mi300x'), ('NVIDIA A100-SXM4-80GB', None), ('', None)])
def test_gpu_family(name, family):
    assert golden.gpu_family(name) == family


@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_sets_are_the_same_case(variant):
    """The H100 and MI300X golden files hold the same run: config, checkpoint and layout."""
    h100, mi300x = golden.load_golden(variant, 'h100'), golden.load_golden(variant, 'mi300x')
    assert set(h100) == set(mi300x)
    assert h100['config'] == mi300x['config'] and h100['checkpoint_sha256'] == mi300x['checkpoint_sha256']


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize('variant', golden.VARIANTS)
def test_golden_aifs_t1tend2z(tmp_path, variant):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    family = golden.gpu_family(golden.gpu_name())
    if family is None:
        pytest.skip(f'no golden files for {golden.gpu_name()!r}')
    try:
        ckpt = golden.checkpoint_path()
    except FileNotFoundError as e:
        pytest.skip(f'T1-TEND2Z checkpoint not found: {e}')
    rc, log, exp, windows, out = golden.run(tmp_path, variant, ckpt)
    assert rc == 0, log[-4000:]
    mismatches = compare(golden.load_golden(variant, family), golden.summarize(exp, windows, out, log), golden.tolerance)
    assert not mismatches, report(mismatches)
