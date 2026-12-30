"""The T1-TEND2Z golden runs (GPU, Ursa): their configs, the run itself
(src/long_window_4dvar.py in a subprocess, as a user runs it) and the golden
summary of their outputs. Shared by tests/gpu/test_golden_aifs_t1tend2z.py
and `python tests/gpu/aifs_t1tend2z_golden.py {run,check,regen}`.

Four variants, all two 6-h cycles from 2025-12-01T00 (recent enough for
modern instruments) with the settings of our Jan-Jun 2015 T1-TEND2Z
cycling (5-day window, 50 iterations, obs-density Jo weights,
jc_ps_weight 25, the hydrostatic reset of each analysis):
  * `ps`: surface pressure only;
  * `all`: every observation type the solver assimilates (now surface
    pressure and radiosonde t, u, v, q). A PR that adds an observation type
    adds it here (and so to `wc`) and regenerates both golden files;
  * `wc`: `all` with weak-constraint 4D-Var (`exp.weak_constraint`, the
    settings of our 2015 T1 cycling: a model-error correction every 24 h,
    learn_rate_factor 0.75, weight_decay 1e-3; docs/weak_constraint.md).
    That is its only difference from `all`;
  * `wc_ps`: `ps` with the same weak constraint, its only difference from `ps`.

The model is T1-TEND2Z (37-level O96 AIFS, step 100000), pinned by sha256.
It runs in bf16 on the GPU, but on Ursa's H100 NVL repeat runs are bitwise
identical (same GPU and across nodes), so `tolerance` is tight. MI300X also
reproduces itself but not the H100, so there are two sets of golden files:
aifs_t1tend2z_<variant>.json from H100 (GH200 reproduces them) and
aifs_t1tend2z_<variant>_mi300x.json from MI300X. `check` and `regen` use the
set of the GPU they run on (`gpu_family`).

Two more cases, `--case jan2015` and `--case may2015`, run the same variants
from 2015-01-01T00 and 2015-05-01T00 and add `rad`: `all` with satellite radiances (ATMS and IASI in the cost, AMSU-A
held out; docs/radiances.md), and `rad_varbc`: `rad` on raw brightness temperatures with online bias correction
(`varbc`). Their obs files exist for 2015 but not for December 2025. They have no committed golden files: `run` writes the summaries of
a code version, and `compare` tests two versions run on the same GPU type.

Every case also has two aircraft variants, without golden files either (`check`
and `regen` cover the four above): `acft`, `all` plus aircraft t, u, v, q (the
observations.aircraft block of configs/config_test_aifs_t1tend2z_aircraft.yml,
every setting at its default: GDASApp QC and errors, the below-surface check
on, density_control and VarBC off), and `acft_varbc`, `acft` with its VarBC on
(bias_correction.enabled, hessian_factor from the overlap: 0.05).

Machine-specific inputs, overridable by environment variables:
  LW4DVAR_T1TEND2Z_CKPT     the checkpoint (sha256-checked)
  LW4DVAR_PREPBUFR_PARQUET  the normalized PREPBUFR parquet archive (2025-12 on)
  LW4DVAR_ACFT_PARQUET      the acft_profiles PREPBUFR parquet archive (aircraft; 2015-01..10, 2025-12 on)
  LW4DVAR_T1TEND2Z_ZARRS    the directory of the 2024+ O96 zarrs (ZARRS)
ICs, verification and forcings are read as from the checkpoint's training
zarrs (training_zarr.py), but those end in 2023: `aifs_zarr_paths` swaps in
S. Frolov's extensions for 2024-01-01..2026-12-05, built with the same
recipes from ARCO-ERA5 (v8ext rebuilds the v8 variables T1-TEND2Z selects).
See docs/golden_t1tend2z.md.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta

import numpy as np
import xarray as xr
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLDEN_DIR = os.path.join(REPO_ROOT, 'tests', 'data', 'golden')
VARIANTS = ('ps', 'all', 'wc', 'wc_ps')
# the weak constraint of `wc` (on `all`) and `wc_ps` (on `ps`): the settings of our Jan-Jun 2015 T1 cycling (docs/weak_constraint.md)
WEAK_CONSTRAINT = {'every_hours': 24, 'learn_rate_factor': 0.75, 'weight_decay': 1.0e-3}

CHECKPOINT = {
    'name': 't1-tend2z-step100000-inference.ckpt',
    'path': '/scratch4/BMC/gsienkf/whitaker/golden/t1-tend2z-step100000-inference.ckpt',
    'sha256': '38aaed988db52bbb1e3a2f243102e2d23979a32ece0aaba2730d85464104ab64',
}
PARQUET = '/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/lw4dvar-torch-dev/parquet_data/observations/prepbufr_parquet'
SDATE, N_CYCLES, WINDOW_H, EPOCHS = '2025-12-01T00', 2, 120, 50
# S. Frolov's extensions of the checkpoint's training zarrs, 2024-01-01T00..2026-12-05T18 (same recipes;
# v8ext rebuilds v8's variables from ARCO-ERA5; docs/golden_t1tend2z.md)
ZARRS = '/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks'
ZARR_SPAN = '2024-01-01T00-2026-12-05T18'
# the checkpoint's training zarrs (by base name) -> their 2024+ extensions under ZARRS
ZARR_STANDINS = {
    'era5-o96-1979-2023-6h-v8.zarr': f'era5-o96-v8ext-{ZARR_SPAN}.zarr',
    'era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr': f'era5-o96-37lev-{ZARR_SPAN}-s4.zarr',
    'era5-o96-stl1-1979-01-01T00-2023-12-31T18.zarr': f'era5-o96-stl1-{ZARR_SPAN}.zarr',
}
# the 2015 cases: the prepbufr archive of 2015; ICs, verification and forcings straight from the training zarrs
SDATES_2015 = {'jan2015': '2015-01-01T00', 'may2015': '2015-05-01T00'}
CASES = ('dec2025', *SDATES_2015)
PARQUET_2015 = '/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/lw4dvar-torch-dev/prepbufr_to_parquet/data/prepbufr_parquet'
# 2015 cases only: `all` + the observations.<sensor> blocks of these configs
RAD_VARIANTS = {'rad': 'config_test_aifs_t1tend2z_radiances.yml',
                'rad_varbc': 'config_test_aifs_t1tend2z_radiances_varbc.yml'}
RAD_SENSORS = ('atms', 'amsua', 'iasi')
# every case: `all` + the observations.aircraft block of ACFT_CONFIG, read from LW4DVAR_ACFT_PARQUET
# (default ACFT_PARQUET); `acft_varbc` also turns its VarBC on. No golden files (not in VARIANTS).
ACFT_VARIANTS = ('acft', 'acft_varbc')
ACFT_CONFIG = os.path.join(REPO_ROOT, 'configs', 'config_test_aifs_t1tend2z_aircraft.yml')
ACFT_PARQUET = '/scratch4/BMC/gsienkf/Bo.Huang/expCodes/ML/lw4dvar-torch-dev/parquet_data/observations/' \
               'prepbufr_acft_profiles_parquet'
CYCLE_DATES = tuple((datetime.strptime(SDATE, '%Y-%m-%dT%H') + timedelta(hours=6 * k)).strftime('%Y-%m-%dT%H')
                    for k in range(N_CYCLES))
REF_CYCLES = 124   # the reference run: December 2025 (one month of 6-h cycles from SDATE)
# analysis-forecast fields summarized at each output time: (file variable, level or None)
FORECAST_FIELDS = (('z', 500), ('t', 850), ('u', 250), ('q', 850), ('sp', None))


def zarr_paths():
    """`exp.aifs_zarr_paths`: the checkpoint's training zarrs -> their 2024+ extensions."""
    root = os.environ.get('LW4DVAR_T1TEND2Z_ZARRS', ZARRS)
    return {name: os.path.join(root, standin) for name, standin in ZARR_STANDINS.items()}


def gpu_family(name):
    """Which set of golden files a GPU reproduces: 'h100' (H100, and GH200 bit for bit: check all,
    job 29171990, 2026-12-15), 'mi300x', or None (no golden files)."""
    if 'H100' in name or 'GH200' in name:
        return 'h100'
    return 'mi300x' if 'MI300X' in name.upper() else None


def golden_path(variant, family='h100'):
    suffix = '' if family == 'h100' else f'_{family}'
    return os.path.join(GOLDEN_DIR, f'aifs_t1tend2z_{variant}{suffix}.json')


def load_golden(variant, family='h100'):
    """The golden summary, without its `generated_on` stamp (GPU, commit, job), which is not compared."""
    with open(golden_path(variant, family)) as f:
        golden = json.load(f)
    golden.pop('generated_on', None)
    return golden


def _generated_on(gpu):
    commit = subprocess.run(['git', 'describe', '--always', '--dirty', '--exclude', '*'], cwd=REPO_ROOT,
                            capture_output=True, text=True).stdout.strip()
    return {'gpu': gpu, 'commit': commit, 'slurm_job': os.environ.get('SLURM_JOB_ID', '')}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_path(verify=True):
    path = os.environ.get('LW4DVAR_T1TEND2Z_CKPT', CHECKPOINT['path'])
    if verify:
        got = _sha256(path)
        assert got == CHECKPOINT['sha256'], f"{path}: sha256 {got} != pinned {CHECKPOINT['sha256']}"
    return path


def cycle_dates(case='dec2025'):
    if case == 'dec2025':
        return CYCLE_DATES
    t0 = datetime.strptime(SDATES_2015[case], '%Y-%m-%dT%H')
    return tuple((t0 + timedelta(hours=6 * k)).strftime('%Y-%m-%dT%H') for k in range(N_CYCLES))


def variants(case='dec2025'):
    return VARIANTS + ACFT_VARIANTS + (tuple(RAD_VARIANTS) if case in SDATES_2015 else ())


def aircraft_block(variant):
    """The observations.aircraft block of an aircraft variant: ACFT_CONFIG's,
    with the archive path from LW4DVAR_ACFT_PARQUET (default ACFT_PARQUET),
    and for `acft_varbc` the VarBC on, everything else at its defaults."""
    with open(ACFT_CONFIG) as f:
        block = dict(yaml.safe_load(f)['exp']['observations']['aircraft'])
    block['path'] = os.environ.get('LW4DVAR_ACFT_PARQUET', ACFT_PARQUET)
    if variant == 'acft_varbc':
        block['bias_correction'] = {'enabled': True}
    return block


def config(workdir, variant, ckpt, overrides=None, case='dec2025'):
    """Write the variant's config under workdir; returns (path, exp, windows).
    `overrides` ({'exp': {...}, 'windows': {...}}) is for planted-change checks."""
    if variant not in variants(case):
        raise ValueError(f'{case}: variant must be one of {variants(case)}, got {variant!r}')
    observations = {'psobs': {
        'path': os.environ.get('LW4DVAR_PREPBUFR_PARQUET', PARQUET), 'nobs_max': 15000, 'use_source_error': True,
    }}
    if variant in ('all', 'wc', *RAD_VARIANTS, *ACFT_VARIANTS):
        # the settings established for AIFS (docs/integrate_multiple_parquetobs_history.md): all four
        # variables, dt_obs/2 time window; error tables, QC and drift corrections at their defaults
        observations['raobs'] = {
            'enabled': True,
            'variables': ['temperature', 'u_component_of_wind', 'v_component_of_wind', 'specific_humidity'],
            'time_tolerance_hours': 3.0,
        }
    if variant in RAD_VARIANTS:
        with open(os.path.join(REPO_ROOT, 'configs', RAD_VARIANTS[variant])) as f:
            rad = yaml.safe_load(f)['exp']['observations']
        observations.update({sensor: rad[sensor] for sensor in RAD_SENSORS})
    if variant in ACFT_VARIANTS:
        observations['aircraft'] = aircraft_block(variant)
    out = os.path.join(str(workdir), 'output') + '/'
    exp = {
        'model_backend': 'aifs',
        'nhrs_back': 48,
        'restart': False,
        'rpath': out + 'restart/',
        'observations': observations,
        'ic_suffix': f'{WINDOW_H}h_{EPOCHS}it',
        'sdate': SDATE,
        'n_init': N_CYCLES,
        'dt_init': 6,
        'save_levs': [1000, 850, 500, 250, 50],
        'cycle': True,
        'hydrostatic_rebuild_z': True,
        'reset_sp_from_z': True,
        'exp_name': f'golden_aifs_t1tend2z_{variant}',
        'model_name': os.path.basename(ckpt),
        'path_model': os.path.dirname(os.path.abspath(ckpt)) + '/',
        'aifs_config': 'backends/aifs/aifs_inference_aifs37.yaml',
        'aifs_ic_source': 'training_zarr',
        'aifs_zarr_paths': zarr_paths(),
        'device': 'cuda',
        'path_output': out,
        'print_every': 1,
        'oberrstart': -1,
        'oberrdeltaperday': 0,
        'control_variables': ['u', 'v', 't', 'z', 'q', 'sp', 'msl', '2t', '2d', '10u', '10v', 'tcw'],
        'checkpoint_stride': 0,
        'obs_density_box_deg': 10.,
        'jc_ps_weight': 25,
        'reset_skt_ocean': True,
        'skt_ocean_lsm_threshold': 0.5,
    }
    if case in SDATES_2015:
        observations['psobs']['path'] = PARQUET_2015
        exp['sdate'] = SDATES_2015[case]
        exp['exp_name'] = f'golden_aifs_t1tend2z_2015_{variant}'
        del exp['aifs_zarr_paths']
    if variant in ('wc', 'wc_ps'):
        exp['weak_constraint'] = dict(WEAK_CONSTRAINT)
    windows = {str(WINDOW_H // 24): {
        'n_verif': WINDOW_H // 6, 'dt_verif': 6, 'dt_obs': 6,
        'learn_rate': 2.0e-3, 'weight_decay': 1.0e-3, 'max_epoch': EPOCHS,
        'warmup_steps': 10, 'start_factor': 0.1, 'end_factor': 1.0,
        'bg_check': 4., 'zthresh': 500., 'zconst': 0.003, 'suffix': '',
    }}
    for key, target in (('exp', exp), ('windows', windows[str(WINDOW_H // 24)])):
        target.update((overrides or {}).get(key, {}))
    os.makedirs(str(workdir), exist_ok=True)
    path = os.path.join(str(workdir), f'config_golden_aifs_t1tend2z_{variant}.yml')
    with open(path, 'w') as f:
        yaml.safe_dump({'exp': exp, 'windows': windows}, f, sort_keys=False)
    return path, exp, windows


REF_OVERRIDES = {'n_init': REF_CYCLES, 'print_every': 10}   # ref: print_every 10 keeps a month's log small


# the candidate config, configs/candidate.yml (docs/candidate.md): this variant of this case's `ref` run
CANDIDATE = ('rad_varbc', 'jan2015')
CANDIDATE_PATH = os.path.join(REPO_ROOT, 'configs', 'candidate.yml')


def tracked_config_path(variant):
    return os.path.join(REPO_ROOT, 'configs', f'config_golden_aifs_t1tend2z_{variant}.yml')


_TRACKED_HEADER = """\
# The T1-TEND2Z golden reference run, variant `{variant}`: December 2025 ({n} 6-h cycles from {sdate}).
# Written by `python tests/gpu/aifs_t1tend2z_golden.py configs` from the test harness
# (tests/gpu/aifs_t1tend2z_golden.py); a CPU test in `make check` fails if the two differ, so change the
# harness and rewrite this file, never edit it by hand. See docs/golden_t1tend2z.md.
#
# The starting point for an experiment against the baseline (a new observing system, an algorithm
# change): copy it, give the copy its own exp_name (and rpath, read only to restart a run: the output
# directory ./output/<exp_name>/), change what the experiment changes, then
#   AIFS3_PYTHON=/scratch4/BMC/gsienkf/whitaker/conda/envs/aifs3-r2t1/bin/python \\
#       sbatch -t 15:00:00 slurm/run_aifs3.sh configs/<your copy>.yml
#   python diagnostics/score_cycling.py output/<exp_name> scores.json \\
#       --era5 {era5} \\
#       --era5-sfc {era5_sfc}
# and compare scores.json with the baseline's (docs/golden_t1tend2z.md). Run it on an H100.
"""


_CANDIDATE_HEADER = """\
# The candidate: the configuration we stand behind, which every experiment starts from. What it is, why, its
# baseline scores and how to change it: docs/candidate.md.
# Written by `python tests/gpu/aifs_t1tend2z_golden.py configs` (variant `{variant}` of case {case}); a CPU test in
# `make check` fails if the two differ, so change the harness and rewrite this file, never edit it by hand.
#
# January 2015, {n} 6-h cycles. To run an experiment, copy it and give the copy its own exp_name and rpath.
"""


def tracked_config(variant, case='dec2025'):
    """The `ref` run's config as a standalone, user-runnable config:
    outputs under ./output/, machine paths at their defaults (not the
    LW4DVAR_* overrides). Returns (exp, windows)."""
    saved = {k: os.environ.pop(k) for k in ('LW4DVAR_PREPBUFR_PARQUET', 'LW4DVAR_T1TEND2Z_ZARRS')
             if k in os.environ}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _, exp, windows = config(tmp, variant, CHECKPOINT['path'], {'exp': dict(REF_OVERRIDES)}, case)
    finally:
        os.environ.update(saved)
    exp.update({'exp_name': f'golden_aifs_t1tend2z_{variant}_ref', 'path_output': './output/',
                'rpath': f'./output/golden_aifs_t1tend2z_{variant}_ref/'})   # read only with restart: True
    return exp, windows


def candidate_config():
    exp, windows = tracked_config(*CANDIDATE)
    exp.update({'exp_name': 'candidate', 'rpath': './output/candidate/'})
    return exp, windows


def write_tracked_configs():
    exp, windows = candidate_config()
    with open(CANDIDATE_PATH, 'w') as f:
        f.write(_CANDIDATE_HEADER.format(variant=CANDIDATE[0], case=CANDIDATE[1], n=REF_CYCLES))
        yaml.safe_dump({'exp': exp, 'windows': windows}, f, sort_keys=False)
    print(f'wrote {CANDIDATE_PATH}')
    for variant in VARIANTS:
        exp, windows = tracked_config(variant)
        zp = exp['aifs_zarr_paths']
        header = _TRACKED_HEADER.format(variant=variant, n=REF_CYCLES, sdate=SDATE,
                                        era5=zp['era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr'],
                                        era5_sfc=zp['era5-o96-1979-2023-6h-v8.zarr'])
        with open(tracked_config_path(variant), 'w') as f:
            f.write(header)
            yaml.safe_dump({'exp': exp, 'windows': windows}, f, sort_keys=False)
        print(f'wrote {tracked_config_path(variant)}')


def run(workdir, variant, ckpt, overrides=None, timeout=3 * 3600, case='dec2025'):
    """Run the solver. Returns (returncode, log, exp, windows, output directory)."""
    cfg, exp, windows = config(workdir, variant, ckpt, overrides, case)
    proc = subprocess.run([sys.executable, '-u', 'src/long_window_4dvar.py', cfg], cwd=REPO_ROOT,
                          capture_output=True, text=True, timeout=timeout)
    log = proc.stdout + proc.stderr
    with open(os.path.join(str(workdir), 'run.log'), 'w') as f:
        f.write(log)
    return proc.returncode, log, exp, windows, os.path.join(exp['path_output'], exp['exp_name'])



def gpu_name():
    """The GPU this process sees (torch.cuda also names ROCm devices), or ''."""
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''


def tolerance(path):
    """(rtol, atol) for a summary value, by its path.

    Measured on Ursa H100 NVL (2015-01-01T00, 2 cycles; docs/golden_t1tend2z.md):
    repeat runs on the same GPU and on two different nodes gave bitwise-identical
    summaries for `ps` and `all`, so the tolerance only has to absorb
    last-digit rounding in the JSON round trip. Planted changes (bg_check 4 -> 3.5,
    learning rate +1%) move the least sensitive values (area-mean z500 and sp of
    the analysis forecast) by ~2e-5 relative and the cost by 2e-2 to 2e-1, so
    rtol 1e-6 catches both. Obs counts stay exact (rtol * count < 1). A software
    stack change (torch, CUDA, cuDNN, driver) may break bitwise reproducibility:
    then regenerate the golden files and say so in the PR, do not loosen this."""
    if path.startswith('/config') or path.startswith('/checkpoint_sha256'):
        return 0.0, 0.0
    return 1e-6, 0.0


def _portable(exp):
    """The run's config without its machine-specific paths; the checkpoint
    under its pinned name."""
    exp = {k: v for k, v in exp.items() if not k.startswith('path') and k not in ('rpath', 'aifs_zarr_paths')}
    exp['model_name'] = CHECKPOINT['name']
    # radiance bundles and tables: their file names (docs/radiances.md; sha256s in the radianced release manifest)
    exp['observations'] = {name: {k: os.path.basename(v) if isinstance(v, str) and v.startswith('/') else v
                                  for k, v in o.items() if k != 'path'}
                           for name, o in exp['observations'].items()}
    return exp


def _weighted_stats(v, w):
    mean = (v * w).sum(axis=-1)
    std = np.sqrt((((v - mean[..., None]) ** 2) * w).sum(axis=-1))
    return mean, std


def _stats(x):
    return (float(x.mean()) if x.size else None, float(np.sqrt((x ** 2).mean())) if x.size else None)


def _ps_obs(path):
    obs = {}
    with xr.open_dataset(path) as ds:
        ob = ds['surface_pressure_observation'].values.astype(np.float64)
        for kind, used_var in (('background', 'surface_pressure_used'),
                               ('analysis', 'surface_pressure_analysis_used')):
            hx = ds[f'surface_pressure_{kind}'].values.astype(np.float64)
            used = ds[used_var].values.astype(bool)
            stats = [_stats((ob[j] - hx[j])[used[j]]) for j in range(len(ob))]
            obs[kind] = {'used': used.sum(axis=1).tolist(),
                         'innov_mean': [m for m, _ in stats], 'innov_rms': [r for _, r in stats]}
        obs['available'] = ds['surface_pressure_available'].values.astype(bool).sum(axis=1).tolist()
        qc = ds['surface_pressure_qc_flag'].values
        obs['qc_flag_counts'] = {str(f): (qc == f).sum(axis=1).tolist() for f in np.unique(qc)}
    return obs


def _raobs(path):
    """Per variable and pressure level, over the window: obs available and
    used, and mean and rms O-B and O-A of the used obs."""
    out = {}
    with xr.open_dataset(path) as ds:
        for base in sorted({v[:-len('_omb')] for v in ds.data_vars if v.endswith('_omb')}):
            levels = ds[f'level_{base}'].values
            avail = ds[f'{base}_available'].values.astype(bool)
            used_b = ds[f'{base}_used'].values.astype(bool)
            used_a = ds[f'{base}_analysis_used'].values.astype(bool)
            omb = ds[f'{base}_omb'].values.astype(np.float64)
            oma = ds[f'{base}_oma'].values.astype(np.float64)
            d = {'levels': [float(p) for p in levels], 'available': [], 'background': {}, 'analysis': {}}
            for kind, used, dep in (('background', used_b, omb), ('analysis', used_a, oma)):
                rows = [_stats(dep[:, i][used[:, i]]) for i in range(len(levels))]
                d[kind] = {'used': [int(used[:, i].sum()) for i in range(len(levels))],
                           'innov_mean': [m for m, _ in rows], 'innov_rms': [r for _, r in rows]}
            d['available'] = [int(avail[:, i].sum()) for i in range(len(levels))]
            out[base] = d
    return out


def _radobs(path):
    """Per radiance sensor file: scenes read and screened, and per channel, over
    the window, the used obs and mean and rms O-B and O-A; the emissivity
    control's rms where there is one."""
    with xr.open_dataset(path) as ds:
        out = {'channels': ds['channel'].values.tolist(), 'monitor_only': int(ds.attrs['monitor_only']),
               'obs': ds['latitude'].notnull().sum('obs_slot').values.tolist(),
               'screened': ds['screened'].values.astype(bool).sum(axis=1).tolist()}
        for kind, dep, used_var in (('background', 'omb', 'used'), ('analysis', 'oma', 'analysis_used')):
            d, used = ds[dep].values.astype(np.float64), ds[used_var].values.astype(bool)
            stats = [_stats(d[..., c][used[..., c]]) for c in range(d.shape[-1])]
            out[kind] = {'used': used.sum(axis=(0, 1)).tolist(),
                         'innov_mean': [m for m, _ in stats], 'innov_rms': [r for _, r in stats]}
        if 'zeta' in ds:
            out['zeta_rms'] = float(np.sqrt(np.nanmean(ds['zeta'].values.astype(np.float64) ** 2)))
    return out


def _aircraft(path):
    """Per aircraft variable and obs slot: obs available and used, and mean
    and rms O-B and O-A of the used obs; with VarBC, t also of the
    bias-corrected departures."""
    out = {}
    with xr.open_dataset(path) as ds:
        for base in sorted({v[:-len('_omb')] for v in ds.data_vars if v.endswith('_omb')}):
            d = {'available': ds[f'{base}_available'].values.astype(bool).sum(axis=1).tolist()}
            deps = [('background', 'used', 'omb'), ('analysis', 'analysis_used', 'oma')]
            if f'{base}_omb_bc' in ds:
                deps += [('background_bc', 'used', 'omb_bc'), ('analysis_bc', 'analysis_used', 'oma_bc')]
            for kind, used_var, dep in deps:
                used = ds[f'{base}_{used_var}'].values.astype(bool)
                x = ds[f'{base}_{dep}'].values.astype(np.float64)
                stats = [_stats(x[j][used[j]]) for j in range(x.shape[0])]
                d[kind] = {'used': used.sum(axis=1).tolist(),
                           'innov_mean': [m for m, _ in stats], 'innov_rms': [r for _, r in stats]}
            out[base] = d
    return out


def _aircraft_bias(path, date):
    """The VarBC state a cycle writes: tails carried and updated this cycle,
    and the mean and rms of the updated tails' coefficients (raw units)."""
    with open(path) as f:
        state = json.load(f)
    tails = state['tails']
    coef = np.array([t['coef'] for t in tails.values() if t.get('last_update') == date],
                    dtype=np.float64).reshape(-1, len(state['predictors']))
    return {'n_tails': len(tails), 'n_updated': int(coef.shape[0]), 'predictors': list(state['predictors']),
            'coef_mean': coef.mean(axis=0).tolist() if coef.size else None,
            'coef_rms': np.sqrt((coef ** 2).mean(axis=0)).tolist() if coef.size else None}


def _forecast(path):
    out = {}
    with xr.open_dataset(path) as ds:
        lat = ds['latitude'].values
        from forecast_model import area_weights_from_lats
        w = area_weights_from_lats(lat)
        w = w / w.sum()
        for name, level in FORECAST_FIELDS:
            da = ds[name]
            if level is not None:
                da = da.sel({f'level_{name}': level})
            v = da.values.astype(np.float64)                  # (time, values)
            assert v.shape[-1] == w.shape[0], (name, v.shape, w.shape)
            mean, std = _weighted_stats(v, w)
            out[f'{name}{level or ""}'] = {'mean': mean.tolist(), 'std': std.tolist()}
    return out


def _corrections(path):
    """The saved model-error corrections (as optimized, in latent units): their
    window hours and steps, and per correction the rms, mean and max |value|."""
    import torch
    wc = torch.load(path, map_location='cpu')
    c = wc['corrections'].double().reshape(len(wc['hours']), -1)
    return {'hours': list(wc['hours']), 'steps': list(wc['steps']),
            'rms': c.pow(2).mean(1).sqrt().tolist(), 'mean': c.mean(1).tolist(), 'absmax': c.abs().amax(1).tolist()}


_Z500 = re.compile(r'^z500err (bg\(t0\)|before|after) (\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)', re.M)
_HYD_Z = re.compile(r'hydrostatic_adjust: z rebuild change rms \(m\) (.*)$', re.M)
_HYD_SP = re.compile(r'hydrostatic_adjust: sp reset change rms (\S+) hPa', re.M)


def log_metrics(log):
    """Per cycle (in order): the z500 rms errors against ERA5 the driver
    prints (NH, tropics, SH, global; background at t0, background and
    analysis at t0 + 6 h) and the hydrostatic reset's rms changes."""
    z = {}
    for label, date, *vals in _Z500.findall(log):
        z.setdefault(label.replace('(t0)', '_t0'), []).append([float(v) for v in vals])
    hyd_z = [{k: float(v) for k, v in zip(m.split()[::2], m.split()[1::2])} for m in _HYD_Z.findall(log)]
    hyd_sp = [float(v) for v in _HYD_SP.findall(log)]
    return {'z500err': z, 'hydrostatic_z_change_rms': hyd_z, 'hydrostatic_sp_change_rms': hyd_sp}


def summarize(exp, windows, out, log, case='dec2025'):
    """The golden summary: per cycle, the cost history (total and Jo per obs
    slot at the first and last epoch), the obs diagnostics, and area-weighted
    mean and std of a few analysis-forecast fields per output time; plus the
    z500 errors and hydrostatic-reset changes from the log."""
    cycles = []
    for date in cycle_dates(case):
        stem = os.path.join(out, f'{date}_%s_{WINDOW_H}h_{EPOCHS}it')
        with open(stem % 'loss_latent' + '.json') as f:
            history = json.load(f)
        c = {
            'date': date,
            'loss': [h['loss'] for h in history],
            'jo_per_slot_first': history[0]['all_loss'],
            'jo_per_slot_last': history[-1]['all_loss'],
            'obs': {'psobs': _ps_obs(stem % 'observation_diagnostics' + '.nc')},
            'analysis_forecast': _forecast(stem % 'optimal_forecast' + '.nc'),
        }
        if history[0].get('all_loss_raobs') is not None:
            c['jo_raobs_per_slot_first'] = history[0]['all_loss_raobs']
            c['jo_raobs_per_slot_last'] = history[-1]['all_loss_raobs']
        if history[0].get('all_loss_rad') is not None:
            c['jo_rad_per_slot_first'] = history[0]['all_loss_rad']
            c['jo_rad_per_slot_last'] = history[-1]['all_loss_rad']
        if history[0].get('all_loss_aircraft') is not None:
            c['jo_aircraft_per_slot_first'] = history[0]['all_loss_aircraft']
            c['jo_aircraft_per_slot_last'] = history[-1]['all_loss_aircraft']
        if 'J_aircraft_bias' in history[0]:
            c['j_aircraft_bias_first_last'] = [history[0]['J_aircraft_bias'], history[-1]['J_aircraft_bias']]
        if os.path.exists(stem % 'raobs_diagnostics' + '.nc'):
            c['obs']['raobs'] = _raobs(stem % 'raobs_diagnostics' + '.nc')
        if os.path.exists(stem % 'aircraft_diagnostics' + '.nc'):
            c['obs']['aircraft'] = _aircraft(stem % 'aircraft_diagnostics' + '.nc')
        if os.path.exists(stem % 'aircraft_bias' + '.json'):
            c['aircraft_bias'] = _aircraft_bias(stem % 'aircraft_bias' + '.json', date)
        for sensor in RAD_SENSORS:
            if sensor in exp['observations']:
                c['obs'][sensor] = _radobs(stem % f'{sensor}_diagnostics' + '.nc')
        if exp.get('weak_constraint'):
            c['corrections'] = _corrections(stem % 'wc_correction' + '.pt')
        cycles.append(c)
    return {
        'config': {'exp': _portable(exp), 'windows': windows},
        'checkpoint_sha256': CHECKPOINT['sha256'],
        'cycles': cycles,
        'log': log_metrics(log),
    }


def main(argv=None):
    """python tests/gpu/aifs_t1tend2z_golden.py MODE [VARIANT ...] [--case CASE] [--workdir DIR] [--cycles N]

    check: run each variant (2 cycles) and compare with this GPU's golden file; exit 1 on a mismatch.
    regen: run each variant and rewrite this GPU's golden file (H100 and GH200: the H100 file; MI300X: the
           _mi300x file). An intended change needs both sets rewritten, one run on each.
    ref:   the reference cycling run of each variant (--cycles, default 124: December 2025), scored
           against ERA5 and the obs by diagnostics/score_cycling.py into DIR/VARIANT/scores.json;
           --workdir is required (the run's outputs are kept).
    run:   run each variant (2 cycles, any GPU) and write DIR/VARIANT/summary.json, no comparison.
    compare: DIR/VARIANT/summary.json of two `run`s (--workdir NEW --base BASE) at the golden tolerance;
           exit 1 on a mismatch. Meaningful only between runs on the same GPU type; no GPU needed.
    configs: rewrite configs/config_golden_aifs_t1tend2z_{ps,all,wc,wc_ps}.yml (the ref run's configs) and
           configs/candidate.yml (docs/candidate.md); no GPU needed.
    --case jan2015 / may2015 (run, compare, ref): the same variants plus `rad` (all + radiances) and
           `rad_varbc` (raw radiances, online bias correction) from the 1st of that month of 2015.
    acft, acft_varbc (every case; run, compare, ref): `all` + aircraft, without and with its VarBC. They have
           no golden files, so check and regen run only ps, all, wc and wc_ps."""
    import argparse
    sys.path[:0] = [os.path.join(REPO_ROOT, 'src'), os.path.join(REPO_ROOT, 'tests', 'golden')]
    from golden_compare import compare, report

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['check', 'regen', 'run', 'compare', 'ref', 'configs'])
    ap.add_argument('variants', nargs='*', help="default: all of the case's")
    ap.add_argument('--case', choices=CASES, default='dec2025')
    ap.add_argument('--base', help='compare: the workdir of the run to compare with')
    ap.add_argument('--workdir', help='keep the runs here (default for check/regen: a temporary directory)')
    ap.add_argument('--cycles', type=int, default=REF_CYCLES, help='ref: number of 6-h cycles')
    ap.add_argument('--any-gpu', action='store_true',
                    help='check: compare with the H100 golden files on any GPU, to measure how far it is from them')
    a = ap.parse_args(argv)
    golden_only = a.mode in ('check', 'regen')
    a.variants = a.variants or list(VARIANTS if golden_only else variants(a.case))
    if golden_only and set(a.variants) - set(VARIANTS):
        ap.error(f'{a.mode}: only {VARIANTS} have golden files, got {sorted(set(a.variants) - set(VARIANTS))} '
                 '(test the others with run and compare)')
    if a.case != 'dec2025' and a.mode in ('check', 'regen', 'configs'):
        ap.error(f'{a.mode}: only the dec2025 case has golden files and tracked configs')
    if a.mode == 'compare':
        if not (a.workdir and a.base):
            ap.error('compare needs --workdir and --base')
        failed = False
        for variant in a.variants:
            base, new = [json.load(open(os.path.join(d, variant, 'summary.json'))) for d in (a.base, a.workdir)]
            mismatches = compare(base, new, tolerance)
            print(f'{variant}: ' + (report(mismatches) if mismatches else 'the two runs match'))
            failed |= bool(mismatches)
        return 1 if failed else 0
    if a.mode == 'configs':
        write_tracked_configs()
        return 0
    if a.mode in ('check', 'regen'):
        gpu = gpu_name()
        family = 'h100' if a.mode == 'check' and a.any_gpu else gpu_family(gpu)
        if family is None:
            ap.error(f'{a.mode}: there are golden files for H100 (GH200 reproduces them) and MI300X, and this GPU is '
                     f'{gpu!r}; run it on u1-h100, u1-gh or u1-mi300x '
                     '(ref runs and experiments may use any partition; check --any-gpu compares with the H100 files)')
        stamp = _generated_on(gpu)   # before regen rewrites a tracked file, which would mark the commit dirty
    if a.mode in ('run', 'ref') and not a.workdir:
        ap.error(f'{a.mode} needs --workdir')
    ckpt = checkpoint_path()
    failed = False
    for variant in a.variants:
        workdir = os.path.join(a.workdir, variant) if a.workdir else tempfile.mkdtemp(prefix=f'golden_{variant}_')
        overrides = {'exp': {**REF_OVERRIDES, 'n_init': a.cycles}} if a.mode == 'ref' else None
        rc, log, exp, windows, out = run(workdir, variant, ckpt, overrides,
                                         timeout=None if a.mode == 'ref' else 3 * 3600, case=a.case)
        if rc != 0:
            print(f'{variant}: the run failed (rc {rc}); log in {workdir}/run.log\n{log[-4000:]}')
            failed = True
            continue
        if a.mode == 'ref':
            scores = os.path.join(workdir, 'scores.json')
            era5 = []   # 2015 cases: score_cycling.py's defaults, the 1979-2023 zarrs
            if a.case == 'dec2025':
                era5 = ['--era5', zarr_paths()['era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr'],
                        '--era5-sfc', zarr_paths()['era5-o96-1979-2023-6h-v8.zarr']]
            rc = subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'diagnostics', 'score_cycling.py'),
                                 out, scores, '--suffix', f'{WINDOW_H}h_{EPOCHS}it', *era5]).returncode
            failed |= rc != 0
            continue
        got = summarize(exp, windows, out, log, a.case)
        if a.workdir:
            with open(os.path.join(workdir, 'summary.json'), 'w') as f:
                json.dump(got, f, indent=1)
        if a.mode == 'run':
            print(f'{variant}: wrote {workdir}/summary.json')
            continue
        if a.mode == 'regen':
            path = golden_path(variant, family)
            with open(path, 'w') as f:
                json.dump({'generated_on': stamp, **got}, f, indent=1)
            print(f'{variant}: wrote {path}')
            continue
        mismatches = compare(load_golden(variant, family), got, tolerance)
        print(f'{variant} ({gpu}, against {os.path.basename(golden_path(variant, family))}): ' + (report(mismatches) if mismatches else 'matches the golden output'))
        failed |= bool(mismatches)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
