"""
this version is a prototype 4dvar solver.

compute optimal initial conditions for the configured forecast model
(AIFS-single-2.0, FourCastNet3, or Microsoft Aurora -- see
`exp['model_backend']`), optionally using expanding optimization time
windows.

Originator: Greg Hakim
            University of Washington
            January 2025
            rev. December 2025
            4dvar test code: April 2026

Jeff Whitaker added mods for real surface pressure observations (June-Aug 2026)

Merged (September 2026) from two independent single-backend ports of this
driver: `long-window-4dvar-aifsv2` (NeuralGCM/JAX -> AIFS-single-2.0/PyTorch)
and `long-window-4dvar-fcstnetv3` (AIFS-single-2.0/PyTorch ->
FourCastNet3/PyTorch), then extended with a third backend, Microsoft Aurora
(AuroraV1p5) -- see long_window_4dvar_utils.py's module docstring for the
structural differences between the three backends this merge is built
around.

Control is latent-only (see long_window_4dvar_utils.py's docstring): the
increment lives in the model's latent space, and the analysis is always
valid at `window_start + dt_verif`, not `window_start`. Observations may be
sampled finer than the 6h model step via a per-window `dt_obs` key (the
decoded model state is linearly interpolated in time to each obs time).

time scheme:
 init_time: starting time for the forecast (lagging real time) (string)
    n_init: number of initializations to cycle through in an experiment, separated by dt_init
    dt_init: spacing between the init times in hours (integer)
 verif_times: list of string times for computing the loss (list of strings)
    n_verif: number of verification times separated by dt_verif
    dt_verif: spacing between verif times in hours (integer) -- must be a
              multiple of the model's fixed 6h timestep.
    dt_obs: observation sampling interval in hours (default dt_verif; must
              divide both dt_verif and 6).

 other parameters:
 max_epoch: max number of iterations during gradient descent
 vvars: variables used to define the loss function
 learn_rate: for AdamW
 weight_decay: for AdamW
 ...
"""

import copy
import os
import shutil
import sys
from datetime import datetime

import numpy as np
import torch

import long_window_4dvar_utils as utils

# initialize logger
logger = utils.get_logger()

# load configuration for the experiment. Config path is an optional argv[1]
# (default 'config.yml'), so a test run can point at a different config
# without touching the `config.yml` symlink an in-flight job may depend on.
config_path = sys.argv[1] if len(sys.argv) > 1 else 'config.yml'
logger.info('config file: ' + config_path)
exp_config, windows = utils.load_config(config_path)

# create the experiment directory if it doesn't exist; copy the configution file there
exp_dir = exp_config['path_output']
os.makedirs(exp_dir, exist_ok=True)
shutil.copy(config_path, exp_dir + 'config.yml.' + datetime.now().strftime("%Y%m%d_%H%M%S"))

logger.info('model_backend: ' + str(exp_config['model_backend']))
logger.info('reading model checkpoint ' + str(exp_config['path_model']))
model = utils.get_model(exp_config)
logger.info('model time step = ' + str(model.timestep))
grid_interp = utils.get_grid_interpolator(model, exp_config)

plevs = model.pressure_levels('z')
nlev500 = int(np.argwhere(plevs == 500)[0].item())
nlev700 = int(np.argwhere(plevs == 700)[0].item())  # used by the ps forward operator only if ps_operator='ps' (AIFS-only in practice -- unsupported for FCN3, no native sp; currently blocked for Aurora too pending testing, see long_window_4dvar_utils.py)
exp_config['nlev500'] = nlev500
exp_config['nlev700'] = nlev700

lats = model.lats  # (n_points,) -- AIFS's grid is an irregular mesh; FCN3's is a row-major flatten of its native 721x1440 lat/lon grid. Neither is a regular lat/lon rectangle you can reshape back into.
# Grid-cell area weights (model.area_weights: exact for every backend's
# latitude-row grid -- cos(lat) per point was wrong for AIFS's reduced
# octahedral grid, where it gave the tropics 42% of the weight instead of 34%).
areaw = model.area_weights
mask_nh = np.where(lats > 20., areaw, np.nan)
mask_sh = np.where(lats < -20., areaw, np.nan)
mask_tr = np.where(np.logical_and(lats >= -20, lats <= 20), areaw, np.nan)


def _z500_rms(mask, z500err):
    # Exclude a point from BOTH the numerator and the weight-sum denominator
    # if EITHER it's outside this region (mask already NaN there) OR the
    # forecast itself is NaN (diverged) -- nansum-ing only the numerator
    # (mask valid, but z500err NaN) would silently score a diverged field as
    # a perfect 0.0 RMS error instead of "no data"; plain np.sum would
    # instead propagate the mask's own expected out-of-region NaNs and
    # report every region as "nan" even when nothing diverged.
    w = np.where(np.isnan(z500err), np.nan, mask)
    return np.sqrt(np.nansum(w * z500err ** 2) / np.nansum(w))


def printz500err(label, f_decoded, verif_ic, date):
    # print z500 rms err
    z500err = (
        utils.z500_field(f_decoded, nlev500).detach().cpu().numpy()
        - utils.z500_field(verif_ic, nlev500).detach().cpu().numpy()
    ) / utils.GRAV
    z500rmserrnh = _z500_rms(mask_nh, z500err)
    z500rmserrsh = _z500_rms(mask_sh, z500err)
    z500rmserrtr = _z500_rms(mask_tr, z500err)
    z500rmserrgl = _z500_rms(areaw, z500err)
    print("%s %s %6.2f %6.2f %6.2f %6.2f" % (label, date, z500rmserrnh, z500rmserrtr, z500rmserrsh, z500rmserrgl))


def steps_for_hours(hours):
    return int(round(hours / (model.timestep.total_seconds() / 3600)))


date = copy.copy(exp_config['sdate'])
analysis_state = None  # make the linter happy
for k in range(exp_config['n_init']):
    logger.info(' ------------------------------')
    logger.info(' ------- ' + date + ' --------')
    logger.info(' ------------------------------')
    exp_config['date'] = date
    exp_config['restart_window'] = exp_config['restart']
    for window in windows.keys():
        # update experiment dictionary
        exp_config = utils.get_window(exp_config, window, windows)
        # log an update about the experiment
        utils.log_window(exp_config, logger)
        # generate initial condition (autonomous cycling or era5 disk/cloud)
        if k == 0 and window == list(windows.keys())[0]:
            # first time, first window, read from a file based on config
            input_encoded, exp_config = utils.get_input(exp_config, model, logger)
            # opt_resume: continue on the background the saved optimization
            # used -- rebuilding it from ERA5 is not bit-reproducible on GPU
            if exp_config.get('opt_resume'):
                input_encoded = utils.load_optstate_background(exp_config, model, input_encoded, logger)
            # if we just read an optimal IC file (restart), advance the state
            from_forecast = bool(exp_config['restart'])
            if exp_config['restart']:
                logger.info('making prior from a forecast initialized with the RESTART optimal...')
                # The saved analysis is dated +dt_verif past its filename date
                # (latent analysis is only valid at +dt_verif -- see
                # compute_optimal). Advance only the REMAINING hours to the
                # next cycle's date, not the full dt_init, or the latent shift
                # is double-counted -- the same correction the k != 0 cycling
                # branch below applies.
                # same tz convention as the model's own state dates (tz-aware
                # UTC for the makani backends FCN3/SFNO, naive otherwise)
                shift_hours = (input_encoded.date - utils._to_utc_datetime(date, exp_config['model_backend'])).total_seconds() / 3600.0
                remaining_hours = exp_config['dt_init'] - shift_hours
                if remaining_hours < -1e-6:
                    raise ValueError(
                        f"dt_init ({exp_config['dt_init']}h) must be >= the restart analysis's shift past its "
                        f"filename date ({shift_hours}h, the latent +dt_verif shift) to cycle"
                    )
                if (exp_config.get('weak_constraint') or {}).get('warm_handoff'):
                    # hand the restart cycle's jumps up to +dt_init on, as the cycling branch below does
                    exp_config['wc_state'] = utils.load_handoff_wc_state(exp_config, model, date, input_encoded, logger)
                    input_encoded = utils.advance_with_jumps(
                        model, input_encoded, steps_for_hours(shift_hours),
                        steps_for_hours(max(remaining_hours, 0.0)), exp_config['wc_state'])
                else:
                    input_encoded = model.advance(input_encoded, steps=steps_for_hours(max(remaining_hours, 0.0)))
                # advance init time to reflect the forecast
                date = utils.add_hours(date, exp_config['dt_init'])
                exp_config['date'] = date
                exp_config['sdate'] = date
                exp_config['restart'] = False
                logger.info('current date/time is now: ' + date)
            is_new_analysis_time = True
        elif exp_config['cycle'] and k != 0 and window == list(windows.keys())[0]:
            # use existing IC, only after the first DA time and first window.
            # analysis_state.date is ahead of input_encoded.date by dt_verif
            # (latent analysis is only ever valid at +dt_verif, not the
            # window-start date -- see compute_optimal) -- advance only the
            # REMAINING hours needed to reach the next cycle's date, not the
            # full dt_init (which would double-count the shift already baked
            # into analysis_state).
            logger.info('making prior from a forecast initialized with the previous-time optimal...')
            shift_hours = (analysis_state.date - input_encoded.date).total_seconds() / 3600.0
            remaining_hours = exp_config['dt_init'] - shift_hours
            # remaining_hours == 0 is valid (dt_init == the analysis's own
            # shift, e.g. dt_init == dt_verif -- analysis_state IS already
            # the next cycle's background, steps_for_hours(0) == 0, a no-op
            # advance) -- only a genuinely negative remainder (dt_init less
            # than the shift already baked into analysis_state) is an error.
            # Tolerance guards against float round-off landing at e.g. -1e-9
            # instead of exactly 0.
            if remaining_hours < -1e-6:
                raise ValueError(
                    f"dt_init ({exp_config['dt_init']}h) must be >= the analysis's shift past window start "
                    f"({shift_hours}h, the latent +dt_verif shift) to cycle"
                )
            # weak constraint: the previous window's jumps up to the new start (none, as
            # every_hours >= dt_init -- see utils._resolve_weak_constraint -- unless
            # weak_constraint.warm_handoff, whose jump at +dt_init lands on the step
            # arriving at the new start: utils._wc_steps)
            input_encoded = utils.advance_with_jumps(
                model, analysis_state, steps_for_hours(shift_hours), steps_for_hours(max(remaining_hours, 0.0)),
                exp_config.get('wc_state'),
            )
            is_new_analysis_time = True
            from_forecast = True
        else:
            # window-to-window within one cycle -- analysis_state is already
            # a fully valid dated state, no forecast-forward step needed, and
            # this isn't a new analysis time (reset_skt_ocean below doesn't
            # apply here -- there's no new ERA5 truth to reset from until the
            # next DA cycle).
            logger.info('using optimal from previous window...')
            input_encoded = analysis_state
            is_new_analysis_time = False
            from_forecast = False
        # get verification at start of window (including ERA5 orography)
        verif_ic = utils.get_verif(exp_config, model, logger)
        logger.info('get verif_ic...')
        # reset_skt_ocean is AIFS/Aurora-only (see reset_skt_over_ocean's
        # docstring) -- load_config() already rejects this key for
        # model_backend='fcn3', so this branch is simply never taken there.
        if is_new_analysis_time and exp_config.get('reset_skt_ocean', False):
            logger.info('resetting skt over ocean from ERA5 (reset_skt_ocean)...')
            input_encoded = utils.reset_skt_over_ocean(
                model, input_encoded, verif_ic, lsm_threshold=exp_config.get('skt_ocean_lsm_threshold', 0.5),
                extra_vars=exp_config.get('reset_ocean_vars', ()), logger=logger,
                all_vars=exp_config.get('reset_all_vars', ()),
            )
        # strat_relax: nudge the cycled background's upper stratosphere toward ERA5 (or a climatology); not an ERA5 IC
        if is_new_analysis_time and from_forecast and (exp_config.get('strat_relax') or {}).get('enabled'):
            input_encoded = utils.relax_to_climatology(model, input_encoded, exp_config, logger=logger, verif_ic=verif_ic)
        # z_rebuild: background z := hydrostatic from T, q (lowest level above orography kept), sp := logpinterp of z
        if is_new_analysis_time and exp_config.get('z_rebuild'):
            input_encoded = utils.rebuild_hydrostatic_state(model, input_encoded, exp_config['z_rebuild'], logger=logger)
        # get real ps observations
        logger.info('reading observations...')
        psobs_traj = utils.get_psobs(exp_config, model, logger, grid_interp)
        # radiosonde (temperature/wind/humidity) profiles -- None unless
        # exp.raobs_enabled is True, in which case every call below just
        # assimilates surface pressure, unchanged (see get_raobs).
        raobs_traj = utils.get_raobs(exp_config, model, logger, grid_interp, psobs_traj)
        # microwave radiances (ATMS, AMSU-A; notes/integrate_atms_obs.md) --
        # None unless an observations.<sensor> block is enabled; same slot
        # grid as psobs.
        mw_trajs = utils.get_mwobs(exp_config, model, logger, grid_interp, psobs_traj)
        if exp_config.get('synthetic_obs'):   # OSSE: obs values from a truth trajectory (make_synthetic_obs)
            utils.make_synthetic_obs(exp_config, model, verif_ic, psobs_traj, raobs_traj, grid_interp, logger)

        # call the optimization routine -- or, with free_rollout (opt-in, default off), skip the
        # assimilation and advance the background by dt_verif: the uncorrected advance, dated
        # window start + dt_verif like an analysis, so cycling (and reset_skt_ocean /
        # reset_ocean_vars at each new analysis time) continues on the background and every
        # consumer below works unchanged (O-A == O-B). Ported from lw4dvar-torch aifs-exp-rollout.
        if exp_config.get('free_rollout', False):
            logger.info('free_rollout: skipping assimilation, advancing the background only...')
            with torch.no_grad():
                analysis_state = model.advance(
                    input_encoded, steps=steps_for_hours(exp_config['dt_verif']), use_checkpoint=False,
                )
            lsave = [float('nan')]
        else:
            analysis_state, lsave = utils.compute_optimal(
                exp_config, model, input_encoded, verif_ic, psobs_traj, grid_interp, logger, raobs_traj,
                mw_trajs=mw_trajs,
            )
        # save initial and final trajectory in model and observation space.
        utils.save_trajectory_diagnostics(
            exp_config, model, input_encoded, analysis_state, verif_ic, psobs_traj,
            exp_config['save_levs'], grid_interp, logger, raobs_traj, mw_trajs=mw_trajs,
        )
        # print z500 error before and after optimization. The latent
        # analysis_state is always valid at window_start + dt_verif, not
        # window_start -- score the background *advanced to that same valid
        # time* and the analysis against ERA5 truth fetched there (an exact,
        # same-valid-time before/after comparison). The extra bg(t0) line is
        # the prior's error at window start, kept for across-cycle tracking.
        vdate = analysis_state.date.strftime('%Y-%m-%dT%H')
        shift_hours = (analysis_state.date - input_encoded.date).total_seconds() / 3600.0
        verif_shifted = utils.get_verif(exp_config, model, logger, date_override=vdate)
        with torch.no_grad():
            bg_shifted = model.advance(
                input_encoded, steps=steps_for_hours(shift_hours), use_checkpoint=False
            )
        printz500err('z500err bg(t0)', model.decode_state(input_encoded), verif_ic, date)
        printz500err('z500err before', model.decode_state(bg_shifted), verif_shifted, vdate)
        printz500err('z500err after', model.decode_state(analysis_state), verif_shifted, vdate)
        # save the inputs and loss info
        utils.save_inputs_pkl(exp_config, input_encoded, analysis_state, lsave)
        if exp_config.get('wc_state'):
            utils.save_window_end_state(exp_config, model, input_encoded, analysis_state, logger)
        utils.save_inputs_nc(exp_config, model, input_encoded, analysis_state, logger)
        # longer forecast, if desired.
        if 'dt_forecast' in exp_config and 'n_forecast' in exp_config:
            utils.make_forecasts(exp_config, model, input_encoded, analysis_state, exp_config['save_levs'], logger)

    # advance init time
    date = utils.add_hours(date, exp_config['dt_init'])

logger.info('-------------------')
logger.info('...JOB COMPLETED...')
logger.info('-------------------')
