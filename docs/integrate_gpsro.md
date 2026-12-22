# GPSRO bending angles

How GNSS radio-occultation bending angles enter the 4D-Var cost: the reader
(`src/gpsro_parquet.py`), the forward operator and its background QC
(`src/gpsro_operator.py`), and the wiring in `src/long_window_4dvar_utils.py`
(`get_gpsro`, `_compute_gpsro_observation_diagnostics_at_time`,
`save_gpsro_diagnostics`). Config: `exp.observations.gpsro` (all keys and
defaults are listed in `configs/config.yml.template`). This page describes the
current state, not the history.

The reference is the GDAS JEDI setup: GDASApp `gnssro*.yaml.j2` (filters),
UFO `GnssroBndNBAM` (operator, super-refraction and model-level checks),
`BackgroundCheckRONBAM` and `ROobserror` NBAM (errors), and
`bufr2ioda_gnssro.py` (the QFRO-to-qualityFlags mapping). Deviations are
listed at the end.

## Archive and read-time QC

The archive is `gpsro_parquet`, one file per GDAS cycle:
`<path>/year=YYYY/month=MM/day=DD/gdas.YYYYMMDD.tHHz.gpsro.parquet`.

- **Rows read.** Only `is_canonical_neutral_bending_angle` rows from the
  configured satellites (`satellites` plus `monitor_satellites`). The reader
  covers every cycle file that overlaps the window ± tolerance ± 3 h. A
  missing file gives a warning; no file at all is an error.
- **Slot assignment.** Whole profiles go to the nearest obs slot by the
  profile's first time, within `time_tolerance_hours` (default dt_obs/2).
  A profile that appears in two cycle files is used once.
- **Checks, in GDASApp order.** Each failing observation is dropped and
  counted under a bit name in the log:
  - invalid values or geometry;
  - PCCF 0 for `pccf_satellites`, using the profile-level PCCF;
  - QFRO & `qfro_reject_mask` (default 3072, bits 5 and 6, the mapping in
    `bufr2ioda_gnssro.py`) for the EUMETSAT-processed `qfro_satellites`.
    If PCCF or QFRO is missing, the profile is rejected for the listed
    satellites;
  - the impact-height Domain Check (0-55.0001 km);
  - the per-satellite limits: 265-269 at most 45.0001 km, MetOp 3-5 at least
    8.0001 km;
  - bending angle above 0.1 rad;
  - repeated impact parameters within a profile;
  - optional thinning (`thinning_km`, off by default: with 37 model levels
    the operator resolves the whole profile, and per-slot checkpointing makes
    the full data set affordable).
- **Impact height.** Impact parameter minus earth radius of curvature minus
  geoid undulation. The operator's radius base is curvature plus geoid.
- **Obs error.** ROobserror NBAM: 0.001/|exp(a + b·h + c·h²)|, where h is the
  impact parameter minus curvature in km (no geoid, as in UFO). There are
  separate fits for each satellite group (EUMETSAT, COSMIC-2 plus commercial,
  other), for |lat| > 40 or ≤ 40, and for each height band.

## Forward operator

- **Levels.** Every model pressure level is used, bottom to top. `get_gpsro`
  reorders t, z and q whatever order the backend gives. q above the
  backend's moisture levels is zero; T1 has q on 1000-70 hPa only.
- **Refractivity.** Rüeger 2002 constants by default, the same formula as
  NBAM use_compress 1: N = a(P−e)/T + b·e/T² + c·e/T. Bevis 1994 and ROPP
  constants are selectable.
- **Heights.** From the model's own geopotential z, converted to geometric
  height with latitude-dependent gravity and effective radius. A check showed
  T1's z is as hydrostatically consistent with its t and q as ERA5's.
- **Integral.** The refractional radius x = n·r. The Abel integral uses the
  exponential layer between each pair of levels; above the top, an
  exponential extrapolation from the top layer is used. For an exponential
  profile it reproduces the closed form exactly; this is tested.
- **Masked columns.** Columns that are not simulated (invalid, below the
  model levels, too high) are replaced by a standard exponential column. This
  keeps gradients finite, and their H(x) is never used.
- **Checkpointing.** On by default (`checkpoint`). Each slot's operator is
  checkpointed, so peak memory stays about 1.5 GiB whatever the number of
  slots. Without it, a slot holds about 1.2 GiB (about 176k obs). On MI300X,
  forward plus backward takes about 0.02 s per slot.

## Background-dependent QC

All of these checks are recomputed without gradient at each evaluation.
`qc_flag` records them per observation (bit masks in
`gpsro_parquet.QC_FLAG_MASKS`).

- **Model-level check.** This is NBAM ModelsigLevelcheck. sIndx is the
  fractional 1-based level index of the impact parameter in the column's x.
  Obs below `min_model_level` (3) are rejected. The count starts at the first
  level above the model's surface pressure, since pressure levels can lie
  underground.
- **Top limit.** Obs more than `top_extrapolation_m` (10 km) above the top
  level are rejected. NBAM rejects everything above the top, but T1's top is
  about 48 km and the data reach 55 km. An earlier check against ERA5 found a
  median O−B within ±1% at 48-55 km.
- **Super-refraction.** The NBAM SR checks (`super_refraction`, `sr_steps`):
  - **Step 1.** For obs less than 5 km above the model surface, find the
    highest layer in the lower half of the levels (counted from the surface,
    as above) with |dN/dz| ≥ 0.75·157 N/km. Reject the obs if its impact
    parameter is at or below x 5 levels above that layer.
  - **Step 2.** In each profile, take the largest bending angle among obs
    that are below 5 km, have a bending angle of at least 0.03, and lie in a
    column with a layer of |dN/dz| ≥ 0.5·157. Reject obs below 5 km that have
    that bending angle or sit at or below its impact parameter.
- **Background Check RONBAM** (`bg_check`). Reject if |y − H(x)| > y·cutoff.
  The cutoff is UFO's function of impact height, latitude and the background
  virtual temperature at sIndx, with the COSMIC-2/commercial and other-satellite
  scalings.
- **RONBAMErrInflate** (`error_inflation`). The error is multiplied by
  sqrt(N), where N is the number of QC-passing obs in the same profile and
  model layer.
- **Frozen QC.** `frozen_qc: false` is the default: the decisions and
  inflation are reevaluated at every iteration, without gradient. With
  `frozen_qc: true`, the background decisions and inflations are kept for
  the whole minimization.
- **Monitored satellites.** Satellites in `monitor_satellites` (default 768,
  as GDASApp) get the same simulation and QC, but no Jo weight
  (`assimilated` is false).

## Diagnostics

`<date>_gpsro_diagnostics_<window>h<suffix>_<n>it.nc` has dims
(time, obs_slot). It holds:

- position, impact height, geoid, satellite, record and profile_id, and the
  profile's time offset;
- observation, H(x_b), H(x_a), O−B and O−A;
- the NBAM error and the background-inflated error;
- the QC bit masks at the background and the analysis;
- the background model layer;
- used, analysis-used, QC-pass and monitored flags.

The background H(x) is the one computed in `compute_optimal`, cached in
`gpsro_traj['background_hx']`. The cost history records `all_loss_gpsro`.

## Deviations from GDAS

- **Forward integral.** NBAM's trapezoidal quadrature on the transformed grid
  is replaced by the exponential-layer Abel integral of the earlier
  `add-amv-gpsro` operator. The model-level, SR and RONBAM logic follows NBAM
  on the same x and N columns.
- **Top.** Exponential extrapolation up to 10 km above the model top, instead
  of a hard rejection (see above).
- **Level counting.** On pressure levels, level counts start from the first
  level above the surface, and the surface height comes from z interpolated
  in ln p to the model's surface pressure.
- **Extra read-time checks.** Bending angles above 0.1 rad and repeated
  impact parameters are rejected. Neither is in GDASApp; both protect the
  operator against archive glitches.
- **Not simulated.** Obs that fail read-time checks are dropped and not
  stored. GDAS keeps them with a QC flag.

## Tests

`tests/unit/test_gpsro_operator.py` covers:

- the Abel integral against the exponential closed form;
- refractivity against NBAM;
- spot values of the NBAM error and the RONBAM cutoff;
- inflation counts;
- the model-level and SR step 1 and 2 checks;
- finite gradients through masked columns.

`tests/unit/test_gpsro_parquet.py` covers:

- the reader on a synthetic archive (PCCF, QFRO, domain limits, duplicates,
  slot assignment, monitored satellites, missing files, thinning);
- `get_gpsro` level reordering;
- the operator's QC on its own simulated bending angles;
- RONBAM rejection and frozen QC;
- checkpointed vs plain gradients;
- config defaults and errors.

## Status

Phase 1, code only: no cycling run has been made yet. Next:

- a 2-cycle December 2025 smoke test on T1;
- baseline vs +GPSRO cycling against the reference run.

The first experiment is planned with `impact_height_range_km: [8., 55.]`.
