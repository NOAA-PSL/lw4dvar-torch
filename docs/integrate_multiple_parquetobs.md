# Parquet observations: surface pressure (ps), radiosondes (raobs), aircraft and GPSRO

Covers three observation types read from normalized PREPBUFR parquet
archives -- surface pressure and radiosonde (temperature/wind/humidity)
profiles from the main archive, and aircraft (temperature/wind/humidity)
from the separate `acft_profiles` archive (see "Aircraft" below), plus
GPSRO bending angles from the `gpsro_parquet` archive (see "GPSRO"
below). The config schema and the `exp.observations` loading mechanism
(see "Config schema" below) are the same ones a future parquet-backed
observation type (AMV, ...) would extend.

Read this when working on: the ps-obs parquet reader (`src/psobs_parquet.py`),
the radiosonde (raobs) parquet reader (`src/raobs_parquet.py`), the aircraft
reader (`src/aircraft_parquet.py`), their shared
`src/prepbufr_parquet_common.py`, the GPSRO reader and forward operator
(`src/gpsro_parquet.py`, `src/gpsro_operator.py`),
`get_psobs`/`get_raobs`/`get_aircraft`/`get_gpsro`, the
`exp.observations.psobs.*`/`.raobs.*`/`.aircraft.*`/`.gpsro.*` config schema (or
adding a new observation type to `exp.observations`), the mini-ACE2 CI
fixture's synthetic obs, or the `pyarrow` dependency this introduces.

This is a **current-state summary**, not a changelog -- it describes what's
implemented today, not how it got there. For the detailed round-by-round
history (every review response, every GSI-matching mechanism tried and
later superseded by a JEDI-consistent one, every investigation that
confirmed or disproved a specific concern), see
`docs/integrate_multiple_parquetobs_history.md`. If the two ever disagree,
this doc and the actual code win.

## Architecture

Both readers pull from the same normalized, cycle-partitioned PREPBUFR
parquet archive: `<path>/<YYYY-MM-DD>/<HH>/{reports,levels,events}/<CLASS>/
part-00000.parquet`, Hive-partitioned by PREPBUFR class (`ADPSFC`/`SFCSHP`
for psobs; `ADPUPA` for raobs). `reports` is one row per BUFR
subset/report; `levels` holds each level's current (top-of-stack) values;
`events` holds the complete PREPBUFR correction-event stack per
(report, level) -- used only for recovering sensible temperature where
VIRTMP was applied (see "QC check" below). Only `src/psobs_parquet.py`,
`src/raobs_parquet.py`, and `src/prepbufr_parquet_common.py` import
`pyarrow` (lazily), so nothing else in the solver needs it installed.

`src/prepbufr_parquet_common.py` holds what both readers share: cycle-
directory resolution, parquet-partition reads, station-key/quality-mark
helpers, and `sensible_temperature` (used by raobs only). `get_psobs`/
`get_raobs` (`src/long_window_4dvar_utils.py`) call the readers and build
each observation type's own trajectory dict (`psobs_traj`/`raobs_traj`)
for `compute_loss_4dvar`/`compute_optimal`.

Raobs is only validated for `model_backend` in `aifs`, `aurora`, `ace2`,
`ngcm`, `neuralgcm`, `graphcast` (`RAOBS_SUPPORTED_BACKENDS`) -- the
`'t'`/`'u'`/`'v'`/`'q'` base-name forward operator has not been checked
for `fcn3`/`sfno`.

## Config schema: `exp.observations`, extensible to future obs types

Observation settings are grouped under `exp.observations.<type>` (`psobs`
and `raobs` so far), each with its own `path`, rather than flat,
per-type-prefixed keys directly on `exp` -- so a future observation type
can be added without renaming anything already here.
`_PSOBS_CONFIG_KEYS`/`_RAOBS_CONFIG_KEYS` (`{nested_key: flat_exp_key}`
tables in `src/long_window_4dvar_utils.py`) and `_resolve_observations_config`
(called from `load_config`) do the translation -- `observations.psobs.path`
becomes `exp['obspath']`, `observations.raobs.variables` becomes
`exp['raobs_variables']`, and so on, raising `ValueError` on any
unrecognized key. **Everything downstream of `load_config` -- `get_psobs`/
`get_raobs` included -- reads only the flat keys**; this translation is
the *only* place the nested schema exists. Adding a new type means adding
its own `_<TYPE>_CONFIG_KEYS` table and a corresponding block in
`_resolve_observations_config` (copy the `raobs` block's pattern).

`observations.psobs.path` is required (the parquet archive root).
`observations.raobs.path` defaults to psobs's own path (same archive,
`ADPUPA` class) if omitted. An absent/omitted `raobs` block, or
`enabled: False`, assimilates surface pressure only.

All defaults below are current as of this writing -- check
`configs/config.yml.template` (the authoritative, always-current
reference) if this doc and the template ever disagree.

## Observation error

- **psobs**: a flat `error_std_hpa` (default `1.0` hPa) applied to every
  observation, or `use_source_error: True` to use each report's own
  archived `pressure_error_mb` value instead.
- **raobs t/u/v**: `error_std` -- GSI's real `prepobs_errtable.global`
  table by default (one `{hPa: value}` table per variable, ln(p)-
  interpolated between entries, held constant beyond the table's range;
  u and v share one table, GSI's wind error being one vector quantity).
  Overridable per variable with a flat scalar or a custom table.
- **raobs q**: `q_error_rh_percent` -- a `{hPa: percent}` RH-error table
  (GSI's real table by default), converted to kg/kg via saturation
  specific humidity (qsat) computed from the archive's own static
  `background_temperature_c` at the level's reported pressure (not
  `background_pressure_mb`, the background surface pressure, which is set
  only on a profile's surface level; using it left ~99% of q obs with a
  NaN error, i.e. unused, until 2026-12) -- the same
  RH-error-table-times-qsat-from-background mechanism as UFO's
  `ObsErrorModelHumidity` (not a flat per-level guess, not a fraction of
  the observed value).

## QC check

Three layers, applied in this order:

1. **Read-time QC** (`raobs_parquet.py`, always applied, not configurable
   away except via the specific knobs below): PREPBUFR `quality_mark_max`
   (psobs default `4`, raobs default `3`); for raobs, a physical height
   range (`height_min_m`/`height_max_m`), a below-station-elevation
   tolerance (`below_station_tolerance_m`), and a non-monotonic-height-
   with-pressure check computed once per COMPLETE source profile (every
   raw level the archive has for that report, regardless of which slot or
   model-level bucket it's assigned to) -- an inversion anywhere in the
   real profile rejects the whole variable for that profile. A per-
   variable physical sanity bound (`physical_bounds`, UFO's real sonde
   `Bounds Check` numbers by default: T 195-327 K, q 1e-8-0.035 kg/kg,
   |u|,|v| <= 130 m/s) is always applied, independent of the background/
   model state.
2. **Background (gross) check** (`bg_check` for raobs, evaluated at the
   current/background state, per variable): reject `|O-B| > threshold *
   qc_error`, OR (if given) `|O-B| > an absolute limit` regardless of
   `qc_error` -- UFO's real per-variable sonde QC config values by
   default (T: `{threshold: 7.0, absolute: 9.0}`, wind: `{threshold: 6.0,
   absolute: 19.0}`, q: `{threshold: 8.0}`, no absolute). This is the
   ONLY background-check mechanism for raobs -- no separate flat-scalar
   fallback. A variable not listed in a configured override keeps the
   full default dict for that variable; a variable set to `null`
   disables its check entirely. psobs has its own pre-existing,
   independent `bg_check`/`zthresh`/`zconst` orography-aware check
   (unrelated to raobs's mechanism, not covered by this doc).
3. **Frozen vs. live QC** (`frozen_qc`, independently configurable for
   `observations.psobs`/`observations.raobs`, both default **False** --
   live QC): if `True`, the background/gross check above is evaluated
   ONCE against the uncorrected background before optimization and held
   fixed for the whole minimization; if `False` (default), it's
   recomputed from the live, still-optimizing state every epoch, matching
   GSI's own practice of re-evaluating QC every outer loop. Live QC has a
   known, accepted tradeoff: the optimizer can lower Jo by pushing an
   observation's live O-A far enough to fail the gross check (dropping it
   from the loss) instead of fitting it -- see
   `tests/unit/test_solver_helpers.py::
   test_raobs_frozen_qc_prevents_gaming_the_gross_check` for a concrete
   adversarial example. Set `frozen_qc: True` to close that off for a
   given run.

**VIRTMP handling** (raobs temperature only): the archive's current TOB
is virtual temperature wherever moisture was reported. `sensible_temperature`
(`prepbufr_parquet_common.py`) recovers sensible temperature from the
PREPBUFR event stack by anchoring on VIRTMP's own `event_index` and
excluding every event at or above that position (not just the literal
VIRTMP-tagged one -- a later, value-preserving event can sit above VIRTMP
in the stack). A level whose only TOB event is VIRTMP has no recoverable
sensible value and is excluded like any other missing observation. GSI's
own Tv-operator path (assimilating virtual temperature directly where
it's available) is not implemented -- levels with no recoverable sensible
value are dropped instead of being assimilated as Tv.

## Balloon drift: time and position

- `use_drift_time` (default **True**): assign each LEVEL to its own
  nearest obs slot using the archive's own balloon-drift-corrected
  `drift_time_hours` (near 0 at the surface, growing smoothly with
  altitude for a deep sounding), instead of every level of a profile
  sharing the report's single launch time. Falls back to the launch time
  wherever `drift_time_hours` is missing for a level.
- `use_drift_position` (default **True**), independent of `use_drift_time`:
  compare each level against the model at that level's own balloon-
  drift-corrected horizontal position (`drift_longitude`/`drift_latitude`),
  instead of every level sharing the station's single launch position.
  Falls back to the launch position wherever missing.
- Both are read-time-graceful: an archive partition with neither drift
  column at all (predating when the archive started recording them)
  falls back to launch time/position for every level, rather than raising.

## Vertical interpolation

`vertical_interpolation` controls how a raobs level is matched to the
model's own pressure levels:

- `'exact'` (default): mandatory-level matching -- a level is kept only
  if within `pressure_match_tolerance_hpa` (default `0.05` hPa) of a
  model level; everything else discarded. No vertical interpolation.
- `'nearest'`: every level kept, snapped to its nearest model level by
  raw hPa distance regardless of how far (no discard) -- so a coarse
  model still gets an observation at every one of its levels. Still no
  vertical correction (the comparison pretends the ob sits exactly on
  that level). Confirmed consistent with JEDI's own `nearest-neighbor`
  `VertInterp` method (read directly from the real `ufo` source): JEDI's
  nearest-neighbor also uses raw, un-logged distance -- ln(p) is a
  `log-linear`-specific step in JEDI, not a general convention this mode
  falls short of.
- `'log-linear'`: same relaxed matching as `'nearest'`, PLUS a vertical
  correction -- the model is log-linearly interpolated between the
  assigned level and its adjacent neighbor to the observation's own real
  pressure, including JEDI's own boundary rule (clamp-extrapolate to the
  edge level, never reject for being out of the model's vertical range).
  A direct port of JEDI's `vert_interp_weights` bracket-and-clamp logic.

## Raobs and aircraft Jo weighting

By default raobs's and aircraft's cost terms (`_raobs_term`,
`_aircraft_term`) are a straight sum of `(innovation / effective_error) **
2` over every used cell or point -- no area or obs-density weighting. So the
ps/raobs/aircraft Jo balance depends on how many levels, variables and
points each type contributes, not just on how well each fits.

`observations.raobs.obs_density_box_deg` and
`observations.aircraft.obs_density_box_deg` (default off) turn on the ps
scheme (`obs_density_box_deg`, top level, ps only and unchanged) for that
type, in `_level_density_weights`:
- an ob in a box gets cos(box-centre latitude) / (number of used obs of
  the same variable in that box **and model level**), then the weights are
  rescaled to sum to the number of used obs;
- the model level is raobs's row and aircraft's nearest model level
  (`level_idx_<base>`), so a sounding's or an ascent's levels in one box
  are not lumped together as one ob;
- like ps, it is computed per obs slot and per variable, and follows the
  live QC mask every epoch (no gradient through the weights).

Because of the rescaling, each type keeps its total weight in each slot:
the option redistributes weight from dense areas (NH land networks, busy
air routes) to isolated obs, it does not change the ps/raobs/aircraft
balance. With every ob on one level it reduces exactly to the ps weights.

## Other settings

- `variables` (raobs, default all four -- `temperature`,
  `u_component_of_wind`, `v_component_of_wind`, `specific_humidity`):
  which variables to assimilate. **`model_backend: ace2` should drop
  `specific_humidity`** -- ACE2's `'q'` is specific *total water*
  (vapor + cloud condensate), not pure water-vapor specific humidity, a
  confirmed non-negligible bias with no way to subtract out.
- `prepbufr_classes`: which PREPBUFR classes to read (psobs default
  `['ADPSFC', 'SFCSHP']`; raobs default `['ADPUPA']`).
  `report_types` (psobs only, default `[180, 181, 187]`): PREPBUFR
  report-type codes kept, `null` to disable the filter.
- `time_tolerance_hours`: max `|report time - slot time|` accepted.
  psobs defaults to a flat `0.5` h (matching the legacy `.txt` reader,
  independent of `dt_obs`); raobs defaults to `dt_obs/2` (tiles the
  window edge to edge with no gaps for any `dt_obs`).
- `humidity_min_pressure_hpa` (raobs, default `300.`): mask `'q'` at any
  matched level with pressure below this (radiosonde humidity sensors
  are unreliable in the upper troposphere); `null` disables the floor.
- `station_capacity` (raobs): fixed per-slot padding size; by default
  sized to the largest slot actually read, set explicitly only if a
  stable shape across configs/runs is needed.

## Aircraft (`observations.aircraft`, `src/aircraft_parquet.py`)

Reference: GDASApp's operational
`parm/jcb-gdas/observations/atmosphere/aircraft.yaml.j2` (NOAA-EMC GDASApp
develop, read 2026-12-09) for the QC filters, observation errors and VarBC.
Its `ObsErrorFactorPressureCheck` (t x8, u/v x4, q x8 per model level below
the surface) is the `below_surface` check ("Below the model surface"
below; on by default since 2026-12-22). Not implemented from it:
`SurfaceWindScalingPressure` (H(x) wind
scaling near the surface), its humidity errors (relative to the model's
saturation q, via that pressure check), the `KX130` VarBC record for AIREP
(see VarBC below) and its wind/q QM rule (rejects only QM 9-15; we keep QM
<= 3, as GSI, by choice).

History: until 2026-12-09 the read-time QC and errors followed JEDI UFO's
test config `test/testinput/instrumentTests/Aircraft_obs/aircraft_gfs_qc.yaml`
instead (a 2.0 K / wind pressure-table default error; Bounds Checks on t, q,
u/v, wind speed and winds above 126 hPa; a 6-sigma / 19 m/s wind
background check and WindDirAngleDiff 50 deg; no inflations, the
altitude-rate x1.5 only with VarBC on). The acftexp1-7 runs used that, at
commit `19fdbce`; it was briefly kept as `qc_reference: ufo_gfs_qc`
(`5e398bc`) and then removed. Their configs (local) now carry only a note.

**Archive.** `prepbufr_acft_profiles_parquet`, a separate archive with the
same `<root>/<YYYY-MM-DD>/<HH>/{reports,levels,events}/<CLASS>/` layout
(classes `AIRCAR`/`AIRCFT`). Never combine it with the main archive's own
AIRCAR/AIRCFT classes: those carry the same observations, split into mass
and wind rows. `observations.aircraft.path` is therefore required, with no
fallback to the psobs path (`load_config` rejects the psobs path). Facts the
reader relies on (checked on 2015-01-01..18):
- one level row carries t, u, v and (sometimes) q together;
- `report_type` is 3xx (single level), 4xx (ascending profile) or 5xx
  (descending profile); the last two digits are the instrument, so UFO's
  ObsType is `100 + rt % 100` for t/q and `200 + rt % 100` for u/v;
- every level has its own flight-path position and time, stored in the
  `drift_latitude`/`drift_longitude`/`drift_time_hours` columns. The names
  come from radiosonde balloon drift; aircraft don't drift -- for them
  these are simply where and when each level was measured. Single-level
  (3xx) reports: identical to the report's position/time. Ascending
  (4xx) levels: median 26 km / 4 min from the report header, up to 537 km
  / 46 min; descending (5xx): median 124 km / 11 min, up to 910 km / 70
  min (AIRCAR, 2015-01-01 00Z);
- `instantaneous_altitude_rate_ms` is filled for 4xx/5xx only;
- no VIRTMP events, so `temperature_c` is sensible temperature
  (`common.sensible_temperature` is still applied, a no-op here);
- each cycle file holds offsets of exactly -3h and +3h, so the reader keeps
  [-3h, +3h) per file (UFO's "bound to include: begin") and a boundary
  observation is not counted twice.

**Observations are points.** Every level is its own observation at its own
flight-path position, time and pressure -- as in JEDI, whose `VertInterp` takes
each location's own model column (`ufo_vertinterp_mod.F90`) with no merging
of levels that fall between the same two model levels; `obsgrouping` only
defines records (for per-record bias correction). Each point goes to the
obs slot nearest its own time (`time_tolerance_hours`, default `dt_obs/2`).
`aircraft_traj` holds flat per-slot point arrays padded to the largest
slot, not raobs's (level x station) layout -- that layout would be almost
entirely padding for ~25k single-level points per hourly slot.

**Forward operator** (`_compute_aircraft_observation_diagnostics_at_time`):
the raobs `'log-linear'` operator with per-level positions (raobs's
`use_drift_position` mechanism) applied per point --
horizontal weights at the point's position (`grid_interp.weights`), its
nearest model level by raw hPa distance, and the log-linear bracket to the
adjacent level (`_vertical_interp_weights`, shared with raobs's
`_raobs_vertical_interp_weights`), clamped at the top/bottom level like
JEDI. Same supported backends as raobs (`AIRCRAFT_SUPPORTED_BACKENDS`).
That is `vertical_interpolation: log-linear`, the default; raobs's other two
modes are also accepted: `'nearest'` (the nearest level's own value, no
vertical correction) and `'exact'` (the same, keeping only points within
`pressure_match_tolerance_hpa`, default 0.05, of that level -- the rest get
the `pressure_match` bit, 32, in the diagnostics' `<base>_qc_flag`). Unlike
radiosondes, aircraft do not report at the model's levels, so `'exact'`
keeps few points: with ACE2's 13 derived levels, about 2% at 0.05 hPa
(mostly FL340 = 250 hPa) and 17% at 5 hPa (2015-01-04T12 window).

**Configuration.** Like raobs's `error_std`, the aircraft errors and QC
thresholds are config keys, `observations.aircraft.error_std`,
`.error_inflation`, `.bg_check` and `.wind_gross_check`, whose defaults
(`aircraft_parquet.AIRCRAFT_ERROR_STD`/`AIRCRAFT_ERROR_INFLATION`,
`AIRCRAFT_BG_CHECK`/`AIRCRAFT_WIND_GROSS_CHECK` in
`long_window_4dvar_utils.py`) are the GDASApp values below; acftexp8/9 and
`configs/config.yml.template` spell them out in full. Override rules:
`error_std` -- a listed variable replaces that variable's whole
{ObsType: error} dict (a type left out gets no error); `error_inflation`
-- a listed entry replaces the default entry (all its keys required),
`null` disables it; `bg_check` -- a listed variable replaces its entry,
`null` disables it; `wind_gross_check` -- listed keys replace the
default's (`cgross` as a whole), `null` disables the check.

**Observation error** (`error_std`: per variable, per UFO ObsType, a
constant or a {hPa: error} table -- UFO `ObsErrorModelStepwiseLinear`:
linear in pressure, NOT ln(p) as raobs's tables, held at the end values):
- t: ObsType 130 1000->800 hPa 2.5->1.7; 131, 133 and 135 1.4706->1.0;
  132 and 134 their own tables. No default: another type has no error and
  is not used (`QC_NO_ERROR`).
- u/v: 230: 3.6, 231: 3.0, 233: 2.5, 234/235: 3.0 m/s, 232 its own table;
  no default.
- inflations (`error_inflation`, `aircraft_parquet.error_inflation_factor`;
  `where` bounds inclusive): `quality_mark` x1.2 for quality mark 3 or 7
  (all variables); `t_upper` t x1.2 at p <= 100 hPa; `t_low_level_types`
  x10 for ObsType 130 t at p >= 500 hPa; `t_climb` x1.5 where the altitude
  rate >= 30 m/s (climbs only; VarBC on or off -- it is a plain error
  filter in GDASApp; it was `bias_correction.rate_error_threshold_ms`/
  `rate_error_factor` until 2026-12-09); `wind_upper` u/v x1.2 at p <= 50
  hPa.
- q: ObsType 133 only (UFO aircraft_gfs_qc.yaml's rule), RELATIVE (`scale_factor_var: ObsValue/
  specificHumidity`: table value ~0.17-0.20 x observed q). Other types
  have no error in this archive and are not used (`QC_NO_ERROR`).

**QC.** Read time (`aircraft_parquet.py`, bits in `<base>_qc_flag`; the
quality mark itself is in the diagnostics' `<base>_quality_mark`): quality
mark <= `quality_mark_max` (default 3 for every variable -- GSI's `lim_qm`;
GDASApp agrees for t but rejects only QM 9-15 for u/v/q; `null` disables
it). No bounds checks (bits 2/4/8 of `<base>_qc_flag`, the old gfs_qc
checks, are unused). In the forward operator, from the current (or, with
`frozen_qc`, the background) state: Background Check |O-B| > threshold x
error (UFO `BackgroundCheck.cc`; `bg_check`: `threshold`, optional
`absolute`, and `quality_mark_factor` for the `quality_marks`): t 7 on the
bias-corrected H(x) (`HofXBc`), q 8, x0.7 (4.9, 5.6) for quality mark 3
(t) / 3, 7 (q). Winds (`wind_gross_check`): GDASApp's gross check, a Background Check with
`function absolute threshold: WindsSPDBCheck` (UFO `WindsSPDBCheck.cc`):
reject u where |u_o - u_b| > cgross x clamp(error, 1.4, 6.1) x |u_o - u_b|
/ |V_o - V_b| -- i.e. the vector O-B exceeds cgross x clamp(error), unless
u's own O-B is 0 -- and v likewise; cgross 6.0/6.5/7.0/7.5/7.5/7.5 for
230-235, x0.7 (QM 3). No direction check.

**Below the model surface** (`observations.aircraft.below_surface`, ON by
default -- absent, `true` or `{}`; `false`/null = off; `_resolve_aircraft_below_surface`).
Runs from before 2026-12-22 (including every acftexp and aifs37-t1 run so far)
did not have it; a restart of one with the current code does, unless its
config sets `below_surface: false`. GDASApp's
`ObsErrorFactorPressureCheck` (UFO `ObsErrorFactorPressureCheck.cc`; for
aircraft, whose obs carry no reported height) adds `inflation factor` x rlow
to the error, rlow = the number of model levels the ob lies below the model
surface, both located in ln p on the model's full levels by `grdcrd1`, which
extrapolates linearly from the lowest two levels. GDASApp's factors are t 8
K, u/v 4 m/s and q 8 -- the q one in kg/kg on an absolute (qsat-scaled)
error, so any q below the surface is effectively dropped. Nothing is
rejected: the background check then uses the inflated error.

A pressure-level model has no terrain-following levels to count, so rlow is
counted on GFS L127's (`global_hyblev.l128.txt`): its lowest levels are pure
sigma, 0.002553 apart in ln p at any surface pressure (2.55 hPa at 1000
hPa), so for any ob below level 1 UFO's count is exactly
`rlow = max(ln(p_obs / sp_b), 0) / level_dlnp`. One GFS level is ~2.5 hPa,
so the GDASApp factors leave a t ob 1 level down ~2% of its weight and a
wind ob ~16% (at 1.4 K / 2.6 m/s errors); 10 hPa down, ~0.2% and ~3%.
`max_depth_hpa` (default 10; not in GDASApp, null = inflation only) also
rejects obs more than that below sp_b (`qc_flag` bit 64,
`below_model_surface`), so the diagnostics' used counts carry only obs with
weight, and the deepest obs -- whose inflated error would otherwise pass
almost any background check -- are out.

sp_b is the BACKGROUND surface pressure (`decode_state`'s
`surface_pressure`, linear in time between the 6 h states and bilinear at
the point, as the loss), resolved once per window in the first background
pass (`compute_ps_observation_hx` with `step_start == 0`) and fixed through
the minimization -- UFO runs its filters once per outer loop -- so frozen or
live QC, the inflation and rejection do not move with the analysis. It is
applied before the background check and the wind gross check, which use the
inflated error (GDASApp defers it to the post filters ahead of them). VarBC's
window (n, H) is built at read time, before it, as for the background check
("Deliberate differences" in `src/aircraft_bias.py`). The diagnostics carry
`below_surface_hpa` (p - sp_b) per point; `<var>_error_std` includes the
inflation. Needs the model's surface pressure: off by default for
`graphcast`, an error if set there.

How many obs it touches (exp5/exp6 of the aifs37-t1 set, 2015-01-01T00 to
01-12T18, first 6 h of each window, obs used by the run): 1.5-1.6% of the
used t and u/v obs are below the background surface (median 11-12 hPa, 90%
37 hPa), ~0.9% more than 10 hPa; 70% ascents, 29% descents, 83% over North
America, mostly at low coastal airports whose smoothed O96 terrain is
higher than the runway (Los Angeles, Phoenix, Denver, Anchorage, Seattle).
Their O-B grows with depth -- t RMS 1.62 K at 0-5 hPa, 2.12 K at 10-25,
2.62 K at 25-50, 4.31 K beyond 50 hPa, with a cold (O-B < 0) bias from -0.55
K at 10-25 hPa to -3.1 K beyond 50 hPa (the model's below-ground
temperatures are too warm); winds only 3.77 -> 4.16 m/s (vector RMS)
over 0-50 hPa. QM-rejected q (none usable in 2015) shows no clear trend
(0.5-0.76 g/kg). The scripts are outside the repo, in the sibling
`add-parquet-acft-dev/diag_below_surface/`.

**Density control** (`observations.aircraft.density_control`, default
null = off; `_density_cap_weights`). Aircraft obs crowd: on exp3 (aifs37-t1,
2015-01-01T00 to 01-07T06, first 6 h of each window) ~118 k wind and ~114 k t
reports are used per 6 h (radiosondes ~7.7 k / 6.7 k), 76% of them over
CONUS; per (1 deg box, nearest of the 37 model levels, hourly slot) the
typical used aircraft ob shares its cell with ~5 others (median cell 6, 90%
of obs in cells of <= 21; 58% in cells of >= 5), worst at 925-1000 hPa
(airport ascents/descents, median 9-11) and at 700 and 200 hPa; radiosondes
are 1 per cell. Their Jo was 55-79% of J (exp5, exp2).

Operational GSI global (`read_prepbufr.f90` -> `phil2.f90:denest`, applied
in `setupw.f90`; X. Su 2019) down-weights aircraft WINDS (uv 230/231/233,
convinfo `ithin=20`: dentrip 2, rmesh 100 km, pmesh 800 m, ptime 1 h; p >=
100 hPa): a randomized-Hilbert-curve estimate of the number of obs per
100 km x 100 km x 800 m volume, per 1-h bin of the window, and Jo weight
min(1, 2 / density) (`ratio_errors *= sqrt(w)`). `setupt` never reads the
weight, so aircraft t has none; no documented reason. Here the density is a
plain count per (box_deg box, the model level the point is compared at
(`level_idx_<var>`), obs slot -- or `time_hours` bin of it, from
`time_offset_hours`), of one variable's USED obs, and the Jo weight is
min(1, cap / n). Defaults: 1 deg, cap 2 (about GSI's volume and dentrip;
100 km x 800 m is ~1 AIFS level aloft, 3-4 in the boundary layer), t, u, v
and q (each counted on its own obs; t too, unlike GSI -- it is as crowded).
Unlike `obs_density_box_deg` (the two are exclusive) nothing is rescaled,
so the total aircraft weight drops; every ob keeps its own error, QC and
VarBC tail (thinning or superobbing would not). The weights follow the used
mask -- fixed with frozen QC, live otherwise, as the other density options
-- and enter the aircraft Jo term only (`<var>_error_std` is unchanged;
the diagnostics' `<var>_density_weight` holds w at the background, the
effective error being error_std / sqrt(w)); the log prints the share of the
used obs' weight kept per slot.

Expected effect, from exp3/exp5 (1 deg, hourly cells): the weight kept is
30% (cap 1), 47% (cap 2), 65% (cap 4) of the obs -- at cap 2, 36% over
CONUS and 79% elsewhere -- but exp5's aircraft wind Jo (background and
analysis alike) only drops to 47 / 65 / 82%: the untouched isolated obs
(oceans, polar, SH) have the larger normalized O-B. To first order that
moves aircraft's share of J from ~55% to ~44% (cap 2) / ~37% (cap 1) in
exp5, ~79% to ~71% / ~64% in exp2. The scripts are outside the repo, in the
sibling `add-parquet-acft-dev/diag_obs_density/`.

**GDASApp vs. the old aircraft_gfs_qc QC on 2015 data** (reader on the 2015-01-05 00-05Z
window; wind QC on exp6's real background O-B, 2015-01-03/05/07 cycles,
leads 0-5 h): the read-time side is nearly identical -- same 136k usable t
and 141k winds; 66 t errors differ (10 AIREP x10 at p >= 500 hPa, 56
climbs x1.5); no QM 3/7, nothing above 100 hPa, and every 135/235 ob is QM
9/13 (rejected by both, so the 135 error rules don't matter for 2015). The
change is the wind QC: GDASApp keeps 99.98% of the usable winds vs. 98.3-
98.8% for gfs_qc, i.e. 1.6-2.6k more per 6 h, almost all rejected by
WindDirAngleDiff before -- light winds (median |V_o| 5 m/s) near 850 hPa
with O-B ~6 m/s; the 6-sigma check rejects only ~20-40 in either.

**Humidity.** In the 2015 archive, 93% of aircraft humidity has quality
mark 9 (set by program code 4), the rest 13/14; none has QM <= 3. GSI
monitors QM >= 4 (`read_prepbufr.F90`: `lim_qm = 4`, `usage = 101`) and
GDASApp rejects QM 9-15, so with the default no aircraft humidity is
assimilated. `quality_mark_max: {q: 9}` turns it on: against ERA5 at
2015-01-01 00Z its O-B std is ~2.4x the UFO error (vs ~1.0x for t/u/v),
so it is noisier than that error assumes. As for raobs, ACE2 (total-water
'q') must drop `specific_humidity`.

**Humidity QM: the public `.nr` file differs from what GSI reads
(resolved 2026-12-07).** "QM <= 3 only" is right for 2015 but not in
general. A GSI test run's `diag_conv_q_ges.2022010600_ensmean.nc4`
(EnKF-only GSI observer, 2022-01-06 00Z) has 7,884 ObsType 133 humidity
obs, all used. Each one matches a level of this archive's `2022-01-06/00`
cycle exactly (tail, pressure, q value), but by the archive's humidity
QM, GSI "used" QM 13 obs:

| QM in archive (`.nr`) | program / reason | levels | used by GSI |
|---|---|---|---|
| 3 | 15 / 822 | 3 | 3 |
| 9 | 4 / 5 | 2,626 | 0 |
| 13 | 13 / 815 | 7,881 | 7,881 |
| 13 | 13 / 6, 7, 21, 23 | 181 | 1 |
| 14 | 1 / -, 13 / 924 | 491 | 0 |
| 15 | 1 / - | 78 | 0 |

Cause: GSI has no QM override. `read_prepbufr.F90` reads the top-of-stack
`QQM` via `ufbint`, and QM >= `lim_qm` (4) is monitor-only (`usage =
101`). With `aircraft_t_bc=.true.` it reads all aircraft from
`prepbufr_profl`, the run's own `gdas.t00z.prepbufr.acft_profiles`.
The run's `enkfgdas_eobs.log` confirms both: the namelist has
`aircraft_t_bc=.true.` (`AIRCRAFT_T_BC = T`), the script runs
`ln -sf .../gdas.t00z.prepbufr.acft_profiles prepbufr_profl`, and the
`OBS_INPUT` table reads t, q and uv from `prepbufr_profl`. The run's
`gdas_prep.log` shows where it was staged from: `prep.sh`/`getdump.sh` copy
it from the global-workflow dump archive (`DMPDIR`),
`/scratch3/NCEPDEV/global/role.glopara/dump/gdas.YYYYMMDD/HH/atmos/`. That
archive is group `rstprod` (restricted data; never copy it outside rstprod
access or into this repo) and only starts at `gdas.20191201`, so there is
no restricted acft_profiles file for the 2015 experiments there. That
file is not the public `gdas.*.prepbufr.acft_profiles.nr` this archive is
built from. Converted with the same `convert_prepbufr_to_parquet.py`, the
run's file has the same 7,881 AIRCAR humidity levels at QM 1 (program 15 /
reason 831), which are exactly the ones GSI used. The `.nr` file has them at
QM 13 / reason 815.

*The QM 1 is in the restricted file itself, not set later by GSI*
(checked 2026-12-08 from the converted `events` tables, which keep each
level's full PREPBUFR event stack). In both files every aircraft
humidity, temperature and wind level has a one-event history, so
neither file shows the other's mark as an earlier event, and GSI reads
the current mark unchanged. Humidity event histories:

| Levels | Restricted `acft_profiles` (GSI's input) | Public `.nr` |
|---|---|---|
| 7,881 AIRCAR | QM 1 / program 15 / reason 831 | QM 13 / program 13 / reason 815 |
| 2,626 AIRCAR | QM 9 / program 4 / reason 5 | QM 9 / program 4 / reason 5 |
| 100 AIRCAR | QM 13 / program 15 / reason 21 | QM 13 / program 13 / reason 21 |

Temperature and wind marks agree closely (current QM, share of levels):

| | Restricted | `.nr` |
|---|---|---|
| t AIRCAR | QM 1 93.5%, 13 5.0%, 14 1.5% | QM 1 93.2%, 13 5.3%, 14 1.5% |
| t AIRCFT | QM 1 83.9%, 13 9.1%, 14 3.8%, 9 3.1% | QM 1 84.7%, 13 9.3%, 9 3.5%, 14 2.5% |
| wind AIRCAR | QM 1 94.3%, 13 5.2%, 14 0.5% | QM 1 94.0%, 13 5.5%, 14 0.5% |
| wind AIRCFT | QM 1 84.3%, 13 10.7%, 14 5.0% | QM 1 89.3%, 13 9.6%, 14 1.2% |

(AIRCFT shares differ mainly because `.nr` lacks ~1,700 AIRCFT levels.)
But their QM 1 / 13 events, too, are program 15 in the restricted file
(t 124,597 + 7,482; wind 124,976 + 7,855) and program 13 in `.nr` (t
122,981 + 7,626; wind 124,000 + 7,887). So the two products come from
different aircraft QC runs (event program 13 vs. 15) that agree on t/wind
and disagree on humidity. What programs 13 and 15 are is not in the
embedded BUFR table (it names the `QPC`/`TPC`/`WPC` fields, not their
values).

*Not an error inflation either.* A data-assimilation expert first
suspected GSI uses QM 13 obs with a very large error. The diag rules that
out: all 7,884 have `Analysis_Use_Flag` 1, input error median 17% RH
(5-95%: 17-19%, the standard ObsType 133 table), final median 22.5% --
smaller than raobs humidity's 28%, i.e. full weight.

Reading: the non-restricted product downgrades these
humidity obs instead of removing them; that they are restricted-
distribution data is an inference, not checked. The differences between the
two files at 2022-01-06 00Z:
- humidity: 7,849 matched levels QM 1 (run) vs. 13 (`.nr`);
- temperature/wind: about 300 matched levels QM 1 vs. 13 (~0.2%);
- AIRCFT: the run file has 1,710 more levels, including 1,462 humidity
  levels the `.nr` file has none of.

Implications: (1) this archive can't reproduce GSI's aircraft humidity use
from QM alone. Matching it would need treating `.nr` QM 13 / reason 815
humidity as QM 1, a rule verified only on this one cycle, or the
restricted files. (2) 2015 has no reason-815 levels (93% QM 9 with
program 4 / reason 3, the rest QM 13 with reasons 6/7/21/23/103), so it
is unknown whether the restricted 2015 file held usable humidity. (3) The
temperature/wind QM differences are small enough not to matter for the
current aircraft experiments. None of this matters for ACE2, which drops
humidity anyway.

Open question (sent to the expert 2026-12-08): why does the NNJA `.nr`
product mark most aircraft humidity QM 13 (program 13, reason 815) when
the restricted product has QM 1 (program 15, reason 831), and what are
event programs 13 and 15? Until answered, use the `.nr` humidity only
with its own QM (i.e. almost none at QM <= 3).

**Offline check** (2015-01-01 00Z slot, ERA5 O96 standing in for the model,
the repo's own `ReducedGaussianBilinearInterpolator`): 24.6k t / 25.5k u,v
points usable after read-time QC, 99-100% passing the background-dependent
checks; O-B std 1.0-1.2 K for t and ~2.6 m/s for u/v at every pressure
band, std(O-B)/error 0.9-1.2.

**Not implemented yet:** error inflations other than VarBC's, thinning
and an aircraft fixture in the mini-ACE2 test -- see "Aircraft:
validation status and remaining work" below.

**Diagnostics.** `<date>_aircraft_diagnostics_<window>h<suffix>_<n>it.nc`:
dims (time, obs_slot); per point lat/lon/pressure/report_type/
time_offset_hours/station_id (aircraft_id, or station_id where empty); per
variable observation, background, analysis, omb, oma, error_std,
available, used, analysis_used and the read-time qc_flag.
`compute_loss_4dvar` returns per-slot aircraft Jo as a 4th value (logged as
`all_loss_aircraft`). With VarBC on, also the bias fields listed below.

### Aircraft temperature bias correction (VarBC, `src/aircraft_bias.py`)

Per-tail variational bias correction of aircraft temperature, following
JEDI UFO's VarBC as GDASApp configures it for aircraft
(`parm/jcb-gdas/observations/atmosphere/aircraft.yaml.j2`; UFO
`ObsBias.cc`, `ObsBiasCovariance.cc`, `ObsBiasOperator.cc`, read
2026-12-07). An earlier GSI-style version (`aircraft_t_bc`) was replaced
before any run; GSI is described under "Remaining work" item 3 for
comparison. Used in real runs in the January 2015 AIFS 37-level T1
cycling (120 h window, 6 h cycles, 2015-01-01 to 01-12): t, u, v, q with
exact and with log-linear vertical interpolation, each with and without
`density_control` (run 9 in the results posted on PR #49).

**Switch.** Off by default. With it off nothing is called and the cost,
outputs and files are unchanged. To turn it on, temperature must be among
`observations.aircraft.variables`:

```yaml
observations:
  aircraft:
    bias_correction:
      enabled: True      # everything else: GDASApp/UFO defaults below
```

**Model.** Per record (tail) j and aircraft t ob i:

    bias_i = sum_k beta_jk p_ik,  p_i = [1, r_i, r_i^2]
    innovation_i = O_i - bias_i - H(x)_i
    J = Jo(innovations) + ... + J_beta,
    J_beta = sum over updated tails j, predictors k (beta_jk - beta_prior_jk)^2 / (f V_jk)

with f the overlap correction (`hessian_factor`, below; 1 = plain UFO).

- **Record** = `stationIdentification`, i.e. the raw PREPBUFR SID (UFO
  `bc by record: true`). Not the reader's `station_id`, which prefers
  `aircraft_id`. Every aircraft t ob with a non-empty SID is corrected,
  all ObsTypes included. GSI's ACARS->ACID swap is not used. AIREP (130)
  flight numbers are tails of their own: GDASApp does reassign ObsType-130
  `stationIdentification` to `KX130` (a pre-filter, as GSI pools them), but
  UFO's `ObsBias` takes its records from the `obsgrouping` built when the
  obs space is read (`ObsBias.cc`, before any filter), so whether that
  reassignment actually pools AIREP in UFO VarBC is unverified (needs a UFO
  run); not implemented. ~1.5k t obs per 6 h, ~700 flight numbers.
- **Predictors**: `obsMetadataPredictor` on `instantaneousAltitudeRate`
  (`instantaneous_altitude_rate_ms`, m/s), orders 1 and 2, uncapped. A
  missing rate (3xx single-level reports; archives without the column)
  contributes nothing, i.e. r = 0, as UFO's `ObsBiasOperator` skips a
  missing predictor term.
- **Background check** tests the corrected innovation.
- **Error**: x1.5 where r >= 30 m/s (GDASApp's filter; climbs only),
  applied at read time whether or not the switch is on (as in GDASApp,
  where it is not part of VarBC); VarBC's H uses that inflated error as
  is. (acftexp5/7 applied it here, with the switch only.) No new-tail
  inflation (that is GSI).
- **Prior variance V** (UFO `ObsBiasCovariance` constructor), per tail
  and predictor, from the tail's carried analysis variance A and its obs
  count n in the last window that saw it:
  - n > `minimal_required_obs_number` (20): V = 1.1 A + 1e-6;
  - otherwise: A = 2.0 A + 1e-6 and V = A;
  - V <= 10 (`variance_range`), A <= 1e4 (`largest_analysis_variance`);
  - a tail not in the state starts at A = 1e4, so V = 10 (std 3.2).
- **This window** (UFO `linearize`): a tail with <= 20 usable t obs is
  frozen -- its prior coefficients are applied but not optimized, and it
  keeps its (inflated) A. Otherwise beta is optimized and
  A = 1 / (1/V + f H), H = sum over its obs of p_k^2 / error^2 (the
  diagonal of H^T R^-1 H); A = 1e4 where H = 0 (e.g. the rate terms of a
  tail with only 3xx reports). f is the overlap correction below.
- **Which obs count.** The usable t obs and their errors after the
  below-surface check (`below_surface`), as UFO's VarBC counts only obs
  that pass the filters, with their final errors. The tables are built at
  read time (`get_aircraft`) and recounted after the first background pass
  (`_refresh_aircraft_bias` -> `aircraft_bias.refresh_window`): n, H, the
  update flags and A, keeping the tails and priors. A tail left with no
  usable obs is not updated and its state entry stays as it was. The log
  shows `aircraft bias correction after the below-surface check: ...`.
  The live background check is not part of the count (it can change every
  epoch). With `density_control` on t, each ob's term in H carries its Jo
  weight min(1, cap/n), computed over each slot's usable t obs, as Jo
  weights it (the recount then also runs without `below_surface`); n
  still counts obs.

**Overlap correction (`hessian_factor`).** This solver's windows overlap
(120 h windows cycled every 6 h: each ob is in ~20 windows), so the
variance carried from one window and the next window's data are mostly
the same obs, and UFO's update would count each ob ~20 times. By default
`load_config` (`_resolve_aircraft_bias_hessian_factor`, using
`aircraft_bias.overlap_hessian_factor`) sets

    f = 1 / (windows each ob is in) = dt_init / sum of window lengths

with window length = `n_verif * dt_verif` of every window run per cycle
(without `cycle: True` and `n_init > 1`: 1 / number of windows), capped at
1. Examples: 120 h / 6 h -> 0.05; 72 h / 6 h -> 0.083; 72 h / 12 h ->
0.167; 6 h / 6 h -> 1; 24 h + 120 h windows every 6 h -> 1/24. It follows
any change of window length or cycle interval. `hessian_factor: <number>`
overrides it (`1` = plain UFO). It is an approximation at the start of a
cold run, when early obs have been in fewer windows.

The factor applies to both the analysis-variance update and the
minimization. A = 1 / (1/V + f H), and J_beta is divided by f
(`aircraft_bias.prior_penalty`), so the minimization's precision for
beta is 1/(f V) + H = (1/V + f H) / f: the same minimizer as the
bookkeeping's, and the analysis variance written to the state file
describes the beta saved with it. (Before, J_beta had no factor, so
within a window beta fitted its obs ~1/f = 20 times more tightly than the
prior intends -- J. Whitaker's review of #49.) In steady state (V = 1.1 A)
the data's weight on beta per window, f H / (f H + 1/V), is
1 - 1/1.1 ~ 0.09, so a tail's memory is ~11 cycles (~2.75 days at 6 h).

**Config keys** (`observations.aircraft.bias_correction`; validated by
`aircraft_bias.validate_config`, unknown keys rejected):

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `False` | the switch |
| `predictors` | `[constant, rate, rate2]` | any non-empty subset, kept in this order |
| `minimal_required_obs_number` | 20 | <= this many usable t obs in the window: applied, not updated (UFO) |
| `variance_range` | `[1.0e-6, 10.]` | [smallest added, largest allowed] prior variance (UFO) |
| `largest_analysis_variance` | 1.0e4 | cap of A, and A where H = 0 (UFO) |
| `new_record_variance` | `null` | A of a new tail; null = `largest_analysis_variance` (UFO) |
| `inflation_ratio` | 1.1 | V = ratio x A + smallest (UFO) |
| `inflation_ratio_small` | 2.0 | the same for a tail with <= 20 obs last time (UFO "ratio for small dataset") |
| `hessian_factor` | `null` | null = overlap correction above; a number overrides (1 = plain UFO) |
| `rate_scale_ms` | 10 | optimizer-internal rescaling only (see below) |
| `learn_rate` | 0.01 | AdamW rate of the (scaled) coefficients |
| `init_file` | `null` | coefficient JSON to cold-start from instead of zeros |

Coefficients and variances are in UFO's raw units (K, K/(m/s), K/(m/s)^2,
variances squared), so the variance keys mean the same as in GDASApp.

**Code path** (all in `src/long_window_4dvar_utils.py` unless noted):

| Step | Where | What |
|---|---|---|
| config | `_validate_aircraft_config`, `_resolve_aircraft_bias_hessian_factor` | `aircraft_bias.validate_config`; requires temperature; resolves `hessian_factor` and `hessian_factor_source` |
| restart | `get_input` | on a restart sets `exp['aircraft_bias_restart_file'] = rpath + <date>_aircraft_bias_<ic_suffix>.json` |
| read | `src/aircraft_parquet.py` `load_aircraft_parquet` | per point `altitude_rate` (NaN where none) and `bias_tail` (`aircraft_bias.tail_keys`: stripped SID, '' = none) |
| tables | `get_aircraft` -> `_setup_aircraft_bias` | first window of the run: `aircraft_bias.initial_state` (restart file, which must exist, else `init_file`, else zeros) into `exp['_aircraft_bias_state']`; every window: `aircraft_bias.build_window` (tails, predictors, prior beta, V, A, H, update flags), the x1.5 applied to `error_t`, tables installed as `traj['bias_t']`; after the first background pass `_refresh_aircraft_bias` recounts n, H, the update flags and A without the obs the below-surface check rejected, with its inflated errors |
| operator | `_aircraft_t_bias`, `_compute_aircraft_observation_diagnostics_at_time` | bias per point, subtracted from the t innovation before the background check and Jo; recorded as `bias` for the diagnostics |
| minimize | `compute_optimal` | beta = a second AdamW parameter group (`learn_rate`, no weight decay, not gradient-clipped); frozen tails held at the prior with `torch.where`; J_beta added to the loss and logged per epoch as `J_aircraft_bias` in `<date>_loss_latent_*.json`; the best epoch's beta kept with the best increment |
| finish | `_finish_aircraft_bias` | best beta -> analysis coefficients; `aircraft_bias.update_state` (coefficients of updated tails, A and n of every tail seen); `aircraft_bias.save_state`; one-line log summary. No improving epoch: the state is left unchanged |
| output | `save_aircraft_diagnostics` | the bias fields below |

**Optimizer scaling.** Internally the coefficients are multiplied by
`rate_scale_ms`^k (k = power of r), the predictors divided by it and V
multiplied by its square, so the three coefficients have comparable size
under one AdamW step. This is a reparametrization only: the bias, J_beta
and the stored values are unchanged.

**State file**, written every cycle to `path_output` as
`<date>_aircraft_bias_<window>h<suffix>_<n>it.json` (atomic write; values
below are illustrative):

```json
{"format": "ufo-varbc-1", "date": "2015-01-01T06",
 "predictors": ["constant", "rate", "rate2"],
 "units": "K, K/(m/s), K/(m/s)^2 (rate in m/s, as UFO)", "n_tails": 6032,
 "tails": {"N123": {"coef": [0.31, 0.004, -1e-4],
                    "analysis_variance": [0.006, 2e-4, 2e-6],
                    "n_obs": 812, "n_updates": 2, "last_update": "2015-01-01T06"}}}
```

It holds every tail ever seen in the run (a tail absent from a window keeps
its entry unchanged). `load_state` rejects a file of another format or
predictor set. Within one job the state is carried in memory; a restarted
job reads the file of its restart date from `rpath` (the name matches when
`ic_suffix` is `<window>h_<n>it`, e.g. `120h_100it`). A missing restart file
is an error (`FileNotFoundError`), as a missing weak-constraint corrections
file is: continuing from `init_file` or zeros would silently restart the
bias from scratch.

**Diagnostics** (`<date>_aircraft_diagnostics_*.nc`, only with the switch
on): `t_bias_background` / `t_bias_analysis` (bias with the prior /
analysis coefficients), `t_omb_bc` / `t_oma_bc` (bias-corrected O-B /
O-A; `t_omb` / `t_oma` stay uncorrected), `altitude_rate`, `bias_tail`,
and the attribute `bias_correction`. `t_error_std` includes the x1.5.

**Deliberate differences from UFO:**
- The obs count deciding "frozen" and the x2.0 inflation is this window's
  count. UFO's by-record `ObsBiasCovariance::linearize` adds each cycle's
  count onto the count read from the previous file without resetting it,
  so its count is cumulative over cycles and outer loops, and a tail is
  effectively never frozen once it has passed 20 obs.
- The count and H use the read-time-usable obs and their errors, not the
  post-background-check set (UFO's EffectiveQC / EffectiveError).
- The overlap correction (UFO has no overlapping windows).
- One minimization per window instead of UFO's outer/inner loops.

**Real-data check** (2015-01-01T00 and T06 120 h windows, t with QM <= 3;
reader and tables only, no model): 2.29M usable t obs, all with a SID, on
6,032 tails; 4,200 updated (> 20 obs) holding 99.4% of the obs. By ObsType:
131 -- 323k obs on 1,151 tails; 133 -- 1.93M on 2,462; 130 (AIREP) -- 37k
on 2,419 flight numbers, 717 of them updated (GSI pools these into one
`KX130` tail, hence GSI-style keying gave 3,614 tails). 5,843 obs (0.26%)
get the x1.5 (every |r| >= 30 m/s is a climb; max |r| 60 m/s); r exists for
61% (the rest are 3xx). Reading a window takes ~10 s. After one cycle (plain
UFO, f = 1) the median analysis std is 0.078 K for the constant, 0.015
K/(m/s) and 0.0014 K/(m/s)^2 for the rate terms; 6 h later the data weight
is ~0.52 on nearly every tail (the UFO steady state).

**Setting up an experiment.**
- Copy the base config, add `bias_correction: {enabled: True}` under
  `observations.aircraft`, and give it its own `exp_name` (runs sharing
  one overwrite each other's files, the bias files included).
- A new run cold-starts from zero coefficients: the first cycles are
  spin-up (new tails have V = 10 and follow the data almost fully).
  To start from earlier coefficients, set `init_file` to a previous run's
  `<date>_aircraft_bias_*.json` with the same predictors.
- A restarted job (`restart: True`) picks up the coefficients from `rpath`
  automatically (log: `tails from restart`); it stops if that file is
  missing.
- Per cycle, the log shows `aircraft bias correction: N tails in window,
  M to update ..., hessian_factor 0.05 (overlap: 6 h cycle / 120 h window)`
  at setup and a summary line (constant mean/std over updated tails, prior
  std range, file saved) after the minimization.
- What to look at: z500 and ps/raobs O-B against the same config without
  VarBC; mean `t_omb_bc` vs `t_omb` by pressure band and by tail (the
  per-tail mean O-B spread should shrink: 0.45 K before); `J_aircraft_bias`
  relative to the aircraft Jo; and the coefficient time series per tail
  across the cycle files (drift, or following ACE2's own error along
  routes -- raobs, uncorrected, are the anchor).

**Tests.** `tests/unit/test_aircraft_bias.py` (record keys, predictors,
the x1.5, UFO prior/analysis variances worked by hand, the overlap factor,
state round trip and file checks); `tests/unit/test_aircraft_parquet.py`
(`altitude_rate`/`bias_tail` from the reader, `get_aircraft` tables, the
corrected innovation and its gradient w.r.t. beta, switch off = nothing
installed); `tests/unit/test_config.py` (validation, defaults, the
resolved overlap factor and the override);
`tests/golden/test_aircraft_toy_run.py`
(`test_aircraft_bias_correction_solver_run`: a toy run with a +-1 K tail
bias -- coefficients move the right way, are written, appear in the
diagnostics and seed the next cycle's prior).

## Aircraft: validation status and remaining work

### First cycling run (t1)

`test_ace2_6h_5d_100it-longcyc-obsint-1hour-ps_raobs_aircraft-t1`: ACE2,
5-day window, hourly obs slots, 100 iterations, ps + raobs (t/u/v,
`'exact'`) + aircraft (t/u/v, `'log-linear'`, all defaults), otherwise
identical to `...-ps_raobs-t6` (add-parquet-raobs-dev worktree). 16 cycles,
2015-01-01T00 to 01-04T18 (the 2 h job's walltime). **Adding aircraft made
the analysis worse:**

| z500 RMSE (m) at 01-04T18 | NH | TR | SH | global |
|---|---|---|---|---|
| ps + raobs + aircraft (t1) | 15.9 | 9.1 | 23.0 | 16.9 |
| ps + raobs (t6) | 10.9 | 5.7 | 12.4 | 10.0 |
| ps only (t6) | 14.2 | 5.7 | 14.1 | 12.0 |

t1's error grows every cycle; SH, with almost no aircraft, is hit hardest.
What the diagnostics show:
- **The aircraft data are fine.** The cycled background fits them better
  every cycle (chi2/n of O-B: t 5.3 -> 2.2, u/v 4.3 -> 1.8); mean O-B is
  below 0.3 K at every pressure band and near 0 for wind.
- **Aircraft dominate the cost.** About 2.4M aircraft points per variable
  per window (vs ~0.9M ps, ~0.2M raobs); aircraft Jo is ~86% of J in every
  cycle (~1.4e7 vs ~1.6e6 ps, ~7e5 raobs).
- **The fit to the other obs gets worse everywhere.** Background O-B RMS
  (first 24 h) at 01-04T12, t1 vs ps_raobs-t6: ps NH 1.79 vs 1.60 hPa,
  SH 1.63 vs 1.38 hPa; raobs t and u worse in every region, most in the SH.
  A global degradation points at the cost balance, not the aircraft data.
- **The balance penalty is diluted.** `jc_ps_weight` is multiplied by the
  number of **ps** obs only, so with J ~10x larger its relative weight drops
  ~10x.
- **No sign of live-QC gaming:** after slot 5 the analysis uses about as
  many aircraft obs as the background does.
- **Cost:** ~7.5 min/cycle vs 5.8 for ps + raobs; ~340 MB of aircraft
  diagnostics per cycle (~100 GB over 300 cycles).

When reading the diagnostics: the analysis (`*_analysis`, `*_oma`) is NaN
in obs slots 0-5 (the first 6 h) for EVERY obs type -- an existing
convention, not an aircraft bug -- so leave those slots out of any
background-vs-analysis QC comparison.

### t2 and t3

Both differ from t1 only as listed (untracked configs
`configs/longcyc-old/config_test_ace2-longcyc-obsint-1hour-ps_raobs_aircraft-t{2,3}.yml`):
- **t2:** aircraft `vertical_interpolation: exact`,
  `pressure_match_tolerance_hpa: 5.` -- keeps ~15-17% of aircraft points,
  mostly at 200-300 hPa (FL340 = 250 hPa dominates), compared with the
  level value.
- **t3:** `obs_density_box_deg: 10.` for raobs and aircraft (ps unchanged).
  The weights are normalized per type (and per slot and variable), so this
  only shifts weight from dense to isolated obs WITHIN each type; aircraft
  keeps ~86% of J. It cannot fix the cross-type imbalance by design.

Result over the 15 shared cycles 2015-01-01T00 to 01-04T12 (lead 24 h,
global z500 RMSE): ps_raobs-t6 9.7 m, t2 11.1, ps_only-t6 11.2, t3 12.7,
t1 15.2. No aircraft run beats ps_raobs-t6 except at 250 hPa wind (t3
best, 3.8 vs 4.6 m/s). t2 beats t1 consistently, but exact matching also
drops ~85% of the aircraft points, so better vertical matching and less
aircraft weight in J are not separated; t3 changes raobs weighting too.

### acftexp1-7: AIFS-1.0deg vs. ACE2 (2026-12-09)

Seven experiments per backend, identical except for the aircraft setup
(`exp_name` `...-acftexp<N>-...`, `aifs2-1.0deg-v1.0` and `ace2`, 5-day
window, hourly slots, 100 iterations, ps + raobs in all):
1 no aircraft; 2/3 + aircraft u/v, `exact` (5 hPa) / `log-linear`;
4/6 + aircraft t/u/v(/q), exact / log-linear; 5/7 as 4/6 with VarBC.
Scored over the 29 cycles all 14 runs share (2015-01-01T00 to 01-08T00),
analysis at 24 h lead vs. ERA5, and as O-B/O-A against raobs. The scripts
live outside the repo, in the sibling `add-parquet-acft-dev/plots/`:
`multivar_err_ts_4x4_panel_compare.py` (now 4 x 6: Z500, Z250, T500,
T250, Q850, 250 hPa wind) and `raobs_tuvq_profile_aifs1deg_acftexp_byregion.py`.

**No humidity is assimilated.** The "tuvq" AIFS runs (4-7) use no
aircraft q (`q_used` is 0 everywhere: every 2015 aircraft q is QM 9 or 13,
see "Humidity" above), and QC also rejects nearly all raobs q (2015-01-05T00:
~100 of ~3,300 at 1000 hPa, none above 925 hPa; O-B itself looks normal,
~1 g/kg RMS at 850 hPa). So 4-7 are effectively t/u/v runs, like ACE2's.

**AIFS beats ACE2 everywhere, and only AIFS gains from aircraft.** Global
24 h analysis RMSE, no aircraft: Z500 6.9 vs. 9.8 m, T500 0.78 vs. 0.94 K,
WIND250 3.3 vs. 4.7 m/s. ACE2 also has biases AIFS lacks (250 hPa wind
-1.8 m/s, T500 -0.3 K, tropical Z500 +3.4 m). Every ACE2 aircraft run
degrades Z500/T500 (best, exp4: 11.4 vs. 9.8 m; SH up to ~21 m with
log-linear); the AIFS exact runs are neutral to better on every variable.
That points at ACE2-specific problems (8 layers, aircraft Jo dominance; see
t1), not the reader or QC.

**`exact` beats `log-linear` for the mass field.** Z500 is worse with
log-linear in all 24 pairs (2 backends x 3 pairs x 4 regions; AIFS
+0.35-0.6 m global, ACE2 +3.4-4.1 m), with a growing positive Z500 bias
(tropics: AIFS +2.3, ACE2 +6.7 m); T500 nearly always worse. 250 hPa wind
is mixed (log-linear often slightly better). The AIFS follow-up uses
exact only.

**AIFS, exact: the impact is an NH 250 hPa effect.** ~94% of the aircraft
t/u/v obs used are north of 20N (86% of those over North America; tropics
2.5%, SH 3.7%), i.e. ~30x the NH density elsewhere. ERA5, 24 h lead, NH:

| NH RMSE | no aircraft | +uv | +tuv | +tuv VarBC |
|---|---|---|---|---|
| Z250 (m) | 10.02 | 9.01 | 9.14 | 8.92 |
| T250 (K) | 0.898 | 0.852 | 0.833 | 0.829 |
| WIND250 (m/s) | 3.02 | 2.62 | 2.60 | 2.59 |
| Z500 (m) | 7.46 | 7.37 | 7.31 | 7.35 |

Raobs O-B (cycles 11+, all leads) agree: NH t at 250 hPa 1.184 / 1.174 /
1.148 / 1.141 K, u/v at 250 hPa ~5% better with aircraft. Globally Z250
improves 3.5-5%, T250 ~4%, Z500 ~1%. That's expected: aircraft are mostly at
cruise level, and Z500 depends on the column below 500 hPa. The
tropics/SH gain little; tropical Z250 gets worse with aircraft t (5.83 ->
6.12 m) from only ~4k cruise-level obs per window.

**Aircraft temperature brings a warm bias at 200-300 hPa.** The analysis
gets warmer against both references: T250 bias vs. ERA5 0.00 -> +0.08 K,
Z250 bias -0.1 -> +2.0 m (global), raobs t O-B bias at 250 hPa -0.13 ->
-0.23 K (model warmer). Without VarBC, adding aircraft t to u/v makes NH
Z250 slightly worse (9.01 -> 9.14 m). Z250 bias drifts upward in every
run, even without aircraft (about -2.5 to +2.5 m over the week);
aircraft add to that drift. Aircraft t O-B (leads 0-24 h, NH) changes sign
at ~200 hPa: +0.15 K at 200-350 hPa, -0.18 K above 200 hPa; both are mostly
level flight. Compared with raobs O-B in the same layers (rough, different
leads and places), the 200-350 hPa aircraft look ~0.3 K warmer than
raobs (an obs bias), while above 200 hPa they roughly agree with raobs (so
there the departure is model bias).

**VarBC (exp5 vs. 4): a small gain at 250 hPa, none at 500 hPa.** NH Z250
-2.4%, T250 -0.5%, wind unchanged; raobs t O-B bias at 250 hPa -0.26 ->
-0.21 K; it consistently lowers the Z500 bias (~0.1 m) but not the Z500/T500
RMSE (SH slightly worse in both periods). Band means of the applied
correction (NH, leads 0-24 h): +0.03 K at 200-350 hPa (against a +0.15 K
departure), -0.15 K above 200 hPa (where the departure looks like model
bias). The coefficient histories (`*_aircraft_bias_*.json`, 5,515 tails,
~2,600 updated per cycle) show:
- **Real per-tail bias, learned fast:** spread of the constant across tails
  0.30 -> 0.58 K within ~4 cycles, then flat; tail constant at 01-04T12
  vs. 01-08T00 correlated 0.85; constant vs. the tail's mean O-B 0.88.
  The first-cycle spread (0.30 K) is below the 0.45 K O-B spread measured
  on ACE2 (item 3 below). The constants spin up in about a day, not weeks.
- **A common-mode drift that follows the model:** the median constant
  falls steadily, +0.16 -> +0.01 K over the week (obs-weighted mean +0.01
  -> -0.05 K), much as the model's NH T250 bias grows. Uncorrected raobs
  are the only anchor and are outnumbered ~10:1 by cruise-level aircraft t
  (by count), and in a 5-day window the model's own bias can't be absorbed
  by the initial state, so part of it goes into the coefficients.
- **The pressure dependence is weak per tail:** tails flying mostly at
  200-350 hPa average +0.056 K, mostly above 200 hPa -0.061 K, small next to
  the 0.58 K spread (correlation with the fraction above 200 hPa -0.10).
- Rate terms are small (+0.006 K/(m/s), +0.0007 K/(m/s)^2; ~+0.13 K at
  10 m/s).

Caveats: one week; ERA5 assimilated these aircraft and the raobs are
assimilated in every run, so neither reference is independent (they agree
in sign). VarBC's 0.5-2% differences need a longer exp4/exp5 pair.

### GDASApp-QC experiment sets: acftexp8/9 and aifs37-t1 acftexp1-4 (2026-12-10)

The first trials with the aircraft implementation following GDASApp
throughout (JEDI `VertInterp` log-linear operator, GDASApp
`aircraft.yaml.j2` errors/QC/VarBC, QM <= 3; see "Aircraft" above). Every
aircraft config spells out the full `error_std` / `error_inflation` /
`bg_check` / `wind_gross_check` block with the GDASApp defaults, ready for
tuning. Configs and launchers are local (gitignored `configs/config*longcyc*.yml`,
`slurm/*longcyc*.sh`).

- **AIFS-1.0deg acftexp8/9** (`config_test_aifs2-1.0deg-v1.0-longcyc-obsint-1hour-acftexp{8,9}-*.yml`):
  acftexp6/7 (ps + raobs `exact` + aircraft t/u/v/q log-linear, without/with
  VarBC) with the GDASApp QC instead of aircraft_gfs_qc.yaml's -- the only
  change, so acftexp8 vs. 6 and 9 vs. 7 isolate the QC. Prepared, not yet run.
- **37-level AIFS (T1) aifs37-t1 acftexp1-4**
  (`config_test_aifs37-t1-longcyc-obsint-1hour-acftexp{1..4}-*.yml`,
  `slurm/run_aifs37-t1-longcyc-obsint-1hour-acftexp{1..4}-*.sh`): the
  acftexp7 settings (120 h window, 1-hourly obs slots, 6 h cycling from
  2015-01-01T00, learn_rate 2e-3, 100 iterations, ps + raobs t/u/v/q) on
  the 37-level O96 T1 checkpoint (`AIFS3ZarrModel`, `aifs3` env,
  `aifs_ic_source: training_zarr` -- ERA5 ICs/verification from its
  training zarrs, no `ic_cache`; `reset_ocean_vars: [siconc]`, as
  `configs/config_test_aifs37.yml`). Raobs use `vertical_interpolation:
  log-linear` too (37 levels are not the mandatory levels, so `exact` would
  keep few):
  1. ps + raobs (no aircraft);
  2. + aircraft u/v;
  3. + aircraft t/u/v/q, no VarBC;
  4. + aircraft t/u/v/q, VarBC for temperature.

  Submitted 2026-12-10 as 7 h jobs (28649392-95; they stop at the walltime,
  continue with `-1rst` restart pairs). Untested before submission: GPU
  memory and time per cycle with 37 levels and 1-hourly slots (the T1
  cycling runs elsewhere used 6-hourly obs); if it runs out of memory, try
  `checkpoint_stride` first. Exp names `test_aifs37-t1-5d_6h_100it-longcyc-obsint-1hour-acftexp{1..4}-*`.

### Remaining work

1. **Evaluate t2 and t3** -- done, see "t2 and t3" above.
2. **Balance between observation types.** Density weighting is per type on
   purpose: a joint, all-type box count would treat one ps ob, one aircraft
   temperature and (later) one AMV, GPSRO or radiance ob as equal units, and
   adding a new type would silently re-weight the others. Cross-type balance
   should come from something explicit and per type, in order of
   preference: (a) observation errors right for this system, including the
   inflations below; (b) an optional per-type rescaling target (e.g. the
   number of occupied boxes instead of the obs count); (c) a plain per-type
   Jo weight, for diagnostic runs only. Also decide whether `jc_ps_weight`'s
   N_obs should count every assimilated ob, not just ps.
3. **Temperature bias correction (per aircraft tail).** All three
   references use per-tail predictors constant, altitude rate and altitude
   rate squared:
   - GSI (`aircraft_t_bc=.true.`, `setupt.f90`, `aircraftinfo.f90`,
     `berror.f90`): coefficients in the control vector (VarBC), carried
     between cycles in `aircftbias_in/out`; tail = SID, ACID for SID
     'ACARS', one 'KX130' tail; |rate| >= 30 m/s sets the predictor to +30
     with the error x1.5; new or all-zero-coefficient tails get the error
     x1.2. The prior is TIGHT: the namelist's `biaspredt=1e5` is replaced,
     with `newpc4pred=.true.` (the GFS setting), by a per-tail variance --
     new tail 0.01 K^2 / 1e-4 / 1e-5 for constant / rate / rate^2 (rate in
     m/s), then the Hessian-updated analysis variance x1.005, capped at
     0.1 / 1e-3 / 1e-4.
   - GDASApp `aircraft.yaml.j2` + UFO: VarBC per record (`bc by record:
     true`, SID) on airTemperature only, `obsMetadataPredictor` on
     `instantaneousAltitudeRate` (orders 1 and 2, uncapped); error x1.5
     where rate >= 30 m/s; per-tail prior variance = previous analysis
     variance x1.1, capped at 10 (new tails 10) -- loose, adapting to the
     data. **Implemented** (see "Aircraft temperature bias correction" above).
   - UFO `aircraft_geos_qc.yaml`: static per-tail coefficients from CSV
     files, rate predictors zeroed where rate >= 50.

   This archive has what's needed: the SID (6.0k tails per window, the
   4.2k with > 20 obs hold 99.4% of the data; keyed by `aircraft_id` it
   would be 12.4k) and
   `instantaneous_altitude_rate_ms` (4xx/5xx only; 0 for 3xx). Per-tail
   bias is real but only partly persistent: per-tail mean O-B spread 0.45 K
   (vs 0.10 K from noise alone; 20% of tails beyond 0.5 K), but the
   correlation between a tail's mean O-B in the first and second 60 h of a
   window is only 0.37, so part of it is ACE2's own error along fixed
   routes. Options: (a) online VarBC -- a [n_tail, 3] coefficient tensor in
   the control with a prior from the previous cycle and a bias file carried
   across cycles/restarts (needs its own step-size scaling under AdamW, and
   can absorb model bias; raobs, uncorrected, anchor it); (b) static
   coefficients -- 2015 GDAS `abias_air` files (tail IDs must match) or an
   offline fit against ERA5. Repeat the per-tail statistics against ERA5
   first to separate obs bias from model bias.

   **Status (2026-12-07):** option (a) is implemented as a switch, UFO-style
   (GDASApp values) -- see
   "Aircraft temperature bias correction" above. Next: t2 + VarBC vs. t2
   (nothing else changed), against ps_raobs-t6, plus the per-tail O-B
   spread before/after.

   **Status (2026-12-09):** evaluated on AIFS (acftexp5 vs. 4, see
   "acftexp1-7" above): it captures a real, persistent per-tail bias, but
   its common mode drifts with the model and it barely corrects the 200-350
   hPa warm departure. Next, cheapest first: (i) a fixed -0.15 to -0.3 K
   on aircraft t at 200-350 hPa in exp4 (no VarBC), to check whether the
   Z250/T250 warm bias goes away; (ii) remove the cross-tail mean from the
   coefficients each cycle (keeping the per-tail spread, stopping the
   drift); (iii) a pressure-dependent term (layer predictor or per-layer
   coefficients); (iv) compare with offline constants from aircraft-raobs
   collocations or ERA5, which separates obs bias from model bias; (v) a
   3-4 week exp4/exp5 pair.
4. **Error inflations.** GDASApp's read-time ones (x1.2 for QM 3/7, t x1.2
   at p <= 100 hPa, x10 for ObsType 130 at p >= 500 hPa, x1.5 for altitude
   rate >= 30 m/s, winds x1.2 at p <= 50 hPa) are implemented
   (2026-12-09). `ObsErrorFactorPressureCheck` is the `below_surface`
   check (2026-12-22, on by default; see "Below the model surface" above),
   not yet run in an experiment. Still missing from
   GDASApp: `SurfaceWindScalingPressure` for winds. From GSI (not in GDASApp): `errormod_aircraft` (`qcmod.f90`;
   within an ascent/descent, inflate levels closer than about half a model
   layer, ignoring neighbours > 60 km away) and its `sqrt(dup)` duplicate
   inflation (`setupt.f90`); `ObsErrorFactorConventional`.
5. **Density: `density_control` (2026-12-22, off by default; "Density
   control" above), not yet run in an experiment.** No GFS/regional JEDI
   config thins or down-weights aircraft (GDASApp, UFO's aircraft test
   yamls, RDASApp: only RDASApp's `DuplicateThinning` of exact duplicates).
   Operational GSI global does not thin them either, but it DOES
   down-weight aircraft winds: `ithin=20` for uv 230/231/233 is outside
   `read_prepbufr.f90`'s `0 < ithin < 5` thinning branch but is its
   Hilbert-curve density weighting (an earlier version of this item missed
   that). Still open: superobbing, thinning proper (`DuplicateThinning`,
   `Gaussian_Thinning`-style), and the regional GSI convinfo.
6. **AIFS aircraft tests** (aifs2-1.0deg-v1.0: 14 pressure levels,
   1000-10 hPa, 13 for q, top 50 hPa): done as acftexp1-7, see above. With
   `exact` (5 hPa) only aircraft near 300/250/200/150 hPa are kept (50 hPa
   apart at cruise level), so ~84% of the points fail the pressure match.
   Still open: evaluate the 37-level T1 set (aifs37-t1 acftexp1-4, all
   log-linear with the GDASApp QC, running since 2026-12-10, see above) --
   whether log-linear on 37 levels removes acftexp3/6/7's loglin deficit
   (which may come from the ~6x larger obs count on 14 levels rather than
   the operator); run acftexp8/9 (prepared); a 3-4 week run of the exact
   set; aircraft q with
   `quality_mark_max: {q: 9}` plus a ~2.4x q error inflation (needs item 4);
   why the tropics get worse with aircraft t.
7. **Housekeeping:** shrink the aircraft diagnostics (used points only,
   float16, or an option to skip the file); an aircraft fixture in the
   mini-ACE2 test (`tests/make_fixtures.py`).

## GPSRO (`observations.gpsro`, `src/gpsro_parquet.py`, `src/gpsro_operator.py`)

How GNSS radio-occultation bending angles enter the 4D-Var cost: the reader
(`src/gpsro_parquet.py`), the forward operator and its background QC
(`src/gpsro_operator.py`), and the wiring in `src/long_window_4dvar_utils.py`
(`get_gpsro`, `_compute_gpsro_observation_diagnostics_at_time`,
`save_gpsro_diagnostics`). Config: `exp.observations.gpsro` (all keys and
defaults are listed in `configs/config.yml.template`). Current state, as the rest of this doc.

The reference is the GDAS JEDI setup: GDASApp `gnssro*.yaml.j2` (filters),
UFO `GnssroBndNBAM` (operator, super-refraction and model-level checks),
`BackgroundCheckRONBAM` and `ROobserror` NBAM (errors), and
`bufr2ioda_gnssro.py` (the QFRO-to-qualityFlags mapping). Deviations are
listed at the end.

### Archive and read-time QC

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
  other), for |lat| > 40 or ≤ 40, and for each height band. The coefficients
  are in `gpsro_parquet.nbam_error_rad`. The archive's own
  `bending_angle_error_rad` is not used. Sample values before inflation, in
  microradians, at latitude 0° / 60°:

  | h | EUMETSAT | COSMIC-2, commercial | Other |
  |---|---|---|---|
  | 8 km | 100 / 52 | 190 / 87 | 144 / 64 |
  | 10 km | 53 / 38 | 97 / 80 | 68 / 43 |
  | 20 km | 19 / 7.5 | 32 / 15 | 13 / 5.7 |
  | 30 km | 2.6 / 1.6 | 5.3 / 3.8 | 1.6 / 1.1 |
  | 40 km | 0.68 / 0.54 | 1.9 / 1.7 | 0.52 / 0.48 |

### Forward operator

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

### Background-dependent QC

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
  model layer. The obs of one layer then weigh about as much as one ob. N
  depends on the model's levels: with 37 levels it is larger than with
  GDAS's 127, so each ob is inflated more.
- **Error scale** (`error_scale`, default 1). A tuning factor on every GPSRO
  error, after the inflation; not in GDASApp. It changes only the Jo weight
  (2 gives a quarter of it): RONBAM's cutoff does not use the error, so at a
  given state the QC is the same.
- **Frozen QC.** `frozen_qc: false` is the default: the decisions and
  inflation are reevaluated at every iteration, without gradient. With
  `frozen_qc: true`, the background decisions and inflations are kept for
  the whole minimization.
- **Monitored satellites.** Satellites in `monitor_satellites` (default 768,
  which no GDASApp gnssro file lists; `null` = none) get the same simulation and QC, but no Jo weight
  (`assimilated` is false).

### Diagnostics

`<date>_gpsro_diagnostics_<window>h<suffix>_<n>it.nc` has dims
(time, obs_slot). It holds:

- position, impact height, geoid, satellite, record and profile_id, and the
  profile's time offset;
- observation, H(x_b), H(x_a), O−B and O−A;
- the NBAM error and the background-inflated error (with `error_scale`);
- the QC bit masks at the background and the analysis;
- the background model layer;
- used, analysis-used, QC-pass and monitored flags.

The background H(x) is the one computed in `compute_optimal`, cached in
`gpsro_traj['background_hx']`. The cost history records `all_loss_gpsro`.

### Deviations from GDAS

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

### GPSRO: validation status and remaining work

**Smoke test (2026-12-22, job 29850035, MI300X).**
- **Setup.** The golden T1-TEND2Z `ps` config
  (`configs/config_golden_aifs_t1tend2z_ps.yml`) plus `observations.gpsro`
  with `impact_height_range_km: [8., 55.0001]`. Two cycles from
  2025-12-01T00 (120 h window, 6-hourly obs slots, 50 iterations). The
  config is untracked: `configs/config_smoke_gpsro_t1tend2z_ps_gpsro.yml`;
  output is in `output/gpsro_smoke_aifs_t1tend2z_ps_gpsro_2cyc/`.
- **Runtime.** It ran without errors in 18:55, versus about 13 min for two
  cycles without GPSRO.
  - About 5 s per iteration, with checkpointing on.
  - The archive read takes about 1.5-2 min per window, which is most of
    the added time.
- **Data volume, cycle 1.**
  - Read-time: 25.4 M canonical bending angles in the window, 15.8 M kept.
    That is 0.68-0.83 M per 6 h slot and about 93k profiles. The 2025-11-30
    18z file is missing from the archive; this only gives a warning.
  - Background QC:
    - 13.5 M pass and 11.9 M are assimilated; the difference is satellite
      768, monitored only;
    - RONBAM rejects 1.42 M (9%);
    - 0.90 M are column-invalid (see the open issue below);
    - about 2k are more than 10 km above the top;
    - none are rejected by super-refraction, as expected with the 8 km
      floor.
  - Mean RONBAMErrInflate factor: 3.06, since all obs are used, about 9
    per profile and model layer.
- **Cost.** In cycle 1 the total fell from 5.78 M to 4.51 M; in cycle 2,
  from 4.54 M to 4.31 M. GPSRO Jo is about 90% of the total, roughly 270k
  per slot vs about 25k for ps. The weight relative to ps is to be decided
  before the baseline comparison.
- **Fit, cycle 1, obs used at both background and analysis.** Relative
  mean O−B is within ±0.4% from 8 to 48 km and −1.0% at 48-55 km.

  | Impact height | Relative std, O−B → O−A | rms(O−B/σ) → rms(O−A/σ) |
  |---|---|---|
  | 8-40 km | 1.65-1.97% → 1.52-1.84% | 1.65-2.00 → 1.51-1.64 |
  | 40-48 km | 3.6% → 3.5% | 2.02 → 1.94 |
  | 48-55 km | 6.7% → 6.6% | 2.15 → 2.13 |

  σ is the NBAM error before inflation. The analysis fits better in every
  band.

**Smoke test 2 (2026-12-23, job 29852362, MI300X), after the duct fix.**
- **Setup.** Same as the first, with its own exp_name:
  `configs/config_smoke2_gpsro_t1tend2z_ps_gpsro.yml`, output in
  `output/gpsro_smoke2_aifs_t1tend2z_ps_gpsro_2cyc/`. It ran without errors
  in 18:36.
- **Cycle 1 background QC.**
  - No columns are invalid (903,597 obs before), and no obs are flagged
    `below_duct`.
  - 14.32 M obs pass (13.49 M before) and 12.60 M are assimilated (11.85 M
    before).
  - RONBAM rejects 1.50 M (1.42 M before), since more profiles reach that
    check.
- **Cycle 2.** 14.61 M pass and 12.86 M are assimilated.
- **Cost.** Cycle 1 fell from 6.01 M to 4.70 M; cycle 2 from 4.74 M to 4.49 M.
- **Fit, cycle 1.** 11.90 M obs are used at both background and analysis,
  against 11.02 M before. In the tropics this is 6.31 M against 5.55 M.

  | Impact height | Relative std, O−B → O−A | rms(O−B/σ) → rms(O−A/σ) |
  |---|---|---|
  | 8-40 km | 1.82% → 1.66% | 1.77 → 1.56 |
  | 40-48 km | 3.58% → 3.48% | 2.00 → 1.91 |
  | 48-55 km | 6.61% → 6.56% | 2.11 → 2.09 |

  The mean is unchanged (−0.1% to −1.0%). The fit statistics match the
  first run, so the recovered tropical profiles fit like the rest.

**Smoke test 3 (2026-12-30, job 30847766, MI300X), after merging main
(`ac33261`).**
- **Setup.** Same as smoke test 2, with its own exp_name:
  `configs/config_smoke3_gpsro_t1tend2z_ps_gpsro.yml` (untracked). It ran
  without errors in 17:07.
- **Result.** Identical to smoke test 2 in both cycles: the total, ps and
  GPSRO cost at all 50 iterations, the logged GPSRO read-time and background
  QC counts, the z500 errors, and every variable of the `optimal_inputs` and
  ps diagnostics files. The GPSRO diagnostics files were not compared value
  by value.
- **Golden check.** On the same commit, `ps`, `all`, `wc` and `wc_ps` match
  their MI300X golden files (job 30847767). None of them includes GPSRO.

**December 2025 experiments (2026-12-31 to 2027-01-01).** 6-hourly cycles
from 2025-12-01T00, 120 h window; 124 cycles (to 12-31T18), except B with 56
(to 12-14T18). GPSRO runs use `impact_height_range_km: [8., 55.0001]` (B:
`[8., 30.]`), live QC, no thinning and the default satellites. Configs are
untracked, `configs/config_<exp_name>.yml`.

| | Obs | GPU | Job | exp_name |
|---|---|---|---|---|
| 1 | ps + raobs | MI300X | 30857719 | `dec2025_aifs37-t1-5d_6h_100it-obsint-1hour-ps_raobs` |
| 2 | ps + raobs + GPSRO | MI300X | 30857720 | `dec2025_aifs37-t1-5d_6h_100it-obsint-1hour-ps_raobs_gpsro` |
| B | as 2, GPSRO 8-30 km | MI300X | 30964579 | `dec2025_aifs37-t1-5d_6h_100it-obsint-1hour-ps_raobs_gpsro-8to30km` |
| 3a | ps + raobs + GPSRO | H100 | 30857792 | `dec2025_golden_aifs_t1tend2z-ps_raobs_gpsro-h100` |
| 3b | ps + raobs + GPSRO | MI300X | 30857721 | `dec2025_golden_aifs_t1tend2z-ps_raobs_gpsro` |
| 4 | ps + raobs | MI300X | 30870485 | `dec2025_golden_aifs_t1tend2z-ps_raobs` |

- **1, 2 and B** use the aifs37-t1 acftexp10 settings (T1 checkpoint, 1-hourly
  obs slots, 100 iterations) with the 2025 obs archives and the 2024-2026
  extension zarrs. 1 and 2 differ only in `gpsro.enabled`.
- **3a, 3b and 4** are the golden `all` reference config
  (`configs/config_golden_aifs_t1tend2z_all.yml`: T1-TEND2Z, 6-hourly slots,
  50 iterations), 3a and 3b with GPSRO added. The H100 run without GPSRO is
  the `all` reference run (`docs/golden_t1tend2z.md`, "Baseline"), made with
  an earlier version of the code.
- **Scores.** `diagnostics/score_cycling.py` and `compare_scores.py`; output
  in `output/scores_dec2025/`. ERA5 also assimilates GPSRO, so it is not fully
  independent.

Change in analysis-minus-ERA5 rmse when GPSRO is added, in % (negative is
better; * = the 95% block-bootstrap interval excludes zero):

| Field | Region | 2 vs 1 | 3b vs 4 (MI300X) | 3a vs reference (H100) |
|---|---|---|---|---|
| z500 | GL | -0.8 | +9.7* | +13.9* |
| z500 | NH | -2.6* | +20.5* | +20.5* |
| z500 | TR | +14.8* | +37.9* | +37.1* |
| z500 | SH | -4.0 | -1.3 | +5.2* |
| T 250 hPa | GL | -25.4* | -21.6* | -21.3* |
| u 250 hPa | GL | -24.2* | -19.8* | -19.7* |
| Surface pressure | GL | -3.3* | -6.8* | -5.7* |
| z500 bias (m), without → with | GL | +0.6 → -3.8 | -0.6 → -5.5 | -0.6 → -5.5 |

- **Upper levels.** Large, consistent gains in T and wind with both setups.
- **z500 is too low with GPSRO**, in every region and with both setups. In 3b
  the degradation is this bias: with the mean bias removed, the global
  rmse is 5.87 m with GPSRO and 7.32 m without.
- **Fit to the other obs.** The ps O−B rms at +6 h rises from 0.933 to 0.947 hPa
  (2 vs 1) and from 1.023 to 1.069 hPa (3b vs 4). Most raob levels also fit
  slightly worse in 2, and more clearly worse in 3b.
- **B (8-30 km).** Over the same 56 cycles the global z500 bias is -3.4 m,
  against -3.5 m in 2, and the 250 hPa gains are the same. Data above 30 km
  are not the main cause of the bias.
- **GPU type.** 3a and 3b agree. Without GPSRO, 4 and the H100 reference differ
  by 4% in global z500 rmse (6.7% in the SH), so smaller z500 changes between
  GPU types mean little.

**Open issues.**
1. **Fixed (`97e4a7f`): column validity rejected whole profiles at a
   boundary-layer duct.**
   - What happened: `column_validity` required the refractional radius
     x = n·r to grow across every layer above the surface. A tropical
     boundary-layer duct (dN/dz below −157 N/km) therefore rejected every obs
     in the profile, up to 55 km.
   - How often: 6.7% of the first run's analysis columns, 10.9% in the
     tropics, always in a layer between 1000 and 825 hPa.
   - The fix: `gpsro_operator.duct_floor_m` gives the lowest impact height a
     column can simulate, which is the running maximum of x up to the duct's
     upper level. Only rays below it are rejected (QC bit `below_duct`).
     Every layer below lies wholly under such a ray, so the Abel integral
     above the floor is unchanged. The level search uses the running
     maximum of x.
   - On that analysis the floors are at most 3.6 km impact height, so with
     the 8 km lower limit no obs are lost.
2. **Diagnostics size.** About 2.45 GB per cycle (21 slots × 0.83 M obs).
   Options: used obs only, float16, or a switch to skip the file.
3. **Jo balance.** GPSRO is about 90% of the total cost (roughly 270k per slot
   vs about 25k for ps, after the 3.06× mean inflation). Its weight relative
   to ps and raobs is not settled; both fit worse with GPSRO in the December
   2025 runs.
4. **Error size.** rms(O−B/σ) is 1.8-2.1 in every band of smoke test 2, so
   the NBAM error before inflation is smaller than the actual misfit. The
   sqrt(N) inflation (3.06 on average) more than offsets this in Jo. If GPSRO
   degrades the fit to ps or raobs, try `thinning_km` or larger errors
   (`error_scale`).
5. **Low z500 bias.** GPSRO makes z500 3-6 m too low on average (December 2025
   runs above); the cause is not known. Next steps: the O−B and O−A bias by
   impact height and latitude from the existing diagnostics, and a two-week run
   with larger GPSRO errors.

## Testing

- `tests/unit/test_psobs_parquet.py` / `tests/unit/test_raobs_parquet.py`:
  each reader against tiny, hand-crafted parquet archives (not the
  mini-ACE2 fixture), one behavior per test.
- `tests/unit/test_config.py`: `_resolve_observations_config`'s
  validation and flat-key resolution (psobs, raobs, aircraft).
- `tests/unit/test_aircraft_parquet.py`: the aircraft reader (report-type
  mapping and the UFO error tables checked against the yaml's own numbers,
  QC bits, per-level flight-path points, the half-open cycle window) and
  `get_aircraft` end to end on a toy field, including the `'exact'`/
  `'nearest'` vertical modes; `tests/unit/test_aircraft_operator.py`:
  the background and wind-direction checks, frozen QC, the vertical blend
  and the Jo gradient.
- `tests/unit/test_solver_helpers.py`: `_level_density_weights` (per-level
  counting, reduction to the ps weights on one level);
  `tests/math/test_cost_gradient.py`: gradient/Taylor/checkpointing gates
  for the raobs and aircraft `obs_density_box_deg` variants.
- VarBC: `tests/unit/test_aircraft_bias.py` and the bias tests in the
  files above, plus `tests/golden/test_aircraft_toy_run.py` -- listed under
  "Aircraft temperature bias correction".
- GPSRO: `tests/unit/test_gpsro_operator.py` covers the Abel integral
  against the exponential closed form, refractivity against NBAM, spot
  values of the NBAM error and the RONBAM cutoff, inflation counts, the
  model-level and SR step 1 and 2 checks, and finite gradients through
  masked columns. `tests/unit/test_gpsro_parquet.py` covers the reader on a
  synthetic archive (PCCF, QFRO, domain limits, duplicates, slot assignment,
  monitored satellites, missing files, thinning), `get_gpsro` level
  reordering, the operator's QC on its own simulated bending angles, RONBAM
  rejection and frozen QC, checkpointed vs plain gradients, and config
  defaults and errors.
- `tests/ace2/test_ace2_mini.py` (`make check-ace2`): the real solver
  end to end against a synthetic parquet archive (`tests/make_fixtures.py`),
  both psobs and raobs (temperature/u/v) enabled.
