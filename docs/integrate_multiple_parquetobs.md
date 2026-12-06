# Parquet observations: surface pressure (ps), radiosondes (raobs) and aircraft

Covers three observation types read from normalized PREPBUFR parquet
archives -- surface pressure and radiosonde (temperature/wind/humidity)
profiles from the main archive, and aircraft (temperature/wind/humidity)
from the separate `acft_profiles` archive (see "Aircraft" below). The
config schema and the `exp.observations` loading mechanism (see "Config
schema" below) are the same ones a future parquet-backed observation type
(AMV, GPSRO, ...) would extend.

Read this when working on: the ps-obs parquet reader (`src/psobs_parquet.py`),
the radiosonde (raobs) parquet reader (`src/raobs_parquet.py`), the aircraft
reader (`src/aircraft_parquet.py`), their shared
`src/prepbufr_parquet_common.py`, `get_psobs`/`get_raobs`/`get_aircraft`, the
`exp.observations.psobs.*`/`.raobs.*`/`.aircraft.*` config schema (or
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
  `background_temperature_c`/`background_pressure_mb` -- the same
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

Reference: JEDI UFO's
`test/testinput/instrumentTests/Aircraft_obs/aircraft_gfs_qc.yaml` -- the
QC filters, observation errors and forward operator below are that file's,
except for the quality-mark limit (see below). GDASApp's operational
`parm/jcb-gdas/observations/atmosphere/aircraft.yaml.j2` differs in places
(no Bounds Checks; per-type `WindsSPDBCheck` instead of the wind background
check; error inflation by quality mark, pressure, ObsType 130 and altitude
rate; `ObsErrorFactorPressureCheck`; per-tail VarBC) -- none of that is
implemented yet.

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

**Observation error** (UFO `ObsErrorModelStepwiseLinear`: linear in
pressure, NOT ln(p), held at the end values; later rules overwrite earlier):
- t: 2.0 K; ObsType 130 1000->800 hPa 2.5->1.7; 131/133 1.4706->1.0;
  132 its own table.
- u/v: a pressure table (1.4 at 1000 hPa ... 3.2 at 250 ... 2.1 at 100)
  for every type, then 230: 3.6, 231: 3.0, 233: 2.5 m/s, 232 its own table.
- q: ObsType 133 only, RELATIVE (`scale_factor_var: ObsValue/
  specificHumidity`: table value ~0.17-0.20 x observed q). Other types
  have no error in this archive and are not used (`QC_NO_ERROR`).

**QC.** Read time (`aircraft_parquet.py`, bits in `<base>_qc_flag`):
quality mark <= `quality_mark_max` (default 3 for every variable --
GSI's `lim_qm` and GDASApp agree; aircraft_gfs_qc.yaml itself has no
quality-mark filter, `null` reproduces that); t 195-327 K, q
1e-7-0.035 kg/kg, |u|,|v| <= 130 m/s (failing either rejects both);
speed <= 130 m/s and pressure >= 126 hPa for winds. In the forward
operator, from the current (or, with `frozen_qc`, the background) state:
Background Check |O-B| > min(absolute, threshold x error) (UFO
`BackgroundCheck.cc`; t 7, u/v 6 with 19 m/s absolute, q 8), each
variable independently; WindDirAngleDiff -- both components rejected
where the observed and model wind directions (atan2(-u, -v)) differ by
more than 50 degrees, difference 0 where both observed components are
below 3.5 m/s.

**Humidity.** In the 2015 archive, 93% of aircraft humidity has quality
mark 9 (set by program code 4), the rest 13/14; none has QM <= 3. GSI
monitors QM >= 4 (`read_prepbufr.F90`: `lim_qm = 4`, `usage = 101`) and
GDASApp rejects QM 9-15, so with the default no aircraft humidity is
assimilated. `quality_mark_max: {q: 9}` turns it on: against ERA5 at
2015-01-01 00Z its O-B std is ~2.4x the UFO error (vs ~1.0x for t/u/v),
so it is noisier than that error assumes. As for raobs, ACE2 (total-water
'q') must drop `specific_humidity`.

**Offline check** (2015-01-01 00Z slot, ERA5 O96 standing in for the model,
the repo's own `ReducedGaussianBilinearInterpolator`): 24.6k t / 25.5k u,v
points usable after read-time QC, 99-100% passing the background-dependent
checks; O-B std 1.0-1.2 K for t and ~2.6 m/s for u/v at every pressure
band, std(O-B)/error 0.9-1.2.

**Not implemented yet:** thinning (none in aircraft_gfs_qc.yaml; at ~25k
points per hourly slot, aircraft Jo can dominate ps/raobs Jo -- watch the
per-slot `all_loss_aircraft` in the loss json; `obs_density_box_deg` only
redistributes weight within aircraft, see "Raobs and aircraft Jo
weighting"), bias correction, GDASApp's
error inflations, `ObsErrorFactorConventional`, `ObsErrorFactorPressureCheck`,
`SurfaceWindScalingPressure`, and an aircraft fixture in the mini-ACE2 test.

**Diagnostics.** `<date>_aircraft_diagnostics_<window>h<suffix>_<n>it.nc`:
dims (time, obs_slot); per point lat/lon/pressure/report_type/
time_offset_hours/station_id (aircraft_id, or station_id where empty); per
variable observation, background, analysis, omb, oma, error_std,
available, used, analysis_used and the read-time qc_flag.
`compute_loss_4dvar` returns per-slot aircraft Jo as a 4th value (logged as
`all_loss_aircraft`).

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
- `tests/ace2/test_ace2_mini.py` (`make check-ace2`): the real solver
  end to end against a synthetic parquet archive (`tests/make_fixtures.py`),
  both psobs and raobs (temperature/u/v) enabled.
