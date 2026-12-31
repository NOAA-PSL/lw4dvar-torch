"""Aircraft (AIRCAR/AIRCFT) observation reader for the NCEP `acft_profiles`
PREPBUFR parquet archive (`prepbufr_acft_profiles_parquet`) -- temperature,
horizontal wind and specific humidity, as flat per-slot point sets.

The observation errors are configurable (observations.aircraft.error_std
and .error_inflation, like raobs's error_std) and default to the
operational GDASApp/jcb-gdas `aircraft.yaml.j2`: its error assignments per
ObsType (AIRCRAFT_ERROR_STD; no default error: every type 130-135 /
230-235 has its own rule) and its error inflations
(AIRCRAFT_ERROR_INFLATION: QM 3/7 x1.2; t x1.2 at p <= 100 hPa, x10 for
AIREP (130) at p >= 500 hPa, x1.5 where the altitude rate >= 30 m/s; winds
x1.2 at p <= 50 hPa). Like
GDASApp there are no read-time bounds checks; the only read-time QC is the
PREPBUFR quality-mark limit (ours: QM <= 3, as GSI; GDASApp rejects only QM
9-15 for winds and humidity).

Humidity errors are JEDI UFO's aircraft_gfs_qc.yaml ones (ObsType 133 only,
relative to the observed q); GDASApp's are relative to the model's
saturation q via ObsErrorFactorPressureCheck, not implemented (no aircraft
humidity passes the quality-mark check in the 2015 archive). The
background-dependent checks need H(x) and live in the forward operator
(`_compute_aircraft_observation_diagnostics_at_time`,
long_window_4dvar_utils.py). See docs/integrate_multiple_parquetobs.md.

Archive facts this reader relies on (checked against the real archive,
2015-01-01..18):

- Same `<root>/<YYYY-MM-DD>/<HH>/{reports,levels,events}/<CLASS>/
  part-00000.parquet` layout as the main PREPBUFR archive, so
  `prepbufr_parquet_common` is reused unchanged. It is a SEPARATE archive:
  the main archive's own AIRCAR/AIRCFT classes carry the same physical
  observations (split into mass and wind rows), so the two must never be
  combined.
- One level row carries temperature, wind and (sometimes) humidity of one
  observation together.
- `report_type` is 3xx (single-level), 4xx (ascending profile) or 5xx
  (descending profile); the last two digits are the instrument, so UFO's
  ObsType is `100 + rt % 100` for temperature/humidity and `200 + rt % 100`
  for wind (e.g. 433 -> 133/233).
- Every level has its own flight-path position and time. The archive keeps
  them in its `drift_longitude`/`drift_latitude`/`drift_time_hours` columns
  -- named for radiosonde balloon drift, but for aircraft they are simply
  where and when each level was measured as the aircraft moved (equal to
  the report's own position/time for single-level reports; up to several
  hundred km and ~1 h away from it along an ascent/descent profile). So
  each level is an independent point observation at its own position and
  time -- the same as JEDI, whose VertInterp evaluates every location in its
  own model column at its own pressure (no merging of levels).
"""

import os
from datetime import timedelta
from pathlib import Path

import numpy as np

import aircraft_bias
import prepbufr_parquet_common as common


DEFAULT_AIRCRAFT_CLASSES = ('AIRCAR', 'AIRCFT')

# Read-time QC bit masks (per variable, per point). Zero means the available
# observation passed every read-time check. Bits 2, 4 and 8 held UFO
# aircraft_gfs_qc.yaml's bounds / wind-pressure / wind-speed checks (removed
# 2026-12-09) and stay unused, so the remaining bits keep their meaning in
# older diagnostics files.
QC_QUALITY_MARK = 1
QC_NO_ERROR = 16
# Set by get_aircraft, not this reader: with observations.aircraft.
# vertical_interpolation 'exact', the point is farther than
# pressure_match_tolerance_hpa from every model level.
QC_PRESSURE_MATCH = 32
# Set from the background, once per window (long_window_4dvar_utils.
# _resolve_aircraft_below_surface): the point is more than observations.
# aircraft.below_surface.max_depth_hpa below the background surface pressure.
QC_BELOW_SURFACE = 64
QC_FLAG_MASKS = np.array(
    [QC_QUALITY_MARK, QC_NO_ERROR, QC_PRESSURE_MATCH, QC_BELOW_SURFACE],
    dtype=np.int16,
)
QC_FLAG_MEANINGS = 'quality_mark no_observation_error pressure_match below_model_surface'

# Observation errors (observations.aircraft.error_std; defaults: GDASApp
# aircraft.yaml.j2's Perform Action / assign error filters). Per variable,
# per UFO ObsType: a constant, or a {pressure_hPa: error} table -- UFO's
# ObsErrorModelStepwiseLinear: linear in pressure (NOT ln p, unlike raobs's
# tables), held at the end values beyond the table. A type not listed gets
# no error and is not used (QC_NO_ERROR), as in GDASApp (no default rule).
# q is RELATIVE: the value is a fraction of the observed q (UFO
# aircraft_gfs_qc.yaml's `scale_factor_var: ObsValue/specificHumidity`;
# GDASApp's q errors need ObsErrorFactorPressureCheck, not implemented).
_AMDAR_T_ERROR = {1000.: 1.4706, 950.: 1.3529, 900.: 1.2353, 850.: 1.1176, 800.: 1.0}
_RECON_WIND_ERROR = {1100.: 2.4, 700.: 2.4, 650.: 2.5, 600.: 2.6, 550.: 2.7, 500.: 2.8, 450.: 2.95,
                     400.: 3.1, 350.: 3.25, 300.: 3.4, 250.: 3.175, 200.: 2.95, 150.: 2.725,
                     100.: 2.5, 75.: 2.6, 50.: 2.7}
AIRCRAFT_ERROR_STD = {
    't': {
        130: {1000.: 2.5, 950.: 2.3, 900.: 2.1, 850.: 1.9, 800.: 1.7},   # AIREP/PIREP
        131: dict(_AMDAR_T_ERROR),                                       # AMDAR
        132: {1100.: 1.2, 1000.: 1.2, 950.: 1.1, 900.: 0.9, 850.: 0.8, 350.: 0.8, 300.: 0.9,
              250.: 1.2, 200.: 1.2, 150.: 1.0, 100.: 0.8, 75.: 0.8, 50.: 0.9, 40.: 0.95,
              30.: 1.0, 20.: 1.25, 10.: 1.5},                            # RECON
        133: dict(_AMDAR_T_ERROR),                                       # MDCRS
        134: {1000.: 1.5, 950.: 1.35, 900.: 1.25, 850.: 1.10, 800.: 1.0, 600.: 1.3,
              400.: 1.7, 75.: 1.e9},                                     # TAMDAR
        135: dict(_AMDAR_T_ERROR),                                       # Canadian AMDAR
    },
    'u': {230: 3.6, 231: 3.0, 232: dict(_RECON_WIND_ERROR), 233: 2.5, 234: 3.0, 235: 3.0},
    'v': {230: 3.6, 231: 3.0, 232: dict(_RECON_WIND_ERROR), 233: 2.5, 234: 3.0, 235: 3.0},
    'q': {
        133: {1100.: .19455, 1050.: .19062, 1000.: .18488, 950.: .17877, 900.: .17342, 850.: .16976,
              800.: .16777, 750.: .16696, 700.: .16605, 650.: .16522, 600.: .16637, 550.: .17086,
              500.: .17791, 450.: .18492, 400.: .18996, 350.: .19294, 300.: .19447, 250.: .19597,
              200.: .19748, 150.: .19866, 100.: .19941, 75.: .19979, 50.: .19994, 40.: .19999, 30.: .2},
    },
}
# Error inflations (observations.aircraft.error_inflation; defaults:
# GDASApp aircraft.yaml.j2's `inflate error` filters, whose `where`
# minvalue/maxvalue bounds are inclusive). Each entry multiplies the error
# where its condition holds; null disables it.
AIRCRAFT_ERROR_INFLATION = {
    # every variable: PREPBUFR quality mark in `marks`
    'quality_mark': {'marks': [3, 7], 'factor': 1.2},
    # t at p <= max_pressure_hpa (GSI read_prepbufr)
    't_upper': {'max_pressure_hpa': 100., 'factor': 1.2},
    # u/v at p <= max_pressure_hpa (GSI read_prepbufr)
    'wind_upper': {'max_pressure_hpa': 50., 'factor': 1.2},
    # t of these ObsTypes at p >= min_pressure_hpa (GSI read_prepbufr: AIREP)
    't_low_level_types': {'obs_types': [130], 'min_pressure_hpa': 500., 'factor': 10.},
    # t where the altitude rate >= min_rate_ms (climbs only)
    't_climb': {'min_rate_ms': 30., 'factor': 1.5},
}
_INFLATION_KEYS = {
    'quality_mark': ('marks', 'factor'),
    't_upper': ('max_pressure_hpa', 'factor'),
    'wind_upper': ('max_pressure_hpa', 'factor'),
    't_low_level_types': ('obs_types', 'min_pressure_hpa', 'factor'),
    't_climb': ('min_rate_ms', 'factor'),
}
_OBS_TYPE_RANGE = {'t': (100, 199), 'q': (100, 199), 'u': (200, 299), 'v': (200, 299)}


def _is_number(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and np.isfinite(x)


def resolve_error_std(error_std):
    """Validate `observations.aircraft.error_std` and merge it over
    AIRCRAFT_ERROR_STD: each listed variable REPLACES that variable's whole
    per-type dict (a type left out gets no error). Returns the full dict."""
    out = {b: dict(v) for b, v in AIRCRAFT_ERROR_STD.items()}
    if error_std is None:
        return out
    if not isinstance(error_std, dict):
        raise ValueError(f'observations.aircraft.error_std must be a dict, got {error_std!r}')
    for base, per_type in error_std.items():
        if base not in _OBS_TYPE_RANGE:
            raise ValueError(f"observations.aircraft.error_std keys must be among ('t', 'u', 'v', 'q'), got {base!r}")
        if not isinstance(per_type, dict):
            raise ValueError(f'observations.aircraft.error_std[{base!r}] must be a dict {{ObsType: error}}, '
                             f'got {per_type!r}')
        lo, hi = _OBS_TYPE_RANGE[base]
        for obs_type, value in per_type.items():
            name = f'observations.aircraft.error_std[{base!r}][{obs_type!r}]'
            if isinstance(obs_type, bool) or not isinstance(obs_type, (int, np.integer)) or not lo <= obs_type <= hi:
                raise ValueError(f'{name}: the key must be a UFO ObsType integer in {lo}-{hi}')
            if isinstance(value, dict):
                if not value:
                    raise ValueError(f'{name} must not be an empty table')
                for p, e in value.items():
                    if not (_is_number(p) and p > 0 and _is_number(e) and e > 0):
                        raise ValueError(f'{name} must map pressures (hPa) > 0 to errors > 0, got {p!r}: {e!r}')
            elif not (_is_number(value) and value > 0):
                raise ValueError(f'{name} must be a positive number or a {{hPa: error}} table, got {value!r}')
        out[base] = dict(per_type)
    return out


def resolve_error_inflation(error_inflation):
    """Validate `observations.aircraft.error_inflation` and merge it over
    AIRCRAFT_ERROR_INFLATION: each listed entry REPLACES the default entry
    (all of its keys are required), null disables it. Returns the full
    dict (disabled entries are None)."""
    out = {k: dict(v) for k, v in AIRCRAFT_ERROR_INFLATION.items()}
    if error_inflation is None:
        return out
    if not isinstance(error_inflation, dict):
        raise ValueError(f'observations.aircraft.error_inflation must be a dict, got {error_inflation!r}')
    for key, entry in error_inflation.items():
        if key not in _INFLATION_KEYS:
            raise ValueError(f'observations.aircraft.error_inflation has unknown entry {key!r} '
                             f'(known: {sorted(_INFLATION_KEYS)})')
        name = f'observations.aircraft.error_inflation.{key}'
        if entry is None:
            out[key] = None
            continue
        if not isinstance(entry, dict) or set(entry) != set(_INFLATION_KEYS[key]):
            raise ValueError(f'{name} must be null or a dict with exactly the keys {list(_INFLATION_KEYS[key])}, '
                             f'got {entry!r}')
        for field, value in entry.items():
            if field in ('marks', 'obs_types'):
                if not (isinstance(value, (list, tuple)) and value
                        and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in value)):
                    raise ValueError(f'{name}.{field} must be a non-empty list of integers, got {value!r}')
            elif field == 'factor':
                if not (_is_number(value) and value > 0):
                    raise ValueError(f'{name}.factor must be a positive number, got {value!r}')
            elif not (_is_number(value) and value >= 0):
                raise ValueError(f'{name}.{field} must be a number >= 0, got {value!r}')
        out[key] = dict(entry)
    return out


_VALUE_COLUMNS = {
    't': ('temperature_c', 'temperature_quality'),
    'u': ('u_wind_ms', 'wind_quality'),
    'v': ('v_wind_ms', 'wind_quality'),
    'q': ('specific_humidity_mg_kg', 'humidity_quality'),
}
_REPORT_COLUMNS = ['report_id', 'station_id', 'aircraft_id', 'latitude', 'longitude', 'time_offset_hours', 'report_type']
_LEVEL_COLUMNS = ['report_id', 'level_index', 'pressure_mb', 'drift_longitude', 'drift_latitude', 'drift_time_hours']
# Optional (read only where the archive has it): the climb/descent rate,
# the VarBC predictor (src/aircraft_bias.py). Missing on 3xx single-level
# reports and in older archives -> NaN.
_RATE_COLUMN = 'instantaneous_altitude_rate_ms'
# Each cycle file holds its synoptic hour +/- 3h with BOTH ends present
# (offsets reach exactly -3 and +3), so an observation exactly on the
# boundary can sit in two neighboring files. Keep [-3h, +3h) per file -- the
# same "bound to include: begin" convention as the UFO yaml's time window.
_HALF_CYCLE_HOURS = 3.
_EDGE_EPS_HOURS = 1.e-6


def stepwise_linear(pressure_hpa, xvals, errors):
    """UFO ObsErrorModelStepwiseLinear: linear interpolation in pressure
    between table entries (any monotonic order), held at the end values
    beyond the table. NaN pressure gives NaN."""
    xvals = np.asarray(xvals, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    order = np.argsort(xvals)
    out = np.interp(np.asarray(pressure_hpa, dtype=np.float64), xvals[order], errors[order])
    return np.where(np.isfinite(pressure_hpa), out, np.nan)


def observation_errors(base, obs_type, pressure_hpa, value, error_std=None):
    """The assigned observation error (before any inflation) for model
    variable `base` ('t'/'u'/'v'/'q'), given UFO ObsType (1xx for t/q, 2xx
    for u/v), pressure (hPa) and the observed value (model units), from
    `error_std` (the resolve_error_std layout; default AIRCRAFT_ERROR_STD).
    NaN for a type with no entry. q's entries are fractions of `value`."""
    if base not in _OBS_TYPE_RANGE:
        raise ValueError(f'unsupported aircraft variable {base!r}')
    per_type = (AIRCRAFT_ERROR_STD if error_std is None else error_std)[base]
    error = np.full(np.shape(obs_type), np.nan)
    for type_code, spec in per_type.items():
        hit = obs_type == type_code
        if not hit.any():
            continue
        if isinstance(spec, dict):
            error[hit] = stepwise_linear(pressure_hpa[hit], list(spec), list(spec.values()))
        else:
            error[hit] = float(spec)
    return error * value if base == 'q' else error


def error_inflation_factor(base, obs_type, pressure_hpa, quality, altitude_rate, error_inflation=None):
    """The product of the `error_inflation` entries (resolve_error_inflation
    layout; default AIRCRAFT_ERROR_INFLATION, GDASApp's) that apply to
    `base`, one factor per point. (GDASApp's background-dependent
    ObsErrorFactorPressureCheck is not included here: it needs the
    background surface pressure, see observations.aircraft.below_surface
    and long_window_4dvar_utils._resolve_aircraft_below_surface.)"""
    cfg = AIRCRAFT_ERROR_INFLATION if error_inflation is None else error_inflation
    factor = np.ones(np.shape(obs_type))
    entry = cfg.get('quality_mark')
    if entry:
        factor = factor * np.where(np.isin(quality, entry['marks']), entry['factor'], 1.0)
    with np.errstate(invalid='ignore'):
        if base == 't':
            entry = cfg.get('t_upper')
            if entry:
                factor = factor * np.where(pressure_hpa <= entry['max_pressure_hpa'], entry['factor'], 1.0)
            entry = cfg.get('t_low_level_types')
            if entry:
                hit = np.isin(obs_type, entry['obs_types']) & (pressure_hpa >= entry['min_pressure_hpa'])
                factor = factor * np.where(hit, entry['factor'], 1.0)
            entry = cfg.get('t_climb')
            if entry:
                climb = np.isfinite(altitude_rate) & (altitude_rate >= entry['min_rate_ms'])
                factor = factor * np.where(climb, entry['factor'], 1.0)
        elif base in ('u', 'v'):
            entry = cfg.get('wind_upper')
            if entry:
                factor = factor * np.where(pressure_hpa <= entry['max_pressure_hpa'], entry['factor'], 1.0)
    return factor


def _cycle_directories(directory, verification_times, time_tolerance_hours, logger=None):
    """The cycle files to read for these slots: `common.cycle_directories`,
    plus, for a slot whose window ends exactly on a cycle boundary (slot +
    tolerance = cycle + 3h, e.g. a 00Z slot with a 3h tolerance), the next
    cycle's file. Under the [-3h, +3h) rule an observation exactly on that
    boundary is kept only from the next file, which `cycle_directories`
    (ties toward the slot's own cycle) does not open. That extra file may be
    missing (the archive's end): it is then skipped with a warning, while
    every file `cycle_directories` asks for must still exist."""
    paths = list(common.cycle_directories(directory, verification_times, time_tolerance_hours))
    tolerance = timedelta(hours=float(time_tolerance_hours))
    root = Path(os.path.expanduser(directory)).resolve()
    for value in verification_times:
        end = common.to_datetime(value) + tolerance
        if end.hour % 6 != 3 or (end.minute, end.second, end.microsecond) != (0, 0, 0):
            continue
        cycle = end + timedelta(hours=_HALF_CYCLE_HOURS)
        path = root / cycle.strftime('%Y-%m-%d') / cycle.strftime('%H')
        if path in paths:
            continue
        if path.is_dir():
            paths.append(path)
        elif logger is not None:
            logger.warning('aircraft: cycle directory for the window\'s closing boundary missing, skipped '
                           '(expected at the archive\'s end): '+str(path))
    return sorted(paths)


def _nearest_slot(verification, times):
    """Index of the verification time nearest each of `times` (both
    datetime64[s]; `verification` sorted ascending), and the absolute
    distance in seconds. A tie goes to the earlier slot -- the same choice
    as raobs_parquet.py's `np.argmin`."""
    v = verification.astype(np.int64)
    t = times.astype(np.int64)
    hi = np.clip(np.searchsorted(v, t, side='left'), 0, v.size - 1)
    lo = np.clip(hi - 1, 0, v.size - 1)
    d_lo = np.abs(t - v[lo])
    d_hi = np.abs(t - v[hi])
    use_lo = d_lo <= d_hi
    return np.where(use_lo, lo, hi), np.where(use_lo, d_lo, d_hi)


def _quality_ok(quality, maximum):
    if maximum is None:
        return np.ones(quality.shape, bool)
    return np.isfinite(quality) & (quality <= float(maximum))


def _read_cycle_class(cycle, prepbufr_class, variables):
    """One cycle's (levels joined to reports) rows for one class, as numpy
    arrays. Returns None for an empty partition."""
    reports = common.read_partition(common.class_file(cycle, 'reports', prepbufr_class), _REPORT_COLUMNS)
    level_columns = list(_LEVEL_COLUMNS)
    for base in variables:
        level_columns.extend(_VALUE_COLUMNS[base])
    levels_file = common.class_file(cycle, 'levels', prepbufr_class)
    has_rate = _RATE_COLUMN in common.available_columns(levels_file)
    if has_rate:
        level_columns.append(_RATE_COLUMN)
    levels = common.read_partition(levels_file, list(dict.fromkeys(level_columns)))
    if levels.num_rows == 0 or reports.num_rows == 0:
        return None

    report_ids = common.column(reports, 'report_id', np.int64)
    order = np.argsort(report_ids)
    sorted_ids = report_ids[order]
    level_report_ids = common.column(levels, 'report_id', np.int64)
    pos = np.clip(np.searchsorted(sorted_ids, level_report_ids), 0, max(len(sorted_ids) - 1, 0))
    joined = sorted_ids[pos] == level_report_ids
    report_row = order[pos]

    def per_level(name, dtype=np.float64):
        return common.column(reports, name, dtype)[report_row]

    aircraft_id = np.asarray(reports['aircraft_id'].to_pylist(), dtype=object)[report_row]
    station_id = np.asarray(reports['station_id'].to_pylist(), dtype=object)[report_row]
    identity = np.where(
        [isinstance(a, str) and a.strip() != '' for a in aircraft_id], aircraft_id, station_id,
    ).astype(object)

    data = {
        'joined': joined,
        'report_id': level_report_ids,
        'level_index': common.column(levels, 'level_index', np.int64),
        'report_type': per_level('report_type'),
        'report_lat': per_level('latitude'),
        'report_lon': per_level('longitude'),
        'report_offset_hours': per_level('time_offset_hours'),
        'pressure': common.column(levels, 'pressure_mb'),
        'level_lat': common.column(levels, 'drift_latitude'),
        'level_lon': common.column(levels, 'drift_longitude'),
        'level_hours': common.column(levels, 'drift_time_hours'),
        'station_id': identity,
        'raw_station_id': station_id,
        'altitude_rate': (common.column(levels, _RATE_COLUMN) if has_rate
                          else np.full(levels.num_rows, np.nan)),
    }
    for base in variables:
        value_column, quality_column = _VALUE_COLUMNS[base]
        data['value_'+base] = common.column(levels, value_column)
        data['quality_'+base] = common.column(levels, quality_column)
    return data


def load_aircraft_parquet(
    directory,
    verification_times,
    time_tolerance_hours,
    variables,
    prepbufr_classes=DEFAULT_AIRCRAFT_CLASSES,
    report_types=None,
    quality_mark_max=None,
    error_std=None,
    error_inflation=None,
    logger=None,
):
    """Read aircraft observations into flat per-slot point sets.

    `variables`: model base names, a subset of ('t', 'u', 'v', 'q').
    `quality_mark_max`: {base: int or None} -- a point's variable is QC-
    flagged where its PREPBUFR quality mark exceeds this (None disables the
    check for that variable; a missing key means 3). `error_std` /
    `error_inflation`: the observation errors and their inflations, as
    observations.aircraft.error_std / .error_inflation (merged over the
    GDASApp defaults by resolve_error_std / resolve_error_inflation here).
    `report_types`: archive report types (3xx/4xx/5xx) to keep; None keeps all.

    Each level row is assigned to the verification time nearest its own
    flight-path time (`cycle + drift_time_hours`, falling back to the
    report's time offset), kept if within `time_tolerance_hours`, and placed
    at its own flight-path position (`drift_latitude`/`drift_longitude`,
    falling back to the report's position).

    Returns a dict of per-slot lists (one numpy array per verification time):
      'lat', 'lon' (0-360), 'pressure' (hPa), 'report_type', 'obs_type_t'
      (UFO 1xx), 'obs_type_w' (UFO 2xx), 'time_offset_hours' (relative to
      the slot's verification time), 'station_id' (object: aircraft_id, or
      station_id where that is empty), 'altitude_rate' (m/s, NaN where the
      archive has none), 'bias_tail' (object: UFO's VarBC record key, the
      raw SID, see aircraft_bias.tail_keys), and per variable `values_<b>`,
      `mask_<b>` (available AND passed every read-time check -- usable),
      `available_<b>` (a finite observed value), `error_<b>` (the
      GDASApp error with its inflations; NaN where none),
      `quality_<b>` (the PREPBUFR quality mark, NaN where missing),
      `qc_flag_<b>` (read-time QC bits, 0 where not available). Points with
      no available variable at all are dropped.
      Plus 'counts': {base: total usable points}.
    """
    variables = tuple(variables)
    error_std = resolve_error_std(error_std)
    error_inflation = resolve_error_inflation(error_inflation)
    unsupported = set(variables) - set(_VALUE_COLUMNS)
    if unsupported:
        raise ValueError('Unsupported aircraft variables: '+str(sorted(unsupported)))
    prepbufr_classes = tuple(str(c).upper() for c in prepbufr_classes)
    qm_max = {base: 3 for base in variables}
    qm_max.update(quality_mark_max or {})

    verification = np.asarray([np.datetime64(common.to_datetime(v), 's') for v in verification_times])
    tolerance_seconds = float(time_tolerance_hours) * 3600.
    n_slots = len(verification)

    pieces = []
    for cycle in _cycle_directories(directory, verification_times, time_tolerance_hours, logger):
        cycle_time = np.datetime64(common.cycle_time_from_directory(cycle), 's')
        for prepbufr_class in prepbufr_classes:
            data = _read_cycle_class(cycle, prepbufr_class, variables)
            if data is None:
                continue
            offset = np.where(np.isfinite(data['level_hours']), data['level_hours'], data['report_offset_hours'])
            lat = np.where(np.isfinite(data['level_lat']), data['level_lat'], data['report_lat'])
            lon = np.where(np.isfinite(data['level_lon']), data['level_lon'], data['report_lon'])
            keep = (
                data['joined'] & np.isfinite(offset)
                & (offset >= -_HALF_CYCLE_HOURS - _EDGE_EPS_HOURS)
                & (offset < _HALF_CYCLE_HOURS - _EDGE_EPS_HOURS)
                & np.isfinite(lat) & (np.abs(lat) <= 90.) & np.isfinite(lon)
                & np.isfinite(data['pressure']) & (data['pressure'] > 0.)
                & np.isfinite(data['report_type'])
            )
            if report_types is not None:
                keep &= np.isin(data['report_type'], np.asarray(report_types, dtype=np.float64))
            obs_seconds = cycle_time + np.round(offset[keep] * 3600.).astype('timedelta64[s]')
            slot, delta = _nearest_slot(verification, obs_seconds)
            in_window = delta <= tolerance_seconds
            rows = np.flatnonzero(keep)[in_window]
            if rows.size == 0:
                continue
            piece = {
                'slot': slot[in_window],
                'dt_hours': ((obs_seconds[in_window] - verification[slot[in_window]]).astype(np.int64) / 3600.),
                'lat': lat[rows],
                'lon': np.mod(lon[rows], 360.),
                'pressure': data['pressure'][rows],
                'report_type': data['report_type'][rows].astype(np.int32),
                'station_id': data['station_id'][rows],
                'raw_station_id': data['raw_station_id'][rows],
                'altitude_rate': data['altitude_rate'][rows],
            }
            values = {}
            for base in variables:
                values[base] = data['value_'+base][rows]
                piece['quality_'+base] = data['quality_'+base][rows]
            if 't' in variables:
                # No-op for this archive (no VIRTMP events), but keeps the
                # same sensible-temperature guarantee raobs has.
                values['t'] = common.sensible_temperature(
                    cycle, prepbufr_class, data['report_id'][rows], data['level_index'][rows], values['t'],
                ) + 273.15
            if 'q' in variables:
                values['q'] = values['q'] * 1.e-6  # mg/kg -> kg/kg
            for base in variables:
                piece['value_'+base] = values[base]
            pieces.append(piece)

    def cat(name, dtype):
        if not pieces:
            return np.zeros(0, dtype=dtype)
        return np.concatenate([p[name] for p in pieces]).astype(dtype)

    slot = cat('slot', np.int64)
    pressure = cat('pressure', np.float64)
    altitude_rate = cat('altitude_rate', np.float64)
    report_type = cat('report_type', np.int32)
    instrument = np.mod(report_type, 100)
    obs_type_t = 100 + instrument
    obs_type_w = 200 + instrument
    value = {base: cat('value_'+base, np.float64) for base in variables}
    quality = {base: cat('quality_'+base, np.float64) for base in variables}

    available, mask, error, qc_flag, n_inflated = {}, {}, {}, {}, {}
    for base in variables:
        available[base] = np.isfinite(value[base])
        flags = np.zeros(slot.size, np.int16)
        flags |= np.where(~_quality_ok(quality[base], qm_max.get(base, 3)), QC_QUALITY_MARK, 0).astype(np.int16)
        obs_type = obs_type_w if base in ('u', 'v') else obs_type_t
        error[base] = observation_errors(base, obs_type, pressure, value[base], error_std)
        factor = error_inflation_factor(base, obs_type, pressure, quality[base], altitude_rate, error_inflation)
        error[base] = error[base] * factor
        n_inflated[base] = factor > 1.
        flags |= np.where(~(np.isfinite(error[base]) & (error[base] > 0)), QC_NO_ERROR, 0).astype(np.int16)
        flags = np.where(available[base], flags, 0).astype(np.int16)
        qc_flag[base] = flags
        mask[base] = available[base] & (flags == 0)

    any_available = np.zeros(slot.size, bool)
    for base in variables:
        any_available |= available[base]

    fields = {
        'lat': (cat('lat', np.float64), np.float32),
        'lon': (cat('lon', np.float64), np.float32),
        'pressure': (pressure, np.float32),
        'report_type': (report_type, np.int32),
        'obs_type_t': (obs_type_t, np.int32),
        'obs_type_w': (obs_type_w, np.int32),
        'time_offset_hours': (cat('dt_hours', np.float64), np.float32),
        'station_id': (cat('station_id', object), object),
        # VarBC (src/aircraft_bias.py): climb/descent rate (m/s, NaN where
        # missing) and UFO's per-record key, the raw SID ('' = none).
        'altitude_rate': (altitude_rate, np.float32),
        'bias_tail': (aircraft_bias.tail_keys(cat('raw_station_id', object)), object),
    }
    for base in variables:
        fields['values_'+base] = (np.where(available[base], value[base], 0.), np.float32)
        fields['mask_'+base] = (mask[base], bool)
        fields['available_'+base] = (available[base], bool)
        fields['error_'+base] = (error[base], np.float32)
        fields['quality_'+base] = (quality[base], np.float32)
        fields['qc_flag_'+base] = (qc_flag[base], np.int16)

    result = {name: [None] * n_slots for name in fields}
    for j in range(n_slots):
        rows = np.flatnonzero((slot == j) & any_available)
        # A stable order within a slot (by pressure, then position) makes
        # runs reproducible regardless of partition read order.
        rows = rows[np.lexsort((fields['lon'][0][rows], fields['lat'][0][rows], -pressure[rows]))]
        for name, (array, dtype) in fields.items():
            result[name][j] = array[rows].astype(dtype)
    result['counts'] = {base: int(sum(int(m.sum()) for m in result['mask_'+base])) for base in variables}
    if logger is not None:
        n_points = sum(arr.size for arr in result['lat'])
        logger.info(
            f'aircraft: {n_points} points in {n_slots} slots; usable after read-time QC: '
            + ', '.join(f'{b}={result["counts"][b]}' for b in variables)
        )
        in_slots = (slot >= 0) & (slot < n_slots) & any_available
        logger.info('aircraft: usable points with an inflated error: ' + ', '.join(
            f'{b}={int((n_inflated[b] & mask[b] & in_slots).sum())}' for b in variables))
    return result
