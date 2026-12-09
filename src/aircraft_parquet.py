"""Aircraft (AIRCAR/AIRCFT) observation reader for the NCEP `acft_profiles`
PREPBUFR parquet archive (`prepbufr_acft_profiles_parquet`) -- temperature,
horizontal wind and specific humidity, as flat per-slot point sets.

The read-time QC and observation errors follow one of two JEDI references,
chosen by `qc_reference` (observations.aircraft.qc_reference):

- 'gdasapp' (default): the operational GDASApp/jcb-gdas
  `parm/atm/obs/config/aircraft.yaml.j2` -- its error assignments per
  ObsType (no default error: every type 130-135 has its own rule) and its
  error inflations (QM 3/7 x1.2; t x1.2 at p <= 100 hPa, x10 for AIREP (130)
  at p >= 500 hPa, x1.5 where the altitude rate >= 30 m/s; winds x1.2 at
  p <= 50 hPa). It has no read-time bounds checks.
- 'ufo_gfs_qc': JEDI UFO's test config
  `test/testinput/instrumentTests/Aircraft_obs/aircraft_gfs_qc.yaml` -- a 2.0
  K / wind pressure-table default error, the Bounds Checks (t, q, u/v,
  speed, winds above 126 hPa) and no inflations.

Humidity errors are the same in both (aircraft_gfs_qc.yaml's: ObsType 133
only, relative to the observed q); GDASApp's humidity errors are relative
to the model's saturation q via ObsErrorFactorPressureCheck, not
implemented (no aircraft humidity passes the quality-mark check in the
2015 archive). The background-dependent checks need H(x) and live in the
forward operator (`_compute_aircraft_observation_diagnostics_at_time`,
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

import numpy as np

import aircraft_bias
import prepbufr_parquet_common as common


DEFAULT_AIRCRAFT_CLASSES = ('AIRCAR', 'AIRCFT')

# Read-time QC bit masks (per variable, per point). Zero means the available
# observation passed every read-time check.
QC_QUALITY_MARK = 1
QC_PHYSICAL_BOUNDS = 2
QC_WIND_PRESSURE = 4
QC_WIND_SPEED = 8
QC_NO_ERROR = 16
# Set by get_aircraft, not this reader: with observations.aircraft.
# vertical_interpolation 'exact', the point is farther than
# pressure_match_tolerance_hpa from every model level.
QC_PRESSURE_MATCH = 32
QC_FLAG_MASKS = np.array(
    [QC_QUALITY_MARK, QC_PHYSICAL_BOUNDS, QC_WIND_PRESSURE, QC_WIND_SPEED, QC_NO_ERROR, QC_PRESSURE_MATCH],
    dtype=np.int16,
)
QC_FLAG_MEANINGS = ('quality_mark physical_bounds wind_pressure wind_speed no_observation_error '
                    'pressure_match')

QC_REFERENCES = ('gdasapp', 'ufo_gfs_qc')
DEFAULT_QC_REFERENCE = 'gdasapp'

# UFO aircraft_gfs_qc.yaml Bounds Checks (model units: K, kg/kg, m/s); the
# 'ufo_gfs_qc' default (GDASApp has none).
AIRCRAFT_PHYSICAL_BOUNDS = {
    't': (195., 327.),
    'q': (1.e-7, 0.034999999),
    'u': (-130., 130.),
    'v': (-130., 130.),
}
# Winds are rejected where pressure < 12600 Pa, or speed > 130 m/s
# (aircraft_gfs_qc.yaml's MetaData/pressure and ObsFunction/Velocity Bounds
# Checks); 'ufo_gfs_qc' defaults (GDASApp has neither).
AIRCRAFT_WIND_MIN_PRESSURE_HPA = 126.
AIRCRAFT_WIND_SPEED_MAX = 130.
# Marks a reader argument left to the qc_reference preset.
PRESET = 'preset'


def preset_read_time_checks(qc_reference):
    """The read-time check defaults of a qc_reference: (physical_bounds,
    wind_min_pressure_hpa, wind_speed_max). GDASApp has none."""
    if qc_reference == 'ufo_gfs_qc':
        return dict(AIRCRAFT_PHYSICAL_BOUNDS), AIRCRAFT_WIND_MIN_PRESSURE_HPA, AIRCRAFT_WIND_SPEED_MAX
    return {}, None, None

# Observation errors: the reference's Perform Action / assign error
# filters, applied in the same order (a later rule overwrites an earlier
# one). Pressures in hPa (the yaml's Pa / 100). A table is UFO's
# ObsErrorModelStepwiseLinear: linear in pressure (not ln p), held at the
# end values beyond the table.
# aircraft_gfs_qc.yaml ('ufo_gfs_qc'):
_WIND_ERROR_RULES = (
    (None, ((1000., 950., 800., 650., 600., 550., 500., 450., 400., 350., 300., 250., 200., 150., 100.),
            (1.4, 1.5, 1.6, 1.8, 1.9, 2.0, 2.1, 2.3, 2.6, 2.8, 3.0, 3.2, 2.7, 2.4, 2.1))),
    ((230,), 3.6),
    ((231,), 3.0),
    ((233,), 2.5),
    ((232,), ((700., 650., 600., 550., 500., 450., 400., 350., 300., 250., 200., 150., 100., 75., 50.),
              (2.4, 2.5, 2.6, 2.7, 2.8, 2.95, 3.1, 3.25, 3.4, 3.175, 2.95, 2.725, 2.5, 2.6, 2.7))),
)
_T_ERROR_RULES = (
    (None, 2.0),
    ((130,), ((1000., 950., 900., 850., 800.), (2.5, 2.3, 2.1, 1.9, 1.7))),
    ((131, 133), ((1000., 950., 900., 850., 800.), (1.4706, 1.3529, 1.2353, 1.1176, 1.0))),
    ((132,), ((1000., 950., 900., 850., 350., 300., 250., 200., 150., 100., 75., 50., 40., 32., 20., 10.),
              (1.2, 1.1, 0.9, 0.8, 0.8, 0.9, 1.2, 1.2, 1.0, 0.8, 0.8, 0.9, 0.95, 1.0, 1.25, 1.5))),
)
# GDASApp aircraft.yaml.j2 ('gdasapp'): no default rule (a type outside
# 130-135 / 230-235 gets no error and is rejected); Canadian AMDAR (135)
# shares AMDAR's t table, TAMDAR/Canadian AMDAR winds (234/235) get 3.0.
_WIND_ERROR_RULES_GDASAPP = (
    ((230,), 3.6),
    ((231,), 3.0),
    ((233,), 2.5),
    ((234, 235), 3.0),
    ((232,), ((1100., 700., 650., 600., 550., 500., 450., 400., 350., 300., 250., 200., 150., 100., 75., 50.),
              (2.4, 2.4, 2.5, 2.6, 2.7, 2.8, 2.95, 3.1, 3.25, 3.4, 3.175, 2.95, 2.725, 2.5, 2.6, 2.7))),
)
_T_ERROR_RULES_GDASAPP = (
    ((130,), ((1000., 950., 900., 850., 800.), (2.5, 2.3, 2.1, 1.9, 1.7))),
    ((131, 133), ((1000., 950., 900., 850., 800.), (1.4706, 1.3529, 1.2353, 1.1176, 1.0))),
    ((132,), ((1100., 1000., 950., 900., 850., 350., 300., 250., 200., 150., 100., 75., 50., 40., 30., 20., 10.),
              (1.2, 1.2, 1.1, 0.9, 0.8, 0.8, 0.9, 1.2, 1.2, 1.0, 0.8, 0.8, 0.9, 0.95, 1.0, 1.25, 1.5))),
    ((134,), ((1000., 950., 900., 850., 800., 600., 400., 75.), (1.5, 1.35, 1.25, 1.10, 1.0, 1.3, 1.7, 1.e9))),
    ((135,), ((1000., 950., 900., 850., 800.), (1.4706, 1.3529, 1.2353, 1.1176, 1.0))),
)
# specificHumidity: only ObsType 133 gets an error, and it is RELATIVE
# (`scale_factor_var: ObsValue/specificHumidity` multiplies the table value
# by the observed q). Other types keep the input file's own error in UFO;
# this archive has none for humidity, so they get no error (QC_NO_ERROR).
_Q_ERROR_RULES = (
    ((133,), ((1100., 1050., 1000., 950., 900., 850., 800., 750., 700., 650., 600., 550.,
               500., 450., 400., 350., 300., 250., 200., 150., 100., 75., 50., 40., 30.),
              (.19455, .19062, .18488, .17877, .17342, .16976, .16777, .16696, .16605, .16522, .16637, .17086,
               .17791, .18492, .18996, .19294, .19447, .19597, .19748, .19866, .19941, .19979, .19994, .19999, .2))),
)
_Q_ERROR_RELATIVE = True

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


def _apply_error_rules(rules, obs_type, pressure_hpa):
    """Apply (types, value) rules in order; a later matching rule
    overwrites an earlier one. `types=None` matches everything; `value` is a
    flat number or an (xvals, errors) stepwise table. Unmatched -> NaN."""
    error = np.full(obs_type.shape, np.nan)
    for types, value in rules:
        hit = np.ones(obs_type.shape, bool) if types is None else np.isin(obs_type, types)
        if not hit.any():
            continue
        if isinstance(value, tuple):
            error[hit] = stepwise_linear(pressure_hpa[hit], *value)
        else:
            error[hit] = float(value)
    return error


def observation_errors(base, obs_type, pressure_hpa, value, qc_reference=DEFAULT_QC_REFERENCE):
    """The reference's assigned observation error (before any inflation)
    for model variable `base` ('t'/'u'/'v'/'q'), given UFO ObsType (1xx for
    t/q, 2xx for u/v), pressure (hPa) and the observed value (model
    units)."""
    if qc_reference not in QC_REFERENCES:
        raise ValueError(f'qc_reference must be one of {QC_REFERENCES}, got {qc_reference!r}')
    gdasapp = qc_reference == 'gdasapp'
    if base in ('u', 'v'):
        return _apply_error_rules(_WIND_ERROR_RULES_GDASAPP if gdasapp else _WIND_ERROR_RULES, obs_type, pressure_hpa)
    if base == 't':
        return _apply_error_rules(_T_ERROR_RULES_GDASAPP if gdasapp else _T_ERROR_RULES, obs_type, pressure_hpa)
    if base == 'q':
        error = _apply_error_rules(_Q_ERROR_RULES, obs_type, pressure_hpa)
        return error * value if _Q_ERROR_RELATIVE else error
    raise ValueError(f'unsupported aircraft variable {base!r}')


def gdasapp_error_inflation(base, obs_type, pressure_hpa, quality, altitude_rate,
                            rate_threshold_ms=30., rate_factor=1.5):
    """GDASApp aircraft.yaml.j2's `inflate error` filters for `base`, as one
    multiplicative factor per point (UFO `where` minvalue/maxvalue bounds
    are inclusive):
      - every variable: x1.2 where the PREPBUFR quality mark is 3 or 7;
      - t: x1.2 at p <= 100 hPa (GSI read_prepbufr), x10 for AIREP/PIREP
        (ObsType 130) at p >= 500 hPa, and x`rate_factor` (1.5) where the
        altitude rate >= `rate_threshold_ms` (30 m/s, climbs only);
      - u/v: x1.2 at p <= 50 hPa.
    (ObsErrorFactorPressureCheck, GDASApp's background-dependent inflation,
    is not included.)"""
    factor = np.where(np.isin(quality, (3., 7.)), 1.2, 1.0)
    if base == 't':
        factor = factor * np.where(pressure_hpa <= 100., 1.2, 1.0)
        factor = factor * np.where((obs_type == 130) & (pressure_hpa >= 500.), 10.0, 1.0)
        with np.errstate(invalid='ignore'):
            climb = np.isfinite(altitude_rate) & (altitude_rate >= rate_threshold_ms)
        factor = factor * np.where(climb, rate_factor, 1.0)
    elif base in ('u', 'v'):
        factor = factor * np.where(pressure_hpa <= 50., 1.2, 1.0)
    return factor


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
    physical_bounds=PRESET,
    wind_min_pressure_hpa=PRESET,
    wind_speed_max=PRESET,
    qc_reference=DEFAULT_QC_REFERENCE,
    rate_error_threshold_ms=30.,
    rate_error_factor=1.5,
    logger=None,
):
    """Read aircraft observations into flat per-slot point sets.

    `variables`: model base names, a subset of ('t', 'u', 'v', 'q').
    `quality_mark_max`: {base: int or None} -- a point's variable is QC-
    flagged where its PREPBUFR quality mark exceeds this (None disables the
    check for that variable; a missing key means 3). `qc_reference`:
    'gdasapp' or 'ufo_gfs_qc' (see the module docstring) -- picks the error
    rules, whether GDASApp's error inflations apply ('gdasapp' only; the
    altitude-rate one uses `rate_error_threshold_ms`/`rate_error_factor`),
    and the defaults of the three read-time checks below. `physical_bounds`:
    {base: (min, max)} added to the preset's (AIRCRAFT_PHYSICAL_BOUNDS for
    'ufo_gfs_qc', none for 'gdasapp'). `wind_min_pressure_hpa` /
    `wind_speed_max`: None disables (preset: 126 / 130 for 'ufo_gfs_qc',
    None for 'gdasapp').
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
      reference's error, inflated for 'gdasapp'; NaN where none),
      `quality_<b>` (the PREPBUFR quality mark, NaN where missing),
      `qc_flag_<b>` (read-time QC bits, 0 where not available). Points with
      no available variable at all are dropped.
      Plus 'counts': {base: total usable points}.
    """
    variables = tuple(variables)
    unsupported = set(variables) - set(_VALUE_COLUMNS)
    if unsupported:
        raise ValueError('Unsupported aircraft variables: '+str(sorted(unsupported)))
    prepbufr_classes = tuple(str(c).upper() for c in prepbufr_classes)
    if qc_reference not in QC_REFERENCES:
        raise ValueError(f'qc_reference must be one of {QC_REFERENCES}, got {qc_reference!r}')
    preset_bounds, preset_wind_pressure, preset_wind_speed = preset_read_time_checks(qc_reference)
    bounds = {**preset_bounds, **(physical_bounds if physical_bounds not in (PRESET, None) else {})}
    if wind_min_pressure_hpa == PRESET:
        wind_min_pressure_hpa = preset_wind_pressure
    if wind_speed_max == PRESET:
        wind_speed_max = preset_wind_speed
    qm_max = {base: 3 for base in variables}
    qm_max.update(quality_mark_max or {})

    verification = np.asarray([np.datetime64(common.to_datetime(v), 's') for v in verification_times])
    tolerance_seconds = float(time_tolerance_hours) * 3600.
    n_slots = len(verification)

    pieces = []
    for cycle in common.cycle_directories(directory, verification_times, time_tolerance_hours):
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

    wind_flags = np.zeros(slot.size, np.int16)
    if wind_min_pressure_hpa is not None:
        wind_flags |= np.where(pressure < float(wind_min_pressure_hpa), QC_WIND_PRESSURE, 0).astype(np.int16)
    if wind_speed_max is not None and 'u' in value and 'v' in value:
        speed = np.hypot(value['u'], value['v'])
        wind_flags |= np.where(speed > float(wind_speed_max), QC_WIND_SPEED, 0).astype(np.int16)
    # UFO's u/v Bounds Check rejects BOTH components where either fails.
    uv_bounds_fail = np.zeros(slot.size, bool)
    for base in ('u', 'v'):
        if base in value and base in bounds:
            lo, hi = bounds[base]
            uv_bounds_fail |= np.isfinite(value[base]) & ((value[base] < lo) | (value[base] > hi))

    available, mask, error, qc_flag, n_inflated = {}, {}, {}, {}, {}
    for base in variables:
        available[base] = np.isfinite(value[base])
        flags = np.zeros(slot.size, np.int16)
        flags |= np.where(~_quality_ok(quality[base], qm_max.get(base, 3)), QC_QUALITY_MARK, 0).astype(np.int16)
        if base in ('u', 'v'):
            flags |= np.where(uv_bounds_fail, QC_PHYSICAL_BOUNDS, 0).astype(np.int16)
            flags |= wind_flags
            obs_type = obs_type_w
        else:
            if base in bounds:
                lo, hi = bounds[base]
                flags |= np.where((value[base] < lo) | (value[base] > hi), QC_PHYSICAL_BOUNDS, 0).astype(np.int16)
            obs_type = obs_type_t
        error[base] = observation_errors(base, obs_type, pressure, value[base], qc_reference)
        if qc_reference == 'gdasapp':
            factor = gdasapp_error_inflation(base, obs_type, pressure, quality[base], altitude_rate,
                                             rate_error_threshold_ms, rate_error_factor)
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
            f'aircraft ({qc_reference}): {n_points} points in {n_slots} slots; usable after read-time QC: '
            + ', '.join(f'{b}={result["counts"][b]}' for b in variables)
        )
        if n_inflated:
            in_slots = (slot >= 0) & (slot < n_slots) & any_available
            logger.info('aircraft (gdasapp): usable points with an inflated error: ' + ', '.join(
                f'{b}={int((n_inflated[b] & mask[b] & in_slots).sum())}' for b in variables))
    return result
