"""GPS radio-occultation (GPSRO) bending-angle reader for the Hive-
partitioned `gpsro_parquet` archive
(`<root>/year=YYYY/month=MM/day=DD/gdas.YYYYMMDD.tHHz.gpsro.parquet`, one
candidate table per GDAS cycle; the `.refractivity` and `.profiles`
companions are not read), with the read-time QC and observation errors of
GDASApp's gnssro*.yaml.j2 (see docs/integrate_multiple_parquetobs.md, "GPSRO"):

  - satellites: `satellites` are assimilated, `monitor_satellites` are read
    and simulated but get no weight (default: 768, which no GDASApp gnssro
    file lists); every other satellite is dropped;
  - `pccf` check (CDAAC-processed satellites 265-269, 750-755, 44, 786,
    820, 825): reject a profile whose profile percent confidence is outside
    [0.1, 100.1] (i.e. 0) or missing;
  - `qfro` check (EUMETSAT-processed 3-5, 421, 440, 821): reject a profile
    whose BUFR QFRO has bit 5 or 6 set (values 2048 / 1024; the GDASApp
    bufr2ioda_gnssro.py `qualityFlags`), or is missing;
  - Domain Check: impact height (impact parameter - earth_local_radius_
    curvature - geoid_undulation, IODA's impactHeightRO) in 0-55 km; at most
    45 km for the commercial 265-269; at least 8 km for MetOp 3-5;
  - errors: GDASApp's ROobserror `errmodel: NBAM` (UFO
    gnssro_mod_obserror.F90 bending_angle_obserr_NBAM), from the impact
    height WITHOUT the geoid, latitude and satellite group.
Plus two checks GDASApp does not have: a non-positive, non-finite or
implausibly large (> 0.1 rad) bending angle or invalid geometry, and
repeated impact parameters within a profile. Optional thinning
(`thinning_km`, greedy, bottom-up; off by default -- JEDI does not thin
GPSRO and RONBAMErrInflate in the forward operator replaces it).

Each canonical level (`is_canonical_neutral_bending_angle`) is a point
observation at its own tangent-point position; a profile is assigned as a
whole to the obs slot nearest its observation time, if within
`time_tolerance_hours`. Observations that fail read-time QC are counted in
the log and not kept. Only this module imports pyarrow, lazily.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def _pyarrow():
    try:
        import pyarrow.compute as compute
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise ImportError('Reading observations from the GPSRO parquet archive requires pyarrow '
                          "(pip install pyarrow into this run's conda env).") from exc
    return compute, parquet


# Read-time QC bits (counted in the log; failing observations are dropped).
QC_INVALID_VALUE = 1
QC_INVALID_GEOMETRY = 2
QC_IMPACT_HEIGHT_RANGE = 4
QC_PCCF = 8
QC_QFRO = 16
QC_DUPLICATE_IMPACT = 32
QC_THINNING = 64
READ_QC_MEANINGS = {
    QC_INVALID_VALUE: 'invalid_value', QC_INVALID_GEOMETRY: 'invalid_geometry',
    QC_IMPACT_HEIGHT_RANGE: 'impact_height_range', QC_PCCF: 'pccf', QC_QFRO: 'qfro',
    QC_DUPLICATE_IMPACT: 'duplicate_impact', QC_THINNING: 'thinning',
}
# Background-dependent bits, set by the forward operator (long_window_4dvar_
# utils._compute_gpsro_observation_diagnostics_at_time); only these appear in
# the diagnostics file's qc_flag (kept observations passed every read-time
# check).
QC_COLUMN_INVALID = 128
QC_BELOW_MODEL_LEVELS = 256
QC_ABOVE_MODEL_TOP = 512
QC_SUPER_REFRACTION = 1024
QC_SUPER_REFRACTION_STEP2 = 2048
QC_BACKGROUND_CHECK = 4096
QC_BELOW_DUCT = 8192   # impact parameter below the top of a ducting layer (gpsro_operator.duct_floor_m)
QC_FLAG_MASKS = np.array([QC_COLUMN_INVALID, QC_BELOW_MODEL_LEVELS, QC_ABOVE_MODEL_TOP, QC_SUPER_REFRACTION,
                          QC_SUPER_REFRACTION_STEP2, QC_BACKGROUND_CHECK, QC_BELOW_DUCT], dtype=np.int16)
QC_FLAG_MEANINGS = ('column_invalid below_model_levels above_model_top super_refraction '
                    'super_refraction_step2 background_check_ronbam below_duct')

# GDASApp gnssro*.yaml.j2 defaults. Satellites with a GDASApp gnssro file:
# MetOp-A/B/C 4/3/5, TerraSAR-X 42, TanDEM-X 43, PAZ 44, Sentinel-6 66,
# commercial 265-269, COSMIC-2 750-755, GRACE-FO 803/804, KOMPSAT-5 825,
# and the EUMETSAT-processed 421/440/821 their QC lists name.
DEFAULT_SATELLITES = (3, 4, 5, 42, 43, 44, 66, 265, 266, 267, 268, 269, 421, 440, 750, 751, 752, 753, 754, 755,
                      803, 804, 821, 825)
DEFAULT_MONITOR_SATELLITES = (768,)
DEFAULT_IMPACT_HEIGHT_RANGE_KM = (0., 55.0001)
# {satellite: [min_km, max_km]} on top of impact_height_range_km (GDASApp:
# commgpstop 45 km; MetOp below 8 km rejected; both bounds 0.1 m inclusive)
DEFAULT_SATELLITE_HEIGHT_LIMITS_KM = {
    **{s: (None, 45.0001) for s in (265, 266, 267, 268, 269)},
    **{s: (8.0001, None) for s in (3, 4, 5)},
}
DEFAULT_PCCF_SATELLITES = (265, 266, 267, 268, 269, 750, 751, 752, 753, 754, 755, 44, 786, 820, 825)
DEFAULT_QFRO_SATELLITES = (3, 4, 5, 421, 440, 821)
DEFAULT_QFRO_REJECT_MASK = 2048 | 1024
DEFAULT_MAXIMUM_BENDING_ANGLE_RAD = 0.1

COLUMNS = (
    'profile_id', 'observation_time', 'satellite_id', 'latitude_deg_north', 'longitude_deg_east',
    'impact_parameter_m', 'bending_angle_rad', 'profile_percent_confidence', 'quality_flags_ro',
    'earth_local_radius_curvature_m', 'geoid_undulation_m', 'is_canonical_neutral_bending_angle',
)

# NBAM error groups (gnssro_mod_obserror.F90)
_NBAM_EUMETSAT = (41, 722, 723, 3, 4, 5, 42, 821, 421, 440, 43, 66)


def nbam_error_rad(impact_height_no_geoid_m, latitude_deg, satellite_id):
    """UFO bending_angle_obserr_NBAM: error (rad) = 0.001 / |exp(poly(H))|,
    H = (impact parameter - earth_local_radius_curvature) in km, a quadratic
    per satellite group (EUMETSAT-processed; COSMIC-2 750-755 and commercial
    265-269; others), |lat| > 40 or not, and height band."""
    h = np.asarray(impact_height_no_geoid_m, dtype=np.float64) / 1000.
    lat = np.abs(np.asarray(latitude_deg, dtype=np.float64))
    said = np.asarray(satellite_id)
    h, lat, said = np.broadcast_arrays(h, lat, said)
    eumetsat = np.isin(said, _NBAM_EUMETSAT)
    cosmic2_commercial = ((said >= 750) & (said <= 755)) | ((said >= 265) & (said <= 269))
    polar = lat > 40.

    def q(a, b, c):
        return a + b * h + c * h * h

    eum = np.where(polar, np.where(h > 12., q(0.19032, 0.287535, -0.00260813), q(-3.20978, 1.26964, -0.0622538)),
                   np.where(h > 18., q(-1.87788, 0.354718, -0.00313189), q(-2.41024, 0.806594, -0.027257)))
    c2 = np.where(polar,
                  np.where(h <= 8., q(-1.0304261, 0.3203316, 0.0141337),
                           np.where(h <= 12., q(2.1750271, 0.0431177, -0.0008567),
                                    q(-0.3447429, 0.2829981, -0.0028545))),
                  np.where(h <= 4., q(0.7285212, -1.1138755, 0.2311123),
                           np.where(h <= 18., q(-3.3878629, 0.8691249, -0.0297196),
                                    q(-2.3875749, 0.3667211, -0.0037542))))
    other = np.where(polar, np.where(h > 12., q(-0.685627, 0.377174, -0.00421934), q(-3.27737, 1.20003, -0.0558024)),
                     np.where(h > 18., q(-2.73867, 0.447663, -0.00475603), q(-3.45303, 0.908216, -0.0293331)))
    poly = np.where(eumetsat, eum, np.where(cosmic2_commercial, c2, other))
    return 0.001 / np.abs(np.exp(poly))


def _utc(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value
    return datetime.strptime(str(value), '%Y-%m-%dT%H')


def cycle_files(directory, verification_times, tolerance_hours, logger=None):
    """The 6-hourly cycle files whose +-3 h dump window can hold an
    observation within `tolerance_hours` of a verification time. A missing
    file is skipped with a warning (the archive has gaps); none at all is an
    error."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError('GPSRO archive directory not found: '+str(root))
    times = [_utc(v) for v in verification_times]
    first = min(times) - timedelta(hours=float(tolerance_hours) + 3.)
    last = max(times) + timedelta(hours=float(tolerance_hours) + 3.)
    cycle = first.replace(minute=0, second=0, microsecond=0)
    cycle = cycle.replace(hour=cycle.hour - cycle.hour % 6)
    paths, missing = [], []
    while cycle <= last:
        if cycle + timedelta(hours=3) > first:
            path = (root / f'year={cycle:%Y}' / f'month={cycle:%m}' / f'day={cycle:%d}'
                    / f'gdas.{cycle:%Y%m%d}.t{cycle:%H}z.gpsro.parquet')
            (paths if path.is_file() else missing).append(path)
        cycle += timedelta(hours=6)
    if missing and logger is not None:
        logger.warning('gpsro: cycle files missing, skipped: ' + ', '.join(p.name for p in missing))
    if not paths:
        raise FileNotFoundError(f'no GPSRO cycle files under {root} for {times[0]:%Y-%m-%dT%H} .. '
                                f'{times[-1]:%Y-%m-%dT%H}')
    return paths


def _numpy(table, name, dtype, fill):
    column = table[name]
    values = column.to_numpy(zero_copy_only=False)
    if column.null_count:
        values = np.where(np.asarray(column.is_null()), fill, values)
    return np.asarray(values, dtype=dtype)


def _read_file(path, keep_satellites):
    compute, parquet = _pyarrow()
    import pyarrow
    table = parquet.read_table(path, columns=list(COLUMNS))
    wanted = pyarrow.array(sorted(keep_satellites), type=table.schema.field('satellite_id').type)
    table = table.filter(compute.and_(compute.equal(table['is_canonical_neutral_bending_angle'], True),
                                      compute.is_in(table['satellite_id'], value_set=wanted)))
    times = table['observation_time'].to_numpy(zero_copy_only=False)
    return {
        'profile_id': np.asarray(table['profile_id'].to_numpy(zero_copy_only=False), dtype=object),
        'time': np.asarray(times).astype('datetime64[s]'),
        'satellite_id': _numpy(table, 'satellite_id', np.int32, -1),
        'lat': _numpy(table, 'latitude_deg_north', np.float64, np.nan),
        'lon': _numpy(table, 'longitude_deg_east', np.float64, np.nan),
        'impact_parameter': _numpy(table, 'impact_parameter_m', np.float64, np.nan),
        'bending_angle': _numpy(table, 'bending_angle_rad', np.float64, np.nan),
        'pccf': _numpy(table, 'profile_percent_confidence', np.float64, np.nan),
        'qfro': _numpy(table, 'quality_flags_ro', np.int64, -1),
        'curvature': _numpy(table, 'earth_local_radius_curvature_m', np.float64, np.nan),
        'geoid': _numpy(table, 'geoid_undulation_m', np.float64, np.nan),
    }


def read_time_qc(data, *, impact_height_range_km=DEFAULT_IMPACT_HEIGHT_RANGE_KM,
                 satellite_height_limits_km=None, pccf_satellites=DEFAULT_PCCF_SATELLITES,
                 qfro_satellites=DEFAULT_QFRO_SATELLITES, qfro_reject_mask=DEFAULT_QFRO_REJECT_MASK,
                 maximum_bending_angle_rad=DEFAULT_MAXIMUM_BENDING_ANGLE_RAD):
    """Read-time QC bits (per observation) of the arrays `_read_file`
    returns, before duplicate/thinning checks."""
    limits = DEFAULT_SATELLITE_HEIGHT_LIMITS_KM if satellite_height_limits_km is None else satellite_height_limits_km
    ba, lat, lon = data['bending_angle'], data['lat'], data['lon']
    impact, curvature, geoid = data['impact_parameter'], data['curvature'], data['geoid']
    said = data['satellite_id']
    qc = np.zeros(ba.shape, dtype=np.int32)
    with np.errstate(invalid='ignore'):
        qc |= np.where(~np.isfinite(ba) | (ba <= 0.) | (ba > maximum_bending_angle_rad), QC_INVALID_VALUE, 0)
        bad_geometry = (~np.isfinite(lat) | (np.abs(lat) > 90.) | ~np.isfinite(lon) | ~np.isfinite(impact)
                        | (impact <= 0.) | ~np.isfinite(curvature) | (curvature < 5.e6) | (curvature > 8.e6)
                        | ~np.isfinite(geoid) | (np.abs(geoid) > 2000.))
        qc |= np.where(bad_geometry, QC_INVALID_GEOMETRY, 0)
        height_km = (impact - curvature - geoid) / 1000.
        lo, hi = impact_height_range_km
        outside = ~np.isfinite(height_km) | (height_km < lo) | (height_km > hi)
        for sat, (sat_lo, sat_hi) in limits.items():
            this = said == int(sat)
            if sat_lo is not None:
                outside |= this & (height_km < sat_lo)
            if sat_hi is not None:
                outside |= this & (height_km > sat_hi)
        qc |= np.where(outside, QC_IMPACT_HEIGHT_RANGE, 0)
        pccf = data['pccf']
        qc |= np.where(np.isin(said, pccf_satellites) & ~((pccf >= 0.1) & (pccf <= 100.1)), QC_PCCF, 0)
        qfro = data['qfro']
        qc |= np.where(np.isin(said, qfro_satellites) & ((qfro < 0) | ((qfro & int(qfro_reject_mask)) != 0)),
                       QC_QFRO, 0)
    return qc


def _nearest_slot(verification, times):
    v = verification.astype(np.int64)
    t = times.astype(np.int64)
    hi = np.clip(np.searchsorted(v, t, side='left'), 0, v.size - 1)
    lo = np.clip(hi - 1, 0, v.size - 1)
    d_lo, d_hi = np.abs(t - v[lo]), np.abs(t - v[hi])
    use_lo = d_lo <= d_hi
    return np.where(use_lo, lo, hi), np.where(use_lo, d_lo, d_hi)


def load_gpsro_parquet(directory, verification_times, time_tolerance_hours, *, satellites=DEFAULT_SATELLITES,
                       monitor_satellites=DEFAULT_MONITOR_SATELLITES,
                       impact_height_range_km=DEFAULT_IMPACT_HEIGHT_RANGE_KM, satellite_height_limits_km=None,
                       pccf_satellites=DEFAULT_PCCF_SATELLITES, qfro_satellites=DEFAULT_QFRO_SATELLITES,
                       qfro_reject_mask=DEFAULT_QFRO_REJECT_MASK,
                       maximum_bending_angle_rad=DEFAULT_MAXIMUM_BENDING_ANGLE_RAD, thinning_km=0., logger=None):
    """Read GPSRO bending angles into flat per-slot observation sets.

    Returns a dict of per-slot lists (one numpy array per verification
    time), observations of one slot ordered by profile then impact height:
      'lat', 'lon' (tangent point), 'impact_height' (impact parameter -
      curvature - geoid, m), 'radius_base' (curvature + geoid, m), 'geoid'
      (m), 'bending_angle' (rad), 'error' (NBAM, rad), 'satellite_id',
      'record' (profile index within the slot, 0..), 'monitor' (bool: a
      monitor_satellites observation, no Jo weight), 'time_offset_hours'
      (profile time minus slot time), 'profile_id' (object);
    plus 'counts' (read and rejected totals) for the log.
    """
    keep_satellites = set(int(s) for s in satellites) | set(int(s) for s in (monitor_satellites or ()))
    verification = np.asarray([np.datetime64(_utc(v), 's') for v in verification_times])
    n_slots = verification.size
    tolerance_s = float(time_tolerance_hours) * 3600.
    qc_kwargs = dict(impact_height_range_km=impact_height_range_km,
                     satellite_height_limits_km=satellite_height_limits_km, pccf_satellites=pccf_satellites,
                     qfro_satellites=qfro_satellites, qfro_reject_mask=qfro_reject_mask,
                     maximum_bending_angle_rad=maximum_bending_angle_rad)

    pieces, seen = [], set()
    counts = {'read': 0, 'outside_window': 0, 'duplicate_profiles': 0}
    counts.update({name: 0 for name in READ_QC_MEANINGS.values()})
    for path in cycle_files(directory, verification_times, time_tolerance_hours, logger):
        data = _read_file(path, keep_satellites)
        if data['profile_id'].size == 0:
            continue
        data['profile_id'] = data['profile_id'].astype(str)
        profiles, first, inverse = np.unique(data['profile_id'], return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        duplicate = np.isin(profiles, np.asarray(sorted(seen), dtype=profiles.dtype)) if seen else \
            np.zeros(profiles.shape, bool)
        seen.update(profiles[~duplicate].tolist())
        counts['duplicate_profiles'] += int(duplicate.sum())
        slot, distance = _nearest_slot(verification, data['time'][first])
        profile_ok = (distance <= tolerance_s) & ~duplicate
        row_ok = profile_ok[inverse]
        counts['outside_window'] += int((~row_ok & ~duplicate[inverse]).sum())
        if not row_ok.any():
            continue
        row_slot = slot[inverse]
        data = {k: v[row_ok] for k, v in data.items()}
        data['slot'] = row_slot[row_ok].astype(np.int64)
        counts['read'] += int(row_ok.sum())
        qc = read_time_qc(data, **qc_kwargs)
        # repeated impact parameters within a profile
        order = np.lexsort((data['impact_parameter'], data['profile_id']))
        same = ((data['profile_id'][order][1:] == data['profile_id'][order][:-1])
                & (data['impact_parameter'][order][1:] == data['impact_parameter'][order][:-1]))
        repeated = np.zeros(order.size, dtype=bool)
        repeated[:-1] |= same
        repeated[1:] |= same
        qc[order[repeated]] |= QC_DUPLICATE_IMPACT
        if thinning_km and thinning_km > 0:
            spacing = float(thinning_km) * 1000.
            height = data['impact_parameter'] - data['curvature'] - data['geoid']
            previous, current = -np.inf, None
            for i in order:
                if data['profile_id'][i] != current:
                    current, previous = data['profile_id'][i], -np.inf
                if qc[i]:
                    continue
                if height[i] < previous + spacing:
                    qc[i] |= QC_THINNING
                else:
                    previous = height[i]
        for bit, name in READ_QC_MEANINGS.items():
            counts[name] += int(((qc & bit) != 0).sum())
        keep = qc == 0
        pieces.append({k: v[keep] for k, v in data.items()})

    empty = {'profile_id': np.zeros(0, dtype=str), 'time': np.zeros(0, dtype='datetime64[s]'),
             'satellite_id': np.zeros(0, dtype=np.int32), 'slot': np.zeros(0, dtype=np.int64)}
    merged = {k: np.concatenate([p[k] for p in pieces]) if pieces else empty.get(k, np.zeros(0)) for k in
              ('profile_id', 'time', 'satellite_id', 'lat', 'lon', 'impact_parameter', 'bending_angle', 'curvature',
               'geoid', 'slot')}
    monitor_list = sorted(int(s) for s in (monitor_satellites or ()))
    result = {name: [] for name in ('lat', 'lon', 'impact_height', 'radius_base', 'geoid', 'bending_angle', 'error',
                                    'satellite_id', 'record', 'monitor', 'time_offset_hours', 'profile_id')}
    for j in range(n_slots):
        rows = np.flatnonzero(merged['slot'] == j)
        rows = rows[np.lexsort((merged['impact_parameter'][rows], merged['profile_id'][rows]))]
        pid = merged['profile_id'][rows]
        record = np.unique(pid, return_inverse=True)[1].reshape(-1).astype(np.int64)
        said = merged['satellite_id'][rows].astype(np.int32)
        curvature, geoid, impact = merged['curvature'][rows], merged['geoid'][rows], merged['impact_parameter'][rows]
        lat, lon = merged['lat'][rows], merged['lon'][rows]
        result['lat'].append(lat.astype(np.float32))
        result['lon'].append(np.mod(lon, 360.).astype(np.float32))
        result['impact_height'].append((impact - curvature - geoid).astype(np.float32))
        result['radius_base'].append((curvature + geoid).astype(np.float32))
        result['geoid'].append(geoid.astype(np.float32))
        result['bending_angle'].append(merged['bending_angle'][rows].astype(np.float32))
        result['error'].append(nbam_error_rad(impact - curvature, lat, said).astype(np.float32))
        result['satellite_id'].append(said)
        result['record'].append(record)
        result['monitor'].append(np.isin(said, monitor_list))
        offset = (merged['time'][rows] - verification[j]).astype('timedelta64[s]').astype(np.float64) / 3600.
        result['time_offset_hours'].append(offset.astype(np.float32))
        result['profile_id'].append(pid.astype(object))
    counts['kept'] = int(sum(a.size for a in result['lat']))
    counts['profiles'] = int(sum(int(r.max()) + 1 if r.size else 0 for r in result['record']))
    counts['monitored'] = int(sum(int(m.sum()) for m in result['monitor']))
    result['counts'] = counts
    if logger is not None:
        rejected = ', '.join(f'{name} {counts[name]}' for name in READ_QC_MEANINGS.values() if counts[name])
        logger.info(f"gpsro: {counts['read']} canonical bending angles in the window, {counts['kept']} kept "
                    f"({counts['profiles']} profiles, {counts['monitored']} monitored only) after read-time QC"
                    + (f' (rejected: {rejected})' if rejected else '')
                    + (f", {counts['duplicate_profiles']} duplicate profiles dropped"
                       if counts['duplicate_profiles'] else ''))
        logger.info('gpsro: observations per slot ' + str([int(a.size) for a in result['lat']]))
    return result
