"""Satellite wind (AMV) reader for the NNJA `satwnd` parquet archive
(`amv_parquet`) -- eastward/northward wind as flat per-slot point sets.

NOT the PREPBUFR archive's 'SATWND' class: this archive is the raw NCEP
satwnd dump, decoded with no quality control, so ObsType, quality control,
observation errors and thinning are all assigned here. They follow
NOAA-EMC GDASApp (commit 865998ca):
- ObsType from the BUFR subset and wind computation method:
  ush/ioda/bufr2ioda/bufr2ioda_satwnd_amv_*.py;
- QC, errors, thinning: parm/jcb-gdas/observations/atmosphere/
  retrieval_amv_*.yaml.j2, one YAML per satellite. A satellite with no YAML
  (GOES-19, NOAA-21) gets its instrument's rules. INSAT has none: not read.

Only the checks that need no model state are applied here, in GDASApp's
order (which matters: Himawari/Meteosat winds are thinned BEFORE the
pressure limits, so a wind can win its cell and then be rejected). The
background-dependent ones (gross check, LNVD, direction, near-surface over
land, error inflation below the surface) belong to the forward operator.

Differences from GDASApp:
- tropopause: UFO's TropopauseEstimate (latitude/season), as in UFO's own
  satwinds_gfs_qc.yaml, not the model's tropopause pressure;
- land/sea: `land_fraction` (e.g. the model's mask) if given, else the
  archive's own qualifier, which Himawari and most LEO-GEO winds lack (those
  then skip the check; the number is logged);
- GOES coefficient of variation: applied only if the archive has the column
  CV_COLUMN (schema 2.0.0 does not); a warning is logged otherwise.

Archive layout: `<root>/year=YYYY/month=MM/day=DD/
gdas.YYYYMMDD.tHHz.satwnd.parquet`, 2-3.5 million rows per 6 h cycle, so
files are read by row group and reduced before anything is concatenated.
"""

import os
from datetime import timedelta
from pathlib import Path

import numpy as np

import prepbufr_parquet_common as common
from aircraft_parquet import _nearest_slot, stepwise_linear


CV_COLUMN = 'coefficient_of_variation'

_GOES = (30, 31, 32, 34, 39)
_AHI = (44, 45, 46)
_SEVIRI = (67, 68, 69)
_AVHRR = (80, 81)
_MODIS = (70, 71)
_LEOGEO = (72,)
_VIIRS = (90, 91)
# {data_subcategory (NC005xxx): {wind_computation_method: ObsType}}
_OBS_TYPES = {}
for _subsets, _by_method in (
    (_GOES, {1: 245, 2: 251, 3: 246, 5: 247}),      # method 1 at >= 5e13 Hz: 240
    (_AHI, {1: 252, 2: 242, 3: 250, 5: 250}),
    (_SEVIRI, {1: 253, 2: 243, 3: 254, 5: 254}),
    (_AVHRR, {1: 244}),
    (_MODIS, {1: 257, 3: 258, 4: 259, 5: 259, 6: 259, 7: 259}),
    (_LEOGEO, {1: 255}),
    (_VIIRS, {1: 260}),
):
    for _subset in _subsets:
        _OBS_TYPES[_subset] = _by_method
_SHORTWAVE_MIN_HZ = 5.e13
OBS_TYPES = tuple(range(240, 261))
GOES_TYPES = (240, 245, 246, 247, 251)
AHI_TYPES = (242, 250, 252)
SEVIRI_TYPES = (243, 253, 254)
_TERRA = 783

# Observation errors (m/s, u and v) per ObsType: {hPa: error}, linear in
# pressure, held beyond the ends (UFO ObsErrorModelStepwiseLinear).
_BASE_ERROR = {750.: 3.8, 700.: 3.9, 650.: 3.9, 600.: 4., 550.: 4., 500.: 4.1, 450.: 5., 400.: 6.,
               350.: 6.3, 300.: 6.6, 250.: 7.}
# GOES-R: twice the others (GSI's table has four times, halved in read_satwnd)
_GOES_ERROR = {p: 2. * e for p, e in _BASE_ERROR.items()}
# below 600 hPa: GSI's dummy value, i.e. no weight
_MODIS_WV_ERROR = {600.: 1.e9, 550.: 4., 500.: 4.1, 450.: 5., 400.: 6., 350.: 6.3, 300.: 6.6, 250.: 7.}
AMV_ERROR_STD = {
    242: _BASE_ERROR, 243: _BASE_ERROR, 244: _BASE_ERROR,
    245: _GOES_ERROR, 246: _GOES_ERROR, 247: _GOES_ERROR,
    250: {**_BASE_ERROR, 400.: 7., 350.: 7.3, 300.: 7.6, 250.: 8.},
    252: _BASE_ERROR, 253: _BASE_ERROR,
    254: {750.: 3.8, 700.: 3.9, 650.: 3.9, 600.: 4., 550.: 4.5, 500.: 6.1, 450.: 6., 400.: 6.5,
          350.: 7.3, 300.: 7.6, 250.: 7., 200.: 7.5, 150.: 7.},
    255: _BASE_ERROR, 257: _BASE_ERROR, 258: _MODIS_WV_ERROR, 259: _MODIS_WV_ERROR, 260: _BASE_ERROR,
}

# Pressure ranges (hPa, inclusive) a type is used in; everything else is
# rejected. An ObsType not listed (240, 251) is not used at all.
ALLOWED_PRESSURE_HPA = {
    242: ((700., 950.),),
    243: ((700., 950.),),
    244: ((0., 950.),),
    245: ((150., 399.), (801., 950.)),
    246: ((150., 300.),),
    247: ((150., 950.),),
    250: ((0., 399.),),
    252: ((0., 499.), (801., 950.)),
    253: ((0., 401.), (801., 950.)),
    254: ((0., 399.),),
    255: ((0., 950.),),
    257: ((249., 950.),),
    258: ((0., 600.),),
    259: ((249., 600.),),
    260: ((0., 950.),),
}
MAX_WIND_MS = 130.
MAX_ZENITH_DEG = 68.                  # geostationary types only
MIN_QI = {**{t: 90. for t in GOES_TYPES}, **{t: 85. for t in AHI_TYPES + SEVIRI_TYPES}}
MAX_EXPECTED_ERROR_RATIO = 0.9        # GOES: (10 - 0.1 EE) / speed
CV_RANGE = (0.04, 0.5)                # GOES 245, 246
LAND_LAT = 20.                        # IR (245, 252, 253) north of this: over water only
LOW_LEVEL_LAND_HPA = 850.             # GOES: no winds below this over land

THINNING_MODES = ('gdasapp', 'all', 'none')
_MESH_KM = (100., 90.)                # p > 500 hPa, p <= 500 hPa
_MESH_SPLIT_HPA = 500.
_VERTICAL_MESH_HPA, _VERTICAL_MIN_HPA, _VERTICAL_MAX_HPA = 100., 1., 1100.
_EARTH_RADIUS_KM = 6371.
_METEOSAT_8_9 = (55, 56)

_COLUMNS = ['data_subcategory', 'satellite_id', 'wind_computation_method', 'channel_center_frequency_hz',
            'observation_time', 'latitude_deg_north', 'longitude_deg_east', 'pressure_pa',
            'u_wind_ms', 'v_wind_ms', 'satellite_zenith_angle_deg', 'land_sea_qualifier',
            'quality_without_forecast_percent', 'expected_error_confidence_percent']
_JMA_QI_APPLICATION = 102             # GNAP of JMA's QI without forecast
_SEA, _LAND = 1, 0                    # land_sea_qualifier (0-08-012; 2 = coast)
_SPAN = timedelta(hours=6)
_HALF_SPAN = timedelta(hours=3)


def resolve_error_std(error_std):
    """Validate {ObsType: m/s or {hPa: m/s}} and merge it over
    AMV_ERROR_STD; a listed type replaces that type's whole entry."""
    out = {t: dict(v) for t, v in AMV_ERROR_STD.items()}
    if error_std is None:
        return out
    if not isinstance(error_std, dict):
        raise ValueError(f'AMV error_std must be a dict {{ObsType: error}}, got {error_std!r}')

    def positive(x):
        return (isinstance(x, (int, float, np.number)) and not isinstance(x, bool)
                and np.isfinite(x) and x > 0)

    for obs_type, value in error_std.items():
        if obs_type not in AMV_ERROR_STD:
            raise ValueError(f'AMV error_std: {obs_type!r} is not a used ObsType {sorted(AMV_ERROR_STD)}')
        table = value if isinstance(value, dict) else {1000.: value}
        if not table or not all(positive(p) and positive(e) for p, e in table.items()):
            raise ValueError(f'AMV error_std[{obs_type}] must be a positive number or a non-empty '
                             f'{{hPa: error}} table of positive numbers, got {value!r}')
        out[obs_type] = dict(table)
    return out


def obs_types(subcategory, method, frequency_hz):
    """ObsType per row; 0 where GDASApp has no rule for it."""
    out = np.zeros(np.shape(subcategory), np.int32)
    for subset, by_method in _OBS_TYPES.items():
        rows = subcategory == subset
        if rows.any():
            for code, obs_type in by_method.items():
                out[rows & (method == code)] = obs_type
    with np.errstate(invalid='ignore'):
        out[(out == 245) & (frequency_hz >= _SHORTWAVE_MIN_HZ)] = 240
    return out


def tropopause_estimate_hpa(latitude, when):
    """UFO TropopauseEstimate with its default options (135 hPa at the
    equator, 360 hPa at the poles, +-50 hPa with season)."""
    latitude = np.asarray(latitude, dtype=np.float64)
    day = when.timetuple().tm_yday - 1
    peak = np.where(latitude > 0., 203, 21)
    slope = np.maximum(0., (np.abs(latitude) - 15.) / 75.)
    return 135. + 225. * slope + 50. * np.cos(np.radians((day - peak) * 0.5))


def thin(lat, lon, pressure_hpa, group, priority):
    """UFO Gaussian_Thinning as GDASApp configures it for AMVs. Keeps one ob
    per `group` value, horizontal cell (100 km mesh at p > 500 hPa, 90 km
    above; reduced grid, bin counts rounded down) and 100 hPa layer: the one
    with the highest `priority`, then nearest the cell centre, then first.
    Returns a boolean keep mask."""
    n = np.size(lat)
    keep = np.zeros(n, bool)
    if n == 0:
        return keep
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.mod(np.asarray(lon, dtype=np.float64), 360.)
    upper = np.asarray(pressure_hpa) <= _MESH_SPLIT_HPA
    ilat, ilon = np.zeros(n, np.int64), np.zeros(n, np.int64)
    distance = np.zeros(n)
    for rows, mesh in ((~upper, _MESH_KM[0]), (upper, _MESH_KM[1])):
        nlat = max(1, int(np.pi * _EARTH_RADIUS_KM / mesh))
        j = np.clip(((lat[rows] + 90.) * nlat / 180.).astype(np.int64), 0, nlat - 1)
        lat_c = (j + 0.5) * 180. / nlat - 90.
        nlon = np.maximum(1, (2 * nlat * np.cos(np.radians(lat_c))).astype(np.int64))
        i = np.clip((lon[rows] * nlon / 360.).astype(np.int64), 0, nlon - 1)
        lon_c = (i + 0.5) * 360. / nlon
        cosine = (np.sin(np.radians(lat[rows])) * np.sin(np.radians(lat_c))
                  + np.cos(np.radians(lat[rows])) * np.cos(np.radians(lat_c))
                  * np.cos(np.radians(lon[rows] - lon_c)))
        ilat[rows], ilon[rows] = j, i
        distance[rows] = np.arccos(np.clip(cosine, -1., 1.))
    nlev = int(np.ceil((_VERTICAL_MAX_HPA - _VERTICAL_MIN_HPA) / _VERTICAL_MESH_HPA))
    layer = np.clip(((pressure_hpa - _VERTICAL_MIN_HPA) / _VERTICAL_MESH_HPA).astype(np.int64), 0, nlev - 1)
    keys = (ilon, ilat, layer, upper, np.asarray(group))
    order = np.lexsort((np.arange(n), distance, -np.asarray(priority, dtype=np.float64)) + keys)
    first = np.zeros(n, bool)
    first[0] = True
    for key in keys:
        first[1:] |= key[order][1:] != key[order][:-1]
    keep[order[first]] = True
    return keep


def cycle_files(directory, verification_times, time_tolerance_hours, logger=None):
    """[(cycle datetime, path)] of the files holding observations within the
    tolerance of any verification time; a file holds [cycle - 3h, cycle + 3h).
    The archive has gaps, so a missing file is skipped with a warning; none
    at all is an error."""
    root = Path(os.path.expanduser(directory)).resolve()
    if not root.is_dir():
        raise FileNotFoundError('AMV parquet directory not found: '+str(root))
    tolerance = timedelta(hours=float(time_tolerance_hours))

    def cycle_of(moment):
        moment = moment + _HALF_SPAN
        return moment.replace(hour=moment.hour // 6 * 6, minute=0, second=0, microsecond=0)

    cycles = set()
    for value in verification_times:
        center = common.to_datetime(value)
        cycle, last = cycle_of(center - tolerance), cycle_of(center + tolerance)
        while cycle <= last:
            cycles.add(cycle)
            cycle += _SPAN
    found = []
    for cycle in sorted(cycles):
        path = root / cycle.strftime('year=%Y/month=%m/day=%d') / cycle.strftime('gdas.%Y%m%d.t%Hz.satwnd.parquet')
        if path.is_file():
            found.append((cycle, path))
        elif logger is not None:
            logger.warning('amv: cycle file missing, its winds are not assimilated: '+str(path))
    if cycles and not found:
        raise FileNotFoundError('AMV parquet archive has no file for any requested cycle: '+str(root))
    return found


def _jma_quality(parquet_file, row_group, n_rows):
    """JMA's QI without forecast per row, from the nested quality entries."""
    import pyarrow.compute as pc
    entries = parquet_file.read_row_group(row_group, columns=['quality_parameters']).column(0).combine_chunks()
    parent = pc.list_parent_indices(entries).to_numpy(zero_copy_only=False)
    flat = pc.list_flatten(entries)
    application = pc.struct_field(flat, 'application').to_numpy(zero_copy_only=False)
    confidence = pc.struct_field(flat, 'confidence_percent').to_numpy(zero_copy_only=False)
    out = np.full(n_rows, np.nan)
    rows = np.flatnonzero(application == _JMA_QI_APPLICATION)[::-1]   # reversed: the first entry wins
    out[parent[rows]] = confidence[rows]
    return out


class _Counts:
    """Observations left per ObsType after each successive check."""

    def __init__(self):
        self.table = {}

    def add(self, name, types):
        row = self.table.setdefault(name, {})
        for t, n in zip(*np.unique(types, return_counts=True)):
            row[int(t)] = row.get(int(t), 0) + int(n)

    def merge(self, table):
        for name, other in table.items():
            row = self.table.setdefault(name, {})
            for t, n in other.items():
                row[t] = row.get(t, 0) + n


def _apply(data, ok, counts, name):
    data = {k: v[ok] for k, v in data.items()}
    counts.add(name, data['obs_type'])
    return data


def _read_cycle(path, cycle, land_fraction, thinning, exclude_satellite_ids, exclude_obs_types, counts):
    """One cycle's winds after every read-time check and thinning. Returns
    (data, has_cv, number of winds whose land check had no land/sea data)."""
    parquet_file = common.parquet().ParquetFile(path)
    names = set(parquet_file.schema_arrow.names)
    missing = set(_COLUMNS) - names
    if missing:
        raise ValueError('Missing required AMV parquet columns in '+str(path)+': '+str(sorted(missing)))
    has_cv = CV_COLUMN in names
    columns = _COLUMNS + ([CV_COLUMN] if has_cv else [])
    start = np.datetime64(cycle - _HALF_SPAN, 'ns')
    end = np.datetime64(cycle + _HALF_SPAN, 'ns')

    pieces = []
    for group in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(group, columns=columns)
        subset = common.column(table, 'data_subcategory')
        time = np.asarray(table['observation_time'].to_numpy()).astype('datetime64[ns]')
        qi = common.column(table, 'quality_without_forecast_percent')
        ahi = np.isin(subset, _AHI)
        if ahi.any():
            qi = np.where(ahi, _jma_quality(parquet_file, group, subset.size), qi)
        data = {
            'obs_type': obs_types(subset, common.column(table, 'wind_computation_method'),
                                  common.column(table, 'channel_center_frequency_hz')),
            'method': common.column(table, 'wind_computation_method'),
            'satellite_id': np.nan_to_num(common.column(table, 'satellite_id'), nan=-1.).astype(np.int32),
            'time': time,
            'lat': common.column(table, 'latitude_deg_north'),
            'lon': common.column(table, 'longitude_deg_east'),
            'pressure': common.column(table, 'pressure_pa') / 100.,
            'u': common.column(table, 'u_wind_ms'),
            'v': common.column(table, 'v_wind_ms'),
            'zenith': common.column(table, 'satellite_zenith_angle_deg'),
            'land_sea': common.column(table, 'land_sea_qualifier'),
            'qi': qi,
            'ee': common.column(table, 'expected_error_confidence_percent'),
            'cv': common.column(table, CV_COLUMN) if has_cv else np.full(subset.size, np.nan),
        }
        counts.add('read', data['obs_type'])
        t, p = data['obs_type'], data['pressure']
        speed = np.hypot(data['u'], data['v'])
        with np.errstate(invalid='ignore'):
            valid = ((time >= start) & (time < end) & np.isfinite(data['lon']) & (np.abs(data['lat']) <= 90.)
                     & (p > 0.) & (speed <= MAX_WIND_MS))      # NaN fails; |u|, |v| <= speed
            clear_sky = np.isin(t, (250, 254)) & (data['method'] == 5)
            terra_wv = np.isin(t, (258, 259)) & (data['satellite_id'] == _TERRA)
            used = (np.isin(t, sorted(set(ALLOWED_PRESSURE_HPA) - set(exclude_obs_types))) & ~clear_sky & ~terra_wv
                    & ~np.isin(data['satellite_id'], tuple(exclude_satellite_ids)))
            geostationary = np.isin(t, tuple(MIN_QI))
            zenith = ~geostationary | (data['zenith'] <= MAX_ZENITH_DEG)
            min_qi = np.select([np.isin(t, GOES_TYPES)], [MIN_QI[245]], MIN_QI[252])
            quality = ~geostationary | ((data['qi'] >= min_qi) & (data['qi'] <= 100.))
        ok = valid
        counts.add('valid', t[ok])
        for name, check in (('used type', used), ('zenith angle', zenith), ('quality indicator', quality)):
            ok = ok & check
            counts.add(name, t[ok])
        pieces.append({k: v[ok] for k, v in data.items() if k != 'method'})
    data = {k: np.concatenate([piece[k] for piece in pieces]) for k in pieces[0]}

    # Himawari and Meteosat, all types of a satellite together (GDASApp has
    # one YAML per satellite) -- except Meteosat-8/9 water vapour winds.
    if thinning != 'none':
        t, satellite = data['obs_type'], data['satellite_id']
        early = np.isin(t, AHI_TYPES + SEVIRI_TYPES) & ~((t == 254) & np.isin(satellite, _METEOSAT_8_9))
        data = _apply(data, _thin_rows(data, early), counts, 'thinning (Himawari, Meteosat)')

    t, p, lat = data['obs_type'], data['pressure'], data['lat']
    ok = np.zeros(t.size, bool)
    for obs_type, ranges in ALLOWED_PRESSURE_HPA.items():
        for low, high in ranges:
            ok |= (t == obs_type) & (p >= low) & (p <= high)
    ok &= p >= tropopause_estimate_hpa(lat, cycle) - 50.
    data = _apply(data, ok, counts, 'pressure limits, tropopause')

    t = data['obs_type']
    goes = np.isin(t, GOES_TYPES)
    speed = np.hypot(data['u'], data['v'])
    with np.errstate(invalid='ignore', divide='ignore'):
        ok = ~goes | ((speed > 0.1) & ((10. - 0.1 * data['ee']) / speed <= MAX_EXPECTED_ERROR_RATIO))
        data = _apply(data, ok, counts, 'expected error (GOES)')
        if has_cv:
            t = data['obs_type']
            ok = ~np.isin(t, (245, 246)) | ((data['cv'] >= CV_RANGE[0]) & (data['cv'] <= CV_RANGE[1]))
            data = _apply(data, ok, counts, 'coefficient of variation (GOES)')

    t, p = data['obs_type'], data['pressure']
    northern_ir = np.isin(t, (245, 252, 253)) & (data['lat'] > LAND_LAT)
    low_goes = np.isin(t, GOES_TYPES) & (p > LOW_LEVEL_LAND_HPA)
    if land_fraction is not None:
        rows = northern_ir | low_goes
        land = np.zeros(t.size)
        if rows.any():
            land[rows] = land_fraction(data['lat'][rows], data['lon'][rows])
        not_water, all_land = land > 0.01, land >= 0.99
        unknown = ~np.isfinite(land)
    else:
        unknown = ~np.isin(data['land_sea'], (0, 1, 2))
        not_water, all_land = ~unknown & (data['land_sea'] != _SEA), data['land_sea'] == _LAND
    n_unknown = int((unknown & (northern_ir | low_goes)).sum())
    data = _apply(data, ~(northern_ir & not_water) & ~(low_goes & all_land), counts, 'land')

    if thinning == 'all':
        # every wind left, so that Meteosat-8/9 water vapour winds share
        # cells with the satellite's other winds; the winds thinned above are
        # already one per cell otherwise
        data = _apply(data, _thin_rows(data, np.ones(data['lat'].size, bool)), counts, 'thinning (all types)')
    return data, has_cv, n_unknown


def _thin_rows(data, rows):
    """Keep mask: `rows` thinned per satellite, everything else kept.
    Meteosat and the types GDASApp does not thin go by QI first; Himawari by
    distance alone (GDASApp sets no priority_variable there)."""
    keep = ~rows
    i = np.flatnonzero(rows)
    qi = np.nan_to_num(data['qi'][i], nan=0.)
    priority = np.where(np.isin(data['obs_type'][i], AHI_TYPES), 0., qi)
    keep[i[thin(data['lat'][i], data['lon'][i], data['pressure'][i], data['satellite_id'][i], priority)]] = True
    return keep


def load_amv_parquet(directory, verification_times, time_tolerance_hours, error_std=None, thinning='gdasapp',
                     land_fraction=None, exclude_satellite_ids=(), exclude_obs_types=(), cache=None, logger=None):
    """Read AMVs into flat per-slot point sets.

    `thinning`: 'gdasapp' (Himawari and Meteosat only, as GDASApp and GSI),
    'all' (every type: one wind per satellite and cell) or 'none'. Winds are thinned once
    per 6 h cycle file, before they are assigned to slots, so the winds used
    do not depend on the slot spacing (dt_obs).
    `error_std`: see resolve_error_std. `land_fraction`: optional function
    (lat, lon) -> land fraction in [0, 1] for the land checks.
    `cache`: optional dict that keeps each cycle's winds for the next call
    (cycles this call does not need are dropped from it); only valid between
    calls with the same directory, thinning, land_fraction and exclusions.

    Each wind goes to the verification time nearest its own time, if within
    `time_tolerance_hours`. `verification_times` must be ascending.

    Returns a dict of per-slot lists (one array per verification time):
    'lat', 'lon' (0-360), 'pressure' (hPa), 'values_u', 'values_v', 'error'
    (m/s, for u and v alike), 'obs_type', 'satellite_id',
    'time_offset_hours' (from the slot's time), 'quality_indicator' (NaN
    where the archive has none), 'land_sea' (0 land, 1 sea, 2 coast, -1
    missing); plus 'counts': {check: {ObsType: winds left after it}}, over
    whole cycles except the last entry, 'in slots' (ObsType 0: not used by
    GDASApp).
    """
    if thinning not in THINNING_MODES:
        raise ValueError(f'AMV thinning must be one of {THINNING_MODES}, got {thinning!r}')
    error_std = resolve_error_std(error_std)
    verification = np.asarray([np.datetime64(common.to_datetime(v), 's') for v in verification_times])
    if np.any(np.diff(verification) <= np.timedelta64(0, 's')):
        raise ValueError('verification_times must be strictly ascending')
    counts = _Counts()
    pieces, without_cv, n_unknown = [], 0, 0
    files = cycle_files(directory, verification_times, time_tolerance_hours, logger)
    cache = {} if cache is None else cache
    for cycle in set(cache) - {cycle for cycle, _ in files}:
        del cache[cycle]
    for cycle, path in files:
        if cycle not in cache:
            own = _Counts()
            cache[cycle] = (*_read_cycle(path, cycle, land_fraction, thinning, exclude_satellite_ids,
                                         exclude_obs_types, own), own.table)
        data, has_cv, unknown, table = cache[cycle]
        counts.merge(table)
        without_cv += not has_cv
        n_unknown += unknown
        seconds = data['time'].astype('datetime64[s]')
        slot, delta = _nearest_slot(verification, seconds)
        ok = delta <= float(time_tolerance_hours) * 3600.
        piece = {k: v[ok] for k, v in data.items()}
        piece['slot'] = slot[ok]
        piece['dt_hours'] = (seconds[ok] - verification[slot[ok]]).astype(np.int64) / 3600.
        pieces.append(piece)
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]} if pieces else None
    if data is None:                         # no verification times
        return {**{name: [] for name in _FIELDS}, 'counts': {}}
    counts.add('in slots', data['obs_type'])

    error = np.full(data['slot'].size, np.nan)
    for obs_type, table in error_std.items():
        rows = data['obs_type'] == obs_type
        error[rows] = stepwise_linear(data['pressure'][rows], list(table), list(table.values()))
    data['error'] = error
    data['lon'] = np.mod(data['lon'], 360.)
    data['land_sea'] = np.where(np.isin(data['land_sea'], (0, 1, 2)), data['land_sea'], -1)

    result = {name: [] for name in _FIELDS}
    for j in range(verification.size):
        rows = np.flatnonzero(data['slot'] == j)
        for name, (source, dtype) in _FIELDS.items():
            result[name].append(data[source][rows].astype(dtype))
    result['counts'] = counts.table

    if logger is not None:
        for name, row in counts.table.items():
            logger.info(f'amv: {name}: {sum(row.values())} winds '
                        + ' '.join(f'{t}={n}' for t, n in sorted(row.items())))
        if without_cv:
            logger.warning(f'amv: {without_cv} of {len(pieces)} cycle files have no {CV_COLUMN!r} column: '
                           'the GOES coefficient-of-variation check (GSI, GDASApp) is NOT applied to them')
        if n_unknown:
            logger.warning(f'amv: {n_unknown} winds kept without a land check (no land/sea data)')
    return result


_FIELDS = {
    'lat': ('lat', np.float32),
    'lon': ('lon', np.float32),
    'pressure': ('pressure', np.float32),
    'values_u': ('u', np.float32),
    'values_v': ('v', np.float32),
    'error': ('error', np.float32),
    'obs_type': ('obs_type', np.int32),
    'satellite_id': ('satellite_id', np.int32),
    'time_offset_hours': ('dt_hours', np.float32),
    'quality_indicator': ('qi', np.float32),
    'land_sea': ('land_sea', np.int32),
}
