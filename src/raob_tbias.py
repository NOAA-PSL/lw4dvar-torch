"""Static radiosonde temperature bias correction, anchored to ERA5 (issue #33).

ERA5 assimilated radiosonde temperatures adjusted with RICH (station break
adjustments) plus a solar-elevation term (RISE). The PREPBUFR sonde
temperatures in the parquet archive carry no such adjustment (their TOB event
stack holds only the original value and the VIRTMP step). This module removes
a static estimate of each sounding's bias relative to ERA5, so the sondes
agree with an observing system whose other bias corrections are fitted to
ERA5. Used by `raobs_parquet.load_raobs_parquet(t_bias_table=...)`, i.e.
`observations.raobs.t_bias_table` in the config; off by default.

Table (JSON, written by tools/raob_tbias/fit_raob_tbias.py; fit it on a
period other than the one being cycled, e.g. 2016 for 2015):

    {"meta":    {...},                                free-form, logged
     "levels":  [1000, 925, ...],                     hPa
     "classes": ["night", "twilight", "day"],
     "bands":   [-90, -60, -30, -10, 10, 30, 60, 90], latitude band edges
     "station": {"<station_id>": [[c_night, c_twilight, c_day] per level]},
     "band":    [[[c per class] per level] per band]}

Values are in K; null/NaN means no estimate. Lookup for one sounding level:
- level: the nearest table level in ln(p); further than 15% in pressure
  (|ln(p / p_table)| > 0.15) gives no correction (no extrapolation);
- class: solar elevation at the launch position and time, night < -5 deg
  <= twilight < 15 deg <= day;
- value: the station's, else its latitude band's, else zero.
The corrected observation is T - correction.
"""

import json

import numpy as np

CLASS_EDGES = (-5., 15.)   # deg: night < -5 <= twilight < 15 <= day
N_CLASSES = 3
LEVEL_MATCH_MAX_LOG_P = 0.15


def solar_elevation(lat, lon, time):
    """Solar elevation (deg) from the NOAA low-precision formulas (about
    0.5 deg). `time` is a UTC datetime64 (any precision) or anything
    np.datetime64 accepts; lat/lon in degrees (lon either convention)."""
    t = np.datetime64(time, 's')
    year_start = t.astype('datetime64[Y]')
    day_of_year = (t - year_start).astype('timedelta64[s]').astype(np.int64) / 86400.   # fractional, from 0
    gamma = 2. * np.pi / 365. * day_of_year
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    equation_of_time_min = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    utc_min = (day_of_year - np.floor(day_of_year)) * 1440.
    lon = ((np.asarray(lon, dtype=np.float64) + 180.) % 360.) - 180.
    hour_angle = np.deg2rad((utc_min + equation_of_time_min + 4. * lon) / 4. - 180.)
    lat = np.deg2rad(np.asarray(lat, dtype=np.float64))
    return np.rad2deg(np.arcsin(
        np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    ))


def solar_class(elevation):
    """0 night (< -5 deg), 1 twilight (-5 to 15 deg), 2 day (>= 15 deg)."""
    return np.digitize(elevation, CLASS_EDGES)


def _as_float(values):
    """JSON lists with nulls -> float64 array with NaN."""
    return np.array(values, dtype=np.float64)


class RaobTBias:
    """A loaded bias table; call it to get one level's correction (K)."""

    def __init__(self, path):
        with open(path) as f:
            table = json.load(f)
        self.path = str(path)
        self.meta = table.get('meta', {})
        self.levels = _as_float(table['levels'])
        self.bands = _as_float(table['bands'])
        self.band = _as_float(table['band'])
        if table.get('classes') != ['night', 'twilight', 'day']:
            raise ValueError(f'{path}: classes must be ["night", "twilight", "day"] in that order')
        self.station = {str(k).strip(): _as_float(v) for k, v in table['station'].items()}

        n_level = len(self.levels)
        if self.levels.ndim != 1 or n_level == 0 or not np.all(self.levels > 0.):
            raise ValueError(f'{path}: levels must be a non-empty list of positive pressures (hPa)')
        if self.bands.ndim != 1 or len(self.bands) < 2 or not np.all(np.diff(self.bands) > 0.):
            raise ValueError(f'{path}: bands must be at least two increasing latitude edges')
        expected = (len(self.bands) - 1, n_level, N_CLASSES)
        if self.band.shape != expected:
            raise ValueError(f'{path}: band has shape {self.band.shape}, expected {expected}')
        for station_id, row in self.station.items():
            if row.shape != (n_level, N_CLASSES):
                raise ValueError(
                    f'{path}: station {station_id!r} has shape {row.shape}, expected {(n_level, N_CLASSES)}'
                )
        self.n_station = 0
        self.n_band = 0
        self.n_none = 0

    def __call__(self, station_id, lat, lon, time, pressure_hpa):
        """Correction (K) to subtract from one temperature at `pressure_hpa`,
        for a sounding launched from `station_id` at (lat, lon, time)."""
        distance = np.abs(np.log(self.levels / max(float(pressure_hpa), 1e-3)))
        level = int(np.argmin(distance))
        if distance[level] > LEVEL_MATCH_MAX_LOG_P:
            self.n_none += 1
            return 0.
        cls = int(solar_class(solar_elevation(lat, lon, time)))
        row = self.station.get(str(station_id).strip())
        if row is not None and np.isfinite(row[level, cls]):
            self.n_station += 1
            return float(row[level, cls])
        band = int(np.clip(np.searchsorted(self.bands, lat, side='right') - 1, 0, len(self.bands) - 2))
        value = self.band[band, level, cls]
        if np.isfinite(value):
            self.n_band += 1
            return float(value)
        self.n_none += 1
        return 0.

    def summary(self):
        return (
            f'raob T bias table {self.path} (fit period {self.meta.get("fit_period", "?")}): '
            f'{self.n_station} station, {self.n_band} band, {self.n_none} uncorrected values'
        )
