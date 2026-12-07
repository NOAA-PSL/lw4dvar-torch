"""The static radiosonde temperature bias correction (issue #33):
src/raob_tbias.py's table lookup, its hook in load_raobs_parquet
(t_bias_table), and the table fit in tools/raob_tbias/fit_raob_tbias.py.
Expected values are written into hand-made tables, so every correction is
known by construction."""

import importlib.util
import json
import os
from datetime import datetime

import numpy as np
import pytest

from raob_tbias import RaobTBias, solar_class, solar_elevation

LEVELS = [1000., 850., 500.]
BANDS = [-90., 0., 90.]          # two bands: SH, NH
NAN = float('nan')


def station_row(night, twilight, day):
    """One station's [level][class] table: a different value per level and class,
    so a wrong index shows up as a wrong number."""
    return [[night + 0.01 * i, twilight + 0.01 * i, day + 0.01 * i] for i in range(len(LEVELS))]


def write_table(tmp_path, station=None, band=None, levels=LEVELS, bands=BANDS, name='tbias.json'):
    if band is None:
        band = [
            [[-0.1, -0.2, -0.3]] * len(levels),   # SH band
            [[0.1, 0.2, 0.3]] * len(levels),      # NH band
        ]
    table = {
        'meta': {'fit_period': 'test'}, 'levels': list(levels), 'classes': ['night', 'twilight', 'day'],
        'bands': list(bands), 'station': station if station is not None else {}, 'band': band,
    }
    path = tmp_path / name
    path.write_text(json.dumps(table))
    return str(path)


# 2015-03-20 at 12 UTC (equinox at 22:45 UTC): the sun is within about 2 deg of overhead at (0, 0).
NOON = np.datetime64('2015-03-20T12:00:00')
MIDNIGHT = np.datetime64('2015-03-20T00:00:00')
TWILIGHT_LON = -84.   # about 6 h before local noon at the equator: elevation about 4 deg


# --- solar elevation and class ------------------------------------------------

def test_solar_elevation_known_geometry():
    assert solar_elevation(0., 0., NOON) > 87.                            # sun nearly overhead
    assert solar_elevation(0., 0., MIDNIGHT) < -87.                       # sun nearly underfoot
    assert solar_elevation(0., 180., NOON) < -87.                         # other side of the globe
    june = np.datetime64('2015-06-21T12:00:00')
    assert solar_elevation(23.44, 0., june) > 89.                         # subsolar point at the solstice
    assert abs(solar_elevation(-66.56, 0., june)) < 1.                    # polar circle: sun on the horizon
    assert solar_elevation(0., 360. + TWILIGHT_LON, NOON) == pytest.approx(
        solar_elevation(0., TWILIGHT_LON, NOON))                          # either longitude convention


def test_solar_class_edges():
    assert list(solar_class(np.array([-90., -5.01, -5., 0., 14.99, 15., 90.]))) == [0, 0, 1, 1, 1, 2, 2]


# --- table lookup ---------------------------------------------------------------

def test_station_value_by_level_and_class(tmp_path):
    tb = RaobTBias(write_table(tmp_path, station={'72451': station_row(1., 2., 3.)}))
    assert 0. < solar_elevation(0., TWILIGHT_LON, NOON) < 15.
    assert tb('72451', 0., 0., MIDNIGHT, 1000.) == pytest.approx(1.00)
    assert tb('72451', 0., TWILIGHT_LON, NOON, 850.) == pytest.approx(2.01)
    assert tb('72451', 0., 0., NOON, 500.) == pytest.approx(3.02)
    assert tb(' 72451 ', 0., 0., NOON, 500.) == pytest.approx(3.02)       # station ids are stripped
    assert tb.n_station == 4 and tb.n_band == 0 and tb.n_none == 0


def test_nearest_level_in_log_pressure_within_15_percent(tmp_path):
    tb = RaobTBias(write_table(tmp_path, station={'S': station_row(1., 2., 3.)}))
    assert tb('S', 0., 0., NOON, 925.) == pytest.approx(3.00)     # |ln(925/1000)| 0.078 < |ln(925/850)| 0.085
    assert tb('S', 0., 0., NOON, 920.) == pytest.approx(3.01)     # now nearer 850
    assert tb('S', 0., 0., NOON, 500. * np.exp(-0.149)) == pytest.approx(3.02)
    assert tb('S', 0., 0., NOON, 500. * np.exp(-0.151)) == 0.     # just beyond 15%: no extrapolation
    assert tb('S', 0., 0., NOON, 10.) == 0.
    assert tb.n_none == 2


def test_band_fallback_for_missing_station_or_cell(tmp_path):
    row = station_row(1., 2., 3.)
    row[1][2] = NAN                                               # no day value at 850 hPa
    tb = RaobTBias(write_table(tmp_path, station={'S': row}))
    assert tb('S', 0., 0., NOON, 850.) == pytest.approx(0.3)      # NH band, day
    assert tb('S', 0., 0., NOON, 1000.) == pytest.approx(3.00)    # station value where it has one
    assert tb('unknown', -30., 0., MIDNIGHT, 500.) == pytest.approx(-0.1)    # SH band, night
    june = np.datetime64('2015-06-21T00:00:00')                   # polar day in the north, night in the south
    assert tb('unknown', 90., 0., june, 500.) == pytest.approx(0.3)       # band edges at the poles
    assert tb('unknown', -90., 0., june, 500.) == pytest.approx(-0.1)
    assert (tb.n_station, tb.n_band) == (1, 4)


def test_no_band_value_gives_zero(tmp_path):
    band = [[[NAN] * 3] * len(LEVELS), [[NAN] * 3] * len(LEVELS)]
    tb = RaobTBias(write_table(tmp_path, band=band))
    assert tb('S', 10., 0., NOON, 850.) == 0.
    assert tb.n_none == 1


def test_null_entries_read_as_missing(tmp_path):
    row = station_row(1., 2., 3.)
    row[0][2] = None                                              # JSON null, as well as NaN
    tb = RaobTBias(write_table(tmp_path, station={'S': row}))
    assert tb('S', 0., 0., NOON, 1000.) == pytest.approx(0.3)


@pytest.mark.parametrize('bad', [
    {'band': [[[0., 0., 0.]] * 3]},                               # one band row for two bands
    {'band': [[[0., 0.]] * 3] * 2},                               # two classes
    {'station': {'S': [[0., 0., 0.]] * 2}},                       # two levels for three
    {'levels': [1000., -850., 500.]},
    {'bands': [0., -90., 90.]},
])
def test_malformed_table_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        RaobTBias(write_table(tmp_path, **bad))


# --- the reader hook (load_raobs_parquet(t_bias_table=...)) ----------------------

pytest.importorskip('pyarrow')
from test_raobs_parquet import level, load, report, write_cycle  # noqa: E402


def _archive(tmp_path, t0, reports, levels):
    root = tmp_path / 'archive'
    write_cycle(root, t0, reports, levels)
    return root


def test_reader_subtracts_station_class_correction(tmp_path):
    t0 = datetime(2015, 3, 20, 12)
    root = _archive(tmp_path, t0, [
        report(1, lat=0., lon=0., time=t0, station_id='DAY'),
        report(2, lat=0., lon=180., time=t0, station_id='NIGHT'),
    ], [
        level(1, pressure=850., temperature=10.), level(1, pressure=500., temperature=-10., height=5500.),
        level(2, pressure=850., temperature=10.), level(2, pressure=500., temperature=-10., height=5500.),
    ])
    table = write_table(tmp_path, station={'DAY': station_row(1., 2., 3.), 'NIGHT': station_row(-1., -2., -3.)})
    levels_hpa = {'t': [850., 500.], 'u': [850., 500.]}
    base = load(root, [t0], levels_hpa, ['t', 'u'])
    corrected = load(root, [t0], levels_hpa, ['t', 'u'], t_bias_table=table)

    assert corrected['mask_t'][0].all() and base['mask_t'][0].all()
    for station in range(2):
        # DAY (lon 0, sun overhead): day class at both levels; NIGHT (lon 180): night class
        is_day_station = base['lon'][0][station] == 0.
        expected = np.array([3.01, 3.02]) if is_day_station else np.array([-0.99, -0.98])
        np.testing.assert_allclose(
            base['values_t'][0][:, station] - corrected['values_t'][0][:, station], expected, atol=1e-4)
    np.testing.assert_array_equal(corrected['values_u'][0], base['values_u'][0])   # only t is corrected


def test_reader_band_fallback_and_out_of_table_levels(tmp_path):
    t0 = datetime(2015, 3, 20, 0)                                 # night at (-30, 0)
    root = _archive(tmp_path, t0, [report(1, lat=-30., lon=0., time=t0, station_id='NEW')], [
        level(1, pressure=850., temperature=10.),
        level(1, pressure=100., temperature=-60., height=16000.),   # beyond every table level
    ])
    table = write_table(tmp_path, station={'OTHER': station_row(1., 2., 3.)})
    levels_hpa = {'t': [850., 100.]}
    base = load(root, [t0], levels_hpa, ['t'])
    corrected = load(root, [t0], levels_hpa, ['t'], t_bias_table=table)
    np.testing.assert_allclose(base['values_t'][0][:, 0] - corrected['values_t'][0][:, 0], [-0.1, 0.], atol=1e-5)


def test_reader_without_table_is_unchanged(tmp_path):
    t0 = datetime(2015, 3, 20, 12)
    root = _archive(tmp_path, t0, [report(1, lat=0., lon=0., time=t0)], [level(1, pressure=850.)])
    a = load(root, [t0], {'t': [850.]}, ['t'])
    b = load(root, [t0], {'t': [850.]}, ['t'], t_bias_table=None)
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], list):
            for x, y in zip(a[key], b[key]):
                np.testing.assert_array_equal(x, y)


def test_reader_logs_table_summary(tmp_path):
    t0 = datetime(2015, 3, 20, 12)
    root = _archive(tmp_path, t0, [report(1, lat=0., lon=0., time=t0, station_id='S')], [level(1, pressure=850.)])
    messages = []

    class Logger:
        def info(self, msg, *args):
            messages.append(msg % args if args else msg)

        warning = debug = info

    load(root, [t0], {'t': [850.]}, ['t'], t_bias_table=write_table(tmp_path, station={'S': station_row(1., 2., 3.)}),
         logger=Logger())
    assert any('raob T bias table' in m and '1 station, 0 band, 0 uncorrected' in m for m in messages)


# --- the table fit (tools/raob_tbias/fit_raob_tbias.py) ---------------------------

def _fit_tool():
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'tools', 'raob_tbias', 'fit_raob_tbias.py')
    spec = importlib.util.spec_from_file_location('fit_raob_tbias', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fit_shrinks_stations_toward_band(tmp_path):
    fit = _fit_tool()
    i850 = fit.LEVELS.index(850)
    day = 2
    rows = [(f'B{i}', 45., i850, day, 1.0) for i in range(60)]            # NH band mean 1.0, n = 60
    rows += [('RICH', 45., i850, day, 3.0)] * 20                           # n = 20 >= 10
    rows += [('SPARSE', 45., i850, day, 9.0)] * 5                          # n = 5 < 10: no station value
    rows += [('SOUTH', -45., i850, day, 2.0)] * 12                         # SH band n = 12 < 50: no band value
    table = fit.fit_table(rows, 'test', 'synthetic')
    nh = fit.band_of(45.)
    band_mean = (60 * 1.0 + 20 * 3.0 + 5 * 9.0) / 85
    assert table['band'][nh][i850][day] == pytest.approx(band_mean, abs=1e-4)
    assert table['station']['RICH'][i850][day] == pytest.approx(
        (20 * 3.0 + fit.K_SHRINK * band_mean) / (20 + fit.K_SHRINK), abs=1e-4)
    assert 'SPARSE' not in table['station']
    assert table['band'][fit.band_of(-45.)][i850][day] is None             # missing -> JSON null
    assert table['station']['SOUTH'][i850][day] == pytest.approx(12 * 2.0 / (12 + fit.K_SHRINK), abs=1e-4)

    # the written table loads and looks up the same numbers
    path = tmp_path / 'fit.json'
    fit.write_table(table, str(path))                                      # strict JSON: no NaN
    tb = RaobTBias(path)
    assert tb('RICH', 45., 0., NOON, 850.) == pytest.approx(table['station']['RICH'][i850][day])
    assert tb('NEW', 45., 0., NOON, 850.) == pytest.approx(band_mean, abs=1e-4)


# --- the committed table (data/obs_tables/raob_tbias_2016.json) ----------------------

COMMITTED = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'obs_tables', 'raob_tbias_2016.json')


def test_committed_table_is_strict_json_and_loads():
    def reject(constant):
        raise ValueError(f'non-standard JSON constant {constant}')

    with open(COMMITTED) as f:
        json.load(f, parse_constant=reject)                                # NaN/Infinity would raise
    tb = RaobTBias(COMMITTED)
    assert list(tb.levels) == [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10]
    assert tb.band.shape == (7, 16, 3)
    assert len(tb.station) == tb.meta['n_stations'] == 878
    values = np.concatenate([row.ravel() for row in tb.station.values()] + [tb.band.ravel()])
    values = values[np.isfinite(values)]
    assert np.abs(values).max() < 8.                                       # the fit's |O - ERA5| < 8 K QC
