"""src/amv_parquet.py against tiny hand-made archives."""

import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import amv_parquet as amv

pa = pytest.importorskip('pyarrow')
pq = pytest.importorskip('pyarrow.parquet')

T0 = datetime(2025, 12, 5, 0)
QUALITY = pa.list_(pa.struct([('application', pa.int16()), ('confidence_percent', pa.int16())]))
INT16 = ('data_subcategory', 'satellite_id', 'wind_computation_method', 'land_sea_qualifier',
         'quality_without_forecast_percent', 'expected_error_confidence_percent')


def wind(subset=30, method=1, sat=272, minutes=0, lat=0., lon=-100., p=300., u=20., v=0., zenith=30.,
         sea=1, qi=95, ee=95, freq=2.7e13, jma=None, cv=0.1):
    """One archive row; the defaults are a GOES IR wind that passes everything."""
    return {
        'data_subcategory': subset, 'satellite_id': sat, 'wind_computation_method': method,
        'channel_center_frequency_hz': freq, 'minutes': minutes, 'latitude_deg_north': lat,
        'longitude_deg_east': lon, 'pressure_pa': None if p is None else p * 100., 'u_wind_ms': u,
        'v_wind_ms': v, 'satellite_zenith_angle_deg': zenith, 'land_sea_qualifier': sea,
        'quality_without_forecast_percent': qi, 'expected_error_confidence_percent': ee,
        'quality_parameters': [] if jma is None else [
            {'application': a, 'confidence_percent': c} for a, c in jma],
        amv.CV_COLUMN: cv,
    }


def ahi(method=1, qi=90, **kw):
    kw = {'sat': 174, 'lon': 140., 'sea': None, 'ee': None, **kw}
    return wind(subset={1: 44, 2: 45, 3: 46, 5: 46}[method], method=method, qi=None,
                jma=[(101, 1), (102, qi), (103, 2), (102, 3)], **kw)


def seviri(method=1, sat=57, **kw):
    return wind(subset={1: 67, 2: 68, 3: 69, 5: 69}[method], method=method, sat=sat, ee=None,
                **{'lon': 0., **kw})


def viirs(**kw):
    return wind(subset=91, sat=225, zenith=None, **{'lat': 70., 'p': 500., **kw})


def write(root, rows, cycle=T0, cv=False, row_group_size=None):
    folder = root / cycle.strftime('year=%Y/month=%m/day=%d')
    folder.mkdir(parents=True, exist_ok=True)
    columns = {}
    for name in rows[0]:
        values = [r[name] for r in rows]
        if name == 'minutes':
            times = [cycle.replace(tzinfo=timezone.utc) + timedelta(minutes=m) for m in values]
            columns['observation_time'] = pa.array(times, pa.timestamp('ns', tz='UTC'))
        elif name == 'quality_parameters':
            columns[name] = pa.array(values, QUALITY)
        elif name != amv.CV_COLUMN or cv:
            columns[name] = pa.array(values, pa.int16() if name in INT16 else pa.float64())
    pq.write_table(pa.table(columns), folder / cycle.strftime('gdas.%Y%m%d.t%Hz.satwnd.parquet'),
                   row_group_size=row_group_size)


def load(root, times=(T0,), tolerance=3., **kw):
    return amv.load_amv_parquet(str(root), list(times), tolerance, **kw)


def kept(tmp_path, rows, **kw):
    """Indices of the rows that survive; each row's u is its marker (20 + i/100)."""
    rows = [{**r, 'u_wind_ms': 20. + i / 100.} for i, r in enumerate(rows)]
    write(tmp_path, rows, cv=kw.pop('cv', False))
    out = load(tmp_path, **{'thinning': 'none', **kw})
    return sorted(int(round((u - 20.) * 100)) for u in out['values_u'][0])


def test_obs_types_follow_gdasapp():
    cases = [(30, 1, 2.7e13, 245), (39, 1, 7.7e13, 240), (32, 2, 4.7e14, 251), (34, 3, 4.8e13, 246),
             (31, 5, 4.8e13, 247), (44, 1, 2.7e13, 252), (45, 2, 4.7e14, 242), (46, 3, 4.8e13, 250),
             (67, 1, 2.8e13, 253), (68, 2, 4.7e14, 243), (69, 3, 4.8e13, 254), (69, 5, 4.8e13, 254),
             (70, 1, 2.7e13, 257), (71, 3, 4.5e13, 258), (71, 5, 4.5e13, 259), (72, 1, np.nan, 255),
             (81, 1, 2.8e13, 244), (91, 1, 2.8e13, 260), (24, 1, 2.8e13, 0), (30, 9, 2.7e13, 0)]
    subset, method, freq, expected = (np.array(c, dtype=float) for c in zip(*cases))
    np.testing.assert_array_equal(amv.obs_types(subset, method, freq), expected)


def test_fields_and_errors(tmp_path):
    write(tmp_path, [wind(p=275., u=3., v=-4., minutes=-30), ahi(p=200., method=3), viirs(p=425.),
                     seviri(p=225., method=3)])
    out = load(tmp_path, thinning='none')
    order = np.argsort(out['obs_type'][0])
    get = {k: v[0][order] for k, v in out.items() if k != 'counts'}
    np.testing.assert_array_equal(get['obs_type'], [245, 250, 254, 260])
    np.testing.assert_allclose(get['lon'], [260., 140., 0., 260.])
    np.testing.assert_allclose(get['pressure'], [275., 200., 225., 425.])
    # halfway between table entries: 245 (13.2, 14), 254 (7, 7.5), 260 (5, 6)
    np.testing.assert_allclose(get['error'], [13.6, 8., 7.25, 5.5], rtol=1e-6)
    assert (get['values_u'][0], get['values_v'][0], get['time_offset_hours'][0]) == (3., -4., -0.5)
    np.testing.assert_array_equal(get['quality_indicator'], [95, 90, 95, 95])  # JMA: first GNAP 102 entry
    np.testing.assert_array_equal(get['land_sea'], [1, -1, 1, 1])


def test_error_std_override(tmp_path):
    write(tmp_path, [wind(p=300.)])
    assert load(tmp_path, error_std={245: 5.})['error'][0][0] == 5.
    assert load(tmp_path, error_std={245: {400.: 4., 200.: 8.}})['error'][0][0] == 6.
    for bad in ({251: 5.}, {245: -1.}, {245: {}}, {245: {300.: np.nan}}, 5., {245: True}):
        with pytest.raises(ValueError, match='error_std'):
            load(tmp_path, error_std=bad)


def test_unused_types_and_bad_values(tmp_path):
    rows = [wind(), wind(subset=39, freq=7.7e13), wind(subset=32, method=2, p=800.), ahi(method=5),
            seviri(method=5), wind(subset=24, sat=473), wind(p=None), wind(lat=None), wind(v=129.),
            wind(v=None), wind(subset=71, method=3, sat=783, p=400.), wind(subset=71, method=3, sat=784, p=400.)]
    assert kept(tmp_path, rows) == [0, 11]


def test_zenith_and_quality(tmp_path):
    rows = [wind(zenith=68.), wind(zenith=68.1), wind(zenith=None), wind(qi=90), wind(qi=89), wind(qi=None),
            wind(qi=101), ahi(qi=85), ahi(qi=84), seviri(qi=85), seviri(qi=84), viirs(qi=10)]
    assert kept(tmp_path, rows) == [0, 3, 7, 9, 11]


@pytest.mark.parametrize('make, good, bad', [
    (wind, [150., 399., 801., 950.], [149., 400., 800., 951.]),
    (lambda **k: wind(subset=34, method=3, **k), [150., 300.], [149., 301.]),
    (lambda **k: wind(subset=31, method=5, **k), [150., 600., 950.], [149., 951.]),
    (ahi, [499., 801., 950.], [500., 800., 951.]),
    (lambda **k: ahi(method=2, **k), [700., 950.], [699., 951.]),
    (lambda **k: ahi(method=3, **k), [399.], [400.]),
    (seviri, [401., 801.], [402., 800.]),
    (lambda **k: seviri(method=2, **k), [700.], [699.]),
    (lambda **k: seviri(method=3, **k), [399.], [400.]),
    (lambda **k: wind(subset=71, method=5, sat=784, **k), [249., 600.], [248., 601.]),
    (viirs, [950.], [951.]),
])
def test_pressure_limits(tmp_path, make, good, bad):
    assert kept(tmp_path, [make(p=p) for p in good + bad]) == list(range(len(good)))


def test_tropopause(tmp_path):
    # UFO's formula by hand: mid-January (day 21) at the equator is the
    # southern peak, 135 + 50 hPa; at 90N the season term is cos(91 deg).
    january = datetime(2025, 1, 22)
    np.testing.assert_allclose(amv.tropopause_estimate_hpa([0., -90., 90.], january),
                               [185., 410., 360. + 50. * np.cos(np.radians(91.))])
    limit = amv.tropopause_estimate_hpa(70., T0) - 50.
    assert kept(tmp_path, [viirs(p=limit + 1.), viirs(p=limit - 1.)]) == [0]


def test_expected_error(tmp_path):
    # (10 - 0.1 EE) / 20 m/s <= 0.9; EE >= 0 always passes at 20 m/s, so use slow winds
    write(tmp_path, [wind(u=5., ee=55), wind(u=5., ee=54), wind(u=5., ee=None), wind(u=0., ee=100),
                     viirs(u=5., ee=0)])
    out = load(tmp_path, thinning='none')
    np.testing.assert_array_equal(sorted(out['obs_type'][0]), [245, 260])
    assert out['counts']['expected error (GOES)'] == {245: 1, 260: 1}


def test_coefficient_of_variation(tmp_path, caplog):
    rows = [wind(cv=0.04), wind(cv=0.039), wind(cv=0.51), wind(cv=None), wind(subset=34, method=3, cv=0.03),
            wind(subset=31, method=5, cv=None), viirs(cv=None)]
    logger = logging.getLogger('amv')
    assert kept(tmp_path / 'with', rows, cv=True, logger=logger) == [0, 5, 6]
    assert 'NOT applied' not in caplog.text
    assert kept(tmp_path / 'without', rows, logger=logger) == list(range(7))
    assert 'NOT applied' in caplog.text


def test_land_checks(tmp_path, caplog):
    rows = [wind(lat=20., sea=0), wind(lat=21., sea=0), wind(lat=21., sea=2), wind(lat=21., sea=1),
            wind(subset=34, method=3, lat=21., sea=0), wind(p=851., sea=0), wind(p=850., sea=0),
            wind(p=851., sea=2), ahi(lat=30.), viirs(sea=0)]
    assert kept(tmp_path, rows, logger=logging.getLogger('amv')) == [0, 3, 4, 6, 7, 8, 9]
    assert '1 winds kept without a land check' in caplog.text
    # a model mask replaces the archive's flag, for every satellite
    assert kept(tmp_path, rows, land_fraction=lambda lat, lon: np.ones(lat.size)) == [0, 4, 6, 9]
    assert kept(tmp_path, rows, land_fraction=lambda lat, lon: np.zeros(lat.size)) == list(range(10))


def reference_thin(lat, lon, p, group, priority):
    """UFO's binning written out one ob at a time (haversine distance)."""
    best = {}
    for i in range(len(lat)):
        mesh = 100. if p[i] > 500. else 90.
        nlat = int(np.pi * 6371. / mesh)
        j = min(int((lat[i] + 90.) / (180. / nlat)), nlat - 1)
        lat_c = -90. + 180. / nlat * (j + .5)
        nlon = max(1, int(2 * nlat * np.cos(np.radians(lat_c))))
        k = min(int((lon[i] % 360.) / (360. / nlon)), nlon - 1)
        lon_c = 360. / nlon * (k + .5)
        a = (np.sin(np.radians(lat[i] - lat_c) / 2) ** 2 + np.cos(np.radians(lat[i])) * np.cos(np.radians(lat_c))
             * np.sin(np.radians(lon[i] - lon_c) / 2) ** 2)
        score = (-priority[i], np.arcsin(np.sqrt(a)), i)
        cell = (group[i], mesh, j, k, int((p[i] - 1.) // 100.))
        best[cell] = min(best.get(cell, score), score)
    return sorted(s[-1] for s in best.values())


@pytest.mark.parametrize('with_priority', [False, True])
def test_thin_matches_reference(with_priority):
    rng = np.random.default_rng(1)
    n = 3000
    lat = np.concatenate([rng.uniform(-6, 6, n - 200), rng.uniform(88, 90, 200)])
    lon = np.concatenate([rng.uniform(-5, 5, n - 200), rng.uniform(-180, 180, 200)])
    p = rng.uniform(100, 1000, n)
    group = rng.integers(56, 58, n)
    priority = rng.integers(85, 88, n) if with_priority else np.zeros(n)
    expected = reference_thin(lat, lon, p, group, priority)
    np.testing.assert_array_equal(np.flatnonzero(amv.thin(lat, lon, p, group, priority)), expected)
    assert len(expected) < 0.8 * n


def test_thinning_modes(tmp_path):
    # pairs in one cell, the second closer to its centre
    nlat = int(np.pi * 6371. / 90.)
    lat_c = 180. / nlat * (nlat // 2 + .5) - 90.
    nlon = int(2 * nlat * np.cos(np.radians(lat_c)))

    def pair(make, base, **kw):
        lon_c = 360. / nlon * (int(base * nlon / 360.) + .5)
        return [make(lat=lat_c, lon=lon_c + d, p=300., **kw) for d in (.2, .1)]

    rows = (pair(ahi, 140.) + pair(seviri, 0.) + pair(seviri, 60., sat=56, method=3) + pair(wind, 260.)
            + pair(viirs, 200.))
    rows[2]['quality_without_forecast_percent'] = 99      # Meteosat: QI beats distance
    rows[0]['wind_computation_method'], rows[0]['data_subcategory'] = 3, 46   # types share a satellite's cells
    assert kept(tmp_path, rows) == list(range(10))
    assert kept(tmp_path, rows, thinning='gdasapp') == [1, 2, 4, 5, 6, 7, 8, 9]
    assert kept(tmp_path, rows, thinning='all') == [1, 2, 5, 7, 9]
    with pytest.raises(ValueError, match='thinning'):
        load(tmp_path, thinning='gsi')


def test_all_thins_meteosat_9_water_vapour_with_its_other_winds(tmp_path):
    # Meteosat-9 IR (253) and water vapour (254) in one cell: GDASApp leaves the
    # latter unthinned, 'all' keeps one wind per satellite and cell
    nlat = int(np.pi * 6371. / 90.)
    lat_c = 180. / nlat * (nlat // 2 + .5) - 90.
    nlon = int(2 * nlat * np.cos(np.radians(lat_c)))
    lon_c = 360. / nlon * (int(60. * nlon / 360.) + .5)
    at = {'lat': lat_c, 'lon': lon_c, 'p': 300.}
    for qi, best in ((99, 1), (86, 0)):
        rows = [seviri(sat=56, qi=90, **at), seviri(sat=56, method=3, qi=qi, **at), seviri(sat=57, qi=85, **at)]
        folder = tmp_path / str(qi)
        assert kept(folder, rows, thinning='gdasapp') == [0, 1, 2]
        assert kept(folder, rows, thinning='all') == [best, 2]


def test_himawari_thinned_before_pressure_limits(tmp_path):
    # both in the 401-501 hPa layer; the winner (nearer the centre) is then
    # rejected by the 252 pressure limit, as in GDASApp
    nlat = int(np.pi * 6371. / 90.)
    lat_c = 180. / nlat * (nlat // 2 + .5) - 90.
    nlon = int(2 * nlat * np.cos(np.radians(lat_c)))
    lon_c = 360. / nlon * (nlon // 2 + .5)
    rows = [ahi(lat=lat_c, lon=lon_c + .2, p=498.), ahi(lat=lat_c, lon=lon_c, p=499.5)]
    assert kept(tmp_path, rows) == [0]
    assert kept(tmp_path, rows, thinning='gdasapp') == []


def test_slots_do_not_change_the_winds(tmp_path):
    rng = np.random.default_rng(2)
    for cycle in (T0, T0 + timedelta(hours=6)):
        rows = [seviri(lat=a, lon=o, p=300., minutes=int(m), u=20. + 5. * r) for a, o, m, r in zip(
            rng.uniform(-3, 3, 400), rng.uniform(-3, 3, 400), rng.integers(-180, 180, 400), rng.random(400))]
        write(tmp_path, rows, cycle=cycle, row_group_size=70)
    six = load(tmp_path, [T0, T0 + timedelta(hours=6)], 3.)
    hourly_times = [T0 + timedelta(hours=h) for h in range(-3, 10)]
    hourly = load(tmp_path, hourly_times, .5)
    a, b = (np.sort(np.concatenate(o['values_u'])) for o in (six, hourly))
    np.testing.assert_array_equal(a, b)
    assert 0 < a.size < 800
    assert max(np.abs(x).max() for x in hourly['time_offset_hours'] if x.size) <= .5


def test_time_window(tmp_path):
    # a file holds [-3 h, +3 h): a wind at the boundary counts once
    write(tmp_path, [wind(minutes=m) for m in (-180, 179, 180)])
    write(tmp_path, [wind(minutes=m) for m in (-180, 0)], cycle=T0 + timedelta(hours=6))
    out = load(tmp_path, [T0, T0 + timedelta(hours=6)], thinning='none')
    np.testing.assert_allclose(np.sort(out['time_offset_hours'][0]), [-3., 179. / 60., 3.], rtol=1e-6)
    np.testing.assert_allclose(out['time_offset_hours'][1], [0.])
    out = load(tmp_path, [T0], .5, thinning='none')
    assert out['lat'][0].size == 0 and out['counts']['in slots'] == {}


def test_missing_files(tmp_path, caplog):
    write(tmp_path, [wind()])
    times = [T0, T0 + timedelta(hours=12)]
    out = load(tmp_path, times, 1., logger=logging.getLogger('amv'))
    assert [x.size for x in out['lat']] == [1, 0]
    assert 'gdas.20251205.t12z' in caplog.text
    with pytest.raises(FileNotFoundError, match='no file'):
        load(tmp_path, [T0 + timedelta(days=9)])
    with pytest.raises(FileNotFoundError, match='not found'):
        load(tmp_path / 'nowhere')


def test_missing_column_and_unsorted_times(tmp_path):
    write(tmp_path, [wind()])
    with pytest.raises(ValueError, match='ascending'):
        load(tmp_path, [T0, T0 - timedelta(hours=6)])
    path = next(tmp_path.rglob('*.parquet'))
    pq.write_table(pq.read_table(path).drop(['pressure_pa']), path)
    with pytest.raises(ValueError, match='pressure_pa'):
        load(tmp_path)


def test_exclude_satellites(tmp_path):
    rows = [viirs(), {**viirs(), 'satellite_id': 226}]
    assert kept(tmp_path, rows, exclude_satellite_ids=[226]) == [0]


def test_excluded_obs_types_are_dropped_and_leave_the_rest_alone(tmp_path):
    write(tmp_path, [wind(), viirs()])
    assert sorted(load(tmp_path)['obs_type'][0]) == [245, 260]
    assert load(tmp_path, exclude_obs_types=(245,))['obs_type'][0].tolist() == [260]


def test_cache_gives_the_same_winds_and_counts_and_drops_old_cycles(tmp_path):
    cycles = [T0 + timedelta(hours=6 * k) for k in range(3)]
    for k, cycle in enumerate(cycles):
        write(tmp_path, [wind(lat=5. * i, u=20. + k) for i in range(4)], cycle=cycle)
    cache = {}
    load(tmp_path, times=cycles[:2], tolerance=2., cache=cache)
    assert sorted(cache) == cycles[:2]
    cached = load(tmp_path, times=cycles[1:], tolerance=2., cache=cache)
    assert sorted(cache) == cycles[1:]
    fresh = load(tmp_path, times=cycles[1:], tolerance=2.)
    assert cached['counts'] == fresh['counts']
    for name in ('values_u', 'lat', 'error'):
        for a, b in zip(cached[name], fresh[name]):
            np.testing.assert_array_equal(a, b)
