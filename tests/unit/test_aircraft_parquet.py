"""load_aircraft_parquet (src/aircraft_parquet.py) and get_aircraft: the
acft_profiles aircraft reader. Each test builds a tiny hand-crafted archive
whose expected result is known by construction -- the observation errors are
checked against numbers read directly off GDASApp's aircraft.yaml.j2 (and,
for humidity, JEDI UFO's aircraft_gfs_qc.yaml), not against the module's own
tables."""

from datetime import datetime

import numpy as np
import pytest
import torch

pa = pytest.importorskip('pyarrow')
pq = pytest.importorskip('pyarrow.parquet')

import aircraft_parquet as ap  # noqa: E402
import long_window_4dvar_utils as utils  # noqa: E402

T0 = datetime(2015, 1, 1, 0)

REPORT_TYPES = {
    'report_id': pa.int64(), 'station_id': pa.string(), 'aircraft_id': pa.string(),
    'latitude': pa.float64(), 'longitude': pa.float64(), 'time_offset_hours': pa.float64(),
    'report_type': pa.int64(),
}
LEVEL_TYPES = {
    'report_id': pa.int64(), 'level_index': pa.int64(), 'pressure_mb': pa.float64(),
    'drift_longitude': pa.float64(), 'drift_latitude': pa.float64(), 'drift_time_hours': pa.float64(),
    'temperature_c': pa.float64(), 'temperature_quality': pa.float64(),
    'u_wind_ms': pa.float64(), 'v_wind_ms': pa.float64(), 'wind_quality': pa.float64(),
    'specific_humidity_mg_kg': pa.float64(), 'humidity_quality': pa.float64(),
}


def write_cycle(root, cycle_time, reports, levels, prepbufr_class='AIRCAR', rates=None):
    # rates: per-level instantaneous_altitude_rate_ms (None entries = missing);
    # omitted -> the archive has no such column, like older archives
    cycle_dir = root / f'{cycle_time:%Y-%m-%d}' / f'{cycle_time:%H}'
    for name, types, rows in (('reports', REPORT_TYPES, reports), ('levels', LEVEL_TYPES, levels)):
        path = cycle_dir / name / prepbufr_class / 'part-00000.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = {c: pa.array([r[c] for r in rows], type=t) for c, t in types.items()}
        if name == 'levels' and rates is not None:
            columns['instantaneous_altitude_rate_ms'] = pa.array(rates, type=pa.float64())
        pq.write_table(pa.table(columns), path)
    path = cycle_dir / 'events' / prepbufr_class / 'part-00000.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        'report_id': pa.array([], pa.int64()), 'level_index': pa.array([], pa.int64()),
        'value_mnemonic': pa.array([], pa.string()), 'event_index': pa.array([], pa.int64()),
        'value': pa.array([], pa.float64()), 'program_code': pa.array([], pa.int64()),
    }), path)


def report(rid, report_type=333, lat=40., lon=260., offset=0., aircraft_id='TAIL1', station_id='STN'):
    return {'report_id': rid, 'station_id': station_id, 'aircraft_id': aircraft_id, 'latitude': lat,
            'longitude': lon, 'time_offset_hours': offset, 'report_type': report_type}


def level(rid, idx=0, p=500., t=-20., u=10., v=5., q=None, tq=1., wq=1., qq=None,
          level_lat=None, level_lon=None, level_time=None):
    # level_lat/level_lon/level_time: the level's own flight-path position
    # and time, stored in the archive's drift_* columns (see aircraft_parquet.py)
    return {'report_id': rid, 'level_index': idx, 'pressure_mb': p,
            'drift_longitude': level_lon, 'drift_latitude': level_lat, 'drift_time_hours': level_time,
            'temperature_c': t, 'temperature_quality': tq, 'u_wind_ms': u, 'v_wind_ms': v, 'wind_quality': wq,
            'specific_humidity_mg_kg': q, 'humidity_quality': qq}


def load(root, times=('2015-01-01T00',), tol=3., variables=('t', 'u', 'v', 'q'), **kw):
    kw.setdefault('prepbufr_classes', ('AIRCAR',))
    return ap.load_aircraft_parquet(root, list(times), tol, variables, **kw)


def test_stepwise_linear_is_linear_in_pressure_and_held_at_ends():
    xvals, errors = (1000., 950., 900., 850., 800.), (2.5, 2.3, 2.1, 1.9, 1.7)
    out = ap.stepwise_linear(np.array([1100., 1000., 975., 800., 200.]), xvals, errors)
    np.testing.assert_allclose(out, [2.5, 2.5, 2.4, 1.7, 1.7])


def test_report_type_mapping(tmp_path):
    write_cycle(tmp_path, T0, [report(1, 431)], [level(1)])
    out = load(tmp_path, variables=('t', 'u', 'v'))
    assert out['obs_type_t'][0].tolist() == [131]
    assert out['obs_type_w'][0].tolist() == [231]
    assert out['values_t'][0][0] == pytest.approx(-20. + 273.15)


@pytest.mark.parametrize('report_type, p, tq, wq, rate, expected_t, expected_w', [
    # 330 -> 130/230 at 975 hPa: t table 2.4, x10 (AIREP at p >= 500 hPa); wind 3.6
    (330, 975., 1., 1., None, 24.0, 3.6),
    # 330 at 400 hPa: table end 1.7, no x10 above 500 hPa
    (330, 400., 1., 1., None, 1.7, 3.6),
    # 335 -> 135/235: Canadian AMDAR shares AMDAR's t table (500 hPa: 1.0); wind 3.0
    (335, 500., 1., 1., None, 1.0, 3.0),
    # 431 at 900 hPa, QM 3 for t and wind: x1.2 each; climbing at 30 m/s: t x1.5 too
    (431, 900., 3., 3., 30., 1.2353 * 1.2 * 1.5, 3.0 * 1.2),
    # 533 descending at -40 m/s: no rate inflation (climbs only); 100 hPa: t x1.2
    (533, 100., 1., 1., -40., 1.0 * 1.2, 2.5),
    # 533 at 50 hPa: t x1.2 (p <= 100), wind x1.2 (p <= 50)
    (533, 50., 1., 1., None, 1.0 * 1.2, 2.5 * 1.2),
    # 332 -> 132/232 (RECON) at 600 hPa: t table 0.8; wind table 2.6
    (332, 600., 1., 1., None, 0.8, 2.6),
])
def test_gdasapp_errors_and_inflations(tmp_path, report_type, p, tq, wq, rate, expected_t, expected_w):
    write_cycle(tmp_path, T0, [report(1, report_type)], [level(1, p=p, tq=tq, wq=wq)], rates=[rate])
    out = load(tmp_path, variables=('t', 'u', 'v'), quality_mark_max={'t': 3, 'u': 3, 'v': 3})
    assert out['error_t'][0][0] == pytest.approx(expected_t, rel=1e-6)
    assert out['error_u'][0][0] == pytest.approx(expected_w, rel=1e-6)
    assert out['error_v'][0][0] == pytest.approx(expected_w, rel=1e-6)
    assert out['quality_t'][0][0] == tq and out['quality_u'][0][0] == wq
    assert out['mask_t'][0][0] and out['mask_u'][0][0]


def test_climb_inflation_climbs_only():
    rate = np.array([np.nan, 29.9, 30., 50., -50.])
    n = rate.size
    factor = ap.error_inflation_factor('t', np.full(n, 133), np.full(n, 300.), np.ones(n), rate)
    np.testing.assert_allclose(factor, [1., 1., 1.5, 1.5, 1.])


def test_error_inflation_is_configurable(tmp_path):
    write_cycle(tmp_path, T0, [report(1, 433)], [level(1, p=300., tq=3.)], rates=[20.])
    # default: QM 3 x1.2, 20 m/s is below the 30 m/s climb threshold
    assert load(tmp_path, variables=('t',))['error_t'][0][0] == pytest.approx(1.2)
    out = load(tmp_path, variables=('t',), error_inflation={
        't_climb': {'min_rate_ms': 20., 'factor': 2.0}, 'quality_mark': None})
    assert out['error_t'][0][0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match='exactly the keys'):
        load(tmp_path, variables=('t',), error_inflation={'t_climb': {'factor': 2.0}})
    with pytest.raises(ValueError, match='unknown entry'):
        load(tmp_path, variables=('t',), error_inflation={'t_bogus': None})


def test_error_std_is_configurable_per_variable_and_type(tmp_path):
    write_cycle(tmp_path, T0, [report(1, 433), report(2, 431, lon=261.)], [level(1, p=500.), level(2, p=500.)])
    out = load(tmp_path, variables=('t', 'u'), error_std={
        't': {133: 0.8, 131: {1000.: 2.0, 400.: 1.0}},  # replaces t's whole default dict
    })
    by_rt = {int(rt): i for i, rt in enumerate(out['report_type'][0])}
    assert out['error_t'][0][by_rt[433]] == pytest.approx(0.8)
    # linear in pressure (not ln p): 500 hPa is 5/6 of the way from 1000 to 400
    assert out['error_t'][0][by_rt[431]] == pytest.approx(2.0 - 5. / 6.)
    assert out['error_u'][0][by_rt[433]] == pytest.approx(2.5)  # u keeps the default
    out = load(tmp_path, variables=('t',), error_std={'t': {133: 0.8}})  # 131 left out: no error
    by_rt = {int(rt): i for i, rt in enumerate(out['report_type'][0])}
    assert out['qc_flag_t'][0][by_rt[431]] == ap.QC_NO_ERROR
    with pytest.raises(ValueError, match='ObsType integer in 100-199'):
        load(tmp_path, variables=('t',), error_std={'t': {233: 1.0}})
    with pytest.raises(ValueError, match='positive number'):
        load(tmp_path, variables=('t',), error_std={'t': {133: -1.0}})


def test_gdasapp_unknown_types_get_no_error(tmp_path):
    # 336 -> 136/236: no GDASApp rule (no default), so no error -> not usable
    write_cycle(tmp_path, T0, [report(1, 336)], [level(1, p=300.)])
    out = load(tmp_path, variables=('t', 'u'))
    assert out['qc_flag_t'][0][0] == ap.QC_NO_ERROR and out['qc_flag_u'][0][0] == ap.QC_NO_ERROR


def test_humidity_error_is_relative_and_only_for_type_133(tmp_path):
    # 900 hPa -> 0.17342 x observed q (kg/kg) for ObsType 133; 131 gets none
    write_cycle(tmp_path, T0, [report(1, 333), report(2, 331)],
                [level(1, p=900., q=5000., qq=1.), level(2, p=900., q=5000., qq=1.)])
    out = load(tmp_path, variables=('q',))
    by_type = dict(zip(out['report_type'][0].tolist(), range(2)))
    i133, i131 = by_type[333], by_type[331]
    assert out['values_q'][0][i133] == pytest.approx(5.e-3)
    assert out['error_q'][0][i133] == pytest.approx(0.17342 * 5.e-3, rel=1e-6)
    assert out['mask_q'][0][i133]
    assert not out['mask_q'][0][i131]
    assert out['qc_flag_q'][0][i131] == ap.QC_NO_ERROR


def test_quality_mark_limit_per_variable(tmp_path):
    write_cycle(tmp_path, T0, [report(1)], [level(1, tq=13., wq=1., q=5000., qq=9.)])
    out = load(tmp_path)
    assert not out['mask_t'][0][0] and out['qc_flag_t'][0][0] == ap.QC_QUALITY_MARK
    assert out['mask_u'][0][0] and out['mask_v'][0][0]
    assert not out['mask_q'][0][0]  # QM 9 rejected by the default limit of 3
    out = load(tmp_path, quality_mark_max={'q': 9, 't': None})
    assert out['mask_q'][0][0] and out['mask_t'][0][0]


def test_no_read_time_bounds_checks(tmp_path):
    """GDASApp has no Bounds Checks: values UFO's aircraft_gfs_qc.yaml would
    reject at read time (winds above 126 hPa, |u| or speed > 130 m/s, t >
    327 K) are kept, for the background checks to judge."""
    write_cycle(tmp_path, T0, [report(r) for r in range(1, 5)], [
        level(1, p=120., u=10., v=5.),
        level(2, p=300., u=-135., v=5.),
        level(3, p=300., u=100., v=100.),
        level(4, p=300., u=10., v=5., t=60.),
    ])
    out = load(tmp_path, variables=('t', 'u', 'v'))
    assert out['lat'][0].size == 4
    for base in ('t', 'u', 'v'):
        assert out['mask_'+base][0].all() and not out['qc_flag_'+base][0].any()


def test_profile_levels_are_separate_points_at_their_own_flight_path_position_and_time(tmp_path):
    # one ascending profile, three levels: each its own point, slot and position
    write_cycle(tmp_path, T0, [report(1, 433, lat=40., lon=260., offset=0.)], [
        level(1, 0, p=900., level_lat=40.0, level_lon=260.0, level_time=0.0),
        level(1, 1, p=880., level_lat=40.1, level_lon=260.2, level_time=0.2),
        level(1, 2, p=700., level_lat=40.5, level_lon=261.0, level_time=0.9),
    ])
    out = load(tmp_path, times=('2015-01-01T00', '2015-01-01T01'), tol=0.5)
    assert out['pressure'][0].tolist() == [900., 880.]
    assert out['pressure'][1].tolist() == [700.]
    assert out['lat'][0].tolist() == pytest.approx([40.0, 40.1])
    assert out['lon'][1].tolist() == pytest.approx([261.0])
    assert out['time_offset_hours'][1][0] == pytest.approx(-0.1, abs=1e-6)
    assert out['station_id'][0].tolist() == ['TAIL1', 'TAIL1']


def test_level_position_falls_back_to_report_position_and_time(tmp_path):
    write_cycle(tmp_path, T0, [report(1, lat=-10., lon=-20., offset=0.25, aircraft_id=None)], [level(1)])
    out = load(tmp_path)
    assert out['lat'][0].tolist() == [-10.]
    assert out['lon'][0].tolist() == [340.]  # 0-360
    assert out['time_offset_hours'][0][0] == pytest.approx(0.25)
    assert out['station_id'][0].tolist() == ['STN']  # aircraft_id empty -> station_id


def test_cycle_window_is_half_open(tmp_path):
    # offsets exactly -3h and +3h of the 06Z file: -3h kept, +3h left to the
    # 12Z file (where it would be -3h), so a boundary report isn't counted twice
    t06 = datetime(2015, 1, 1, 6)
    write_cycle(tmp_path, t06, [report(1), report(2)],
                [level(1, level_time=-3.0), level(2, level_time=3.0)])
    for neighbor in (T0, datetime(2015, 1, 1, 12)):  # opened too (slots on the 3h boundaries), empty
        write_cycle(tmp_path, neighbor, [], [])
    out = load(tmp_path, times=('2015-01-01T03', '2015-01-01T09'), tol=0.5)
    assert out['lat'][0].size == 1 and out['lat'][1].size == 0


def test_window_ending_on_a_cycle_boundary_reads_the_next_file(tmp_path):
    # 00Z slot, 3h tolerance: its window ends at 03Z, the 00Z/06Z boundary. A
    # 03Z observation is kept only from the 06Z file (offset -3h), so that
    # file must be opened too, although the slot's own cycle is 00Z.
    write_cycle(tmp_path, T0, [report(1)], [level(1, level_time=3.0)])          # dropped: [-3h, +3h)
    write_cycle(tmp_path, datetime(2015, 1, 1, 6), [report(1), report(2)],
                [level(1, level_time=-3.0), level(2, level_time=-2.0)])       # 03Z kept, 04Z outside
    out = load(tmp_path, times=('2015-01-01T00',), tol=3.)
    assert out['lat'][0].size == 1
    assert out['time_offset_hours'][0].tolist() == [3.0]


def test_missing_next_file_at_the_closing_boundary_is_skipped(tmp_path):
    # The extra file may be missing (the archive's end): a warning, not an
    # error -- but the slot's own cycle file is still required.
    write_cycle(tmp_path, T0, [report(1)], [level(1, level_time=1.0)])
    logger = utils.get_logger()
    out = load(tmp_path, times=('2015-01-01T00',), tol=3., logger=logger)
    assert out['lat'][0].size == 1
    with pytest.raises(FileNotFoundError):
        load(tmp_path, times=('2015-01-01T06',), tol=3.)


def test_time_tolerance_and_report_type_filter(tmp_path):
    write_cycle(tmp_path, T0, [report(1, 333), report(2, 433), report(3, 333)],
                [level(1, level_time=0.4), level(2, level_time=0.0), level(3, level_time=0.6)])
    out = load(tmp_path, tol=0.5)
    assert sorted(out['report_type'][0].tolist()) == [333, 433]
    out = load(tmp_path, tol=0.5, report_types=[433])
    assert out['report_type'][0].tolist() == [433]


def test_points_with_no_available_variable_are_dropped(tmp_path):
    write_cycle(tmp_path, T0, [report(1), report(2)], [level(1, t=None, u=None, v=None), level(2)])
    out = load(tmp_path, variables=('t', 'u', 'v'))
    assert out['lat'][0].size == 1
    assert out['counts'] == {'t': 1, 'u': 1, 'v': 1}


class _FakeModel:
    device = torch.device('cpu')

    def pressure_levels(self, base):
        return np.array([1000., 850., 700., 500., 300.])


class _NearestGrid:
    """grid_interp fake: grid points at the given longitudes (lat ignored),
    weight 1 on the nearest one."""

    def __init__(self, lons):
        self.lons = np.asarray(lons, dtype=np.float64)

    def weights(self, lon, lat, k=4, device=None):
        nearest = np.argmin(np.abs(np.asarray(lon, dtype=np.float64)[:, None] - self.lons), axis=1)
        idx = np.repeat(nearest[:, None], k, axis=1)
        wts = np.zeros((len(nearest), k))
        wts[:, 0] = 1.
        return torch.as_tensor(idx), torch.as_tensor(wts, dtype=torch.float32)


def _aircraft_exp(tmp_path, **extra):
    return {'aircraft_enabled': True, 'aircraft_path': str(tmp_path), 'obspath': '/elsewhere',
            'aircraft_variables': ['temperature', 'u_component_of_wind', 'v_component_of_wind'],
            'aircraft_prepbufr_classes': ['AIRCAR'], 'dt_obs': 1, 'date': '2015-01-01T00', **extra}


def test_get_aircraft_end_to_end_log_linear_operator(tmp_path):
    """get_aircraft + the forward operator against a known field: t is
    linear in ln(p), so log-linear interpolation must reproduce it exactly
    at any pressure between two model levels; each point is sampled at its
    own grid column."""
    write_cycle(tmp_path, T0, [report(1, lon=10.), report(2, lon=20.)],
                [level(1, p=600.), level(2, p=920.)])
    traj = utils.get_aircraft(_aircraft_exp(tmp_path), _FakeModel(), utils.get_logger(), _NearestGrid([10., 20.]),
                              {'step_lo': [0, 0], 'alpha': [0., 1.], 'n_steps': 1})
    levels = np.array([1000., 850., 700., 500., 300.])
    column_offset = np.array([0., 5.])  # grid point 0 (lon 10) and 1 (lon 20)
    field = torch.as_tensor(200. + 10. * np.log(levels)[:, None] + column_offset[None, :], dtype=torch.float32)
    decoded = {'t': field, 'u': torch.zeros(5, 2), 'v': torch.zeros(5, 2)}
    results = utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0)
    _, hx, err, used = results['t']
    order = traj['pressure'][0].numpy()
    expected = {600.: 200. + 10. * np.log(600.), 920.: 205. + 10. * np.log(920.)}
    for i, p in enumerate(order):
        assert hx[i].item() == pytest.approx(expected[float(p)], abs=1e-3)
    # observation -20 C vs ~260-275 K model: rejected by the 7-sigma check
    assert not used.any()
    # slot 1 (01Z) has no observations: padding is never used
    assert traj['n_valid'].tolist() == [2, 0]
    assert not traj['mask_t'][1].any()


def _exact_mode_traj(tmp_path, mode, **extra):
    # model levels 1000/850/700/500/300; points 0.03, 3 and 50 hPa from 700
    write_cycle(tmp_path, T0, [report(1, lon=10.), report(2, lon=10.), report(3, lon=20.)],
                [level(1, p=700.03), level(2, p=697.), level(3, p=650.)])
    exp = _aircraft_exp(tmp_path, aircraft_vertical_interpolation=mode, **extra)
    return utils.get_aircraft(exp, _FakeModel(), utils.get_logger(), _NearestGrid([10., 20.]),
                              {'step_lo': [0], 'alpha': [0.], 'n_steps': 1})


@pytest.mark.parametrize('tolerance, kept', [(None, {700.03}), (5., {700.03, 697.})])
def test_get_aircraft_exact_keeps_points_near_a_level_only(tmp_path, tolerance, kept):
    extra = {} if tolerance is None else {'aircraft_pressure_match_tolerance_hpa': tolerance}
    traj = _exact_mode_traj(tmp_path, 'exact', **extra)
    pressure = traj['pressure'][0].numpy()
    for base in ('t', 'u', 'v'):
        mask = traj['mask_'+base][0].numpy()
        flag = traj['meta']['qc_flag_'+base][0]
        for i, p in enumerate(pressure):
            p = round(float(p), 2)
            assert bool(mask[i]) == (p in kept), (base, p)
            # rejected points carry the pressure-match QC bit; kept ones don't
            assert bool(flag[i] & ap.QC_PRESSURE_MATCH) == (p not in kept), (base, p)
        # no vertical correction: alpha 0, compared with the nearest level (700 hPa, index 2)
        assert traj['vert_alpha_'+base][0].abs().max().item() == 0.
        assert traj['level_idx_'+base][0].tolist() == [2, 2, 2]
        assert traj['meta']['available_'+base][0].all()


def test_get_aircraft_nearest_keeps_every_point_without_vertical_correction(tmp_path):
    traj = _exact_mode_traj(tmp_path, 'nearest')
    assert traj['mask_t'][0].all()
    assert traj['vert_alpha_t'][0].abs().max().item() == 0.
    assert not (traj['meta']['qc_flag_t'][0] & ap.QC_PRESSURE_MATCH).any()
    field = torch.arange(10., dtype=torch.float32).reshape(5, 2)  # level L, column c -> 2L + c
    decoded = {b: field for b in ('t', 'u', 'v')}
    hx = utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0)['t'][1]
    columns = np.where(traj['lon'][0].numpy() == 10., 0., 1.)
    np.testing.assert_allclose(hx.numpy(), 4. + columns)  # level 700 (index 2) at each point's own column


def test_get_aircraft_log_linear_is_the_default(tmp_path):
    traj = _exact_mode_traj(tmp_path, None)
    assert traj['vertical_interpolation'] == 'log-linear'
    assert traj['mask_t'][0].all()
    assert traj['vert_alpha_t'][0].abs().max().item() > 0.


def test_get_aircraft_gdasapp_installs_its_checks(tmp_path):
    """GDASApp: no u/v Background Check but the WindsSPDBCheck cgross per wind
    type (x0.7 for QM 3), and t threshold 7 (x0.7 for QM 3)."""
    write_cycle(tmp_path, T0, [report(1, 333, lon=10.), report(2, 330, lon=20.)],
                [level(1, p=300., tq=3., wq=3.), level(2, p=300.)])
    run = lambda exp: utils.get_aircraft(exp, _FakeModel(), utils.get_logger(), _NearestGrid([10., 20.]),
                                         {'step_lo': [0], 'alpha': [0.], 'n_steps': 1})
    traj = run(_aircraft_exp(tmp_path))
    assert 'bg_check_threshold_u' not in traj
    assert traj['bg_check_threshold_t'] == 7.0
    by_type = {int(t): i for i, t in enumerate(traj['meta']['report_type'][0])}
    i333, i330 = by_type[333], by_type[330]
    assert traj['wind_gross_cgross_u'][0, i333].item() == pytest.approx(7.5 * 0.7)
    assert traj['wind_gross_cgross_v'][0, i330].item() == pytest.approx(6.0)
    assert traj['bg_check_scale_t'][0, i333].item() == pytest.approx(0.7)
    assert traj['bg_check_scale_t'][0, i330].item() == pytest.approx(1.0)
    # wind: O-B (30, 5) m/s, |O-B| 30.4 (error 2.5 x1.2 for QM 3) fails 5.25 x 3.0 = 15.75 m/s;
    # the 230 point (error 3.6, cgross 6.0: 21.6 m/s) too.
    # t O-B 6.5 K: the QM-3 point (error 1.0 x1.2) fails 4.9 x 1.2 = 5.88 K;
    # the 130 point (error 1.7 at 300 hPa) passes 7 x 1.7 = 11.9 K
    decoded = {'t': torch.full((5, 2), 253.15 - 6.5), 'u': torch.full((5, 2), -20.), 'v': torch.full((5, 2), 0.)}
    results = utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0)
    assert not results['u'][3][i333] and not results['v'][3][i333] and not results['u'][3][i330]
    assert not results['t'][3][i333] and results['t'][3][i330]


def test_get_aircraft_qc_keys_are_configurable(tmp_path):
    """bg_check quality-mark tightening and wind_gross_check come from the
    config; wind_gross_check null disables WindsSPDBCheck."""
    write_cycle(tmp_path, T0, [report(1, 333, lon=10.)], [level(1, p=300., tq=3., wq=3.)])
    run = lambda **kw: utils.get_aircraft(_aircraft_exp(tmp_path, **kw), _FakeModel(), utils.get_logger(),
                                          _NearestGrid([10.]), {'step_lo': [0], 'alpha': [0.], 'n_steps': 1})
    traj = run(aircraft_bg_check={'t': {'threshold': 5.0, 'quality_marks': [3], 'quality_mark_factor': 0.5}},
               aircraft_wind_gross_check={'cgross': {233: 4.0}, 'quality_mark_factor': 1.0})
    assert traj['bg_check_threshold_t'] == 5.0
    assert traj['bg_check_scale_t'][0, 0].item() == pytest.approx(0.5)
    assert traj['wind_gross_cgross_u'][0, 0].item() == pytest.approx(4.0)
    assert traj['wind_gross_check']['error_max'] == pytest.approx(6.1)  # unlisted keys keep the default
    traj = run(aircraft_bg_check={'t': {'threshold': 7.0}}, aircraft_wind_gross_check=None)
    assert 'bg_check_scale_t' not in traj and 'wind_gross_check' not in traj


def test_get_aircraft_rejects_humidity_for_total_water_checkpoint():
    class FakeModel:
        humidity_family = 'specific_total_water'

    exp = {'aircraft_enabled': True, 'aircraft_variables': ['specific_humidity']}
    with pytest.raises(ValueError, match='specific_total_water'):
        utils.get_aircraft(exp, FakeModel(), utils.get_logger(), None, {'step_lo': [0]})


def test_get_aircraft_disabled_returns_none():
    assert utils.get_aircraft({}, None, None, None, None) is None


# --- VarBC (src/aircraft_bias.py) inputs and get_aircraft setup ----------------

def test_altitude_rate_and_bias_tail(tmp_path):
    write_cycle(tmp_path, T0,
                [report(1, 433, station_id='N123', aircraft_id='EXLB'),
                 report(2, 333, station_id='ACARS', aircraft_id='TAILB', lon=261.),
                 report(3, 330, station_id='FLT9', aircraft_id='', lon=262.),
                 report(4, 333, station_id='MASKSTID', aircraft_id='', lon=263.)],
                [level(1, p=500.), level(2, p=510.), level(3, p=520.), level(4, p=530.)],
                rates=[12.5, None, None, None])
    out = load(tmp_path, variables=('t',))
    by_rt = {int(rt): i for i, rt in enumerate(out['report_type'][0])}
    # UFO: the raw SID is the record key -- no ACID swap, no shared KX130
    assert out['bias_tail'][0][by_rt[433]] == 'N123'
    assert out['bias_tail'][0][by_rt[330]] == 'FLT9'
    assert sorted(out['bias_tail'][0][out['report_type'][0] == 333].tolist()) == ['ACARS', 'MASKSTID']
    assert out['altitude_rate'][0][by_rt[433]] == pytest.approx(12.5)
    assert np.isnan(out['altitude_rate'][0][by_rt[330]])


def test_missing_altitude_rate_column_reads_as_nan(tmp_path):
    write_cycle(tmp_path, T0, [report(1, 433)], [level(1)])
    out = load(tmp_path, variables=('t',))
    assert np.isnan(out['altitude_rate'][0]).all()


def _bias_exp(tmp_path, **bc):
    import aircraft_bias
    return _aircraft_exp(tmp_path, aircraft_variables=['temperature'], aircraft_bias_correction=
                         aircraft_bias.validate_config({'enabled': True, 'minimal_required_obs_number': 0, **bc}))


def test_get_aircraft_bias_correction_off_installs_nothing(tmp_path):
    write_cycle(tmp_path, T0, [report(1, 433)], [level(1)], rates=[5.])
    exp = _aircraft_exp(tmp_path, aircraft_variables=['temperature'])
    traj = utils.get_aircraft(exp, _FakeModel(), utils.get_logger(), _NearestGrid([260.]),
                              {'step_lo': [0], 'alpha': [0.], 'n_steps': 1})
    assert 'bias_t' not in traj and '_aircraft_bias_state' not in exp


def test_get_aircraft_bias_correction_tables_and_corrected_innovation(tmp_path):
    """Cold start: the bias is 0 and only a climb at >= 30 m/s has its error
    x1.5 (GDASApp). With coefficients (raw UFO units) the innovation is
    O - bias - H(x), bias = c0 + c1 r + c2 r^2, r uncapped."""
    write_cycle(tmp_path, T0,
                [report(1, 433, station_id='A', lon=10.), report(2, 533, station_id='B', lon=10.)],
                [level(1, p=500., t=-20.), level(2, p=520., t=-20.)], rates=[35., -40.])
    run = lambda exp: utils.get_aircraft(exp, _FakeModel(), utils.get_logger(), _NearestGrid([10.]),
                                         {'step_lo': [0], 'alpha': [0.], 'n_steps': 1})
    factor = {'A': 1.5, 'B': 1.0}  # A climbs at 35 m/s; B's descent is not inflated
    # GDASApp: the x1.5 is applied at read time, VarBC on or off -- and not
    # twice, neither in the error nor in VarBC's H = p^2 / error^2
    plain = run(_aircraft_exp(tmp_path, aircraft_variables=['temperature']))
    order = ['A' if rt == 433 else 'B' for rt in plain['meta']['report_type'][0][:2]]
    np.testing.assert_allclose(plain['error_t'][0].numpy(), [factor[t] for t in order], rtol=1e-6)  # 1 K above 800 hPa
    exp = _bias_exp(tmp_path)
    traj = run(exp)
    assert exp['_aircraft_bias_state'] == {}
    np.testing.assert_allclose(traj['error_t'][0].numpy(), plain['error_t'][0].numpy(), rtol=1e-6)
    window = traj['bias_t']['window']
    for i, t in enumerate(order):
        np.testing.assert_allclose(window['hessian'][window['tails'].index(t), 0], 1. / factor[t] ** 2, rtol=1e-6)
    decoded = {'t': torch.full((5, 1), 250.)}
    innov0 = utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0)['t'][0]
    np.testing.assert_allclose(innov0.numpy(), 253.15 - 250., atol=1e-4)  # float32
    # new tails: prior variance = the largest variance (10) for every predictor,
    # held in the optimizer's scaled units (x rate_scale^2k)
    np.testing.assert_allclose(traj['bias_t']['window']['prior_variance'], 10.)
    np.testing.assert_allclose(traj['bias_t']['prior_variance'][0].numpy(), [10., 1e3, 1e5], rtol=1e-6)

    exp = _bias_exp(tmp_path)
    entry = {'coef': [0.5, 0.02, 0.001], 'analysis_variance': [0.01, 1e-4, 1e-6], 'n_obs': 50, 'n_updates': 1}
    exp['_aircraft_bias_state'] = {'A': dict(entry), 'B': dict(entry)}
    traj = run(exp)
    expected_bias = {'A': 0.5 + 0.02 * 35. + 0.001 * 35. ** 2, 'B': 0.5 + 0.02 * -40. + 0.001 * 40. ** 2}
    innov = utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0)['t'][0]
    order = [traj['meta']['bias_tail'][0][i] for i in range(2)]
    np.testing.assert_allclose(innov.numpy(), [3.15 - expected_bias[t] for t in order], atol=1e-4)
    # carried tails (50 > 20 obs last time): V = 1.1 A + 1e-6
    np.testing.assert_allclose(traj['bias_t']['window']['prior_variance'][0],
                               [1.1 * 0.01 + 1e-6, 1.1 * 1e-4 + 1e-6, 1.1 * 1e-6 + 1e-6])
    # the bias is differentiable in beta: d innovation / d beta = -predictors
    beta = traj['bias_t']['beta'].clone().requires_grad_(True)
    traj['bias_t']['beta'] = beta
    utils._compute_aircraft_observation_diagnostics_at_time(None, decoded, traj, None, 0)['t'][0].sum().backward()
    pred = traj['bias_t']['predictors'][0].numpy()
    idx = traj['bias_t']['tail_idx'][0].numpy()
    expected = np.zeros_like(beta.detach().numpy())
    for i in range(2):
        expected[idx[i]] -= pred[i]
    np.testing.assert_allclose(beta.grad.numpy(), expected, rtol=1e-6)
