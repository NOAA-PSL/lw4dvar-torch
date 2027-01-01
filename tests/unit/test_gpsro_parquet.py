"""src/gpsro_parquet.py and get_gpsro + the GPSRO forward operator's QC, on
a synthetic gpsro_parquet archive: the GDASApp read-time checks (pccf, qfro,
domain checks), slot assignment, monitored satellites, NBAM errors, and the
background-dependent RONBAM check, RONBAMErrInflate and frozen QC on a
model atmosphere whose own bending angles are the observations."""

from datetime import datetime, timezone

import numpy as np
import pytest
import torch

import gpsro_operator as op
import gpsro_parquet
import long_window_4dvar_utils as utils

pa = pytest.importorskip('pyarrow')
pq = pytest.importorskip('pyarrow.parquet')

CURVATURE, GEOID = 6.37e6, 20.


def profile(pid, sat, minute, heights_km, pccf=90, qfro=0, lon=10., canonical_extra=True):
    rows = []
    for k, h in enumerate(heights_km):
        rows.append(dict(profile_id=pid, minute=minute, satellite_id=sat, latitude_deg_north=30.,
                         longitude_deg_east=lon, impact_parameter_m=CURVATURE + GEOID + 1000. * h,
                         bending_angle_rad=0.02 * np.exp(-h / 7.), profile_percent_confidence=pccf,
                         quality_flags_ro=qfro, earth_local_radius_curvature_m=CURVATURE,
                         geoid_undulation_m=GEOID, is_canonical_neutral_bending_angle=True))
    if canonical_extra:   # a non-canonical (e.g. L1) row is never read
        rows.append({**rows[0], 'bending_angle_rad': 1., 'is_canonical_neutral_bending_angle': False})
    return rows


def write_cycle(root, cycle, rows):
    day = root / f'year={cycle:%Y}' / f'month={cycle:%m}' / f'day={cycle:%d}'
    day.mkdir(parents=True, exist_ok=True)
    base = np.datetime64(cycle.replace(tzinfo=None), 'ns')
    cols = {name: [r[name] for r in rows] for name in rows[0] if name != 'minute'}
    times = [base + np.timedelta64(int(r['minute']), 'm') for r in rows]
    table = pa.table({
        'profile_id': pa.array(cols['profile_id'], pa.string()),
        'observation_time': pa.array(np.asarray(times, dtype='datetime64[ns]'), pa.timestamp('ns', tz='UTC')),
        'satellite_id': pa.array(cols['satellite_id'], pa.int32()),
        'latitude_deg_north': pa.array(cols['latitude_deg_north'], pa.float64()),
        'longitude_deg_east': pa.array(cols['longitude_deg_east'], pa.float64()),
        'impact_parameter_m': pa.array(cols['impact_parameter_m'], pa.float64()),
        'bending_angle_rad': pa.array(cols['bending_angle_rad'], pa.float64()),
        'profile_percent_confidence': pa.array(cols['profile_percent_confidence'], pa.int16()),
        'quality_flags_ro': pa.array(cols['quality_flags_ro'], pa.uint32()),
        'earth_local_radius_curvature_m': pa.array(cols['earth_local_radius_curvature_m'], pa.float64()),
        'geoid_undulation_m': pa.array(cols['geoid_undulation_m'], pa.float64()),
        'is_canonical_neutral_bending_angle': pa.array(cols['is_canonical_neutral_bending_angle'], pa.bool_()),
    })
    pq.write_table(table, day / f'gdas.{cycle:%Y%m%d}.t{cycle:%H}z.gpsro.parquet')


T0 = datetime(2025, 12, 1, 0, tzinfo=timezone.utc)


def _archive(tmp_path):
    rows = (profile('P1', 750, 20, [10., 20., 30.])
            + profile('P2', 750, 10, [10., 20.], pccf=0)            # pccf 0: rejected
            + profile('P3', 3, 40, [10., 20.], qfro=1024)           # qfro bit 6: rejected
            + profile('P4', 3, 50, [5., 10.], qfro=256)             # MetOp below 8 km rejected
            + profile('P5', 267, 5, [40., 50., 20., 20.])            # > 45 km rejected; repeated 20 km
            + profile('P6', 768, 15, [10., 20.], pccf=0)             # monitored (no pccf check: not listed)
            + profile('P7', 999, 15, [10.])                          # not a configured satellite
            + profile('P8', 750, 120, [10.]))                        # 02 UTC: outside both slots
    write_cycle(tmp_path, T0, rows)


def test_read_time_qc_slots_and_errors(tmp_path):
    _archive(tmp_path)
    data = gpsro_parquet.load_gpsro_parquet(tmp_path, ['2025-12-01T00', '2025-12-01T01'], 0.5,
                                            logger=utils.get_logger())
    assert [len(a) for a in data['lat']] == [6, 1]
    assert data['profile_id'][0].tolist() == ['P1'] * 3 + ['P5'] + ['P6'] * 2
    assert data['record'][0].tolist() == [0, 0, 0, 1, 2, 2]
    np.testing.assert_allclose(data['impact_height'][0], [10000., 20000., 30000., 40000., 10000., 20000.])
    assert data['monitor'][0].tolist() == [False] * 4 + [True] * 2
    assert data['profile_id'][1].tolist() == ['P4'] and float(data['impact_height'][1][0]) == 10000.
    expected = gpsro_parquet.nbam_error_rad(data['impact_height'][0] + GEOID, 30., data['satellite_id'][0])
    np.testing.assert_allclose(data['error'][0], expected, rtol=1e-6)
    counts = data['counts']
    assert counts['pccf'] == 2 and counts['qfro'] == 2 and counts['duplicate_impact'] == 2
    assert counts['impact_height_range'] == 2    # P4 5 km, P5 50 km
    np.testing.assert_allclose(data['time_offset_hours'][1], [50. / 60. - 1.], rtol=1e-6)


def test_missing_cycle_files(tmp_path):
    _archive(tmp_path)
    # 2025-11-30 18z (the -3 h halo) is missing: a warning, not an error
    gpsro_parquet.load_gpsro_parquet(tmp_path, ['2025-12-01T00'], 0.5, logger=utils.get_logger())
    with pytest.raises(FileNotFoundError):
        gpsro_parquet.load_gpsro_parquet(tmp_path, ['2025-12-03T00'], 0.5)


def test_thinning_is_optional(tmp_path):
    write_cycle(tmp_path, T0, profile('P1', 750, 0, [10., 10.3, 10.6, 11.1, 11.5]))
    full = gpsro_parquet.load_gpsro_parquet(tmp_path, ['2025-12-01T00'], 0.5)
    thinned = gpsro_parquet.load_gpsro_parquet(tmp_path, ['2025-12-01T00'], 0.5, thinning_km=1.)
    assert full['lat'][0].size == 5
    np.testing.assert_allclose(thinned['impact_height'][0], [10000., 11100.])


# ---------------------------------------------------------------------------
# get_gpsro + the forward operator
# ---------------------------------------------------------------------------

LEVELS = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 700, 850, 925, 1000.])
Q_LEVELS = LEVELS[LEVELS >= 100.]


class _FakeModel:
    device = torch.device('cpu')

    def pressure_levels(self, base):
        # surface-first for t (as AIFS), top-first for z: get_gpsro must reorder
        return {'t': LEVELS[::-1], 'z': LEVELS, 'q': Q_LEVELS[::-1]}[base].copy()


class _NearestGrid:
    def __init__(self, lons):
        self.lons = np.asarray(lons, dtype=np.float64)

    def weights(self, lon, lat, k=4, device=None):
        nearest = np.argmin(np.abs(np.asarray(lon, dtype=np.float64)[:, None] - self.lons), axis=1)
        idx = np.repeat(nearest[:, None], k, axis=1)
        wts = np.zeros((len(nearest), k))
        wts[:, 0] = 1.
        return torch.as_tensor(idx), torch.as_tensor(wts, dtype=torch.float32)


def _atmosphere(n_points=2):
    """t/q/z (model level order of _FakeModel) and sp on `n_points` columns:
    a lapse-rate troposphere, isothermal-ish stratosphere, z hydrostatic."""
    p = LEVELS[::-1]                                   # 1000 .. 1 hPa
    t = np.clip(288. - 6.5 * 7.3 * np.log(1000. / p), 216.6, None) + np.where(p < 50., 2.5 * np.log(50. / p), 0.)
    q_full = 0.01 * (p / 1000.) ** 3
    tv = t * (1. + utils.FV * q_full)
    z = np.concatenate([[110. * utils.GRAV], 110. * utils.GRAV + np.cumsum(
        utils.RD * 0.5 * (tv[1:] + tv[:-1]) * np.log(p[:-1] / p[1:]))])
    offsets = np.arange(n_points)[None, :]
    t_field = torch.as_tensor(t[:, None] + offsets, dtype=torch.float64)
    z_levels_first = z[::-1]                                # z is top-first in _FakeModel
    z_field = torch.as_tensor(z_levels_first[:, None] + 0. * offsets, dtype=torch.float64)
    q_field = torch.as_tensor(q_full[p >= 100.][:, None] + 0. * offsets, dtype=torch.float64)
    sp = torch.full((n_points,), 101300., dtype=torch.float64)
    return {'t': t_field, 'q': q_field, 'z': z_field, 'sp': sp}


def _gpsro_exp(tmp_path, **extra):
    exp = {'gpsro_enabled': True, 'gpsro_path': str(tmp_path), 'dt_obs': 1, 'date': '2025-12-01T00',
           'model_backend': 'aifs', **extra}
    utils._validate_gpsro_config(exp, 'aifs')
    return exp


def _traj(tmp_path, **extra):
    # impact heights include the ~2 km refractive offset n r - r near the surface: 5.0-5.4 km is
    # between the 700 and 500 hPa levels (one layer), 0.3 km below the lowest level
    heights = [0.3, 5., 5.2, 5.4, 8., 15., 15.2, 25., 40., 52.]
    write_cycle(tmp_path, T0, profile('A', 750, 0, heights, lon=10.) + profile('B', 3, 10, heights[4:], lon=20.)
                + profile('M', 768, 5, [10., 20.], lon=20.))
    traj = utils.get_gpsro(_gpsro_exp(tmp_path, **extra), _FakeModel(), utils.get_logger(), _NearestGrid([10., 20.]),
                           {'step_lo': torch.tensor([0]), 'alpha': torch.tensor([0.]), 'n_steps': 1})
    # the model's own bending angles become the observations
    out = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0)
    traj['values'] = torch.where(torch.isfinite(out['model_equivalent']), out['model_equivalent'],
                                 traj['values'].to(torch.float64)).to(torch.float32)
    return traj


def test_get_gpsro_reorders_levels_and_pads(tmp_path):
    traj = _traj(tmp_path)
    assert traj['pressure_hpa'].tolist() == LEVELS[::-1].tolist()
    assert traj['q_present'].tolist() == [True] * Q_LEVELS.size + [False] * (LEVELS.size - Q_LEVELS.size)
    assert int(traj['n_valid'][0]) == 10 + 5 + 2     # A all; B (MetOp) without 8 km; M
    assert traj['valid'][0].sum() == traj['n_valid'][0]


def test_operator_qc_on_its_own_bending_angles(tmp_path):
    traj = _traj(tmp_path)
    out = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0)
    valid = traj['valid'][0]
    height = traj['impact_height'][0]
    qc = out['qc_flag']
    # 0.3 km is below the 3rd model level above the surface
    low = valid & (height < 1000.)
    assert ((qc[low] & gpsro_parquet.QC_BELOW_MODEL_LEVELS) != 0).all()
    # 52 km: 4 km above a ~48 km top, inside the 10 km extrapolation; everything else simulated passes
    simulated = valid & ~low
    assert out['used'][simulated].all(), qc[simulated].tolist()
    assert not out['assimilated'][traj['monitor'][0]].any()
    np.testing.assert_allclose(out['innovation'][simulated].numpy(), 0., atol=1e-9)
    # RONBAMErrInflate: sqrt(number of assimilated obs in the same profile and layer)
    layer, record = out['layer'], traj['record'][0]
    for i in torch.nonzero(out['assimilated']).flatten().tolist():
        same = out['assimilated'] & (record == record[i]) & (layer == layer[i])
        assert float(out['inflation'][i]) == pytest.approx(float(same.sum()) ** 0.5)
    assert float(out['inflation'].max()) == pytest.approx(3. ** 0.5)     # 5.0/5.2/5.4 km share a layer
    np.testing.assert_allclose(out['effective_error'].numpy(), (traj['error'][0] * out['inflation']).numpy())


def test_ronbam_rejects_a_large_relative_departure_and_frozen_qc_keeps_it(tmp_path):
    traj = _traj(tmp_path)
    i = int(torch.nonzero(traj['valid'][0] & (traj['impact_height'][0] > 14000.)
                          & (traj['impact_height'][0] < 16000.)).flatten()[0])
    background = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0)
    traj['values'][0, i] *= 1.10            # 10 % > the ~5 % COSMIC-2 cutoff at 15 km
    out = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0)
    assert not out['used'][i] and (int(out['qc_flag'][i]) & gpsro_parquet.QC_BACKGROUND_CHECK)
    # its layer partner is no longer inflated by it
    partner = int(torch.nonzero(out['assimilated'] & (out['layer'] == out['layer'][i])
                                & (traj['record'][0] == traj['record'][0][i])).flatten()[0])
    assert float(out['inflation'][partner]) == pytest.approx(1.)
    # frozen at the earlier background decision: still used, with the background's inflation
    traj['bg_used'] = background['used'][None]
    traj['bg_inflation'] = background['inflation'][None]
    frozen = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0, frozen_qc=True)
    assert frozen['used'][i] and float(frozen['inflation'][partner]) == pytest.approx(2. ** 0.5)


@pytest.mark.parametrize('frozen_qc', [False, True])
def test_error_scale_changes_only_the_weight(tmp_path, frozen_qc):
    traj = _traj(tmp_path)
    traj['values'] = traj['values'] * 1.01
    background = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0)
    traj['bg_used'], traj['bg_inflation'] = background['used'][None], background['inflation'][None]

    def run(scale):
        return utils._compute_gpsro_observation_diagnostics_at_time(
            None, _atmosphere(), {**traj, 'error_scale': scale}, 0, frozen_qc=frozen_qc)

    one, two = run(1.), run(2.)
    assert traj['error_scale'] == 1.                     # the default, and exactly no scaling
    assert torch.equal(one['effective_error'][one['used']],
                       (traj['error'][0] * one['inflation'].to(traj['error'].dtype))[one['used']])
    assert torch.equal(two['effective_error'][one['used']], 2. * one['effective_error'][one['used']])
    for key in ('innovation', 'used', 'assimilated', 'qc_flag', 'inflation'):
        assert torch.equal(one[key], two[key]), key
    assert one['assimilated'].any()


@pytest.mark.parametrize('scale', [0, -1., True, 'x', float('nan'), None])
def test_error_scale_must_be_positive(scale):
    with pytest.raises(ValueError, match='error_scale'):
        utils._validate_gpsro_config({'gpsro_error_scale': scale}, 'aifs')


def test_checkpointed_gradient_matches(tmp_path):
    traj = _traj(tmp_path)
    traj['values'] = traj['values'] * 1.01

    def grads(use_checkpoint):
        decoded = {k: v.clone().requires_grad_(k != 'sp') for k, v in _atmosphere().items()}
        out = utils._compute_gpsro_observation_diagnostics_at_time(None, decoded, traj, 0,
                                                                   use_checkpoint=use_checkpoint)
        a = out['assimilated']
        J = ((torch.where(a, out['innovation'], 0.) / torch.where(a, out['effective_error'], 1.)) ** 2).sum()
        J.backward()
        return J.item(), [decoded[k].grad.clone() for k in ('t', 'q', 'z')]

    j0, g0 = grads(False)
    j1, g1 = grads(True)
    assert j0 == pytest.approx(j1) and j0 > 0
    for a, b in zip(g0, g1):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b)
    assert g0[0].abs().sum() > 0 and g0[2].abs().sum() > 0


def test_config_defaults_and_errors(tmp_path):
    exp = {'observations': {'psobs': {'path': 'x'}, 'gpsro': {'enabled': True, 'path': str(tmp_path)}}}
    utils._resolve_observations_config(exp)
    utils._validate_gpsro_config(exp, 'aifs')
    assert exp['gpsro_monitor_satellites'] == (768,) and 750 in exp['gpsro_satellites']
    assert exp['gpsro_frozen_qc'] is False and exp['gpsro_checkpoint'] is True
    assert exp['gpsro_impact_height_range_km'] == (0., 55.0001)
    assert exp['gpsro_satellite_height_limits_km'][267] == (None, 45.0001)
    with pytest.raises(ValueError, match='unknown keys'):
        utils._resolve_observations_config({'observations': {'psobs': {'path': 'x'},
                                                             'gpsro': {'enabled': True, 'path': 'p', 'oops': 1}}})
    with pytest.raises(ValueError, match='both satellites and monitor_satellites'):
        utils._validate_gpsro_config({'gpsro_satellites': [750], 'gpsro_monitor_satellites': [750]}, 'aifs')
    with pytest.raises(ValueError, match='model_backend'):
        utils._validate_gpsro_config({}, 'graphcast')
    exp = {'gpsro_impact_height_range_km': [8, 55], 'gpsro_monitor_satellites': None}
    utils._validate_gpsro_config(exp, 'aifs')
    assert exp['gpsro_impact_height_range_km'] == (8., 55.) and exp['gpsro_monitor_satellites'] == ()
    assert op.DEFAULT_REFRACTIVITY_CONSTANTS == exp['gpsro_refractivity_constants'] == 'rueger2002'


def test_null_settings_mean_the_defaults():
    # as configs/config.yml.template documents; monitor_satellites: null is an explicit "none"
    keys = ('satellites', 'pccf_satellites', 'qfro_satellites', 'satellite_height_limits_km')
    default, null = {}, {f'gpsro_{key}': None for key in keys}
    utils._validate_gpsro_config(default, 'aifs')
    utils._validate_gpsro_config(null, 'aifs')
    for key in keys:
        assert null[f'gpsro_{key}'] == default[f'gpsro_{key}'] and null[f'gpsro_{key}'], key
    # empty values still switch a check off
    off = {'gpsro_pccf_satellites': [], 'gpsro_qfro_satellites': [], 'gpsro_satellite_height_limits_km': {}}
    utils._validate_gpsro_config(off, 'aifs')
    assert off['gpsro_pccf_satellites'] == () and off['gpsro_qfro_satellites'] == ()
    assert off['gpsro_satellite_height_limits_km'] == {}


@pytest.mark.parametrize('name', ['t', 'q', 'z'])
def test_a_non_finite_column_is_flagged_not_fatal(tmp_path, name):
    traj = _traj(tmp_path)
    reference = utils._compute_gpsro_observation_diagnostics_at_time(None, _atmosphere(), traj, 0)
    decoded = _atmosphere()
    decoded[name][3, 0] = float('nan')     # one level of column 0 (profile A)
    decoded = {k: v.requires_grad_(k != 'sp') for k, v in decoded.items()}
    out = utils._compute_gpsro_observation_diagnostics_at_time(None, decoded, traj, 0)
    valid, on_a = traj['valid'][0], traj['record'][0] == 0
    invalid = (out['qc_flag'] & gpsro_parquet.QC_COLUMN_INVALID) != 0
    assert invalid[valid & on_a].all() and not invalid[valid & ~on_a].any()
    assert not out['used'][on_a].any()
    # the other profiles are unchanged, and the cost gradient stays finite
    torch.testing.assert_close(out['model_equivalent'][valid & ~on_a], reference['model_equivalent'][valid & ~on_a])
    assert torch.equal(out['used'][~on_a], reference['used'][~on_a])
    (out['innovation'] ** 2).sum().backward()
    for key in ('t', 'q', 'z'):
        assert torch.isfinite(decoded[key].grad).all(), key


def test_a_duct_flags_only_the_rays_below_it(tmp_path):
    traj = _traj(tmp_path)
    atmosphere = _atmosphere()
    # a strong moisture step between 925 and 850 hPa in column 0 (profile A): x decreases across it
    q = atmosphere['q'].clone()   # surface-first in _FakeModel
    q[0, 0] = 0.03                # 1000 hPa
    q[1, 0] = 0.03                # 925 hPa
    q[2, 0] = 0.0                 # 850 hPa
    atmosphere['q'] = q
    out = utils._compute_gpsro_observation_diagnostics_at_time(None, atmosphere, traj, 0)
    valid, on_a = traj['valid'][0], traj['record'][0] == 0
    flagged = (out['qc_flag'] & gpsro_parquet.QC_BELOW_DUCT) != 0
    assert flagged[valid & on_a].any() and not flagged[valid & ~on_a].any()
    assert not ((out['qc_flag'] & gpsro_parquet.QC_COLUMN_INVALID) != 0).any()
    high = valid & on_a & (traj['impact_height'][0] > 8000.)
    assert torch.isfinite(out['model_equivalent'][high]).all()
