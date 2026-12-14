"""backends/aifs/training_zarr.py: reading ERA5 from an AIFS checkpoint's
own training join (exp.aifs_ic_source: training_zarr). Tiny zarrs with the
training layout (data: dates x variables x ensemble x points) are written at
test time, with values that encode (member, variable, date, point), so every
read is checked against a known number."""

import datetime

import numpy as np
import pytest

zarr = pytest.importorskip('zarr')

from backends.aifs.training_zarr import (  # noqa: E402
    ConcatTrainingZarr, TrainingZarr, TrainingZarrIC, ZarrForcings, dataset_spec, join_spec, open_training_zarr,
)

N_POINTS = 5
LAT = np.linspace(-60., 60., N_POINTS)
LON = np.linspace(0., 300., N_POINTS)
T0 = datetime.datetime(2015, 1, 1, 0)
SIX_H = datetime.timedelta(hours=6)


def value(member, var_index, date_index):
    """Field value at every point: member*1000 + variable*100 + date + point/10 (float32, as the training zarrs)."""
    return (member * 1000. + var_index * 100. + date_index + np.arange(N_POINTS) / 10.).astype(np.float32)


def write_zarr(path, variables, member, start=T0, n_dates=8, lat=LAT):
    root = zarr.open_group(str(path), mode='w')
    data = np.stack([np.stack([value(member, v, d) for v in range(len(variables))])
                     for d in range(n_dates)])[:, :, None, :]                     # (dates, vars, 1, points)
    root.create_dataset('data', data=data, chunks=(1, len(variables), 1, N_POINTS))
    root.create_dataset('dates', data=np.array([np.datetime64(start + i * SIX_H, 's') for i in range(n_dates)]))
    root.create_dataset('latitudes', data=lat)
    root.create_dataset('longitudes', data=LON)
    root.attrs['variables'] = list(variables)
    return str(path)


@pytest.fixture
def join(tmp_path):
    """Three members as in T1: a selected surface zarr, a selected level zarr starting
    one day later, and an unselected zarr that repeats 'q_850' (last member wins)."""
    a = write_zarr(tmp_path / 'sfc.zarr', ['2t', 'msl', 'cvh', 'junk'], member=1)
    b = write_zarr(tmp_path / 'lev.zarr', ['t_850', 'q_850', 'unused'], member=2, start=T0 - 4 * SIX_H, n_dates=12)
    c = write_zarr(tmp_path / 'stl.zarr', ['stl1', 'q_850'], member=3)
    return [(a, ('2t', 'msl', 'cvh')), (b, ('t_850', 'q_850')), (c, None)]


# --- the join recorded in the checkpoint ----------------------------------------

def test_join_spec_multi_dataset_layout():
    config = {'dataloader': {'training': {'datasets': {'data': {'dataset_config': {'dataset': {'join': [
        {'dataset': '/a/sfc.zarr', 'select': ['2t', 'msl'], 'start': '1979-01-01', 'end': '2023-12-31'},
        '/c/stl.zarr',
    ]}}}}}}}
    assert join_spec(config) == [('/a/sfc.zarr', ('2t', 'msl')), ('/c/stl.zarr', None)]


def test_join_spec_single_dataset_layout_and_unsupported_options():
    assert join_spec({'dataloader': {'training': {'dataset': '/a/x.zarr'}}}) == [('/a/x.zarr', None)]
    with pytest.raises(NotImplementedError):
        join_spec({'dataloader': {'training': {'dataset': {'join': [{'dataset': '/a', 'frequency': '12h'}]}}}})


def test_join_spec_ignores_empty_options_and_rejects_set_ones():
    """Real checkpoints carry `drop: []` on the join (anemoi-training writes it);
    an option that would change the data (join- or member-level) is rejected."""
    def cfg(dataset):
        return {'dataloader': {'training': {'datasets': {'data': {'dataset_config': {'dataset': dataset}}}}}}
    members = [{'dataset': '/a/sfc.zarr', 'drop': []}, '/b/pl.zarr']
    assert join_spec(cfg({'join': members, 'drop': [], 'start': None, 'end': None})) == \
        [('/a/sfc.zarr', None), ('/b/pl.zarr', None)]
    for bad in ({'drop': ['2t']}, {'rescale': {'sp': [0.01, 0]}}):
        with pytest.raises(NotImplementedError):
            join_spec(cfg({'join': ['/a/sfc.zarr'], **bad}))
        with pytest.raises(NotImplementedError):
            join_spec(cfg({'join': [{'dataset': '/a/sfc.zarr', **bad}]}))


# --- reading fields -------------------------------------------------------------

def test_fields_follow_select_dates_and_last_member_wins(join):
    tz = TrainingZarr(join)
    assert tz.variables == sorted(['2t', 'msl', 'cvh', 't_850', 'q_850', 'stl1'])     # no 'junk', no 'unused'
    f = tz.fields(T0 + 2 * SIX_H)
    np.testing.assert_array_equal(f['msl'], value(1, 1, 2))
    np.testing.assert_array_equal(f['t_850'], value(2, 0, 2 + 4))      # lev.zarr starts 24 h earlier
    np.testing.assert_array_equal(f['q_850'], value(3, 1, 2))          # from the last member
    assert f['msl'].dtype == np.float32
    with pytest.raises(ValueError, match='not a date'):
        tz.fields(T0 + 100 * SIX_H)
    with pytest.raises(ValueError, match='not a date'):
        tz.fields(T0 + datetime.timedelta(hours=3))


def test_timezone_aware_dates_are_read_as_utc(join):
    tz = TrainingZarr(join)
    aware = (T0 + SIX_H).replace(tzinfo=datetime.timezone.utc)
    np.testing.assert_array_equal(tz.fields(aware)['2t'], value(1, 0, 1))


def test_path_overrides_by_base_name(join, tmp_path):
    moved = write_zarr(tmp_path / 'elsewhere' / 'sfc.zarr', ['2t', 'msl', 'cvh'], member=7)
    spec = [('/old/place/sfc.zarr', ('2t', 'msl', 'cvh'))] + join[1:]
    tz = TrainingZarr(spec, path_overrides={'sfc.zarr': moved})
    np.testing.assert_array_equal(tz.fields(T0)['2t'], value(7, 0, 0))


def test_inconsistent_join_rejected(join, tmp_path):
    with pytest.raises(ValueError, match='not in the zarr'):
        TrainingZarr([(join[0][0], ('2t', 'missing'))])
    other_grid = write_zarr(tmp_path / 'grid.zarr', ['x'], member=4, lat=LAT[::-1])
    with pytest.raises(ValueError, match='grid differs'):
        TrainingZarr([join[0], (other_grid, None)])


# --- initial conditions and forcings ---------------------------------------------

def test_input_state_stacks_the_lagged_dates(join):
    tz = TrainingZarr(join)
    ic = TrainingZarrIC(tz, ['2t', 't_850', 'cvh'], [-SIX_H, datetime.timedelta(0)])
    state = ic.build_input_state(None, T0 + 3 * SIX_H)
    assert state['date'] == T0 + 3 * SIX_H and set(state['fields']) == {'2t', 't_850', 'cvh'}
    np.testing.assert_array_equal(state['fields']['t_850'], np.stack([value(2, 0, 6), value(2, 0, 7)]))
    np.testing.assert_array_equal(state['latitudes'], LAT)
    assert set(ic.read_single_date_fields(None, T0)) == set(tz.variables)
    with pytest.raises(ValueError, match='missing'):
        TrainingZarrIC(tz, ['2t', 'sp'], [datetime.timedelta(0)])


def test_forcings_provider_matches_coupled_forcings_layout(join):
    tz = TrainingZarr(join)
    provider = ZarrForcings(tz, ['cvh', 'stl1'], mask=[4, 9])
    arr = provider.load_forcings_array([T0 + SIX_H, T0 + 2 * SIX_H], None)
    assert arr.shape == (2, 2, N_POINTS) and arr.dtype == np.float32      # (variables, dates, points)
    np.testing.assert_array_equal(arr[0, 1], value(1, 2, 2))
    np.testing.assert_array_equal(arr[1, 0], value(3, 0, 1))
    assert provider.mask == [4, 9] and provider.kinds == {'retrieved': True}


# --- a concat of joins in time -----------------------------------------------------

def test_dataset_spec_concat_and_single():
    seg1 = {'join': [{'dataset': '/a/sfc.zarr', 'select': ['2t'], 'start': '1979', 'end': '2023'}, '/c/stl.zarr'],
            'drop': []}
    seg2 = {'join': [{'dataset': '/a/sfc-2024.zarr', 'select': ['2t']}, '/c/stl-2024.zarr']}
    config = {'dataloader': {'training': {'dataset': {'concat': [seg1, seg2]}}}}
    assert dataset_spec(config) == [[('/a/sfc.zarr', ('2t',)), ('/c/stl.zarr', None)],
                                    [('/a/sfc-2024.zarr', ('2t',)), ('/c/stl-2024.zarr', None)]]
    with pytest.raises(NotImplementedError, match='dataset_spec'):
        join_spec(config)
    with pytest.raises(NotImplementedError, match='concat options'):
        dataset_spec({'dataloader': {'training': {'dataset': {'concat': [seg1], 'frequency': '12h'}}}})
    assert dataset_spec({'dataloader': {'training': {'dataset': '/a/x.zarr'}}}) == [[('/a/x.zarr', None)]]


@pytest.fixture
def concat(tmp_path):
    """Two segments, each a join of a selected zarr and an unselected one; the second starts
    right after the first (8 dates each)."""
    later = T0 + 8 * SIX_H
    a1 = write_zarr(tmp_path / 'sfc.zarr', ['2t', 'msl', 'junk'], member=1)
    b1 = write_zarr(tmp_path / 'stl.zarr', ['stl1'], member=2)
    a2 = write_zarr(tmp_path / 'sfc-ext.zarr', ['msl', '2t'], member=5, start=later)   # other order, no 'junk'
    b2 = write_zarr(tmp_path / 'stl-ext.zarr', ['stl1'], member=6, start=later)
    return [[(a1, ('2t', 'msl')), (b1, None)], [(a2, ('2t', 'msl')), (b2, None)]]


def test_concat_reads_each_date_from_its_segment(concat):
    tz = open_training_zarr(concat)
    assert isinstance(tz, ConcatTrainingZarr) and tz.variables == ['2t', 'msl', 'stl1']
    np.testing.assert_array_equal(tz.fields(T0 + 7 * SIX_H)['msl'], value(1, 1, 7))
    np.testing.assert_array_equal(tz.fields(T0 + 8 * SIX_H)['msl'], value(5, 0, 0))
    np.testing.assert_array_equal(tz.fields(T0 + 9 * SIX_H)['stl1'], value(6, 0, 1))
    ic = TrainingZarrIC(tz, ['2t'], [-SIX_H, datetime.timedelta(0)])          # lagged state across the seam
    state = ic.build_input_state(None, T0 + 8 * SIX_H)
    np.testing.assert_array_equal(state['fields']['2t'], np.stack([value(1, 0, 7), value(5, 1, 0)]))
    with pytest.raises(ValueError, match='any segment'):
        tz.fields(T0 + 16 * SIX_H)


def test_concat_single_segment_is_a_plain_join(join):
    assert isinstance(open_training_zarr([join]), TrainingZarr)


def test_concat_segments_must_match(concat, tmp_path):
    extra = write_zarr(tmp_path / 'more.zarr', ['tco3'], member=8, start=T0 + 8 * SIX_H)
    with pytest.raises(ValueError, match='different variables'):
        open_training_zarr([concat[0], concat[1] + [(extra, None)]])
