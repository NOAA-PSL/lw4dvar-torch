"""Surface and cloud screens (radiance_screen.py): each rule on written-out cases, and that `hx_at_time` applies them
once, from the background."""

import pytest
import torch

import long_window_4dvar_utils as utils
import radiance_obs
import radiance_screen as rs
from rad_problem import RadProblem

S = rs.SURFACE_DEFAULTS


def test_background_surface():
    def ok(scene, lsm, siconc):
        return bool(rs.background_surface_ok(torch.tensor([scene]), torch.tensor([lsm]), torch.tensor([siconc]), S, 0.01))
    nan = float('nan')
    sea, land, coast = [0.0] * 4, [1.0] * 4, [0.0, 0.0, 0.0, 1.0]
    none, ice, edge = [0.0] * 4, [0.95] * 4, [0.0, 0.0, 0.0, 0.3]
    for scene in (0, 4):
        assert ok(scene, sea, none) and not ok(scene, sea, edge) and not ok(scene, sea, ice) and not ok(scene, coast, none)
    assert ok(1, land, [nan] * 4) and not ok(1, coast, none) and not ok(1, sea, ice)
    assert ok(3, sea, ice) and not ok(3, sea, edge) and not ok(3, sea, none) and not ok(3, coast, ice)
    assert ok(2, land, none) and ok(2, sea, ice) and not ok(2, sea, edge) and not ok(2, coast, ice)


def test_obs_surface():
    nan = float('nan')
    # scene, lat, Tb 23.8, Tb 50.3, 23.8 GHz departure, over sea, expected
    cases = [(0, 60, 160.0, 220.0, 1.0, True, True), (0, 60, 230.0, 240.0, 60.0, True, False),
             (4, -60, 172.0, 224.0, 12.0, True, False), (0, 10, 200.0, 250.0, 12.0, True, True),
             (3, -65, 235.0, 240.0, 0.0, True, True), (3, -60, 157.0, 222.0, 0.0, True, False),
             (2, -65, 157.0, 222.0, 0.0, True, False), (2, 65, 157.0, 222.0, 0.0, False, True),
             (1, 50, 157.0, 222.0, 0.0, False, True), (0, 60, nan, nan, nan, True, True), (3, 80, nan, 240.0, nan, True, True)]
    y = torch.full((len(cases), 5), 250.0)
    d = torch.zeros(len(cases), 5)
    for i, c in enumerate(cases):
        y[i, 0], y[i, 2], d[i, 0] = c[2], c[3], c[4]
    got = rs.obs_surface_ok(torch.tensor([c[0] for c in cases]), torch.tensor([float(c[1]) for c in cases]), y, d,
                            torch.tensor([c[5] for c in cases]), S)
    assert got.tolist() == [c[6] for c in cases]


def test_cloudy_channels():
    height = torch.tensor([100., 200., 300., 400., 500., 600., 700., 800., 900., 1000., 850., 250.])
    test_idx = torch.arange(10)                      # channels 10 and 11 are in another band
    r = torch.zeros(5, 12)
    r[1, 6:10] = torch.tensor([-1.0, -3.0, -8.0, -20.0])   # a cloud seen from 700 hPa down
    r[2, 2] = -20.0                                  # one bad channel high up, nothing below: not cloud
    r[3, 9] = 6.0                                    # warm surface error: the lowest channels go too
    r[4, :10] = float('nan')
    c = rs.cloudy_channels(r, height, test_idx, threshold=0.7, width=2)
    assert not c[0].any() and not c[2].any() and not c[4].any()
    assert c[1].tolist() == [False] * 7 + [True] * 3 + [True, False]
    assert c[3].tolist() == [False] * 9 + [True, False, False]
    assert rs.cloudy_channels(torch.full((1, 12), -5.0), height, test_idx, 0.7, 2).all()   # overcast


def test_channel_table_matches_the_iasi_decoder():
    import json
    info = json.load(open(rs._IASI))
    assert len(info['height']) == 175 and len(set(info['test_channels'])) == len(info['test_channels'])
    h = [info['height'][c - 1] for c in info['test_channels']]
    assert h == sorted(h)


@pytest.mark.parametrize('block, match', [({'nope': 1}, 'unknown keys')])
def test_bad_settings(block, match):
    with pytest.raises(ValueError, match=match):
        rs.settings(block, S, 'x')
    assert rs.settings(False, S, 'x') is None and rs.settings(True, S, 'x') == S
    assert rs.settings({'ice_omb_max': 5}, S, 'x') == {**S, 'ice_omb_max': 5.0}


def test_applied_once_from_the_background(tmp_path):
    p = RadProblem(tmp_path)
    t = p.traj
    assert t['surface_check'] is None and t['cloud_check'] is None      # off by default
    real = radiance_obs.hx_at_time
    ice = {'value': 0.0}

    def with_ice(model, decoded, *a, **k):
        return real(model, {**decoded, 'siconc': torch.full_like(decoded['lsm'], ice['value'])}, *a, **k)

    def run():
        with torch.no_grad():
            return utils.compute_ps_observation_hx(p.model, p.state, p.verif_ic, p.psobs_traj, p.exp, p.grid_interp,
                                                   p.interp_specs, rad_trajs=p.rad_trajs)[-1][0]['screened'].astype(bool)
    before = run()
    ocean = ((t['scene'] == 0) | (t['scene'] == 4)).numpy()
    t.update(surface_check=dict(S), cloud_check=None, screen_ok=torch.ones_like(t['y'], dtype=torch.bool),
             screen_set=[False] * len(t['y']), screen_counts={})
    radiance_obs.hx_at_time = with_ice
    try:
        after = run()
        assert (after[ocean] == before[ocean]).all()     # no ice in the background: ocean obs stay
        ice['value'] = 1.0
        assert (run() == after).all()                    # a later state does not change the screen
        t['screen_set'] = [False] * len(t['y'])
        assert not run()[ocean].any()
    finally:
        radiance_obs.hx_at_time = real
