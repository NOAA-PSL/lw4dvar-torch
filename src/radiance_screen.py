"""Surface and cloud screens for radiances, from the background and the obs.

They exist for obs files made without a GSI run (radianced
`scripts/build_nnja_obs.py`), whose surface labels come from an ice analysis
that can disagree with the real ice, and whose IASI is not cloud-screened.
Both are decided at a slot's first evaluation in a window (the background)
and then held fixed, so the analysis cannot change its own obs.

`surface_check` (ATMS, AMSU-A, IASI). An ob is used only if everything that
knows its surface agrees:
  - the background: all 4 interpolation neighbours have the label's surface
    (ocean: siconc <= `siconc_max`, next to the lsm check that is always on;
    land: lsm >= 1 - `edge_max`; ice: siconc >= 1 - `edge_max`). On the
    1-degree grid this also drops obs within about a grid length of a
    coast or an ice edge;
  - the obs: over ocean poleward of `lat_min`, the 23.8 GHz departure is
    below `ice_omb_max` (K). Ice is up to 100 K warmer than water there.
    Obs labelled ice must have Grody's ice index
    2.85 + 0.020 Tb(23.8) - 0.028 Tb(50.3) >= `ice_index_min`.
    Only the background tests apply where the channel is missing (IASI,
    MetOp-B AMSU-A).

`cloud_check` (IASI), after McNally and Watts (2003): channels sorted by how
low they see, departures in units of sigma_o averaged over `width`
neighbours. Cloud makes them grow towards the surface, so from the lowest
channel up, every channel is cloudy until the average falls below
`threshold`; channels that see lower than that one, in any band, are not
used.
"""

import json
import os

import torch

SURFACE_DEFAULTS = {'siconc_max': 0.05, 'edge_max': 0.2, 'ice_omb_max': 8.0, 'ice_index_min': 0.15, 'lat_min': 45.0}
CLOUD_DEFAULTS = {'threshold': 0.75, 'width': 5}
OCEAN, LAND, SNOW, SEAICE = (0, 4), 1, 2, 3
_IASI = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'iasi_cloud_channels.json')


def settings(value, defaults, name):
    """None if off, else the defaults updated by the config block (True: the defaults)."""
    if not value:
        return None
    block = {} if value is True else dict(value)
    unknown = set(block) - set(defaults)
    if unknown:
        raise ValueError(f"{name} has unknown keys {sorted(unknown)}; known {sorted(defaults)}")
    return {**defaults, **{k: type(defaults[k])(v) for k, v in block.items()}}


def setup(traj, cfg, model, logger):
    sensor = traj['sensor']
    s = settings(cfg('surface_check'), SURFACE_DEFAULTS, f'observations.{sensor}.surface_check')
    c = settings(cfg('cloud_check'), CLOUD_DEFAULTS, f'observations.{sensor}.cloud_check')
    if c and sensor != 'iasi':
        raise ValueError(f"observations.{sensor}.cloud_check is for iasi")
    if s and not model.is_known_variable('siconc'):
        raise ValueError(f"observations.{sensor}.surface_check needs siconc, which this checkpoint does not have")
    traj['surface_check'], traj['cloud_check'] = s, c
    if not (s or c):
        return
    if c:
        with open(_IASI) as fh:
            info = json.load(fh)
        device = traj['y'].device
        traj['cloud_height'] = torch.as_tensor(info['height'], dtype=torch.float32, device=device)
        # channels the decoder predicts, highest first
        ok = set(traj['tb_ok_idx'])
        traj['cloud_test_idx'] = torch.as_tensor([k - 1 for k in info['test_channels'] if k - 1 in ok], device=device)
    traj['screen_ok'] = torch.ones_like(traj['y'], dtype=torch.bool)
    traj['screen_set'] = [False] * traj['y'].shape[0]
    traj['screen_counts'] = {}
    logger.info(f"{sensor} screens: surface_check {s}, cloud_check {c}")


def background_surface_ok(scene, lsm, siconc, s, lsm_max):
    """(n,) bool from the background's (n, 4) lsm and siconc at each ob's neighbours."""
    lo, hi = lambda a: a.min(dim=-1).values, lambda a: a.max(dim=-1).values
    siconc = torch.nan_to_num(siconc, nan=0.0)   # NaN over land
    land = lo(lsm) >= 1.0 - s['edge_max']
    ice = (hi(lsm) <= lsm_max) & (lo(siconc) >= 1.0 - s['edge_max'])
    water = (hi(lsm) <= lsm_max) & (hi(siconc) <= s['siconc_max'])
    ocean = (scene == 0) | (scene == 4)
    # snow: on land, or on sea ice (obs files that count sea ice as snow)
    return torch.where(ocean, water, torch.where(scene == LAND, land, torch.where(scene == SEAICE, ice, land | ice)))


def obs_surface_ok(scene, lat, y, innovation, over_sea, s):
    """(n,) bool from the 23.8 and 50.3 GHz channels (1 and 3); True where they are missing."""
    ocean = (scene == 0) | (scene == 4)
    water = ~(innovation[:, 0] > s['ice_omb_max']) | (lat.abs() < s['lat_min'])
    index = 2.85 + 0.020 * y[:, 0] - 0.028 * y[:, 2]
    ice = ~(index < s['ice_index_min'])
    iced = (scene == SEAICE) | ((scene == SNOW) & over_sea)
    return torch.where(ocean, water, torch.where(iced, ice, torch.ones_like(water)))


def cloudy_channels(r, height, test_idx, threshold, width):
    """(n, nch) bool: channels that see cloud. `r` (n, nch): departures / sigma_o; `test_idx`: channels, highest
    first. Missing channels count as 0."""
    t = torch.nan_to_num(r[:, test_idx], nan=0.0)
    c = torch.cumsum(torch.nn.functional.pad(t, (width, 0)), dim=1)
    mean = (c[:, width:] - c[:, :-width]) / width           # trailing mean: this channel and those just above
    hit = mean.abs() > threshold
    run = torch.cumprod(hit.flip(1).to(torch.int64), dim=1).sum(1)   # cloudy channels in a row, from the lowest
    n = len(test_idx)
    top = height[test_idx][(n - run).clamp(max=n - 1)]
    top = torch.where(run > 0, top, torch.full_like(top, float('inf')))
    return height[None, :] >= top[:, None]


@torch.no_grad()
def screen(traj, oind, decoded, idx, innovation, sigma):
    """(capacity, nch) bool, set at the slot's first evaluation."""
    if not traj['screen_set'][oind]:
        ok = torch.ones_like(traj['screen_ok'][oind])
        scene, valid = traj['scene'][oind].long(), traj['valid'][oind]
        s, c = traj['surface_check'], traj['cloud_check']
        if s:
            lsm = decoded['lsm'][idx]
            bg = background_surface_ok(scene, lsm, decoded['siconc'][idx], s, traj['lsm_max'])
            ob = torch.ones_like(bg)
            if traj['sensor'] in ('atms', 'amsua'):
                over_sea = lsm.max(dim=-1).values <= traj['lsm_max']
                ob = obs_surface_ok(scene, traj['lat'][oind], traj['y'][oind], innovation, over_sea, s)
            ok &= (bg & ob)[:, None]
            traj['screen_counts'][oind] = {'surface_background': int((valid & ~bg).sum()),
                                           'surface_obs': int((valid & bg & ~ob).sum())}
        if c:
            cloudy = cloudy_channels(innovation / sigma, traj['cloud_height'].to(innovation.dtype),
                                     traj['cloud_test_idx'], c['threshold'], c['width'])
            ocean = (scene == 0) | (scene == 4)
            ok &= ~cloudy & ocean[:, None]    # the test is made for open sea, where the surface is known
        traj['screen_ok'][oind] = ok
        traj['screen_set'][oind] = True
    return traj['screen_ok'][oind]
