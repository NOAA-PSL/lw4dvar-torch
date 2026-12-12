"""Hydrostatic rebuild of geopotential on pressure levels, and surface pressure from it (exp.z_rebuild;
long_window_4dvar_utils.rebuild_hydrostatic_state, docs/integrate_multiple_backends.md "Hydrostatic hand-off").

Why: in long cycling, T1's z drifts away from its own T (north of 65N the z500 error is +14..+25 m while T implies
+2..+3 m, and z zig-zags level to level), and its sp drifts to ~30 hPa rms of grid-scale noise. No observation
constrains either directly. The ps obs (ps_operator logpinterp) see only the low-level z; radiances and raobs see T, q.
At each hand-off we therefore make z a diagnostic of T, q (anchored at the lowest level above the orography, which
the ps obs constrain) and sp the logpinterp surface pressure of that z.

  rebuild_z : phi(p) = phi(p_a) + Rd * integral of Tv d(-ln p) from p_a, with p_a the lowest level whose z is above
              the orography (chosen by z, not by the unreliable sp) and Tv = T (1 + 0.608 q) as a monotone cubic
              (PCHIP) in ln p, integrated exactly. Levels below the anchor (below ground) keep their own values (below='keep', default).
              Optional top_hpa (default 100 in z_rebuild): above it keep the model's own thicknesses. Optional static correction: subtract the mean residual of this method on ERA5 per level and latitude
              band (tools/zrebuild/fit_zrebuild_correction.py; data/zrebuild/), mostly the tropical tropopause layer (100-70 hPa) that the 37
              levels under-resolve.
  sp_from_z : ln p linear in geopotential between the two levels bracketing the orography, linearly extrapolated
              below the bottom level: the logpinterp ps-obs operator applied at every grid point.

Offline (feature/lwatms a37tmp/strat_drift): method error on ERA5 0.8 / 1.3 / 3.0 m at 500 / 250 / 100 hPa before correction;
sp from rebuilt z 0.23 hPa vs ERA5 sp; on the H2iR background in Dec 2015 sp rms 30.7 -> 2.4 hPa.
Arrays are (n_lev, n_points) with levels in any order; plev in hPa; geopotential in m2 s-2; sp in Pa.
"""
import json

import numpy as np
from scipy.interpolate import PchipInterpolator

RD = 287.05
GRAV = 9.80665


def _order(plev):
    plev = np.asarray(plev, dtype=np.float64)
    o = np.argsort(-plev)                       # highest pressure (lowest altitude) first
    return o, plev[o]


def rebuild_z(t, q, phi, orog, plev, correction=None, lat=None, top_hpa=None, below='keep'):
    """Hydrostatic geopotential (n_lev, n) in the input level order. q may be None (dry). With top_hpa, levels above
    it keep the input's own thicknesses, shifted to join the rebuilt z at top_hpa (above ~70 hPa the 37 levels resolve
    T too coarsely: method rms 10-40 m, more than the model's own z error there)."""
    o, p = _order(plev)
    T = np.asarray(t, np.float64)[o]; PHI = np.asarray(phi, np.float64)[o]
    Q = np.zeros_like(T) if q is None else np.asarray(q, np.float64)[o]
    x = -np.log(p * 100.)                       # increasing upward
    tv = T * (1.0 + 0.608 * Q)
    anti = PchipInterpolator(x, tv, axis=0).antiderivative()
    cum = RD * (anti(x) - anti(x[0]))           # phi(l) - phi(0) per column
    n = T.shape[1]; cols = np.arange(n)
    ka = np.argmax(PHI > np.asarray(orog, np.float64)[None], 0)   # lowest level above the orography (0 if none)
    out = PHI[ka, cols][None] + cum - cum[ka, cols][None]
    if correction is not None:
        out = out - GRAV * correction.dz(p, lat)
    if below == 'keep':
        # below-ground levels keep the input's own values: T1 learned ERA5's below-ground extrapolation, and a
        # hydrostatic rewrite there shocked the model over high terrain (forecast test 2026-12-05: z850 > 1500 m
        # rms 37 -> 86 m, first-step sp tendency 1.4x ERA5's, also when rebuilding ERA5 itself)
        bg = np.arange(len(p))[:, None] < ka[None]
        out = np.where(bg, PHI, out)
    if top_hpa is not None:
        it = int(np.argmin(np.abs(p - float(top_hpa))))
        up = np.arange(len(p)) > it
        out[up] = PHI[up] + (out[it] - PHI[it])[None]
    res = np.empty_like(out); res[o] = out
    return res


def sp_from_z(phi, orog, plev):
    """Surface pressure (Pa): logpinterp at every point."""
    o, p = _order(plev)
    PHI = np.asarray(phi, np.float64)[o]; lnp = np.log(p * 100.)
    orog = np.asarray(orog, np.float64); cols = np.arange(PHI.shape[1])
    k = np.clip(np.argmax(PHI > orog[None], 0), 1, len(p) - 1)
    lo, hi = k - 1, k
    f = (orog - PHI[lo, cols]) / (PHI[hi, cols] - PHI[lo, cols])
    return np.exp(lnp[lo] + f * (lnp[hi] - lnp[lo]))


class ZCorrection:
    """Static per-level x latitude-band residual (m) of rebuild_z on ERA5, to subtract. JSON:
    {"meta": {...}, "levels": [hPa...], "lat_edges": [-90, ..., 90], "dz_m": [[per band] per level]}"""

    def __init__(self, path):
        tab = json.load(open(path))
        self.meta = tab.get('meta', {})
        self.levels = np.asarray(tab['levels'], np.float64)
        self.edges = np.asarray(tab['lat_edges'], np.float64)
        self.dz_m = np.asarray(tab['dz_m'], np.float64)          # (n_level, n_band)

    def dz(self, plev_sorted, lat):
        bi = np.clip(np.searchsorted(self.edges, np.asarray(lat), side='right') - 1, 0, len(self.edges) - 2)
        rows = [int(np.argmin(np.abs(self.levels - pl))) for pl in plev_sorted]
        return self.dz_m[rows][:, bi]                             # (n_lev, n)
