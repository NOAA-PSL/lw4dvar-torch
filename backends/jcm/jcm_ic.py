"""ERA5 inputs for the jax-gcm backend (jcm_model.py), read straight from the
O96 training-style zarrs (no login-node prefetch).

`ERA5Reader(levels_path, surface_path, lats, lons, a, b, orography)`:
- `initial_state(date)`: u, v, T, q, geopotential on the model's hybrid layer
  mid-points and ps, from the 37 pressure levels. ps is moved hydrostatically
  from ERA5's orography to the model's, then every 3-D field is interpolated
  in ln p to the layer pressures of the ADJUSTED ps.
- `surface(date)`: sea surface temperature (ERA5 skin temperature over sea,
  spread to land and coastal points from the three nearest sea points, not
  below freezing) and sea-ice cover.
- `pressure_level(date, name, level)`: one field for verification.
All fields are float32 (lev, lon, lat) / (lon, lat), latitudes south to north.

A file `ic_YYYY-MM-DDTHH.nc` in `ic_dir` (u, v, t, q, z, ps on the model
layers, same order), e.g. one made from ERA5 model levels, replaces the
pressure-level interpolation for that date.
"""

import datetime
import os

import numpy as np
import xarray as xr
import zarr
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

GRAV, RD, RV, LAPSE = 9.80665, 287.05, 461.5, 0.0065
T_FREEZE_SEA = 271.35
STATE_KEYS = ("u", "v", "t", "q", "z", "ps")


def _xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def interp_lnp(field, p_source, p_target):
    """(nsource, ...) on 1-D pressures `p_source` (increasing) -> (ntarget, ...)
    at `p_target` (ntarget, ...), linear in ln p, held constant outside."""
    ls, lt = np.log(p_source), np.log(p_target)
    i = np.clip(np.searchsorted(ls, lt) - 1, 0, ls.size - 2)
    lo, hi = np.take_along_axis(field, i, 0), np.take_along_axis(field, i + 1, 0)
    w = np.clip((lt - ls[i]) / (ls[i + 1] - ls[i]), 0, 1)
    return lo + w * (hi - lo)


def adjust_ps(ps, t, q, p, z_source, z_target):
    """ps moved hydrostatically from orography `z_source` to `z_target` (m):
    layer-mean virtual temperature from T at the source ps and 6.5 K/km."""
    tv = interp_lnp(t * (1 + (RV / RD - 1) * q), p, ps[None])[0] + 0.5 * LAPSE * (z_source - z_target)
    return ps * np.exp(-GRAV * (z_target - z_source) / (RD * tv))


class ERA5Reader:
    def __init__(self, levels_path, surface_path, lats, lons, a_centers, b_centers, orography, ic_dir=None):
        self.levels, self.surface_store = zarr.open(levels_path, mode="r"), zarr.open(surface_path, mode="r")
        self.lats, self.lons = np.asarray(lats, "f8"), np.asarray(lons, "f8")
        self.a, self.b = np.asarray(a_centers, "f8"), np.asarray(b_centers, "f8")
        self.orography = np.asarray(orography, "f8")     # (lon, lat), m
        self.ic_dir = ic_dir
        self.shape = (self.lons.size, self.lats.size)
        self._names = {id(s): list(s.attrs["variables"]) for s in (self.levels, self.surface_store)}
        self._dates = {id(s): np.asarray(s["dates"][:]).astype("datetime64[s]")
                       for s in (self.levels, self.surface_store)}
        la, lo = np.asarray(self.levels["latitudes"][:]), np.asarray(self.levels["longitudes"][:]) % 360
        # the longitudes wrap: repeat the points near 0 / 360 on the other side
        east, west = np.where(lo < 15)[0], np.where(lo > 345)[0]
        points = np.concatenate([np.c_[lo, la], np.c_[lo[east] + 360, la[east]], np.c_[lo[west] - 360, la[west]]])
        self._source = np.concatenate([np.arange(la.size), east, west])
        self._triangles = Delaunay(points)
        LO, LA = np.meshgrid(self.lons, np.clip(self.lats, la.min(), la.max()), indexing="ij")
        self._targets = np.c_[LO.ravel(), LA.ravel()]
        # the surface store's points in the levels store's order
        sla, slo = np.asarray(self.surface_store["latitudes"][:]), np.asarray(self.surface_store["longitudes"][:])
        self._reorder = cKDTree(_xyz(sla, slo)).query(_xyz(la, lo))[1]
        self._sea = self._fields(self._dates[id(self.surface_store)][0], ["lsm"])["lsm"] < 0.5
        d, self._sea_index = cKDTree(_xyz(la[self._sea], lo[self._sea])).query(
            _xyz(LA.ravel(), LO.ravel()), k=3)
        w = 1.0 / np.maximum(d, 1e-9)
        self._sea_weight = w / w.sum(1, keepdims=True)

    def _fields(self, date, names) -> dict:
        """{name: (points,)} at `date`, each from the store that has it, in the
        levels store's point order."""
        out, date = {}, np.datetime64(date, "s")
        for store in (self.levels, self.surface_store):
            index = self._names[id(store)]
            here = [n for n in names if n in index and n not in out]
            if not here:
                continue
            k = np.where(self._dates[id(store)] == date)[0]
            if k.size == 0:
                raise ValueError(f"no ERA5 data at {date} in {store.store}")
            x = np.asarray(store["data"][int(k[0]), :, 0, :])
            points = slice(None) if store is self.levels else self._reorder
            out.update({n: x[index.index(n)][points].astype("f8") for n in here})
        missing = [n for n in names if n not in out]
        if missing:
            raise ValueError(f"{missing} not in the ERA5 stores")
        return out

    def _to_grid(self, fields):
        """(k, points) -> (k, lon, lat), linear on the source triangulation."""
        out = LinearNDInterpolator(self._triangles, np.asarray(fields).T[self._source])(self._targets)
        if not np.isfinite(out).all():
            raise ValueError("ERA5 field with missing values, or a model point outside its grid")
        return out.T.reshape(-1, *self.shape)

    def pressure_level(self, date, name, level) -> np.ndarray:
        key = f"{name}_{int(level)}"
        return self._to_grid(self._fields(date, [key])[key][None])[0].astype("f4")

    def surface(self, date) -> dict:
        x = self._fields(date, ["skt", "siconc"])
        spread = lambda f: (np.nan_to_num(f)[self._sea][self._sea_index] * self._sea_weight).sum(1).reshape(self.shape)
        return {"sst": np.maximum(spread(x["skt"]), T_FREEZE_SEA).astype("f4"),
                "sic": np.clip(spread(x["siconc"]), 0, 1).astype("f4")}

    def initial_state(self, date) -> dict:
        if self.ic_dir:
            path = os.path.join(self.ic_dir, f"ic_{np.datetime64(date, 'h')}.nc")
            if os.path.exists(path):
                with xr.open_dataset(path) as ds:
                    if not (np.allclose(ds.lat, self.lats, atol=1e-3) if "lat" in ds.coords else True):
                        raise ValueError(f"{path}: latitudes differ from the model's")
                    return {k: ds[k].values.astype("f4") for k in STATE_KEYS}
        names = self._names[id(self.levels)]
        levels = np.array(sorted(int(n[2:]) for n in names if n.startswith("t_") and n[2:].isdigit()))
        p, n = levels * 100.0, levels.size
        wanted = [f"{k}_{lev}" for k in "tquvz" for lev in levels]
        x = self._fields(date, wanted + ["sp", "z"])
        f = self._to_grid(np.stack([x[k] for k in wanted + ["sp", "z"]]))
        t, q, u, v, z = (f[i * n:(i + 1) * n] for i in range(5))
        ps = adjust_ps(f[-2], t, q, p, f[-1] / GRAV, self.orography)
        target = self.a[:, None, None] + self.b[:, None, None] * ps
        out = {k: interp_lnp(y, p, target).astype("f4")
               for k, y in dict(u=u, v=v, t=t, q=np.maximum(q, 0), z=z).items()}
        out["ps"] = ps.astype("f4")
        return out


def np_datetime(date: datetime.datetime) -> np.datetime64:
    if date.tzinfo is not None:
        date = date.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return np.datetime64(date, "s")
