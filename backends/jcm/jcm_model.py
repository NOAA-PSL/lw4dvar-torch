"""
jax-gcm (jcm: dinosaur dynamics + ECHAM physics, T63L47, emulated radiation)
behind the torch 4D-Var solver, via backends/jax_bridge.py.

Same forecast_model.LatentForecastModel contract as the other backends; the
closest relative is backends/ngcm/ngcm_model.py. What is specific to jcm:

- Time step 12 min. One solver step (`timestep`, `step_hours`, default 6) is a
  `lax.scan` over 5 model steps per hour, each under `jax.checkpoint`, and one
  bridge crossing. The bridge itself recomputes it in backward, so a window
  costs one packed state per solver step plus one model step's residuals.
  `step_hours` 1 is for `jc_z_weight`, which penalizes the first solver step.
- The physics carries memory between steps (TKE, radiation held between
  calls, soil, ...). Everything a later step can read is part of the PACKED
  state, so states can be masked, pickled and rebuilt from the tensor alone.
  Of jcm's 0.6 GiB carry (276 leaves), 29 leaves (45 MiB, CARRY_KEYS) are
  read back; the rest are diagnostics, given to each step as zeros. CARRY_KEYS is
  checked by `smoke_test_jcm.py carry`, which derives it from the step's own
  jaxpr: rerun it after changing the jcm version or configuration.
- THE ADJOINT IGNORES CLOUDS. The gradient with respect to the four
  prognostic cloud tracers (CLOUD_TRACERS) is set to zero at every step
  (`stop_gradient` on their value entering the step; the forward model is
  unchanged). Without it the reverse-mode gradient through the 2-moment
  microphysics grows without bound within ~6 h; with it, it matches central
  differences to ~2 % over 6 h and ~7 % over 24 h (docs/integrate_jax_backend.md).
  Clouds are therefore not a control variable: they follow the forecast.
- IT ALSO IGNORES THE HUMIDITY INPUT OF THE RADIATION EMULATOR
  (`_ignore_radiation_humidity`; temperature and cloud inputs keep their
  derivatives). That derivative makes the humidity gradient grow at every
  radiation call, > 100-fold in a day in single dry columns, and ruins a
  5-day gradient. Without radiation in the adjoint at all, the gradient
  stays bounded but is wrong after 24 h.
  `radiation_h2o_hold` replaces this cut: the derivative is kept, and the
  emulator's h2o ** 0.25 input is constant in it below that mixing ratio
  (jcm's own 1e-12 is too low, jax-gcm issue 1300).
- Needs a jcm with the bounded physics derivatives (jax-gcm `dev`,
  f67b2c16); release 3.1.0's gradient blows up. slurm/run_jcm.sh sets the path.

Packed torch state, channels-first `(1, C, 192, 96)` (longitude, latitude
south to north): modal vorticity, divergence, temperature (47 each) and
ln ps (1), (127, 65) zero-padded; nodal specific_humidity (47); then the
cloud tracers (4 x 47); then the physics carry. Units are SI
(vorticity and divergence in s^-1, temperature in K, humidity in kg/kg).

Latent: the first 3 * 47 + 1 + 47 channels, added at window start and divided
by the family's `state_scales` factor (the optimizer works on factor * state).
Default: the original NeuralGCM experiments' setup in SI units, as for ngcm:
vorticity and divergence 1 / (2 Omega) ~ 6857, humidity 1e5, the rest 1.

SST and sea ice are read from ERA5 every 6 h (00, 06, 12, 18 UTC) and held
in between. Other boundary conditions are the configuration's climatologies.
"""

import contextlib
import datetime
import sys

import numpy as np
import torch

import forecast_model
from backends import hybrid_levels
from backends import jax_bridge

import jax  # noqa: E402  (jcm-torch env only)
import jax.numpy as jnp  # noqa: E402

GRAV = hybrid_levels.GRAV
CONFIGURATION = "t63-echam-emulated-2m"
SURFACE_HOURS = 6   # interval of the ERA5 SST and sea ice

MODAL_KEYS = ("vorticity", "divergence", "temperature_variation")
LNPS_KEY = "log_surface_pressure"
HUMIDITY = "specific_humidity"
CLOUD_TRACERS = ("qc", "qi", "qnc", "qni")   # cloud water, cloud ice, droplet and crystal numbers
# control families (control_variables, state_scales) -> state keys.
CHANNEL_FAMILIES = {
    "vorticity": "vorticity",
    "divergence": "divergence",
    "air_temperature": "temperature_variation",
    "log_surface_pressure": LNPS_KEY,
    "hybrid_specific_humidity": HUMIDITY,
}
LAYER_FAMILIES = ("air_temperature", "hybrid_specific_humidity", "eastward_wind", "northward_wind")
DERIVED = ("z", "t", "q", "u", "v")
LOWEST_LEVEL_KEYS = ("t_lowest", "q_lowest", "p_lowest")
OMEGA = 7.292e-5  # s^-1
DEFAULT_STATE_SCALES = {"vorticity": 1.0 / (2.0 * OMEGA), "divergence": 1.0 / (2.0 * OMEGA),
                        "hybrid_specific_humidity": 1.0e5}

RADIATION_TERM = "nn_emulator_radiation"

# Physics-carry leaves (jax.tree_util.keystr) that a later step can read.
CARRY_KEYS = (
    "['_post_physics_state']['specific_humidity']",  # (47, 18432) float32
    "['_post_physics_state']['temperature']",  # (47, 18432) float32
    "['_post_physics_state']['tracers']['qc']",  # (47, 18432) float32
    "['_post_physics_state']['tracers']['qi']",  # (47, 18432) float32
    "['_post_physics_state']['tracers']['qnc']",  # (47, 18432) float32
    "['_post_physics_state']['tracers']['qni']",  # (47, 18432) float32
    "['_post_physics_state']['valid']",  # () float32
    "['_prev_step']['q_tendency']",  # (47, 18432) float32
    "['_prev_step']['specific_humidity']",  # (47, 18432) float32
    "['clouds'][<flat index 0>]",  # (47, 18432) float32
    "['convection'][<flat index 7>]",  # (18432,) int32
    "['radiation'][<flat index 3>]",  # (18432,) float32
    "['radiation'][<flat index 13>]",  # (47, 18432) float32
    "['radiation'][<flat index 19>]",  # (18432,) float32
    "['radiation'][<flat index 37>]",  # () int32
    "['radiation'][<flat index 42>]",  # (47, 18432) float32
    "['radiation'][<flat index 45>]",  # (18432,) float32
    "['slim_land'][<flat index 0>]",  # (10, 18432) float32
    "['slim_land'][<flat index 1>]",  # (10, 18432) float32
    "['slim_land'][<flat index 2>]",  # (18432,) float32
    "['slim_land'][<flat index 3>]",  # (18432,) float32
    "['surface'][<flat index 26>]",  # (18432,) float32
    "['surface'][<flat index 27>]",  # (18432,) float32
    "['surface'][<flat index 28>]",  # (18432,) float32
    "['vertical_diffusion'][<flat index 2>]",  # (18432, 3) float32
    "['vertical_diffusion'][<flat index 5>]",  # (47, 18432) float32
    "['vertical_diffusion'][<flat index 6>]",  # (47, 18432) float32
    "['vertical_diffusion'][<flat index 11>]",  # (18432,) float32
    "['vertical_diffusion'][<flat index 13>]",  # (18432, 3) float32
)


_SCAN = jax.lax.scan


def checkpoint_level_loops(enabled: bool = True) -> None:
    """From now on, in this process, checkpoint the body of every `lax.scan`
    that jcm's physics calls (its loops over the 47 levels), or stop doing so.

    The backward pass then stores each level's inputs instead of a few hundred
    intermediates, each written to its own stack by its own GPU kernel: about
    twice as fast and half the memory, same gradient to rounding
    (docs/integrate_jax_backend.md). jcm has no option for this.

    Not limited to the tracing of a step: jcm's convection has its own
    derivative rule (`custom_jvp`), which jax traces only when it
    differentiates, after the step function has returned."""
    def scan(f, *args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__", "").startswith("jcm.physics"):
            f = jax.checkpoint(f, prevent_cse=False)
        return _SCAN(f, *args, **kwargs)

    jax.lax.scan = scan if enabled else _SCAN


class JCMState:
    def __init__(self, state: torch.Tensor, date: datetime.datetime):
        self.state = state
        self.date = date

    def __copy__(self) -> "JCMState":
        return JCMState(self.state, self.date)


def step_index(date: datetime.datetime, dt_seconds: int) -> int:
    """Model step count since 2000-01-01, so that the physics' own step
    schedule (radiation every n-th step) is a function of the date."""
    if date.tzinfo is not None:
        date = date.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return int((date - datetime.datetime(2000, 1, 1)).total_seconds()) // dt_seconds


class JCMModel(forecast_model.LatentForecastModel):
    def __init__(
        self,
        era5_levels: str,
        era5_surface: str,
        ic_dir: "str | None" = None,
        device: str = "cuda",
        plevs=hybrid_levels.DEFAULT_PLEVS,
        state_scales: "dict[str, float] | None" = None,
        configuration: str = CONFIGURATION,
        step_hours: int = 6,
        radiation_h2o_hold: "float | None" = None,
        tendency_filter: "tuple[float, float] | None" = None,
        time_step_minutes: "float | None" = None,
        checkpoint_model_steps: bool = True,
        checkpoint_levels: bool = True,
        sponge_levels: "int | None" = None,
        sponge_timescale_h: "float | None" = None,
        top_relaxation: "dict | None" = None,
        increment_fade_hpa: "tuple[float, float] | None" = None,
        truncation: "int | None" = None,
        overrides: "dict | None" = None,
    ):
        import jcm
        from jcm import configurations
        from jcm.constants import p0
        from jcm.date import DateData, to_datetime

        import jcm_ic

        self._ic, self._DateData, self._to_datetime, self._p0 = jcm_ic, DateData, to_datetime, float(p0)
        self._device = torch.device(device)
        extra, overrides = dict(overrides or {}), {"run.start_time": "2000-01-01"}
        if time_step_minutes is not None:   # default: the configuration's 12 min
            overrides["run.time_step"] = time_step_minutes
        # jcm's upper sponge (damps zonal anomalies of u, v, T); default: the configuration's, top level only at 3 h
        if sponge_levels is not None:
            overrides["run.sponge.levels"] = int(sponge_levels)
        if sponge_timescale_h is not None:
            overrides["run.sponge.timescale_h"] = float(sponge_timescale_h)
        checkpoint_level_loops(checkpoint_levels)   # before anything traces the physics: jax keeps those traces
        overrides.update(extra)   # further jcm configuration keys, e.g. diffusion.scale, sl_off_centering
        with self._top_relaxation(top_relaxation):
            experiment = configurations.load(configuration, **overrides)
            model = experiment.model
            if truncation is not None:
                model = self._with_truncation(experiment.config, int(truncation))
        self._model = model
        if tendency_filter is not None:
            self._filter_tendency_derivative(model.dycore, *(float(x) for x in tendency_filter))
        if radiation_h2o_hold is None:
            self._ignore_radiation_humidity(model)
        else:
            self._hold_radiation_humidity(model, float(radiation_h2o_hold))
        horizontal, vertical = model.coords.horizontal, model.coords.vertical
        self._lat1d = np.rad2deg(np.asarray(horizontal.latitudes))
        self._lon1d = np.rad2deg(np.asarray(horizontal.longitudes))
        self._nlat, self._nlon = self._lat1d.size, self._lon1d.size
        self._lats, self._lons = np.repeat(self._lat1d, self._nlon), np.tile(self._lon1d, self._nlat)
        self._dt = int(round(float(model.dt_si.m)))
        if step_hours not in (1, 2, 3, 6):
            raise ValueError(f"step_hours must be 1, 2, 3 or 6, got {step_hours!r}")
        self._timestep = datetime.timedelta(hours=step_hours)
        if step_hours * 3600 % self._dt:
            raise ValueError(f"jcm time step {self._dt} s does not divide {step_hours} h")
        self._nsub = step_hours * 3600 // self._dt
        # False keeps the residuals of all _nsub model steps of a solver step at once,
        # about 17 GiB each; no measurable speedup
        self._checkpoint_model_steps = bool(checkpoint_model_steps)
        self._ckpt_id = f"jcm:{configuration}@{getattr(jcm, '__version__', '?')}"
        if self._dt != 720:
            self._ckpt_id += f":dt{self._dt}"
        if sponge_levels is not None or sponge_timescale_h is not None:
            self._ckpt_id += f":sponge{sponge_levels}x{sponge_timescale_h}h"
        if top_relaxation is not None:
            self._ckpt_id += ":top" + ",".join(f"{k}={v}" for k, v in sorted(top_relaxation.items()))
        if truncation is not None:
            self._ckpt_id += f":T{truncation}"
        if tendency_filter is not None:
            self._ckpt_id += f":tendency{tendency_filter[0]:g}e{tendency_filter[1]:g}"
        for k, v in sorted(extra.items()):
            self._ckpt_id += f":{k}={v}"
        # orography as the dycore sees it (truncated), m
        orography = np.asarray(horizontal.to_nodal(model.dycore._truncated_orography), "f8")
        self._phi_sfc = torch.as_tensor((GRAV * orography).T.reshape(-1).astype("f4"), device=self._device)
        a, b = np.asarray(vertical.a_boundaries, "f8"), np.asarray(vertical.b_boundaries, "f8")
        self._nlay = a.size - 1
        self._ak = torch.as_tensor(a.astype("f4"), device=self._device)   # Pa
        self._bk = torch.as_tensor(b.astype("f4"), device=self._device)
        self._plevs = np.asarray(plevs, dtype=np.float32)
        self._era5 = jcm_ic.ERA5Reader(era5_levels, era5_surface, self._lat1d, self._lon1d, vertical.a_centers,
                                       vertical.b_centers, orography, ic_dir)
        # SST and ice are replaced per call (constants of the bridged function)
        shape = jnp.zeros((self._nlon, self._nlat), jnp.float32)
        self._forcing = jax.tree.map(jnp.asarray,
                                     experiment.forcing.copy(sea_surface_temperature=shape, sice_am=shape))
        self._surface_cache = {}
        self._build_layout()

        scales = dict(DEFAULT_STATE_SCALES if state_scales is None else state_scales)
        unknown = set(scales) - set(CHANNEL_FAMILIES)
        if unknown:
            raise KeyError(f"state_scales families {sorted(unknown)} not in {list(CHANNEL_FAMILIES)}")
        inverse = np.ones(self._n_control, np.float32)
        for family, factor in scales.items():
            inverse[self._channels[CHANNEL_FAMILIES[family]]] = 1.0 / float(factor)
        if increment_fade_hpa is not None:
            fade = self._increment_fade(vertical, *(float(x) for x in increment_fade_hpa))
            for key, channels in self._channels.items():
                if channels[-1] < self._n_control and len(channels) == self._nlay:
                    inverse[channels] *= fade
        self._channel_scale = torch.as_tensor(inverse, device=self._device)[:, None, None]

        self._levels_by_base = {k: [(i, None) for i in range(self._nlay)] for k in LAYER_FAMILIES}
        for k in DERIVED:
            self._levels_by_base[k] = [(int(p), None) for p in self._plevs]
        self._single_by_base = {"sp": None, "z500": None, **{k: None for k in LOWEST_LEVEL_KEYS}}
        self._build_functions()

    @staticmethod
    def _with_truncation(config: dict, truncation: int):
        """The configuration's model with another spectral truncation on the SAME grid points (jcm ties the two).

        Only the dynamics changes: physics, its resolution-dependent parameters, terrain and forcing stay those of
        the configuration's grid. The hyperdiffusion is jcm's own rule for the new truncation."""
        import copy
        import dataclasses

        import jcm.dycore.dinosaur.dycore as dycore_module
        from jcm import runners
        from omegaconf import OmegaConf

        high = copy.deepcopy(config)
        high["grid"]["spectral_truncation"] = truncation
        diffusion = runners.build_diffusion(OmegaConf.create(high))
        dycore_class = dycore_module.DinosaurDycore

        def dycore(coords, **kwargs):
            grid = coords.horizontal
            if truncation > grid.longitude_nodes // 2 - 1:
                raise ValueError(f"truncation {truncation} needs more than {grid.longitude_nodes} longitudes")
            grid = dataclasses.replace(grid, longitude_wavenumbers=truncation + 1, total_wavenumbers=truncation + 2)
            kwargs["diffusion"] = diffusion
            return dycore_class(coords=dataclasses.replace(coords, horizontal=grid), **kwargs)

        dycore_module.DinosaurDycore = dycore
        try:
            return runners.build_model(OmegaConf.create(config))
        finally:
            dycore_module.DinosaurDycore = dycore_class

    @staticmethod
    @contextlib.contextmanager
    def _top_relaxation(settings: "dict | None"):
        """Models built inside get jcm's UpperTemperatureRelaxation after the sponge: the top `levels` temperatures
        relax to the US Standard Atmosphere in `temperature_h` hours at the top level (2.5 times longer per level
        down), and winds to rest in `wind_h` hours at the top (half strength at the 4th level, fading below).
        jcm's sponge damps zonal anomalies only, so nothing else limits the zonal-mean wind near the model top."""
        if settings is None:
            yield
            return
        unknown = set(settings) - {"levels", "temperature_h", "wind_h"}
        if unknown or not {"temperature_h", "wind_h"} <= set(settings):
            raise ValueError(f"top_relaxation needs temperature_h and wind_h, optionally levels; got {dict(settings)}")
        from jcm import runners
        from jcm.physics.dissipation.upper_temperature_relaxation import UpperTemperatureRelaxation

        add_sponge = runners.maybe_add_sponge

        def add_both(physics, cfg):
            vertical = runners.build_coords(cfg).vertical
            return add_sponge(physics, cfg) + UpperTemperatureRelaxation.from_ussa(
                np.asarray(vertical.a_boundaries), np.asarray(vertical.b_boundaries),
                n_levels=int(settings.get("levels", 8)), timescale_s=float(settings["temperature_h"]) * 3600.0,
                wind_timescale_s=float(settings["wind_h"]) * 3600.0)

        runners.maybe_add_sponge = add_both
        try:
            yield
        finally:
            runners.maybe_add_sponge = add_sponge

    @staticmethod
    def _increment_fade(vertical, full_hpa: float, zero_hpa: float) -> np.ndarray:
        """(nlay,) weight of the increment: 1 at and below `full_hpa`, 0 at and above `zero_hpa`, linear in
        log(pressure) between. No observation constrains the top layers, and the optimizer's normalized steps
        otherwise change them as much as the observed ones, every cycle."""
        if not 0.0 < zero_hpa < full_hpa:
            raise ValueError(f"increment_fade_hpa must be [full, zero] with full > zero > 0, got {[full_hpa, zero_hpa]}")
        p = (np.asarray(vertical.a_centers, "f8") + np.asarray(vertical.b_centers, "f8") * 101325.0) / 100.0
        return np.clip(np.log(p / zero_hpa) / np.log(full_hpa / zero_hpa), 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------

    @property
    def timestep(self) -> datetime.timedelta:
        return self._timestep

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def lats(self) -> np.ndarray:
        return self._lats

    @property
    def lons(self) -> np.ndarray:
        return self._lons

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        return (self._n_control, self._nlon, self._nlat)

    @property
    def surface_geopotential(self) -> torch.Tensor:
        """(n_points,) m^2/s^2, the model's truncated orography."""
        return self._phi_sfc

    @property
    def state_layout(self) -> str:
        return "channels_first"

    def resolve_columns(self, name: str) -> list[int]:
        if name in CHANNEL_FAMILIES:
            return list(self._channels[CHANNEL_FAMILIES[name]])
        raise KeyError(f"{name!r} is not a control family of the jcm state (one of {list(CHANNEL_FAMILIES)}; "
                       "clouds are not controllable, see backends/jcm/jcm_model.py)")

    def is_known_variable(self, name: str) -> bool:
        return (name in CHANNEL_FAMILIES or name in LAYER_FAMILIES or name in DERIVED
                or name in ("sp", "z500") or name in LOWEST_LEVEL_KEYS)

    def pressure_levels(self, base: str = "z") -> np.ndarray:
        if base not in DERIVED:
            raise KeyError(f"{base!r} is not a derived pressure-level family")
        return self._plevs.copy()

    def wrap_state(self, state: torch.Tensor, date: datetime.datetime) -> JCMState:
        return JCMState(state, date)

    def checkpoint_id(self) -> str:
        return self._ckpt_id

    def _prime_noise(self) -> None:
        """No-op: deterministic."""

    # the latent is (the leading part of) the state: the analysis is valid at window start
    increment_at_start = True

    def apply_increment(self, state: JCMState, latent_increment: torch.Tensor) -> JCMState:
        """Control channels + increment / their family's state_scales factor."""
        x = state.state[0]
        control = x[:self._n_control] + latent_increment * self._channel_scale
        return JCMState(torch.cat([control, x[self._n_control:]])[None], state.date)

    def latent_from_state_diff(self, diff: torch.Tensor) -> torch.Tensor:
        scale = self._channel_scale   # 0 where the increment is faded out: no latent can change those layers
        return torch.where(scale == 0, 0.0, diff[:self._n_control] / torch.where(scale == 0, 1.0, scale))

    # ------------------------------------------------------------------
    # JAX side: packing, bridged functions
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        """Where every state and carry leaf sits in the packed tensor."""
        state, carry = self._model.bootstrap_state(None)
        carry_leaves, self._carry_tree = jax.tree_util.tree_flatten_with_path(carry)
        order = (*MODAL_KEYS, LNPS_KEY, HUMIDITY, *CLOUD_TRACERS)
        if set(state.tracers) != {HUMIDITY, *CLOUD_TRACERS}:
            raise ValueError(f"unexpected jcm tracers {sorted(state.tracers)}")
        self._state_template = jax.tree.map(lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.asarray(x).dtype), state)
        self._shapes = {k: self._field(state, k).shape for k in order}
        self._channels, c = {}, 0
        for k in order:
            n = self._shapes[k][0]
            self._channels[k] = list(range(c, c + n))
            c += n
            if k == HUMIDITY:
                self._n_control = c

        # physics carry: any shape, flattened into whole (lon, lat) channels
        self._carry_leaves = [(jnp.shape(leaf), jnp.asarray(leaf).dtype) for _, leaf in carry_leaves]
        names = [jax.tree_util.keystr(path) for path, _ in carry_leaves]
        missing = set(CARRY_KEYS) - set(names)
        if missing:
            raise ValueError(f"jcm physics carry lacks {sorted(missing)}: another jcm version or configuration? "
                             "Update CARRY_KEYS (smoke_test_jcm.py carry)")
        size, self._carry_slots = self._nlon * self._nlat, []
        for k in CARRY_KEYS:
            i = names.index(k)
            shape, dtype = self._carry_leaves[i]
            if dtype not in (jnp.float32, jnp.int32, jnp.bool_):   # the integers are step counters and level indices
                raise ValueError(f"carry leaf {k} has dtype {dtype}: not packable as float32")
            n = -(-int(np.prod(shape, dtype=int)) // size)
            self._carry_slots.append((i, c, n))
            c += n
        self._n_channels = c

    @staticmethod
    def _field(state, key):
        return state.tracers[key] if key in state.tracers else getattr(state, key)

    def _pack(self, state, carry) -> jax.Array:
        parts = []
        for k in self._channels:
            x = self._field(state, k)
            if x.shape[1:] != (self._nlon, self._nlat):
                # a linear grid has one more total wavenumber than latitudes; dinosaur keeps that last one at zero
                x = x[:, :, :self._nlat]
                x = jnp.pad(x, ((0, 0), (0, self._nlon - x.shape[1]), (0, self._nlat - x.shape[2])))
            parts.append(x)
        leaves = jax.tree.leaves(carry)
        for i, _, n in self._carry_slots:
            x = jnp.asarray(leaves[i], jnp.float32).reshape(-1)
            parts.append(jnp.pad(x, (0, n * self._nlon * self._nlat - x.size)).reshape(n, self._nlon, self._nlat))
        return jnp.concatenate(parts, axis=0)

    def _unpack_state(self, packed: jax.Array):
        x = {k: packed[c[0]:c[-1] + 1, :self._shapes[k][1], :self._shapes[k][2]] for k, c in self._channels.items()}
        x = {k: jnp.pad(v, ((0, 0), (0, 0), (0, self._shapes[k][2] - v.shape[2]))) for k, v in x.items()}
        tracers = {k: x.pop(k) for k in (HUMIDITY, *CLOUD_TRACERS)}
        time = self._state_template.sim_time   # elapsed-time counter; every step is given its date instead
        return self._state_template.replace(
            **x, tracers=tracers, sim_time=None if time is None else jnp.zeros(time.shape, time.dtype))

    def _unpack_carry(self, packed: jax.Array):
        leaves = [jnp.zeros(shape, dtype) for shape, dtype in self._carry_leaves]   # diagnostics: never read
        for i, c, n in self._carry_slots:
            shape, dtype = self._carry_leaves[i]
            x = packed[c:c + n].reshape(-1)[:int(np.prod(shape, dtype=int))].reshape(shape)
            leaves[i] = x if dtype == jnp.float32 else jnp.round(x).astype(dtype)
        return jax.tree_util.tree_unflatten(self._carry_tree, leaves)

    @staticmethod
    def _filter_tendency_derivative(core, n0: float, power: float) -> None:
        """Backward pass only: the derivative of the physics' wind, temperature and ln(ps) tendencies times
        exp(-(n / n0)^power), n total wavenumber. Forward values and the (nodal) tracers are unchanged."""
        n = np.asarray(core.coords.horizontal.modal_axes[1])
        keep = jnp.asarray(np.exp(-(n / n0) ** power), jnp.float32)
        add = core._apply_physics_tendency

        def smooth(old, new):
            y = keep * new + (1 - keep) * old
            return y + jax.lax.stop_gradient(new - y)

        def add_tendency(state, tendency):
            new = add(state, tendency)
            return new.replace(**{k: smooth(getattr(state, k), getattr(new, k)) for k in (
                "vorticity", "divergence", "temperature_variation", "log_surface_pressure")})

        core._apply_physics_tendency = add_tendency

    @staticmethod
    def _ignore_clouds(state):
        """Zero adjoint with respect to the cloud tracers (values unchanged)."""
        return state.replace(tracers={k: jax.lax.stop_gradient(v) if k in CLOUD_TRACERS else v
                                      for k, v in state.tracers.items()})

    @staticmethod
    def _radiation_class(model):
        terms = [t for t in model.physics.terms if t.name == RADIATION_TERM]
        if len(terms) != 1:
            raise ValueError(f"expected one {RADIATION_TERM} physics term, found {len(terms)}: "
                             "the adjoint is only checked with emulated radiation")
        return type(terms[0])

    @classmethod
    def _hold_radiation_humidity(cls, model, hold: float) -> None:
        """Raise the mixing ratio below which the emulator's gas inputs are constant in the derivative
        (values unchanged). jcm uses one constant for h2o and o3; ozone is prescribed here."""
        from jcm.physics.radiation import nn_emulator

        if getattr(cls._radiation_class(model), "_lw4dvar_ignores_humidity", False):
            raise ValueError("this process already built a jcm model that ignores radiation's humidity input")
        if not nn_emulator.GAS_HOLD <= hold < 1e-6:
            raise ValueError(f"radiation_h2o_hold {hold} is not between jcm's {nn_emulator.GAS_HOLD} and 1e-6 "
                             "(stratospheric humidity is 2-4e-6)")
        nn_emulator.GAS_HOLD = hold

    @classmethod
    def _ignore_radiation_humidity(cls_, model) -> None:
        """Zero adjoint with respect to the emulated radiation's humidity input (values unchanged)."""
        cls = cls_._radiation_class(model)
        if getattr(cls, "_lw4dvar_ignores_humidity", False):   # the class is patched once per process
            return
        compute = cls._compute_full

        def compute_full(self, state, *args, **kwargs):
            state = state.copy(specific_humidity=jax.lax.stop_gradient(state.specific_humidity))
            return compute(self, state, *args, **kwargs)

        cls._compute_full = compute_full
        cls._lw4dvar_ignores_humidity = True

    def _build_functions(self) -> None:
        model = self._model

        def one_step(constants, packed, when):
            date, index = when
            forcing = constants["forcing"].copy(sea_surface_temperature=constants["sst"], sice_am=constants["sic"])
            state, carry = self._ignore_clouds(self._unpack_state(packed)), self._unpack_carry(packed)
            state, carry = model.step_function(forcing)(state, carry, self._DateData(date, index, float(self._dt)))
            return self._pack(state, carry)

        def advance(constants, packed):
            def step(x, when):
                return one_step(constants, x, when)

            if self._checkpoint_model_steps:
                step = jax.checkpoint(step)
            return jax.lax.scan(lambda x, when: (step(x, when), None), packed, constants["when"])[0]

        def decode(constants, packed):
            del constants
            p = model.dycore.to_physics_state(self._unpack_state(packed))
            return jnp.concatenate([p.temperature, p.specific_humidity, p.u_wind, p.v_wind,
                                    (p.normalized_surface_pressure * self._p0)[None]], axis=0)

        self._one_step = one_step
        self._pack_jit = jax.jit(self._pack)
        self._advance_fn = jax_bridge.torch_function(advance)
        self._decode_fn = jax_bridge.torch_function(decode)

    def _constants(self, date: datetime.datetime) -> dict:
        """Forcing and the clock of the `timestep` from `date` (fixed
        structure, so the jitted function never retraces)."""
        t0 = self._ic.np_datetime(date)
        since = t0 - t0.astype("datetime64[D]")
        analysis = t0 - since % np.timedelta64(SURFACE_HOURS, "h")   # the last 00, 06, 12 or 18 UTC
        if analysis not in self._surface_cache:
            if len(self._surface_cache) > 256:
                self._surface_cache.clear()
            self._surface_cache[analysis] = {k: jnp.asarray(v) for k, v in self._era5.surface(analysis).items()}
        clocks = [self._to_datetime(str(t0 + np.timedelta64(k * self._dt, "s"))) for k in range(self._nsub)]
        first = step_index(date, self._dt)
        when = (jax.tree.map(lambda *x: jnp.stack([jnp.asarray(v) for v in x]), *clocks),
                jnp.arange(first, first + self._nsub, dtype=jnp.int32))
        return {"forcing": self._forcing, "when": when, **self._surface_cache[analysis]}

    # ------------------------------------------------------------------
    # state construction / decoding
    # ------------------------------------------------------------------

    def read_inputs(self, date: datetime.datetime) -> dict:
        """ERA5 on the model's grid and layers at `date` (local files)."""
        return self._era5.initial_state(self._ic.np_datetime(date))

    def read_z500(self, date: datetime.datetime) -> torch.Tensor:
        """(n_points,) ERA5 500 hPa geopotential (m^2/s^2) on the model grid."""
        z = self._era5.pressure_level(self._ic.np_datetime(date), "z", 500)
        return torch.as_tensor(z.T.reshape(-1).copy(), device=self._device)

    def prepare_initial_state(self, input_state: dict, date: datetime.datetime) -> JCMState:
        """Clouds start at zero and the physics carry at jcm's cold start;
        both spin up within the background forecast (nhrs_back)."""
        from jcm.physics_interface import PhysicsState

        x = {k: jnp.asarray(v) for k, v in input_state.items()}
        state, carry = self._model.bootstrap_state(PhysicsState(
            u_wind=x["u"], v_wind=x["v"], temperature=x["t"], specific_humidity=x["q"], geopotential=x["z"],
            normalized_surface_pressure=x["ps"] / self._p0))
        return JCMState(jax_bridge.to_torch(self._pack_jit(state, carry)).to(self._device)[None], date)

    def prime_from_state(self, state: JCMState) -> JCMState:
        if tuple(state.state.shape) != (1, self._n_channels, self._nlon, self._nlat):
            raise ValueError(f"saved jcm state {tuple(state.state.shape)} does not match this model's layout "
                             f"{(1, self._n_channels, self._nlon, self._nlat)} (another jcm version?)")
        return state

    def decode_state(self, state: JCMState, time_index: int = -1,
                     only: "list[str] | None" = None) -> dict[str, torch.Tensor]:
        """Native layer families (nodal, (47, n_points) top -> bottom), derived
        pressure-level 'z'/'t'/'q'/'u'/'v' ((n_plevs, n_points), surface
        first), 'sp' (Pa), 'z500', the lowest-layer 't_lowest'/'q_lowest'/
        'p_lowest' (ps_operator 'ps_native') and the canonical aliases.
        `time_index` is ignored (one time level)."""
        raw = self._decode_fn(state.state[0], constants=None)
        flat = raw.transpose(1, 2).reshape(raw.shape[0], -1)   # latitude-major, like lats/lons
        n = self._nlay
        layer = {name: flat[i * n:(i + 1) * n] for i, name in enumerate(LAYER_FAMILIES)}
        ps = flat[-1]
        want = None if only is None else set(only)
        need = lambda *names: want is None or any(x in want for x in names)
        out = {k: v for k, v in layer.items() if need(k)}
        canonical = {"z": "geopotential", "t": "temperature", "q": "specific_humidity"}
        if need(*DERIVED, *canonical.values(), "z500"):
            plev = hybrid_levels.to_pressure_levels(
                ps, layer["air_temperature"], layer["hybrid_specific_humidity"], self._phi_sfc,
                self._ak, self._bk, self._plevs,
                others={"u": layer["eastward_wind"], "v": layer["northward_wind"]},
                want_z=need("z", "geopotential", "z500"))
            out.update(plev)
            for base, alias in canonical.items():
                if base in plev:
                    out[alias] = plev[base]
            if "z" in plev:
                out["z500"] = plev["z"][int(np.argmin(np.abs(self._plevs - 500.0)))]
        out["sp"] = out["surface_pressure"] = ps
        if need(*LOWEST_LEVEL_KEYS):
            out["t_lowest"] = layer["air_temperature"][-1]
            out["q_lowest"] = layer["hybrid_specific_humidity"][-1]
            out["p_lowest"] = 0.5 * ((self._ak[-2] + self._bk[-2] * ps) + (self._ak[-1] + self._bk[-1] * ps))
        return out

    # ------------------------------------------------------------------
    # differentiable rollout
    # ------------------------------------------------------------------

    def advance(self, state: JCMState, steps: int = 1, use_checkpoint: bool = True,
                latent_increment: "torch.Tensor | None" = None) -> JCMState:
        """`steps` solver steps, one bridge crossing each; `latent_increment`
        (latent_shape) is added before the first. The bridge recomputes each
        step in backward, so `use_checkpoint` has nothing further to do."""
        del use_checkpoint
        if latent_increment is not None:
            state = self.apply_increment(state, latent_increment)
        x, date = state.state[0], state.date
        for _ in range(steps):
            x = self._advance_fn(x, constants=self._constants(date))
            date = date + self._timestep
        return JCMState(x[None], date)
