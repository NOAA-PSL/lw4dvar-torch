"""Differentiable 1D GPS radio-occultation bending-angle forward operator,
with the background-dependent quality control of JEDI UFO's GnssroBndNBAM
operator and its GDASApp filters (see docs/integrate_multiple_parquetobs.md, "GPSRO").

H(x): the exponential-layer Abel integral of the add-amv-gpsro branch
(`gpsro_operator.py` there, itself a PyTorch port of the long-window-4dvar
JAX operator after the ROPP 1D forward-model formulation): refractivity on
the model's pressure levels, layers in which refractivity decays
exponentially with refractional height (a constant-gradient layer where it
increases), integrated in closed form with `torch.special.erfcx`, plus an
exponential extrapolation above the model top. It is differentiable as is,
so it is used in place of NBAM's own numerical integration (an 80-point
quadrature on an extended grid); refractivity uses NBAM's constants
(`use_compress: 1`, Rueger 2002) by default.

Background-dependent QC, as NBAM (ufo_gnssro_bndnbam_mod.F90, EMC
settings) and GDASApp gnssro*.yaml.j2:
  - an observation whose impact parameter lies below the
    `min_model_level`-th model level above the surface (NBAM
    `ModelsigLevelcheck` 3) is not simulated; one above the model top by
    more than `top_extrapolation_m` is not either (NBAM's own grid reaches
    80 km, so it never has to);
  - the NBAM super-refraction check (`super_ref_qc: NBAM`) in the
    lowest `SRcheckHeight` (5 km) above the model surface: an observation at
    or below `SRcloseLayers` (5) levels above the highest model layer whose
    refractivity gradient reaches 0.75 x 157 N/km is rejected; and its
    second step (`sr_steps: 2`): in a profile where some observation at or
    below 5 km with bending angle >= 0.03 rad sees a model layer of
    0.5 x 157 N/km, every observation at or below 5 km at or below the
    largest such bending angle is rejected;
  - the model layer each observation falls in (NBAM's `modelLayerIndex`)
    and the background virtual temperature there, for the GDASApp filters
    Background Check RONBAM (`ronbam_relative_cutoff`) and RONBAMErrInflate
    (`layer_inflation_factor`).

Model columns are passed bottom-to-top (decreasing pressure). Heights are
kept relative to the local ray-geometry radius (`earth_local_radius_
curvature + geoid_undulation`, here `radius_base`), which avoids
differencing two ~6.4e6 m float32 values inside the operator.
"""

import math

import torch


GPSRO_OPERATOR_VERSION = 'gpsro-1d-exponential-v2-nbam-qc'

# Neutral refractivity N = k1 (P - e) / T + k2 e / T^2 + k3 e / T (P, e in
# hPa), the form of NBAM's compute_refractivity (gnssro_mod_transform.F90,
# whose n_c is k3 - k1).
REFRACTIVITY_CONSTANTS = {
    'rueger2002': (77.6890, 3.75463e5, 71.2952),   # NBAM use_compress: 1 (GDASApp)
    'bevis1994': (77.60, 3.739e5, 70.4),           # NBAM use_compress: 0
    'ropp': (77.60, 3.73e5, 77.60),                # the add-amv-gpsro operator's
}
DEFAULT_REFRACTIVITY_CONSTANTS = 'rueger2002'
RD_OVER_RV = 287.05 / 461.5

STANDARD_GRAVITY_M_S2 = 9.80665
WGS84_SEMI_MAJOR_AXIS_M = 6378137.0
WGS84_FLATTENING = 0.003352811
WGS84_GRAVITY_RATIO = 0.003449787
WGS84_EQUATORIAL_GRAVITY_M_S2 = 9.7803253359
SOMIGLIANA_CONSTANT = 1.931853e-3
WGS84_ECCENTRICITY = 0.081819

MINIMUM_INVERSE_SCALE_HEIGHT_M1 = 1.e-6
MINIMUM_LAYER_THICKNESS_M = 10.

# NBAM (EMC) settings
CRITICAL_REFRACTIVITY_GRADIENT_N_PER_KM = 157.0
SUPER_REFRACTION_FRACTION = 0.75
SUPER_REFRACTION_STEP2_FRACTION = 0.5
SUPER_REFRACTION_CHECK_HEIGHT_M = 5000.
SUPER_REFRACTION_CLOSE_LAYERS = 5
SUPER_REFRACTION_STEP2_MIN_BENDING_ANGLE_RAD = 0.03
DEFAULT_MIN_MODEL_LEVEL = 3
DEFAULT_TOP_EXTRAPOLATION_M = 10000.


def refractivity_constants(name):
    try:
        return REFRACTIVITY_CONSTANTS[name]
    except KeyError:
        raise ValueError(f'unknown refractivity constants {name!r}; one of {sorted(REFRACTIVITY_CONSTANTS)}')


def neutral_refractivity(temperature_k, specific_humidity, pressure_hpa, constants=DEFAULT_REFRACTIVITY_CONSTANTS):
    """Neutral refractivity (N-units) from T (K), q (kg/kg), P (hPa)."""
    k1, k2, k3 = refractivity_constants(constants)
    vapor_pressure = pressure_hpa * specific_humidity / ((1. - RD_OVER_RV) * specific_humidity + RD_OVER_RV)
    return (k1 * (pressure_hpa - vapor_pressure) / temperature_k + k2 * vapor_pressure / temperature_k ** 2
            + k3 * vapor_pressure / temperature_k)


def surface_gravity_m_s2(latitude_degrees):
    """WGS-84 normal gravity at the ellipsoid surface."""
    sin_squared = torch.sin(torch.deg2rad(latitude_degrees)) ** 2
    return (WGS84_EQUATORIAL_GRAVITY_M_S2 * (1. + SOMIGLIANA_CONSTANT * sin_squared)
            / torch.sqrt(1. - WGS84_ECCENTRICITY ** 2 * sin_squared))


def effective_earth_radius_m(latitude_degrees):
    """Latitude-dependent effective radius used for gravity-height."""
    sin_squared = torch.sin(torch.deg2rad(latitude_degrees)) ** 2
    return WGS84_SEMI_MAJOR_AXIS_M / (1. + WGS84_FLATTENING + WGS84_GRAVITY_RATIO - 2. * WGS84_FLATTENING * sin_squared)


def geopotential_to_geometric_height_m(geopotential_m2_s2, latitude_degrees):
    """Geometric height above the geoid from geopotential (m^2/s^2), as
    NBAM's geop2geometric."""
    geopotential_height = geopotential_m2_s2 / STANDARD_GRAVITY_M_S2
    radius = effective_earth_radius_m(latitude_degrees)
    gravity_ratio = surface_gravity_m_s2(latitude_degrees) / STANDARD_GRAVITY_M_S2
    return radius * geopotential_height / (gravity_ratio * radius - geopotential_height)


def column_geometry(temperature_k, specific_humidity, geopotential_m2_s2, pressure_hpa, latitude_degrees,
                    radius_base_m, constants=DEFAULT_REFRACTIVITY_CONSTANTS):
    """Refractivity N, geometric height h (above the geoid) and refractional
    height x = n r - radius_base = h + 1e-6 N (radius_base + h) of each level.
    Columns (..., n_levels) bottom-to-top; latitude/radius (...,);
    pressure (n_levels,)."""
    refractivity = neutral_refractivity(temperature_k, specific_humidity, pressure_hpa, constants)
    height = geopotential_to_geometric_height_m(geopotential_m2_s2, latitude_degrees[..., None])
    refractional_height = height + 1.e-6 * refractivity * (radius_base_m[..., None] + height)
    return refractivity, height, refractional_height


def _nonnegative_sqrt(value):
    """sqrt(max(value, 0)) with a finite derivative at zero."""
    positive = value > 0.
    safe_value = torch.where(positive, value, torch.ones_like(value))
    return torch.where(positive, torch.sqrt(safe_value), torch.zeros_like(value))


def exponential_layer_bending_angle(impact_height_m, radius_base_m, lower_refractional_height_m,
                                    upper_refractional_height_m, lower_refractivity, upper_refractivity):
    """Bending contribution of one layer in which refractivity decays
    exponentially with refractional height (arguments broadcast; the layer
    axis is an ordinary trailing dimension)."""
    x0, x1 = lower_refractional_height_m, upper_refractional_height_m
    n0, n1 = lower_refractivity, upper_refractivity
    thickness = x1 - x0
    safe_thickness = torch.clamp(thickness, min=MINIMUM_LAYER_THICKNESS_M)
    tiny = torch.finfo(impact_height_m.dtype).tiny
    scale_inverse = torch.log(torch.clamp(n0, min=tiny) / torch.clamp(n1, min=tiny)) / safe_thickness
    scale_inverse = torch.clamp(scale_inverse, min=MINIMUM_INVERSE_SCALE_HEIGHT_M1)
    lower = torch.maximum(x0, impact_height_m)
    upper = x1
    z0 = _nonnegative_sqrt(scale_inverse * torch.clamp(lower - impact_height_m, min=0.))
    z1 = _nonnegative_sqrt(scale_inverse * torch.clamp(upper - impact_height_m, min=0.))
    # exp(z0^2) (erf(z1) - erf(z0)) without losing the upper layers when both
    # error functions round to one in float32
    scaled_erf_difference = torch.special.erfcx(z0) - torch.exp(z0 ** 2 - z1 ** 2) * torch.special.erfcx(z1)
    refractivity_at_lower = n0 * torch.exp(-scale_inverse * (lower - x0))
    physical_impact = torch.clamp(radius_base_m + impact_height_m, min=1.)
    contribution = (1.e-6 * torch.sqrt(2. * math.pi * physical_impact * scale_inverse)
                    * refractivity_at_lower * scaled_erf_difference)
    active = (upper > lower) & (thickness >= MINIMUM_LAYER_THICKNESS_M) & (n0 > 0.) & (n1 > 0.)
    return torch.where(active, contribution, torch.zeros_like(contribution))


def increasing_layer_bending_angle(impact_height_m, radius_base_m, lower_refractional_height_m,
                                   upper_refractional_height_m, lower_refractivity, upper_refractivity):
    """Bending contribution of a constant-gradient layer, used where
    refractivity increases with height (the exponential form is ill-posed
    there)."""
    x0, x1 = lower_refractional_height_m, upper_refractional_height_m
    n0, n1 = lower_refractivity, upper_refractivity
    thickness = x1 - x0
    safe_thickness = torch.clamp(thickness, min=MINIMUM_LAYER_THICKNESS_M)
    gradient = (n1 - n0) / safe_thickness
    lower = torch.maximum(x0, impact_height_m)
    upper = x1
    physical_impact = torch.clamp(radius_base_m + impact_height_m, min=1.)
    contribution = (-2.e-6 * torch.sqrt(2. * physical_impact) * gradient
                    * (_nonnegative_sqrt(upper - impact_height_m) - _nonnegative_sqrt(lower - impact_height_m)))
    active = (upper > lower) & (thickness >= MINIMUM_LAYER_THICKNESS_M) & (n0 > 0.) & (n1 >= n0)
    return torch.where(active, contribution, torch.zeros_like(contribution))


def exponential_top_bending_angle(impact_height_m, radius_base_m, top_refractional_height_m, top_refractivity,
                                  inverse_scale_height_m1):
    """Bending above the model top under exponential extrapolation."""
    scale_inverse = torch.clamp(inverse_scale_height_m1, min=MINIMUM_INVERSE_SCALE_HEIGHT_M1)
    lower = torch.maximum(top_refractional_height_m, impact_height_m)
    z = _nonnegative_sqrt(scale_inverse * torch.clamp(lower - impact_height_m, min=0.))
    refractivity_at_lower = top_refractivity * torch.exp(-scale_inverse * (lower - top_refractional_height_m))
    physical_impact = torch.clamp(radius_base_m + impact_height_m, min=1.)
    contribution = (1.e-6 * torch.sqrt(2. * math.pi * physical_impact * scale_inverse)
                    * refractivity_at_lower * torch.special.erfcx(z))
    return torch.where(top_refractivity > 0., contribution, torch.zeros_like(contribution))


def abel_bending_angle(impact_height_m, radius_base_m, refractional_height_m, refractivity):
    """1D Abel bending angle (rad) of a batch of bottom-to-top columns
    (`refractional_height_m`/`refractivity`: (..., n_levels), at least 2
    levels; `impact_height_m`/`radius_base_m`: (...,))."""
    x, n = refractional_height_m, refractivity
    x0, x1, n0, n1 = x[..., :-1], x[..., 1:], n[..., :-1], n[..., 1:]
    impact = impact_height_m[..., None]
    radius = radius_base_m[..., None]
    exponential = exponential_layer_bending_angle(impact, radius, x0, x1, n0, n1)
    increasing = increasing_layer_bending_angle(impact, radius, x0, x1, n0, n1)
    layer_sum = torch.where(n1 < n0, exponential, increasing).sum(dim=-1)
    top_thickness = torch.clamp(x[..., -1] - x[..., -2], min=MINIMUM_LAYER_THICKNESS_M)
    tiny = torch.finfo(impact_height_m.dtype).tiny
    top_inverse_scale_height = torch.log(torch.clamp(n[..., -2], min=tiny) / torch.clamp(n[..., -1], min=tiny)) \
        / top_thickness
    top = exponential_top_bending_angle(impact_height_m, radius_base_m, x[..., -1], n[..., -1],
                                        top_inverse_scale_height)
    return layer_sum + top


def simulate_bending_angles(temperature_k, specific_humidity, geopotential_m2_s2, pressure_hpa, latitude_degrees,
                            radius_base_m, impact_height_m, mask, constants=DEFAULT_REFRACTIVITY_CONSTANTS):
    """Bending angles (rad) of a batch of observations, each with its own
    model column (..., n_levels), bottom-to-top. Zero where `mask` is False.

    Masked-out rays are replaced by a fixed, valid standard column and ray
    BEFORE evaluation: the Abel integral's logs/sqrts can be finite forward
    but have a non-finite local gradient for invalid geometry, and masking
    only the output is too late for reverse-mode autodiff (0 * NaN)."""
    dtype, device = temperature_k.dtype, temperature_k.device
    n_levels = temperature_k.shape[-1]
    mask = mask.to(torch.bool)
    column_mask = mask[..., None]
    standard_latitude = torch.zeros((), dtype=dtype, device=device)
    effective_radius = effective_earth_radius_m(standard_latitude)
    gravity_ratio = surface_gravity_m_s2(standard_latitude) / STANDARD_GRAVITY_M_S2
    standard_height = torch.linspace(0., 50000., n_levels, dtype=dtype, device=device)
    standard_geopotential = (standard_height * gravity_ratio * effective_radius / (effective_radius + standard_height)
                             * STANDARD_GRAVITY_M_S2)
    # the standard column: heights spread evenly to 50 km with an exponential
    # refractivity (scale height 7 km) -- valid on any level set, since only
    # the refractivity/height pairs enter the integral
    standard_refractivity = 300. * torch.exp(-standard_height / 7000.)
    safe_temperature = torch.where(column_mask, temperature_k, torch.full_like(temperature_k, 250.))
    safe_humidity = torch.where(column_mask, specific_humidity, torch.zeros_like(specific_humidity))
    safe_geopotential = torch.where(column_mask, geopotential_m2_s2, standard_geopotential)
    safe_latitude = torch.where(mask, latitude_degrees, standard_latitude)
    safe_radius = torch.where(mask, radius_base_m, torch.full_like(radius_base_m, 6371000.))
    safe_impact = torch.where(mask, impact_height_m, torch.full_like(impact_height_m, 10000.))
    refractivity = neutral_refractivity(safe_temperature, safe_humidity, pressure_hpa, constants)
    refractivity = torch.where(column_mask, refractivity, standard_refractivity)
    height = geopotential_to_geometric_height_m(safe_geopotential, safe_latitude[..., None])
    refractional_height = height + 1.e-6 * refractivity * (safe_radius[..., None] + height)
    values = abel_bending_angle(safe_impact, safe_radius, refractional_height, refractivity)
    return torch.where(mask, values, torch.zeros_like(values))


# ---------------------------------------------------------------------------
# background-dependent QC (no gradients)
# ---------------------------------------------------------------------------

def levels_below_surface(pressure_hpa, surface_pressure_hpa):
    """Number of (bottom-to-top) pressure levels below the model surface,
    i.e. with p > sp."""
    return (pressure_hpa[None, :] > surface_pressure_hpa[:, None]).sum(dim=-1)


def surface_geopotential_height_m(geopotential_m2_s2, pressure_hpa, surface_pressure_hpa):
    """Model surface height (geopotential metres): z interpolated linearly
    in ln p to the surface pressure, extrapolated from the lowest two levels
    where sp exceeds the lowest level's pressure. Columns (n, n_levels)
    bottom-to-top."""
    n_levels = pressure_hpa.shape[0]
    lnp = torch.log(pressure_hpa.to(geopotential_m2_s2.dtype))
    above = levels_below_surface(pressure_hpa, surface_pressure_hpa).clamp(1, n_levels - 1)
    rows = torch.arange(geopotential_m2_s2.shape[0], device=geopotential_m2_s2.device)
    z_lo, z_hi = geopotential_m2_s2[rows, above - 1], geopotential_m2_s2[rows, above]
    lnp_lo, lnp_hi = lnp[above - 1], lnp[above]
    weight = (torch.log(surface_pressure_hpa.to(lnp.dtype)) - lnp_lo) / (lnp_hi - lnp_lo)
    return (z_lo + weight * (z_hi - z_lo)) / STANDARD_GRAVITY_M_S2


def fractional_level_index(values, coordinate):
    """NBAM's get_coordinate_value(..., 'increasing'): the 1-based
    fractional position of `values` (n,) in each row of the increasing
    `coordinate` (n, n_levels), extrapolated linearly from the end layers
    (< 1 below the first level, > n_levels above the last)."""
    n_levels = coordinate.shape[-1]
    values = values.to(coordinate.dtype)
    k = torch.searchsorted(coordinate.contiguous(), values[:, None].contiguous()).squeeze(-1).clamp(1, n_levels - 1)
    lo = torch.gather(coordinate, -1, (k - 1)[:, None]).squeeze(-1)
    hi = torch.gather(coordinate, -1, k[:, None]).squeeze(-1)
    span = torch.where(hi > lo, hi - lo, torch.ones_like(hi))
    return k.to(values.dtype) + (values - lo) / span


def column_validity(temperature_k, specific_humidity, geopotential_m2_s2, refractivity, refractional_height_m,
                    radius_base_m, n_below_surface):
    """Columns the operator can integrate: finite, physical t/q/z, positive
    refractivity, finite refractional height, and refractivity decreasing
    across the top layer (the exponential extrapolation's scale height).
    Refractional height need not increase everywhere: a ducting layer
    (dN/dz < -157 N/km, x decreasing) rejects only the observations below
    it (`duct_floor_m`), not the column. Returns (n,) bool."""
    thermodynamic = (torch.isfinite(temperature_k).all(-1) & ((temperature_k > 100.) & (temperature_k < 400.)).all(-1)
                     & torch.isfinite(specific_humidity).all(-1)
                     & ((specific_humidity >= 0.) & (specific_humidity < 1.)).all(-1)
                     & torch.isfinite(geopotential_m2_s2).all(-1)
                     & torch.isfinite(radius_base_m) & (radius_base_m > 5.e6) & (radius_base_m < 8.e6))
    positive = torch.isfinite(refractivity).all(-1) & (refractivity > 0.).all(-1)
    top = refractivity[..., -1] < refractivity[..., -2]
    return thermodynamic & positive & torch.isfinite(refractional_height_m).all(-1) & top


def duct_floor_m(refractional_height_m, n_below_surface):
    """Lowest impact height (m) the column can simulate, per column (n,):
    -inf when refractional height x increases by >= 10 m across every layer
    whose upper level is above the model surface; otherwise the largest x
    at or below the upper level of the highest layer that does not (a duct
    or a near-duct). A ray whose impact parameter is at or above it only
    meets the part of the column above that layer, where x increases, and
    every layer below lies wholly below the ray and contributes nothing to
    the Abel integral. NBAM keeps the column and flags only the
    observations near the duct (its super-refraction checks); this is the
    same idea, made exact for the operator."""
    n_levels = refractional_height_m.shape[-1]
    thickness = refractional_height_m[..., 1:] - refractional_height_m[..., :-1]
    upper_level = torch.arange(1, n_levels, device=refractional_height_m.device)[None, :]
    failing = (thickness < MINIMUM_LAYER_THICKNESS_M) & (upper_level >= n_below_surface[:, None])
    top_upper = torch.where(failing, upper_level.expand_as(failing), torch.zeros_like(failing, dtype=torch.int64)
                            ).amax(-1)
    running_max = torch.cummax(refractional_height_m, dim=-1).values
    floor = torch.gather(running_max, -1, top_upper[:, None]).squeeze(-1)
    return torch.where(failing.any(-1), floor, torch.full_like(floor, -float('inf')))


def nbam_screen(refractivity, height_m, refractional_height_m, impact_height_m, bending_angle_rad, record,
                n_below_surface, surface_height_m, virtual_temperature_k, min_model_level=DEFAULT_MIN_MODEL_LEVEL,
                top_extrapolation_m=DEFAULT_TOP_EXTRAPOLATION_M, super_refraction=True, sr_steps=2):
    """NBAM's background-dependent decisions for one slot (n observations,
    columns (n, n_levels) bottom-to-top). `record`: (n,) int, the profile
    each observation belongs to (0..n_records-1). Returns a dict of (n,)
    tensors:
      'layer': NBAM modelLayerIndex (1-based model layer of the impact
        parameter, clipped to [1, n_levels]);
      'virtual_temperature': background Tv at that position (for RONBAM);
      'below_model_levels': impact parameter below the `min_model_level`-th
        level above the surface (NBAM ModelsigLevelcheck);
      'above_model_top': more than `top_extrapolation_m` above the top level;
      'super_refraction': rejected by NBAM's first super-refraction step;
      'super_refraction_step2': rejected by its second step (sr_steps 2).
    Heights in metres; impact height = impact parameter - radius_base."""
    with torch.no_grad():
        n, n_levels = refractivity.shape
        device = refractivity.device
        impact_height_m = impact_height_m.to(refractional_height_m.dtype)
        bending_angle_rad = bending_angle_rad.to(refractional_height_m.dtype)
        surface_height_m = surface_height_m.to(refractional_height_m.dtype)
        # the running maximum keeps the search coordinate non-decreasing below
        # a duct; above duct_floor_m (the only rays simulated) it is x itself
        sindex = fractional_level_index(impact_height_m, torch.cummax(refractional_height_m, dim=-1).values)
        # a non-finite column (rejected by column_validity) has no index: put
        # it below the model levels, so that the gathers below stay in range
        sindex = torch.where(torch.isfinite(sindex), sindex, torch.zeros_like(sindex))
        below = sindex < (n_below_surface + int(min_model_level)).to(sindex.dtype)
        above = impact_height_m > refractional_height_m[:, -1] + float(top_extrapolation_m)
        layer = torch.clamp(torch.floor(sindex), 1, n_levels).to(torch.int64)
        lower = torch.clamp(torch.floor(sindex), 1, n_levels).to(torch.int64) - 1
        upper = torch.clamp(lower + 1, max=n_levels - 1)
        weight = torch.clamp(sindex - (lower + 1).to(sindex.dtype), 0., 1.)
        tv_lo = torch.gather(virtual_temperature_k, -1, lower[:, None]).squeeze(-1)
        tv_hi = torch.gather(virtual_temperature_k, -1, upper[:, None]).squeeze(-1)
        tv = tv_lo * (1. - weight) + tv_hi * weight

        sr1 = torch.zeros(n, dtype=torch.bool, device=device)
        sr2 = torch.zeros(n, dtype=torch.bool, device=device)
        if super_refraction:
            obs_height = impact_height_m - surface_height_m
            low = obs_height <= SUPER_REFRACTION_CHECK_HEIGHT_M
            dh = height_m[:, 1:] - height_m[:, :-1]
            gradient = 1000. * (refractivity[:, 1:] - refractivity[:, :-1]) / torch.where(
                dh.abs() > 1.e-3, dh, torch.full_like(dh, 1.e-3))
            k = torch.arange(n_levels - 1, device=device)[None, :]
            # NBAM checks layers 1..nlev/2 from its (terrain-following) surface
            # level; here: layers whose lower level is above the surface and
            # below level n_levels // 2
            in_range = (k >= n_below_surface[:, None]) & (k < n_levels // 2)
            critical = in_range & (gradient.abs() >= SUPER_REFRACTION_FRACTION * CRITICAL_REFRACTIVITY_GRADIENT_N_PER_KM)
            has_critical = critical.any(-1)
            top_critical = torch.where(critical, k.expand_as(critical), torch.full_like(critical, -1, dtype=torch.int64)
                                       ).amax(-1)
            close = torch.clamp(top_critical + SUPER_REFRACTION_CLOSE_LAYERS, 0, n_levels - 1)
            close_height = torch.gather(refractional_height_m, -1, close[:, None]).squeeze(-1)
            sr1 = low & has_critical & (impact_height_m <= close_height)
            if int(sr_steps) >= 2 and n > 0:
                half = in_range & (gradient.abs()
                                   >= SUPER_REFRACTION_STEP2_FRACTION * CRITICAL_REFRACTIVITY_GRADIENT_N_PER_KM)
                simulated = ~below & ~above
                candidate = (low & simulated & (bending_angle_rad >= SUPER_REFRACTION_STEP2_MIN_BENDING_ANGLE_RAD)
                             & half.any(-1))
                n_records = int(record.max().item()) + 1
                value = torch.where(candidate, bending_angle_rad, torch.zeros_like(bending_angle_rad))
                record_max = torch.zeros(n_records, dtype=value.dtype, device=device).scatter_reduce(
                    0, record, value, reduce='amax', include_self=True)
                at_max = candidate & (bending_angle_rad == record_max[record])
                record_height = torch.full((n_records,), -float('inf'), dtype=impact_height_m.dtype,
                                           device=device).scatter_reduce(
                    0, record, torch.where(at_max, impact_height_m, torch.full_like(impact_height_m, -float('inf'))),
                    reduce='amax', include_self=True)
                tossed = record_max[record] > 0.
                sr2 = (low & tossed & ((bending_angle_rad == record_max[record])
                                       | (impact_height_m <= record_height[record]))
                       & simulated & ~sr1)
    return {'layer': layer, 'virtual_temperature': tv, 'below_model_levels': below, 'above_model_top': above,
            'super_refraction': sr1, 'super_refraction_step2': sr2}


def ronbam_relative_cutoff(impact_height_km, latitude_degrees, virtual_temperature_k, satellite_id):
    """GDASApp's Background Check RONBAM (UFO BackgroundCheckRONBAM.cc): an
    observation y is rejected where |H(x) - y| > y * cutoff. Impact height
    here is impact parameter - earth_local_radius_curvature (no geoid), in
    km, as UFO's."""
    imp = impact_height_km
    lat = torch.deg2rad(latitude_degrees)
    cutoff1 = -4.725 + 0.045 * imp + 0.005 * imp * imp
    cutoff2 = 1.5 + torch.cos(lat)
    cutoff3 = torch.where(virtual_temperature_k > 240., 0.005 * virtual_temperature_k ** 2
                          - 2.3 * virtual_temperature_k + 266., torch.full_like(imp, 2.))
    cutoff4 = 4. + 8. * torch.cos(lat)
    cosmic2_or_commercial = ((satellite_id >= 750) & (satellite_id <= 755)) | ((satellite_id >= 265)
                                                                               & (satellite_id <= 269))
    factor = torch.where(cosmic2_or_commercial, torch.full_like(imp, 0.5), torch.full_like(imp, 2. / 3.))
    cutoff1, cutoff3, cutoff4 = cutoff1 * factor, cutoff3 * factor, cutoff4 * factor
    cutoff12 = ((36. - imp) / 2.) * cutoff2 + ((imp - 34.) / 2.) * cutoff1
    cutoff23 = ((11. - imp) / 2.) * cutoff3 + ((imp - 9.) / 2.) * cutoff2
    cutoff34 = ((6. - imp) / 2.) * cutoff4 + ((imp - 4.) / 2.) * cutoff3
    cutoff = torch.where(imp > 36., cutoff1, torch.where(imp > 34., cutoff12, torch.where(
        imp > 11., cutoff2, torch.where(imp > 9., cutoff23, torch.where(imp > 6., cutoff3, torch.where(
            imp > 4., cutoff34, cutoff4))))))
    return cutoff * torch.where(cosmic2_or_commercial, torch.full_like(imp, 0.02), torch.full_like(imp, 0.03))


def layer_inflation_factor(used, record, layer, n_levels):
    """GDASApp's RONBAMErrInflate (UFO ROobserrInflation.cc): the error of
    every observation is multiplied by sqrt(N), N = the number of used
    observations in its profile (`record`) and model layer (`layer`), 1
    where N is 0. Returns (n,) float."""
    with torch.no_grad():
        stride = int(n_levels) + 2
        key = record.to(torch.int64) * stride + layer.to(torch.int64)
        size = int(key.max().item()) + 1 if key.numel() else 1
        counts = torch.zeros(size, dtype=torch.float32, device=key.device).index_add_(
            0, key[used], torch.ones(int(used.sum().item()), dtype=torch.float32, device=key.device))
        n = counts[key]
        return torch.where(n > 0, torch.sqrt(n), torch.ones_like(n))
