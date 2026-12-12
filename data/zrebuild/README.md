# z_rebuild correction tables

`zrebuild_corr_era5_2016.json`: the static correction for `exp.z_rebuild.correction`
(`src/hydrostatic_rebuild.py`, `ZCorrection`). It is the mean residual (m) of
`rebuild_z` against ERA5's own geopotential, per pressure level and 5-degree
latitude band. Mostly the tropical tropopause layer (100-70 hPa), which 37
levels under-resolve, and the near-surface levels over high terrain.

- Source: ERA5 on 37 pressure levels, O96 (the T1/T2 training zarrs).
- Fit dates: 2016, 00 and 12 UTC on the 1st, 8th, 15th and 22nd of each month (96 dates).
- Model-independent: fitted on ERA5 alone, so it applies to any 37-level AIFS model.
- Fit and check with `tools/zrebuild/fit_zrebuild_correction.py fit|eval`.
