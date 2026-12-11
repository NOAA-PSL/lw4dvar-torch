# Observation tables

Small data tables read by the solver at run time. They are plain JSON in git (not LFS): each file is under about
1 MB. Each table's provenance is recorded below: the tool and command that wrote it, its inputs, and its
out-of-sample check. Config paths such as `data/obs_tables/<file>` are relative to the repository root, where
runs start.

## `raob_tbias_2016.json`: radiosonde temperature bias

- **Read by:** `src/raob_tbias.py`, via `observations.raobs.t_bias_table` (issue #33).
- **Content:** mean O − ERA5 for 878 stations × 16 mandatory levels (1000–10 hPa) × 3 solar classes. 73% of the
  station cells have a value; the rest are `null` and fall back to a 7-band latitude table.
- **Fit:** all of 2016, 6.6 million temperatures, written by `tools/raob_tbias/fit_raob_tbias.py fit` (Ursa job
  27421710, 2026-11-25):
  - archive: the normalized PREPBUFR parquet archive on Ursa, `/scratch4/BMC/gsienkf/Sergey.Frolov/obs/prepbufr_to_parquet/data/prepbufr_parquet`;
  - ERA5: the 37-level O96 anemoi training zarr of the T1 AIFS model,
    `/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/era5-o96-37lev-1979-01-01T00-2023-12-31T18-s4.zarr`;
  - QC: PREPBUFR quality mark ≤ 3, |O − ERA5| < 8 K; station values shrunk toward their band with K = 30
    soundings.
- **Missing values:** the original output stored them as `NaN`. This copy stores them as `null`, so it is strict
  JSON. Its values are otherwise identical.
- **Out-of-sample check:** `eval` on 2015-01-01 to 2015-05-31 (2.5 million temperatures, job 27421711):

  | Level (hPa) | NH mean O − ERA5 (K), raw → corrected | Station-to-station rms (K), NH |
  |---|---|---|
  | 925 | +0.21 → +0.03 | 0.55 → 0.31 |
  | 850 | +0.18 → +0.02 | 0.45 → 0.23 |
  | 500 | +0.18 → +0.05 | 0.35 → 0.21 |
  | 200 | −0.15 → −0.00 | 0.32 → 0.22 |
  | 100 | +0.07 → +0.02 | 0.32 → 0.23 |

  The tropics and SH behave the same way. For example, the tropical 925 hPa mean goes from +0.44 to +0.07 K.
- **Use it for cycling outside 2016.** For a 2016 experiment, refit on another year.
