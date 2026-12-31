# Radiances in lw4dvar

lw4dvar assimilates satellite brightness temperatures from ATMS, AMSU-A and IASI through radianced's two-head decoders.
This document covers the lw4dvar side: how to turn radiances on, every config key, the files lw4dvar reads, the error
model, the diagnostics, and the experiments behind the recommended configuration. The decoders themselves (training,
accuracy against CRTM, Jacobian fine-tuning, IASI channel selection) are documented in radianced,
`docs/lw4dvar_decoders.md` (NOAA-PSL/radianced, release `decoders-lw4dvar-2026-12`).

Code: `src/radiance_obs.py` (reader, operator with QC, error model, cost term, diagnostics file),
`src/obs_radiance_operator.py` and `src/scene_bc.py` (byte-identical copies of radianced's `radianced/operator.py` and
`radianced/scene_bc.py`; `tests/radiance/test_radiance_operator.py` pins their hashes). The solver calls into
`radiance_obs` from `long_window_4dvar_utils` (config, loss, optimizer, diagnostics) and the driver.

## What it does

lw4dvar assimilates satellite brightness temperatures (ATMS, AMSU-A, IASI) with a learned observation operator: a two-head neural decoder trained in radianced on ERA5–observation pairs, in place of a radiative-transfer model such as CRTM.

The operator maps the model state at the observation (interpolated in space and time) to brightness temperatures:

```math
\begin{aligned}
x_n &= (x - \bar{x}) / s_x \\
(\hat{e},\ \log \sigma_k) &= P(x_n) \\
e &= \hat{e} + U z, \qquad z \sim N(0, \sigma_k^2) \\
T_b &= D\big(x_n,\ (e - \mu_e)/s_e\big)\, s_y + \bar{y}
\end{aligned}
```

- **Inputs x:** T on its pressure levels, q on its levels, surface fields (skt, 2t, 2d, sp, msl, 10u, 10v, tcw, lsm, orography; the 37-level decoders also take snow, sea ice, soil and vegetation fields), and per-ob geometry and surface fractions from the obs file.
- **Surface head P:** predicts the emissivity of each channel, ê, and a small emissivity basis U with prior spreads σ\_k.
- **Emissivity control z:** a few numbers per observation (K of them), solved for by the 4D-Var minimizer along with the state. It absorbs surface-emissivity error, which a decoder cannot know over land, snow and sea ice.
- **Radiance head D:** predicts the brightness temperatures from the state and the emissivity. The target is the observation minus GSI's bias correction (y\_o − BC).

Both heads are small MLPs in pure torch, so the gradient of the cost with respect to the state comes from autograd; no separate tangent-linear or adjoint code is needed.

**Compared with CRTM:** the decoder is fast on the GPU and differentiable end to end, and the control z gives it a way to fit surface emissivity. Its Jacobians are learned, not physical: the q sensitivity in the upper troposphere is a proxy, which is why q is detached above a set pressure (see Design choices).

**Accuracy and speed** (details and figures in radianced `docs/lw4dvar_decoders.md`). On clear-sky ocean the decoders' O−B is close to torch-CRTM's on
the same 37 ERA5 levels: better on 17 of the 22 ATMS channels and on every one of the 77 IASI channels the release
assimilates. GSI's CRTM, which runs on the finer 127-level replay background, is still better in the sounding
channels. For 50,000 obs the decoder's forward and gradient take a few milliseconds on one GPU, about 140x (forward)
and 240x (forward + gradient) faster than torch-CRTM, with a tenth of the memory.

**Jacobian fine-tuning.** A decoder trained only to fit obs gets the brightness temperatures right and its
sensitivities wrong, and 4D-Var moves the state along those sensitivities. Every release decoder is therefore
fine-tuned so that its tangent linear matches torch-CRTM's Jacobian on clear-sky ocean (median skill vs CRTM's K
0.84 -> 0.999 for ATMS, 0.81 -> 0.998 for IASI) at no cost in fit to obs. Cycled on the earlier A2 model, the
Jacobian-tuned ATMS decoder cut z500 error by about 6% at every lead; in cold-start 5-day windows without cycling it
was worse, which is not explained. The tuning constrains nothing over land, snow and sea ice (torch-CRTM has no
microwave surface emissivity there), and ATMS 6-7 keep a q-Jacobian 2-8x too large, which is why
`detach_q_channels: [6, 7]` (see Design choices).

## Quick start

The smallest useful setup assimilates ATMS temperature-sounding channels 5–7 over clear ocean, on top of surface pressure. Each sensor is a block under `exp.observations`; only `enabled`, `path` and `bundle` are required.

```yaml
exp:
  observations:
    psobs:
      path: /path/to/prepbufr_parquet
    atms:
      enabled: True
      path: /path/to/obs/atms_2015            # one parquet per 6-h cycle, YYYYMMDDHH.parquet
      bundle: /path/to/decoders/atms_twohead_l37q70_clwobs_jac10.pt   # from the radianced release
      assimilate_channels: [5, 6, 7]
      monitor_channels: [8, 9, 10, 11]
```

What to expect:

- The log reports, per sensor, the obs read per slot, the scenes kept and the channels in Jo.
- The cost gains one observation term per enabled sensor.
- The run writes a diagnostics file per sensor and cycle with O-B and O-A for every assimilated and monitored channel (see Diagnostics).

Adding AMSU-A or IASI is another block with its own `path` and `bundle`. The obs files and the bundle come from
radianced; compute nodes have no internet, so both must already be on disk:

- decoders and tables: the assets of the radianced GitHub release `decoders-lw4dvar-2026-12`, fetched and checked
  against the release manifest's sha256 with radianced's `scripts/lw4dvar_release.py fetch` (radianced
  `docs/lw4dvar_release.md`);
- obs files: radianced's `scripts/build_lw4dvar_obs.py --sensor atms|amsua|iasi --start ... --end ...` from the GSI
  replay diag files, or `scripts/build_nnja_obs.py` from the NNJA archive, without a GSI run (schema in radianced
  `docs/lw4dvar_obs_schema.md`).

The release decoders read the 37-level AIFS variables, and their tables were fitted for them; they are the decoders
for the T2 model (`configs/config_test_aifs_t1tend2z.yml`). `configs/config.yml.template` documents every key under
`observations.atms`.

## Config reference

Every key sits under `exp.observations.<sensor>`, with `<sensor>` one of `atms`, `amsua`, `iasi`. Channels are 1-based channel numbers of the sensor. Defaults are the code's; "—" means off.

**Inputs and channels**

| Key | Default | What it does |
| --- | --- | --- |
| `enabled` | False | Turns the sensor on. |
| `path` | required | Directory of per-cycle obs files `YYYYMMDDHH.parquet`. |
| `bundle` | required | Decoder bundle (`.pt`); its sensor must match the block. |
| `assimilate_channels` | ATMS 5–7, AMSU-A 4–8, IASI none | Channels in Jo. |
| `monitor_channels` | ATMS 8–11, AMSU-A 9–10, IASI none | O-B and O-A only. |
| `monitor_only` | False | Read, QC and score the whole sensor, never in J: a held-out check. |
| `sat_alias` | — | `{from: to}` sat\_id map at read time, for a satellite the decoder never saw (2022: ATMS NOAA-20 1:0, AMSU-A MetOp-C 5:4, IASI MetOp-C 2:1). `varbc` still gives it its own bias. |
| `time_tolerance_hours` | dt\_obs / 2 | Slot j takes obs in \[t\_j − tol, t\_j + tol). |
| `capacity` | max obs per slot | Padded obs per slot. |

**Scenes and screening**

| Key | Default | What it does |
| --- | --- | --- |
| `scenes` | `[ocean_clear]` | Scene classes read: `ocean_clear`, `land`, `snow`, `seaice`, `ocean_cloudy`. |
| `water_frac_min` | 0.99 | Ocean scenes: minimum FOV water fraction. |
| `clw_max` | 0.05 kg/m² | Clear vs cloudy ocean, by the obs's own cloud-liquid-water retrieval. |
| `lsm_max` | 0.01 | Ocean scenes: all 4 interpolation neighbours must have lsm ≤ this. |
| `bg_check` | 4.0 | Reject a channel where \|O−B\| > bg\_check × σ, re-evaluated at every iteration of the minimization. |
| `surface_check` | off | Drop obs whose surface label the background's sea ice or the window channels contradict, and obs near coasts and ice edges (see "Obs without a GSI run"). |
| `cloud_check` | off | IASI: drop the channels that see cloud, found from the background departures. |
| `channel_scenes` | — | `{channel: [scenes]}`: those channels enter Jo only in the listed scenes and are monitored elsewhere. |

**Cost and gradient**

| Key | Default | What it does |
| --- | --- | --- |
| `huber_c` | — (quadratic) | Huber norm: quadratic for \|d\|/σ ≤ c, linear beyond. |
| `detach_q_above_hpa` | 250 hPa | No Jo gradient to q above this pressure. |
| `detach_q_channels` | `[]` | Channels that constrain T and the surface but not q (values unchanged). |
| `emis_control` | `none` | `per_obs`: one emissivity control z per ob, solved for with the state. |
| `emis_channels` | ATMS 1–4, 16, 17; AMSU-A 1–3, 15 | Window channels that fit z (state detached). |
| `z_learn_rate` | 0.1 | Learning rate of z (its own AdamW group, held constant: not on the warmup / cosine schedule). |
| `window_state_scenes` | `[]` | Scenes whose window-channel obs also act on the state (needs `per_obs`). |

**Observation error and bias**

| Key | Default | What it does |
| --- | --- | --- |
| `sigma_o` | bundle's | `{channel: K}` per-channel overrides. |
| `sigma_o_scale` | 1.0 | Multiplies all σ\_o. |
| `oberr_model` | `none` | `scene_cloud`: per-ob σ inflated by cloud (ocean) or scene (land, snow, ice). |
| `oberr_table` | — | The inflation table for `scene_cloud`. |
| `cloud_max` | 0.5 kg/m² | Ocean obs with symmetric cloud above this are not used. |
| `corr_r` | — (diagonal) | Inter-channel correlated R, per scene, from a table. |
| `corr_r_masked` | False | Correlated R restricted to each ob's own channels (IASI). |
| `corr_cond_max` | 50 | Recondition each correlation matrix to this condition number. |
| `corr_r_window` | False | A separate correlated-R block for the window channels. |
| `extra_bc` | — | Decoder-bias table b(channel, latitude band, day), subtracted from y\_o − BC. An error more than 7 days from the table's days. |
| `scene_bc` | — | Per-scene bias correction table. |
| `varbc` | on for a raw decoder, else off | Online bias correction, estimated with the state (see "Online bias correction"). |

Two options of the research branch are not here: the scattering screen (`si_screen`, neutral in the H2 ladder below) and decoders on model layers (rejected at read time).

## Obs files and bundles

Both come from radianced and are its release contract with lw4dvar; lw4dvar only reads them. The full specifications live in radianced (`docs/lw4dvar_obs_schema.md`, `docs/lw4dvar_release.md`); this is what lw4dvar relies on.

**Obs files.** One parquet per 6-hour cycle, `<path>/YYYYMMDDHH.parquet`, all satellites of the sensor together:

| Column | Units | Meaning |
| --- | --- | --- |
| `lat`, `lon` | deg | Ob location. |
| `dt_hours` | h | Obs time minus cycle time, −3 to 3. |
| `sat_id` | — | Index into the decoder's satellite list. |
| `Sat_Zenith_Angle`, `Scan_Angle`, `Sat_Azimuth_Angle` | deg | Scan geometry (decoder inputs). |
| `land_frac`, `water_frac`, `ice_frac`, `snow_frac` | 0–1 | FOV surface fractions (decoder inputs, scene classes). |
| `clw_obs` | kg/m² | Cloud liquid water retrieved from the ob (0 for IASI). |
| `yobc_01` … `yobc_NN` | K | y\_o − BC per channel; NaN where the channel is off for that satellite and date. |
| `withheld` | bool | A seeded random 20% kept out of J and scored only. |

A slot at time t\_j keeps the obs whose time is within the time tolerance of t\_j, read from every 6-hourly cycle whose ±3 h window can reach it (t\_j − 6 h, t\_j and t\_j + 6 h for 6-hourly slots). A missing cycle file leaves its slots empty, with a warning; a window with no files at all is an error.

**Bundles.** A `torch.save` dict of tensors, lists and strings only (loaded with `weights_only=True`), format `twohead/2`:

- `version`, `sensor`, `nch`: format, sensor name, channel count.
- `input_features`: the decoder's input names in order (`tmp-k`, `spfh-k`, surface fields, geometry, `sat-i` one-hot).
- `t_levels_hpa`, `q_levels_hpa`: the pressure levels of the T and q inputs (14 or 37 levels).
- `P`, `D`, `hidden`, `K`: the two heads' weights, their layer widths, the number of emissivity modes.
- `x_mean`, `x_std`, `y_mean`, `y_std`, `e_mu`, `e_sd`: normalisation.
- `U`: emissivity basis; `sigma_o`: per-channel default observation error (K).
- `channel_sets`: the decoder's default assimilate, monitor and emissivity channels.

The manifest of a release adds what the bundle does not carry: sha256, training period and held-out months, Jacobian fine-tuning, and the tables fitted to it.

## Obs without a GSI run

From mid-2025 the obs files come straight from the NNJA archive (radianced `scripts/build_nnja_obs.py`): raw brightness
temperatures without GSI's QC. Two screens (`src/radiance_screen.py`) take its place. Both are set from the background
at the first evaluation of a window and then held fixed. The decoders and their error tables were still trained on GSI's
ncdiag files; radianced `docs/ncdiag_dependence.md` lists what is left.

**January 2015, NNJA against replay obs.** Same decoders, tables, channels and `varbc` as `rad_varbc`, 124 cycles; only the
ATMS and IASI obs change, and IASI uses `cloud_check`. RMSE against ERA5; "kept" is the share of `rad_varbc`'s global gain
over no radiances.

| ATMS and IASI obs | z500 GL (m) | kept, z500 | kept, 7 fields | z500 NH | z500 tropics | z500 SH |
| --- | --- | --- | --- | --- | --- | --- |
| replay (`rad_varbc`) | 4.995 | | | | | |
| NNJA, the replay's surface labels | 5.064 | 97% | 93-98% | +0.5% | −1.5% | +3.5% |
| NNJA, ERA5's labels | 5.035 | 98% | 95-102% | +0.2% | −1.6% | +2.6% |
| the same with `surface_check` | 5.094 | 95% | 94-99% | +1.2% | −1.4% | +4.3% |

The regional columns are the change from `rad_varbc`; the 7 fields are z500, t850, t250, q850, u250, v250 and sp. With
ERA5's labels the z500 bias in the SH goes from −1.0 to −1.7 m. `surface_check` did not help here, so
`configs/config_aifs_t1tend2z_nnja2026.yml` leaves it off.

**`surface_check`.** The file's surface labels come from ERA5's ice, which can differ from the real ice and from the
model's. An ob is used only if all agree:

- the background at the 4 interpolation neighbours: ocean obs need siconc ≤ `siconc_max`, land obs lsm ≥ 1 − `edge_max`,
  ice obs siconc ≥ 1 − `edge_max`. On the 1° grid this also drops obs within about a grid length of a coast or an ice edge;
- the ob: poleward of `lat_min`, an ocean ob whose 23.8 GHz departure exceeds `ice_omb_max` sees ice, and an ice ob
  whose index 2.85 + 0.020 Tb(23.8) − 0.028 Tb(50.3) is below `ice_index_min` sees water. IASI and MetOp-B AMSU-A lack
  these channels and rely on the background.

**`cloud_check`** (IASI, open sea only), after McNally and Watts (2003). Channels are sorted by how low they see and
the departures, in units of σ_o, averaged over `width` neighbours. From the lowest channel up, channels are cloudy until
the average falls below `threshold`; every channel that sees at least as low is dropped.
Scored on 143,592 MetOp-B ocean obs of 2022, with ERA5 as the background and the assimilated channels:

| | channel-obs kept | rms / σ | below −3σ |
| --- | --- | --- | --- |
| GSI's screening | 43% | 1.15 | 0.67% |
| only `bg_check` 4 | 76% | 1.41 | 4.3% |
| `cloud_check` (0.75, 5) | 55% | 1.04 | 0.41% |

It keeps 91% of what GSI kept. The test selects on the departure itself, so part of the smaller rms is by construction,
and a cycled background is less accurate than ERA5.

**New satellites.** `varbc` keeps one bias per real satellite, also for a satellite that `sat_alias` maps to another.
On 2022 pairs, with the 2015-2016 raw decoders and such a bias fitted on half of the cycles, NOAA-20 (read as S-NPP) and
AMSU-A MetOp-C (read as MetOp-B) fit the other half as well as their twins, channel by channel. With one bias for both
twins, up to 0.16 K (ATMS 7) and 0.24 K (AMSU-A 12) stay in the departures.

*Configuration for December 2025 to February 2026:* `configs/config_aifs_t1tend2z_nnja2026.yml`. IASI MetOp-C has not had
the test above.

## Error model and bias correction

Each sensor adds one term to the cost. For ob i and channel c, with the departure d = y − H(x) in K and the error σ:

```math
J_o = \sum_{i}\sum_{c \in \text{used}} \rho\!\left(\frac{d_{ic}}{\sigma_{ic}}\right),
\qquad
\rho(r) = \begin{cases} r^2 & |r| \le c_H \\ 2 c_H |r| - c_H^2 & |r| > c_H \end{cases}
```

Without `huber_c`, ρ(r) = r². A channel is used when the ob is screened in, is not withheld, its scene is allowed for the channel, and it passes the background check |d| ≤ `bg_check` × σ. The check is re-evaluated at every iteration of the minimization, as for psobs and raobs with `frozen_qc: False`.

**Bias, applied once when the obs are read** (the observation the cost sees is y = y\_o − BC − b):

- BC is GSI's bias correction from the replay, already in the obs file.
- `extra_bc` subtracts the decoder's own mean bias, b(channel, latitude band, day): the mean of (y\_o − BC) − H(x\_ERA5).
- `scene_bc` subtracts a linear model per scene and channel, Σ β\_k p\_k, whose predictors come only from the obs file: cloud (clw, clw²), scattering index, scan angle, Legendre terms in sin(lat), season and satellite offsets.

**Online bias correction** (`varbc`, `src/radiance_bias.py`). The cost sees y − Σ β\_k p\_k. β is one set per satellite,
scene (`by_scene`) and channel, constant over the window.

*When it is on.* A decoder trained on raw brightness temperatures needs it, and its bundle says so (`target: raw`, written
by radianced's `export_operator.py`). With such a bundle `varbc` is on, with the defaults, unless the config says
`varbc: False`, which logs a warning. With any other bundle it is off unless the config sets `varbc: True` or a block.

*Held-out sensors.* A `monitor_only` sensor has `varbc` only if the config asks for it. It is not in the cost, so its β
is fitted once per cycle to y − H(x\_a), after the minimization, and used from the next cycle on: a cycle's departures
are never corrected with their own fit, and the analysis never sees the sensor. The background check is made around the
fitted bias, starting from the median, since a raw decoder can be off by more than the check allows; `withheld` obs
are left out. After correction, the sensor checks the pattern and scatter of the analysis, not its mean: a mean error
of the analysis goes into β.

*Predictors* p\_k:

| name | what | default |
| --- | --- | --- |
| `1`, `scan`, `scan2`, `scan3` | offset; scan angle, squared, cubed | yes |
| `clw` | the ob's cloud liquid water, over ocean | ATMS |
| `si` | scattering index Tb(89) − Tb(165), 0 when negative, over ocean: ice cloud and precipitation | ATMS |
| `thick_1000_300`, `thick_200_50`, `thick_50_5`, `thick_10_1` | air mass: thickness of the layer between the two pressures (hPa), standardized; the layers the IFS uses | yes |

The thicknesses are computed at each ob from the background's T and q, once per window, and then held fixed, so the
analysis cannot change its own correction. The default takes the layers whose bottom and top are among the decoder's
temperature levels; naming a layer the decoder lacks is an error. They let the bias follow the air mass, but they also let
more of a model temperature bias into β; `anchor_channels` guards against that in long runs. `predictors` replaces the whole
list, so `['1', scan, scan2, clw, si]` (ATMS) and `['1', scan, scan2]` turn the air mass off. A state file saved with other
predictors is refused on restart.

- *In the window:* β is re-solved after every iteration by weighted least squares on the obs the cost uses, so it has no
  learning rate and lags the trajectory by one iteration. The solve ignores inter-channel correlations
  (`corr_r`), so for IASI β is a consistent estimate, not the minimizer of the cost.
- *Across cycles:* overlapping windows read an ob window / `dt_init` times, so the least-squares sums are scaled by
  `dt_init` / window and each ob counts once. The sums are carried to the next cycle and fade by a factor e over
  `timescale_days` (default 20 days): that is the memory of β.
  Each cycle writes `<date>_radiance_varbc_*.pt`; a restart reads it and stops if it is missing.
- `ridge_obs` pulls every coefficient towards 0 with the weight of that many obs.
- `anchor_channels` are never corrected. A broad, steady model bias looks the same as an obs bias, so without anchors
  β can absorb model drift.
- `lead_term` also fits a slope in lead time and drops it, so error that grows with lead stays out of β.
- `init` starts β from another run's state file.
- The diagnostics file gains `bias_background` and `bias_analysis`; `omb` and `oma` are after the correction.

**Error σ per ob.** With `oberr_model: none`, σ is the per-channel σ\_o: the bundle's, then `sigma_o` overrides, then `sigma_o_scale`. With `scene_cloud`, σ = σ\_o × r, r ≥ 1, set from the background once per cycle and held fixed:

- Over ocean, r ramps in the symmetric cloud amount C = (clw(y\_o) + clw(H(x\_b))) / 2, after Geer and Bauer (2011): r = 1 below c₀, the table's ramp ratio above c₁, linear between. Obs with C > `cloud_max` are not used.
- Over land, snow and sea ice, r is a per-scene ratio from `oberr_table`.

**Correlated R.** With `corr_r`, each scene has an inter-channel correlation matrix C, reconditioned to keep the unit diagonal:

```math
C' = \frac{C + \delta I}{1 + \delta}, \qquad \delta \text{ chosen so that } \operatorname{cond}(C') \le \texttt{corr\_cond\_max}
```

The departures are whitened with the Cholesky factor of C′, so the term is rᵀC′⁻¹r with r = d/σ. By default only obs that use every assimilated channel are whitened; the rest keep a diagonal R. With `corr_r_masked` (IASI, whose clear channels differ per ob), each ob is whitened over the channels it uses, with C′ restricted to them. This is exact, and the submatrix is never worse conditioned than C′.

## Design choices and the experiments behind them

**The configuration here is H2iRZ without its stratospheric channels.** `configs/config_test_aifs_t1tend2z_radiances.yml` (golden variant `rad`) takes the H2iRZ settings described below, with three changes made on 2026-12-24:

- ATMS 10–13 and the 36 IASI channels with at least half of their temperature sensitivity at 100 hPa and above are monitored, not assimilated.
- No `extra_bc`. Its tables are 15-day means against ERA5 over the period being cycled, end on 2015-06-15, and would not exist in real time.
- `scene_bc` on ATMS 5–7 is fitted on 2016 only, at all four times of day (`atms_scene_bc_2016_ch5-7.json`), so it can be used for any month of 2015.

*Why.* Cycled every 6 h from 2015-01-01, the H2iRZ set made the equator too cold at 70 hPa, by 2 to 3 K in places. The bias of these channels against the decoder on ERA5 varies by latitude and longitude inside the tropics and from month to month: static corrections fitted on other months (latitude, scene, air mass) removed only 2–7% of it. The channels also see layers too thick to resolve the alternating errors that grow. Ten-day runs, T1-TEND2Z (the last two without `extra_bc` and with the 2016 `scene_bc`):

| 2015-01-01 to 01-10 | no radiances | H2iRZ settings | 4 × σ on these channels | without them |
| --- | --- | --- | --- | --- |
| T at 70 hPa minus ERA5, 7.5°S–7.5°N, from 01-04 (K) | +0.70 | −1.00 | −0.39 | +0.18 |
| z500 RMSE vs ERA5, global, change from no radiances | | −22.2% | −23.1% | −23.3% |
| t50 RMSE vs ERA5, tropics, change from no radiances | | +16.6% | +11.9% | +9.3% |

All of January 2015 (124 cycles from a fresh start) confirms it:

| 2015-01-01 to 01-31 | no radiances | H2iRZ settings | this configuration |
| --- | --- | --- | --- |
| T at 70 hPa minus ERA5, 7.5°S–7.5°N, from 01-04 (K) | +0.93 | −1.00 | +0.30 |
| z500 RMSE vs ERA5, global, change from no radiances | | −27.5% | −28.1% |
| t50 RMSE vs ERA5, tropics, change from no radiances | | +12.5% | +9.7% |
| ps O−B at 120 h (obs not yet assimilated), global, change from no radiances | | +3.6% | +2.6% |

The cost is in the stratosphere outside the tropics: the 120 h fit to radiosonde temperatures above 100 hPa is 1.8% worse globally than with the H2iRZ settings (2.7% in the NH). The configuration was chosen on the first 10 days of the same month; 11–31 January alone gives the same picture, but no other season has been run. Record: `frolovsa/pr41-golden-2015` in lw4dvar-torch-experiments.

**The same channels with their bias corrected online** (golden variant `rad_varbc`, `configs/config_test_aifs_t1tend2z_radiances_varbc.yml`). ATMS and IASI enter as raw brightness temperatures, through decoders and error tables trained on raw brightness temperatures (radianced release `lw4dvar-raw-2026-12`, NOAA-PSL/radianced#2). The surface labels are the obs files' own, which call some open water near the poles bare ice. `varbc` starts from 0 and replaces both GSI's bias correction and `scene_bc`. AMSU-A is unchanged: held out, GSI-corrected. All of January 2015, 124 cycles, RMSE vs ERA5; brackets are 95% block-bootstrap intervals. The predictors are the defaults, air mass included:

| 2015-01-01 to 01-31 | `rad`, change from no radiances | `rad_varbc`, change from no radiances | `rad_varbc`, change from `rad` |
| --- | --- | --- | --- |
| z500, global | −28.1% | −28.4% | −0.4% [−0.7, −0.1] |
| z500, SH | −41.2% | −41.1% | +0.3% [−0.1, +0.7] |
| z500, tropics | −15.5% | −17.9% | −2.9% [−3.7, −1.9] |
| t850, global | −17.9% | −17.3% | +0.8% [+0.4, +1.2] |
| t250, global | −12.6% | −14.3% | −2.0% [−2.6, −1.2] |
| t250, SH | −20.9% | −24.4% | −4.5% [−5.5, −3.2] |
| t50, global | +5.6% | +6.9% | +1.3% [+0.4, +2.1] |
| t50, tropics | +9.7% | +11.8% | +2.0% [+0.7, +3.2] |
| q850, global | −26.0% | −26.2% | −0.2% [−0.3, −0.1] |

So the online correction does about as well as GSI's correction plus a table fitted against ERA5, and needs neither. It is slightly better for z500 and t250 and slightly worse for t850, t50 and surface pressure (+0.5%). SH z500 has the same RMSE but a larger mean error (−1.02 against −0.63 m). At 120 h, on obs not yet assimilated, the fit to surface pressure and radiosondes is within about 1% of `rad`; surface pressure is 2.8% worse than without radiances. What this does not show: it is one month, GSI's QC still selects the obs, and ERA5 is both the decoders' training state and the reference here. The stratospheric channels stay monitored only.

*Air mass.* The same month without the air-mass predictors (`scan3` and the four thicknesses) shows what they add. With them z500 is 0.9% better globally [−1.2, −0.5] and 1.6% better in the SH [−2.3, −1.0], and tropical t250 is 2.1% better [−2.4, −1.9]. NH t50 is 0.7% worse [+0.3, +1.1] and SH surface pressure 0.3% worse [+0.1, +0.5]. The global fit at 120 h, on obs not yet assimilated, stays within 0.7%, so the gain shows against ERA5 more than against independent obs.

### How H2iRZ was built

H2iRZ is the research branch's best cycled configuration on the T1 model, and "the candidate" in this section; its radiance settings are the release's. They were built one change at a time on cycled T1 runs. The biggest single gain came from going from 30 to 77 IASI channels (z500 −4.6%, every variable 4–6% better); the scattering screen did nothing and was dropped.

**The H2 ladder** (each run adds one change to the previous; cycled daily, 151 cycles 2015-01-01 to 05-31; analysis RMSE vs the 37-level ERA5, change vs the previous run, negative = better):

| Step | What changed | z500 GL | z500 SH | t850 GL | u250 GL | q850 GL |
| --- | --- | --- | --- | --- | --- | --- |
| gold → H2 | Cloud-aware ATMS decoder (input: the ob's own cloud retrieval), Jacobian-tuned, with its own tables | −1.5% | +2.7% | −4.5% | −0.2% | −0.5% |
| H2 → H2b | ATMS 6–7 detached from q; per-scene bias correction on ATMS 5–7 | −1.4% | −0.1% | −0.1% | −0.1% | +0.1% |
| H2b → H2i | IASI 30 → 77 channels | −4.6% | −7.2% | −5.3% | −5.3% | −4.6% |
| H2i → H2is | Scattering screen (`si_screen`) | +0.1% | +0.1% | +0.1% | +0.1% | −0.1% |

H2i then gained the radiosonde T bias table (H2iR) and the hydrostatic hand-off (H2iRZ); neither changes the radiance setup. Source: `a37tmp/strat_drift/h2_scorecard5.py`, cache `figures/h2/scorecard_5run.npz` (feature/lwatms); to be filed in the experiments repo.

**Each choice and its evidence:**

| Choice | Candidate value | Evidence | Record |
| --- | --- | --- | --- |
| Jacobian-tuned decoders | ATMS and IASI, λ = 10 | Cycled: z500 −6.0% at 6 h, −6.5% at 66 h (55 of 60 dates better). Cold-start windows: worse (t850 +5.9%). | `jac-decoder` |
| Cloud-aware ATMS decoder and its tables | H2 decoder | gold → H2 above: t850 −4.5%, z500 −1.5%, SH z500 +2.7%. | H2 ladder |
| q detached for ATMS 6–7, per-scene BC on 5–7 | `detach_q_channels: [6, 7]`, `scene_bc` | H2 → H2b: NH z500 −3.5%, the rest neutral. | H2 ladder |
| 77 IASI channels with masked correlated R | 77 channels, ocean\_clear | H2b → H2i: 4–7% better in every variable and region. | H2 ladder |
| Window channels act on the state over ocean | `window_state_scenes: [ocean_clear, ocean_cloudy]` | q850 analysis −12 to −15%, gone by 120 h; mass and wind neutral to slightly better. | `atms-cycled-arm-a` |
| Correlated R and per-channel σ | per-scene `corr_r`, cond 50; decoder σ for humidity channels | Best of the error-tuning sweeps; Desroziers fails with overlapping windows, so fresh-innovation bounds were used. | `atms-obs-error-tuning` |
| AMSU-A held out | `monitor_only` | Assimilated, it helped the SH but degraded tropical z500 (3.4 → 3.9 m). Held out, it is an independent check. | `atms-cycled-arm-a` |
| No scattering screen | `si_screen` off | H2i → H2is: neutral. | H2 ladder |

**Choices outside the H2 ladder** (from the lwatms notes and earlier session records on Ursa):

- **ATMS over snow and ice, kept** (`c13wh4_ns`, 2026-11-20: ch 5–7 restricted to open ocean with `channel_scenes`, restarted at day 89 of `c13wh4`). The NH polar warm z500 bias shrank (+5.3 → +4.2 m over days 90–120), so ATMS over snow and ice does push the analysis warm. But overall errors grew: SH polar z500 RMSE 15.5 vs 13.9 m, t850 1.84 vs 1.65 K, and NH polar t500 worse over days 120–150. Losing those obs costs more than their bias, so the candidate keeps all scenes and corrects the bias per scene (`scene_bc`).
- **ATMS ch 10–13 assimilated, with `extra_bc`.** The 1 hPa-top model holds their weighting functions. Against the M3 run without them, `c13wh4` brought 10 hPa T error vs ERA5 from 4.6 to 1.9 K and 1 hPa T from 5.4 to 3.1 K (days 100–110), with z500 about equal (7.2 vs 7.5 m). Caveat: `c13wh4` also added the weak-constraint jumps and warm hand-off, so this is not a clean single-change test. Channels 14–15 peak near or above the model top and stay monitored; why 8 and 9 are monitored is not recorded.
- **q detached above 250 hPa.** Not ablated. It comes from the decoder diagnosis (`integrate_atms_obs.md`, 2026-10-16): the decoder uses stratospheric q as a proxy (+1e-7 kg/kg of q at 50 hPa moved the window channels about 0.7 K), which would put spurious q increments at 100–200 hPa. The q70 decoders (no q input above 70 hPa) came from the same finding.
- **q detached for ATMS 6–7 rather than fixed in the decoder.** A decoder fine-tuned on per-channel q-Jacobians (H2c, 2026-11-23) fixed 6–7 but cost at least 10% of the fit to obs (validation ℓ\_y +10.6%; a LoRA variant +27%). The line was closed and detaching kept. The overall skill of 0.999 for 6–7 is dominated by the T part and hides the q error.
- **`huber_c: 1.5`, `bg_check: 4`.** Inherited from the first ATMS configuration (accept arm A) and not ablated. The error-tuning check found Huber is not switching obs off: 0.5–6% of obs lie beyond 1.5σ in ch 5, 6, 18, 19 and the windows, 6–15% in ch 7 and 20–22, against 13.4% for a Gaussian (`notes/obs_error_tuning.md`).
- **Snow is not reset from ERA5.** A snow reset (`gold_icesnow`) added nothing over the sea-ice reset.

**Land, snow and sea ice.** The candidate (H2iRZ) assimilates ATMS over all five scenes (ocean\_clear, ocean\_cloudy, land, snow, seaice). Over land, snow and sea ice it relies on these five settings:

- **Emissivity control z per ob** (`emis_control: per_obs`). It is fitted from the window channels 1–4, 16 and 17 with the state detached; the sounding channels see z but do not move it.
- **Window channels never act on the state there.** `window_state_scenes` is ocean only, so over land, snow and ice the window channels fit z and nothing else.
- **Inflated errors for the sounding channels, per scene** (`oberr_model: scene_cloud`). σ is multiplied by land / snow / sea-ice ratios from `oberr_table`: ch 5 × 3.4 / 5.2 / 2.9, ch 6 × 2.3 / 2.4 / 1.6, ch 7 × 1.2 / 1.3 / 1.3, ch 18 × 2.3 / 3.5 / 1.7, ch 22 about × 1. Stratospheric ch 10–13 get no scene inflation, since they see no surface.
- **Per-scene bias correction** on ch 5–7 (`scene_bc`).
- **Surface inputs held to ERA5.** Sea ice (`reset_ocean_vars: [siconc]`) and ocean skt (`reset_skt_ocean`) are reset from ERA5 every cycle, so the decoder's surface inputs do not drift. Snow is not reset.

IASI is used over clear ocean only. AMSU-A is read over all scenes but is monitor-only.

Evidence: the two-head design (z) cut ATMS 5–7 RMSE against obs by 39% over snow, 42% over sea ice and 25% over land, compared with a single-head decoder. In the cycled ATMS runs, window-channel O−A over land, snow and ice beat GSI's on the same obs (`atms-cycled-arm-a`).

## IASI channels

The release's IASI configuration assimilates 77 of the 175 channels in GSI's replay list: 30 stratospheric CO2
channels plus the 58 channels that carry the most information by degrees of freedom for signal, with 11 in both sets.
How they were chosen, and the decoder's accuracy on them, is in radianced `docs/lw4dvar_decoders.md`. IASI is used over open ocean only, on the channels
GSI's cloud QC marks clear (NaN `yobc_*` elsewhere, which the background check rejects), with the masked correlated R
(`corr_r_masked`), since the clear channels differ from ob to ob. The configuration here assimilates 41 of the
77 and monitors the other 36 (Design choices).

## Diagnostics

Each cycle writes one netCDF per enabled sensor, `<date>_<sensor>_diagnostics_<window>h<suffix>_<iterations>it.nc`, beside the ps and radiosonde diagnostics. Dimensions are `time` (obs slot times), `obs_slot` (index within a time, padded) and `channel` (1-based, the assimilated, monitored and emissivity channels).

| Variable | Dims | Meaning |
| --- | --- | --- |
| `observation` | time, obs\_slot, channel | y = y\_o − BC − bias corrections (K). |
| `background`, `analysis` | time, obs\_slot, channel | H(x\_b), H(x\_a) (K). |
| `omb`, `oma` | time, obs\_slot, channel | O−B, O−A (K). |
| `used` | time, obs\_slot, channel | Screened, passes the background check at x\_b, not withheld. |
| `analysis_used` | time, obs\_slot, channel | The same, re-evaluated at the analysis. |
| `screened` | time, obs\_slot | Real ob with finite H(x\_b); clear-ocean obs also need all-ocean neighbours. |
| `withheld` | time, obs\_slot | In the 20% kept out of J. |
| `scene` | time, obs\_slot | Scene index (the `scenes` attribute names them; −1 = padding). |
| `latitude`, `longitude`, `sat_id` | time, obs\_slot | Location and satellite. |
| `sigma_o` | channel | Per-channel σ\_o (K). |
| `sigma_obs`, `cloud_sym` | time, obs\_slot, (channel) | Per-ob σ and symmetric cloud, with `scene_cloud` only. |
| `zeta` | time, obs\_slot, emis\_pc | Analysis emissivity control in prior-std units (z = ζ σ\_k), with `per_obs` only. |

Reading it:

- Fit to the assimilated obs: compare std(O−A) with std(O−B) over `used`.
- Independent check: the same on `withheld` obs and on monitored channels or a `monitor_only` sensor. Those obs never enter J, so a drop in O−A there is a real improvement.
- Mean O−B by scene and latitude band shows the bias that `extra_bc` and `scene_bc` are meant to remove.

The file's attributes record the bundle, channel sets, scenes, `huber_c` and the window, so a file can be read on its own.

The loss history (`<date>_loss_latent_<window>h<suffix>_<iterations>it.json`) has `all_loss_rad`: per epoch and per sensor in J, the radiance Jo of each obs slot, as `all_loss_raobs` has for radiosondes. The emissivity control's penalty is not in it. It is null without radiances.

## Known limits

- **Learned Jacobians.** The decoder's q sensitivity is too large in places (ATMS 6–7: 2–8× CRTM's), hence the q detaching. Jacobian fine-tuning against torch-CRTM (the `jac` decoders) reduces this. Users should always use a `jac` decoder (Jacobian-tuned). What is left: K comes from clear-sky ocean only, so over land, snow and sea ice the Jacobian is not constrained.
- **Land, snow and sea ice.** The Jacobian over these surfaces is not constrained, because torch-CRTM has no microwave land, snow or ice emissivity. How the candidate handles these scenes is under Design choices.
- **Training period and test period.** A decoder must not be scored on months it was trained on. The 2015–16 IASI and AMSU-A decoders exclude only Jan–Feb 2015, so runs from March to June 2015 overlap their training data. The release manifest lists each decoder's training and held-out months. Before choosing a test period, always check the manifest and pick months outside the decoder's training data.
- **New satellites.** A satellite the decoder never saw can only be mapped to a similar one with `sat_alias`. For NOAA-20 and MetOp-C this costs nothing once `varbc` has their bias (see "Obs without a GSI run"); NOAA-21 and IASI MetOp-C have not been checked.
- **Bias tables are tied to one decoder and one model.** `extra_bc`, `scene_bc`, `oberr_table` and `corr_r` are fitted for one decoder against ERA5 (the release's against T1's training zarr, i.e. ERA5 on the 37 levels T1 and T2 share). They have not been refit for T2; changing the decoder, or a model whose state differs from ERA5 by more than T1's, means refitting them (radianced `scripts/lw4dvar_tables/`).
- **`varbc` can absorb model bias.** No channel is an anchor in the `rad_varbc` configuration, so a broad, steady model bias can go into β. No drift was seen in one month; longer runs have not been done.
- **Stratosphere.** With the channels above left out, radiances add little there, and t50 in the tropics and the NH is still worse than without radiances. Using them again needs a bias estimate that follows their bias in space and time.

## Tests

`tests/radiance/` runs in `make check` on CPU with a synthetic decoder bundle, synthetic obs files and the toy model
(no decoder files, no GPU):

- `test_radiance_operator.py`: the operator against a written-out reference, input assembly, the q top-level fill,
  the clw clip, gradient vs finite differences, the adjoint dot-product test, bundle versions, and the hashes of the
  two copied radianced files.
- `test_radiance_reader.py`: config parsing and validation, the backend guard, slot assignment, scenes, `sat_alias`,
  `extra_bc`, `scene_bc`, the all-ocean-neighbour screen, the background check, `channel_scenes`, the
  `scene_cloud` errors, the correlated-R reconditioning, the Huber norm, and that the template documents every key.
- `test_radiance_cost.py`: the gradient of `compute_loss_4dvar` with radiances against finite differences for every
  option that changes the cost's code path (plain, Huber, correlated R, masked correlated R, `scene_cloud`,
  `channel_scenes`, sigma overrides, emissivity control with `window_state_scenes`; ~1e-8, tolerance 1e-6), a planted
  bug the gate must catch (radiance gradient lost: 0.98), the emissivity control's split gradient, `detach_q_channels`
  and withheld obs.
- `test_radiance_solver.py`: `compute_optimal` and `save_trajectory_diagnostics` end to end (the emissivity control
  as its own optimizer group, `monitor_only` out of the cost, the per-sensor netCDF, the background pass reused).

These check the plumbing and the math, not radiances: the real decoders and obs are checked by a GPU run (one T2
cycle, compared with the research branch), recorded in the experiments repo.
