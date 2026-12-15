# PR plan: landing feature/lwatms on main as sequential PRs

Draft, 2026-12-06; radiance plan added 2026-12-11. Replaces the 2026-11-01 draft (in git history).
- Rules: `notes/merge_plan.md`. One `make check` gate, PRs of about 400 lines, agents open PRs and humans merge,
  result claims link their runs.
- Merge work starts the week of 2026-12-07.

## Where things stand

**Main has landed what the old plan's PRs 1 and 3 asked for:**
- CI and `make check` (#21), the math gates on a toy model (#23), golden outputs (#28) and a mini-ACE2 smoke job.
- The parquet ps reader (#26) and the radiosonde reader (#29).
- Also on main: `jc_z_weight` (#27), latent `jb_samples` (#16), the `aifs3` backend, the JAX backend, the dry-mass
  fixer, and the move of the solver into `src/`.

**Our side:**
- feature/lwatms is 13 commits on a base 144 commits behind main.
- Compared with that base, the solver utils grew from 1,937 to 4,054 lines. About 1,300 lines are new functions;
  the rest is growth in `compute_optimal` (267 → 602) and `compute_loss_4dvar` (144 → 282).
- A trial merge gave 17 conflicting files, 57 hunks in utils alone. Merging whole is not an option. We rebuild each
  feature on main, as before.

**The system to land is the gold candidate, H2iRZ** (`config_a37_r2t1_h2irz`). It uses:
- **Model:** the `aifs37` backend with the T1 checkpoint.
- **Cycling:** daily, with restart, 96 h windows.
- **Weak constraint:** 24-hourly jumps, `warm_start`, `warm_handoff`.
- **Hand-off steps:** `z_rebuild` with `hydrostatic_z`, and `reset_skt_ocean` with `reset_ocean_vars`.
- **Ps obs:** `use_source_error`.
- **Radiosondes:** T, q, u, v with a static T bias table.
- **ATMS:** scenes, per-obs emissivity, `scene_cloud` error, `extra_bc`, `scene_bc`, `corr_r`, Huber, `detach_q`,
  `window_state_scenes`.
- **IASI:** 77 channels with `corr_r_masked`.
- **AMSU-A:** `monitor_only`, a held-out check.

## Decisions taken

1. **Radiosondes:** use main's implementation and defaults (JEDI-consistent error and QC, RH×qsat q error,
   UFO bg_check). Our static T bias correction becomes an option on top: `observations.raobs.t_bias_table`.
   Our `q_error_g_kg` and `q_bg_check` are dropped. Consequence: the main-based candidate is not bit-identical to
   today's H2iRZ, so it needs its own baseline run (step 4 below).
2. **Production stays on feature/lwatms** until the candidate PR (PR 11) merges. The live checkout runs the chain,
   so all PR work happens in separate worktrees off `origin/main`.

3. **Candidate model: T1** (2026-12-07). The candidate config uses the `aifs37` backend with the T1 checkpoint.
   Tables fitted against ERA5 use T1's training data, the 37-level O96 zarr.
4. **Data tables in git** (2026-12-07, decision (c) for tables): small JSON tables go in plain git under
   `data/obs_tables/`, each with its provenance in `data/obs_tables/README.md`, stored as strict JSON (`null`, not
   `NaN`). The first one, `raob_tbias_2016.json` (320 kB), is in PR 1 (#34). The decoder bundles are still open.

5. **PR 2 design** (2026-12-07, decision (b)): T1 runs as a subclass of main's `AIFS3Model` in the `aifs3` env, not as a
   separate `aifs37` backend. PR 2 also carries the resets T1 needs for cycling: sea ice with skt, and snow (off by default).
6. **Weak constraint and hand-off land together** (2026-12-07): the golden run only ever uses both, so main supports only
   that combination, tested by one cycling test. Old PRs 3 and 4 become one PR.

## Decisions still needed

- **(a) Ps defaults.** Main's ps time tolerance is 0.5 h; ours is dt_obs/2 = 3 h, which keeps about 6× more obs.
  Main's `quality_mark_max` is 4; ours is 3. Recommended: keep main's defaults in code and set 3 h and 3 explicitly
  in the candidate config.
- **(b) The 37-level backend.** A separate `aifs37` backend (today's code, smallest diff), or a mode of main's
  `aifs3`? Recommended: separate now, fold in later. The T1/A2 checkpoints load from the training zarr, not
  anemoi-inference's IC path.
- **(c) Where data tables live.** Tables settled (decision 4 above); bundles still open.
  - The candidate needs about 1.9 MB of JSON tables: the raob T bias, the z-rebuild correction, and the ATMS/IASI
    error, correlation and bias tables.
  - It also needs three decoder bundles of about 2.3 MB each.
  - Recommended: tables under `data/obs_tables/` in git; bundles stay on Ursa, referenced by path, and tests use
    synthetic bundles.
- **(d) Reviewers per PR.** Bo for the raob PR; Jeff for the weak-constraint and hand-off PRs.

## The PR sequence

Every PR:
- branches from current `origin/main`;
- puts the feature behind a config key that defaults to off, so existing configs don't change;
- adds its tests to `make check`.

"Gate" below means those tests. Sizes are estimates of real diff (code + tests).

| # | PR | Contents | Size | Gate | Depends on |
|---|---|---|---|---|---|
| 1 | Raob T bias option | `raob_tbias.py` (station × level × solar-class table, ln p interpolation); hook in `src/raobs_parquet.py` and `get_raobs`; config key `t_bias_table`; `tools/raob_tbias/fit_raob_tbias.py` | ~300 | known table on a hand-made archive → exact corrected T; off → identical to main; solar-class edges | — |
| 2 | 37-level AIFS (T1) on main's `aifs3` | `AIFS3ZarrModel` (subclass of main's `AIFS3Model`): ICs, truth and loaded forcings from the checkpoint's own training zarrs (`training_zarr.py`, `exp.aifs_ic_source: training_zarr`); `aifs_attention` fix for `AIFS3Model`; `reset_ocean_vars: [siconc]` with `reset_skt_ocean`; `reset_all_vars` (snow, off by default); `config_test_aifs37.yml` | ~590 | reader on tiny zarrs; reader == anemoi-datasets on T1's join (done, exact); GPU: same forecast/gradient as feature AIFS37Model, one window J falls | decision (b): subclass (2026-12-07) |
| 3 | Weak-constraint cycling (old PRs 3 + 4) | `exp.weak_constraint` (`every_hours`, `learn_rate_factor`, `weight_decay`); jumps always carried and shifted cycle to cycle, the +dt_init jump in the next IC (no `warm_start`/`warm_handoff` flags, no non-hand-off step placement); jump state across restarts. Not ported: `prior_dir`, `node_scale`, `control_prior`, `wc_prior_state` | ~650 | one toy cycling test of the combination (carry, shift, hand-off, restart == no restart) with a golden output; FD of the full WC cost gradient with a planted bug (jump one step late); zero jumps == strong constraint | — |
| 4 | (merged into 3) | `reset_skt_ocean` + `reset_ocean_vars` moved to PR 2; `tools/cycling/` (chain_job, chain_next) is Ursa job plumbing: separate PR or off main | — | — | — |
| 5 | Hydrostatic hand-off | `hydrostatic_rebuild.py`, `exp.z_rebuild`, `exp.hydrostatic_z`, `fit_zrebuild_correction.py` | ~300 | isothermal column: exact z; rebuild of a hydrostatic state == identity; `sp_from_z` inverts logpinterp; below-ground levels untouched | 3 |
| 6 | Radiances: ATMS, AMSU-A, IASI (old PRs 6–9, see "PR 6 in detail") | operator, reader, cost term, per-obs emissivity control, errors and bias, `channel_scenes`, diagnostics saver | ~1,400 + ~500 tests | see "PR 6 in detail" | radianced companion PR for the bundles and tables (not for its tests); rebase after 3 |
| 7–9 | (merged into 6) | — | — | — | — |
| 10 | Verification | `diagnostics/forecast_skill.py` (ERA5, raob, conv and aircraft O-F, below-ground masks, `npz:` external source), `convobs_parquet.py`, `sfcobs_parquet.py`, `gsi_convinfo.py` | ~900, split 10a readers / 10b scoring | pooled-rms and below-ground mask unit tests on synthetic data; readers on hand-made parquet | — |
| 11 | Candidate config | `configs/candidate.yml` (H2iRZ on main: main raobs + T bias, pinned ps settings), the data tables (decision c), `CAPABILITIES.md` | ~150 + tables | candidate parses; its smoke passes on the toy backend with synthetic obs | 1–6, radianced release |

**Order.** The hydrostatic hand-off (PR 5) comes straight after cycling (PR 3, which now includes the hand-off), because it is what makes cycled runs
behave: without it, z and sp drift (H2iR: sp error reaching 12 hPa north of 65°N; H2iRZ holds about 0.6 hPa).
After PRs 1–5, main can run well-behaved cycling with ps and radiosondes. The MW stack (6–9) then adds radiances to
a system that already cycles.

**Parallel tracks.** PRs 1, 2, 3, 6, 10 and the radianced release are independent and can be open at once. The core of PR 5
(`hydrostatic_rebuild.py` and its tests) is pure numpy and can be opened alongside 3; its hook into the hand-off
rebases on 4. The solver PRs touch the same cost function and `compute_optimal`, so they merge in order
3 → 5 → 7 → 8, each rebased on the last (old PR 4 is folded into 3).

Suggested first week: 1 (small, sets the pattern), 3, 5 (core), and 6.

## PR 6 in detail: radiances (decided 2026-12-11)

One PR for the whole radiance capability: ATMS, AMSU-A and IASI with the two-head decoder operator, everything
the candidate (H2iRZ) uses. It replaces old PRs 6–9. Everything is behind `observations.<sensor>.enabled`
(off by default), so existing configs and the golden outputs stay unchanged.

**Size and review.** About 1,400 lines of code plus 500 of tests, roughly 4× the merge-plan rule. It is
reviewed by commit, each commit passing `make check`:
operator → reader → cost term → emissivity control → errors and bias → diagnostics.
If reviewers object, the same commits split into three stacked PRs.

| Commit | Contents (from feature/lwatms) | ~lines |
|---|---|---|
| operator | `obs_atms_operator.py` → `src/obs_radiance_operator.py` (an identical copy of radianced's `atmsdec/operator.py`, header names the radianced commit) | 200 |
| reader | `get_atmsobs` and helpers → `src/radiance_obs.py`: per-cycle parquet → obs slots, scenes, read-time screens, withheld obs, `sat_alias` | 350 |
| cost | radiance term in `compute_loss_4dvar`: Huber, bg check, `monitor_only`, `detach_q_above_hpa` / `detach_q_channels`, `window_state_scenes`, `channel_scenes` | 170 |
| emissivity | per-obs control `z` and its learning rate in `compute_optimal` | 80 |
| errors and bias | `scene_cloud` + `oberr_table`, `sigma_o`, `extra_bc`, `scene_bc`, `corr_r` / `corr_r_masked` / `corr_cond_max` | 300 |
| config + diagnostics | config parsing, `config.yml.template`, `save_atms_diagnostics`, user docs | 280 |

**Naming.** Internals become `rad_*` / `RadianceOperator` (IASI is not microwave); the user config stays
`observations.atms|amsua|iasi`.

**Left out:** `si_screen` (H2is test, not in the golden run) and layer decoders (need the parked `aifsml`
backend). Builders of obs files, bundles and tables move to radianced (below).

**Gates** (all on synthetic bundles built at test time, no Ursa files, no GPU):
1. Operator: forward == plain reference; Taylor test of Tb wrt fields and `z`; adjoint dot-product.
2. Reader on hand-made parquet: slot assignment at the ±tol edges, scene and screen masks, withheld obs never
   in J, `sat_alias`.
3. Cost on the toy model with a synthetic sensor: FD of J wrt the control and `z`, which must catch a planted
   one-slot time shift; `monitor_only` leaves J bit-identical; no sensor enabled → golden outputs unchanged;
   `channel_scenes`: a channel limited to `[ocean_clear]` contributes to J only there and is still in O-B / O-A
   elsewhere.
4. Errors: whitened cost == rᵀC⁻¹r exactly; masked == full when all channels are used; conditioning cap; Huber
   continuous at c.
5. Single-ob toy analysis moves toward the ob by the B/R ratio.

**GPU check** (check 3 below): one H2iRZ cycle (2015-01-10) on the PR branch with radiosondes off reproduces
feature/lwatms's radiosondes-off reference, J to 1e-6 relative or a stated reason. Prediction in the
experiments repo first.

## Companion PR in NOAA-PSL/radianced: decoder release for lw4dvar

radianced produces the bundles; lw4dvar consumes them. The contract between them: the bundle format
(`twohead/2`), the obs-file schema, the table formats.

1. **One operator:** `atmsdec/operator.py` brought up to lw4dvar's multi-sensor version (they had drifted by
   about 130 lines); lw4dvar keeps an identical copy.
2. **One exporter:** `export_mw_bundle.py` folded into `scripts/export_operator.py` (any sensor, 14 or 37
   levels, `clw_obs`, satellite one-hot), keeping its forward check (to 1e-3 K, z = 0 and random z).
3. **Release manifest** `releases/lw4dvar/manifest.json`, per bundle: sensor, file, sha256, bundle version, run
   and radianced commit, training period and held-out months, Jacobian fine-tune (λ), input levels, the
   ERA5 / zarr trained against, default channel sets.
4. **The tables of each decoder** (`oberr_table`, `corr_r`, `extra_bc`, `scene_bc`) ship in its release,
   since each is fitted to one decoder; their builders (`atms_cloud_error.py`, `atms_decoder_error.py`,
   `iasi_decoder_error.py`) move to radianced. This settles decision (c) for the radiance tables.
5. **One obs builder:** `build_lw4dvar_obs.py` + `build_mw_obs.py` → one script for all sensors, with
   `docs/lw4dvar_obs_schema.md`.
6. **Files:** three candidate bundles (2.3–2.6 MB each) + tables ≈ 9 MB per release.
7. **Tests** (radianced's first): export a tiny random two-head model → load → forward matches; manifest
   sha256s match.

Candidate bundles: ATMS `atms_twohead_clwobs_no15h1_t1jac_s1.pt`, AMSU-A `amsua_twohead_a1q70_s1.pt`, IASI
`iasi_twohead_a1q70_jac10_s1.pt` (under radianced `outputs/`).

Order: lw4dvar PR 6 does not wait for this PR (synthetic bundles). Any lw4dvar PR that points at the released
decoders (PR 11) merges only after it.

**Open for these two PRs:**
- (i) One ~1,900-line PR reviewed by commit (fallback: three stacked PRs)? Recommended: yes.
- (iv) Reviewer of PR 6.
- (v) Provenance, decided 2026-12-11: **the radianced release PR merges before any lw4dvar PR that uses its
  decoders** (in practice PR 11). The manifest cites radianced `main` commits; the training code on `aifs37-data`
  comes to `main` through the release PR (or ahead of it), and the training commit is also tagged
  (`decoders-lw4dvar-2026-12`).
- (vi) Where the files live: GitHub release assets with a login-node fetch script (recommended), plain git, or
  Ursa paths only.
- (vii) Reviewer of the radianced PR.
- Documentation: written together with the user, before review (see the user-doc outline in the PR).

## Checks across the stack (GPU, outside CI)

1. **Freeze a reference now**, on feature/lwatms: one H2iRZ cycle (2015-01-10), with the J trace per iteration, the
   window-end state and the obs diagnostics. Run three variants: as configured, with radiosondes off, and ps only.
2. **After PR 5**, a ps-only H2iRZ cycle (radiances and radiosondes off) on main must reproduce the same cycle on
   feature/lwatms. Target: J to 1e-6 relative, or a stated reason. So the reference set needs a ps-only variant too.
   - Then a 2-week ps + raobs cycling run on main, to confirm the cycling is well behaved: sp and z500 vs ERA5 stay
     flat, as in H2iRZ.
3. **After PR 6**, the main-based branch with radiosondes off must reproduce the radiosondes-off reference (all
   radiances on). Then one cycle with main's raobs + T bias. The J and raob O-B differences should be explained by
   the raob change only.
4. **Before PR 11 merges**, a 31-day cycled baseline of the candidate (2015-01-01 to 01-31, about 31 GH200
   jobs). Merge-plan rule 7 applies, so the prediction goes in the experiment note first. Prediction: z500 vs ERA5
   within ±0.2 m of H2iRZ's 4.8 m; aircraft T/wind O-F within 2%.
   - A clear gain or loss is a finding to explain, not a blocker. The candidate is still the best we have.

## What stays off main

Kept on archive branches and recorded in the experiments repo:
- **Model experiments:** the `aifsml` layer backend (parked), `strat_relax`, the static tendency correction
  (`model_correction`), PIT / multiple shooting.
- **Training-side tools:** the adjoint-quality battery and the A2 fine-tuning tools.
- **Our old raob options:** `q_error_g_kg` and `q_bg_check` (superseded by main), `control_prior` (the candidate
  uses `weight_decay`; main has `jb_samples`), and `fg_cache`.
- **One-off scripts and data:** one-off analysis scripts, all of `a37tmp/`, experiment configs other than the
  candidate, and `figures/`.
- Unused MW options (`si_screen`, `channel_scenes`, layer decoders) stay out unless someone names them a capability.

## Open questions

1. Decisions (a) to (d) above.
2. Does anyone want `jb_samples` and our jump `weight_decay` unified now, or later?
3. How long do we keep feature/lwatms alive after PR 11? Suggested: frozen once the candidate baseline (check 4)
   reproduces, then tagged `archive/feature-lwatms`.
