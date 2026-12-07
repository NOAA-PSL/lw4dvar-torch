# PR plan: landing feature/lwatms on main as sequential PRs

Draft, 2026-12-06. Replaces the 2026-11-01 draft (in git history).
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
| 6 | MW operator | `obs_atms_operator.py` (two-head bundle loader, any channel count), `export_mw_bundle.py`, `build_mw_obs.py`, `MW_SENSORS` config schema, the `get_mwobs` reader | ~450 | synthetic bundle (seeded, built at test time): forward == reference; Taylor and adjoint dot-product of H; planted bug | — |
| 7 | MW in the cost | scenes, background check, per-obs emissivity control, Huber, `detach_q_above_hpa` / `detach_q_channels`, `window_state_scenes`, `monitor_only`; MW diagnostics saver | ~500 | toy model with a synthetic MW sensor: FD of J; single-ob analysis moves toward the ob; monitor_only leaves J unchanged | 6 (rebase after 3) |
| 8 | MW errors and bias | `scene_cloud` error model, `extra_bc`, `scene_bc.py`, correlated R (`corr_r`, `corr_cond_max`, `corr_r_masked`) | ~450 | whitened cost == rᵀC⁻¹r exactly; masked == full when all channels are used; conditioning bound | 7 |
| 9 | Sensors: ATMS, AMSU-A, IASI | sensor entries, default channel sets, `sat_alias`; IASI with masked correlated R | ~150 | config tests; IASI > 30-channel masked R exactness | 8 |
| 10 | Verification | `diagnostics/forecast_skill.py` (ERA5, raob, conv and aircraft O-F, below-ground masks, `npz:` external source), `convobs_parquet.py`, `sfcobs_parquet.py`, `gsi_convinfo.py` | ~900, split 10a readers / 10b scoring | pooled-rms and below-ground mask unit tests on synthetic data; readers on hand-made parquet | — |
| 11 | Candidate config | `configs/candidate.yml` (H2iRZ on main: main raobs + T bias, pinned ps settings), the data tables (decision c), `CAPABILITIES.md` | ~150 + tables | candidate parses; its smoke passes on the toy backend with synthetic obs | 1–9 |

**Order.** The hydrostatic hand-off (PR 5) comes straight after cycling (PR 3, which now includes the hand-off), because it is what makes cycled runs
behave: without it, z and sp drift (H2iR: sp error reaching 12 hPa north of 65°N; H2iRZ holds about 0.6 hPa).
After PRs 1–5, main can run well-behaved cycling with ps and radiosondes. The MW stack (6–9) then adds radiances to
a system that already cycles.

**Parallel tracks.** PRs 1, 2, 3, 6 and 10 are independent and can be open at once. The core of PR 5
(`hydrostatic_rebuild.py` and its tests) is pure numpy and can be opened alongside 3; its hook into the hand-off
rebases on 4. The solver PRs touch the same cost function and `compute_optimal`, so they merge in order
3 → 5 → 7 → 8, each rebased on the last (old PR 4 is folded into 3).

Suggested first week: 1 (small, sets the pattern), 3, 5 (core), and 6.

## Checks across the stack (GPU, outside CI)

1. **Freeze a reference now**, on feature/lwatms: one H2iRZ cycle (2015-01-10), with the J trace per iteration, the
   window-end state and the obs diagnostics. Run three variants: as configured, with radiosondes off, and ps only.
2. **After PR 5**, a ps-only H2iRZ cycle (radiances and radiosondes off) on main must reproduce the same cycle on
   feature/lwatms. Target: J to 1e-6 relative, or a stated reason. So the reference set needs a ps-only variant too.
   - Then a 2-week ps + raobs cycling run on main, to confirm the cycling is well behaved: sp and z500 vs ERA5 stay
     flat, as in H2iRZ.
3. **After PR 9**, the main-based branch with radiosondes off must reproduce the radiosondes-off reference (all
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
