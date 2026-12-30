# The candidate config

`configs/candidate.yml` is the configuration we stand behind. Every
experiment starts from it. An experiment ends *adopted* (a PR changes the
candidate) or *abandoned*. The other things `main` keeps are in
`CAPABILITIES.md`.

## What it is

| | |
|---|---|
| Model | T1-TEND2Z step 100000: 37-level O96 AIFS (`model_backend: aifs`) |
| Observations | surface pressure; radiosonde t, u, v, q; ATMS and IASI radiances. AMSU-A is read and scored but held out of the cost |
| Radiance bias | estimated online from raw brightness temperatures (`varbc`), starting from 0 |
| Window | 5 days, 6-h slots, 50 iterations |
| Cycling | every 6 h, with the hydrostatic reset of z and sp after each analysis |
| Weights and penalties | observation-density weights (10 deg), `jc_ps_weight` 25 |
| Period | January 2015, 124 cycles |
| Off | weak constraint, aircraft |

It is variant `rad_varbc` of case `jan2015` in the T1-TEND2Z golden harness
(`docs/golden_t1tend2z.md`).

## Why these choices

- **Radiances.** The largest measured gain: z500 RMSE against ERA5 is 28%
  lower than with surface pressure and radiosondes alone (table below).
- **Online bias correction** rather than GSI's correction plus a table fitted
  to ERA5: about the same scores, and it needs neither (`docs/radiances.md`).
- **Weak constraint off.** Skill is mixed: in 70 daily cycles NH z500 improved
  by 17.5%, but tropical z500 was 20% worse and t850 28% worse
  (`docs/golden_t1tend2z.md`).
- **Aircraft off.** The code is on `main`, but no month has been scored yet.
- **January 2015** rather than December 2025: the radiance files exist for
  2015 only.

## Baseline

January 2015, 124 cycles, analysis against ERA5, bias / RMSE, scored by
`diagnostics/score_cycling.py` (z500 m, t K, q850 g/kg, wind m/s, sp hPa). The
last column is the change in global RMSE from the same month with surface
pressure and radiosondes only (variant `all`).

| | NH | TR | SH | GL | GL vs `all` |
|---|---|---|---|---|---|
| z500 | 0.26 / 5.87 | 0.65 / 3.44 | -1.02 / 5.36 | -0.04 / 5.00 | -28.4% |
| t850 | -0.03 / 0.84 | -0.04 / 0.71 | 0.03 / 0.82 | -0.02 / 0.79 | -17.3% |
| t250 | 0.05 / 0.68 | 0.04 / 0.46 | -0.01 / 0.69 | 0.02 / 0.62 | -14.3% |
| t50 | -0.08 / 0.92 | -0.29 / 1.44 | -0.06 / 0.72 | -0.14 / 1.07 | +6.9% |
| q850 | 0.03 / 0.66 | 0.02 / 1.34 | 0.08 / 0.97 | 0.05 / 1.04 | -26.2% |
| u250 | -0.06 / 2.22 | 0.19 / 2.76 | -0.02 / 2.28 | 0.04 / 2.43 | -14.0% |
| v250 | 0.00 / 2.25 | -0.18 / 2.73 | -0.01 / 2.31 | -0.06 / 2.44 | -14.1% |
| sp | -0.06 / 0.65 | 0.08 / 0.43 | -0.06 / 0.56 | -0.01 / 0.55 | -16.5% |

Provenance:

- GPU: MI300X, 10.7 h. A GH200 or H100 run differs slightly, so compare on
  MI300X or rerun the baseline.
- Scores: `/scratch4/BMC/gsienkf/Sergey.Frolov/varbc/pr50_old_air/month/air/rad_varbc/scores.json`;
  the `all` month: `/scratch4/BMC/gsienkf/Sergey.Frolov/golden_pr41/ref2015/all/scores.json`.
- The run's config equals the harness's on `main` at b7e8292, output paths
  aside.

## Known limits

- One month, one season.
- ERA5 is the reference here and also what the model and the radiance decoders
  were trained on. AMSU-A is the held-out check.
- t50 is worse than without radiances.
- No channel anchors the bias correction, so it can absorb a steady model bias.
- The decoders, their tables and the radiance files are in a personal
  directory on Ursa, with no checksum. The model checkpoint has one.

## An experiment against it

1. Copy `configs/candidate.yml`; give the copy its own `exp_name` and `rpath`,
   and change only what the experiment changes.
2. Write the prediction in the experiment's README (rule 7 in `CLAUDE.md`).
3. Run it on an MI300X and score it:

   ```
   sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf -t 16:00:00 \
       slurm/run_aifs3.sh configs/<copy>.yml
   python diagnostics/score_cycling.py output/<exp_name> scores.json
   python diagnostics/compare_scores.py scores BASE/scores.json scores.json --labels candidate EXP --out report/exp
   ```

## Changing it

The harness writes the file, so the GPU test and the candidate stay the same
thing. A PR that changes it:

1. changes `CANDIDATE` or `config()` in `tests/gpu/aifs_t1tend2z_golden.py` and
   runs `python tests/gpu/aifs_t1tend2z_golden.py configs`;
2. shows `make config-diff CONFIG=configs/candidate.yml` if a default changed;
3. shows the month's scores against the baseline above, and replaces the table.

## What tests it

- `make check`: the file equals the harness's config and loads. The operators,
  bias correction and cost it uses are tested on the toy model with synthetic
  observations (`tests/radiance/`, `tests/math/`, `tests/golden/`), but not
  with the candidate's own settings.
- On a GPU: `tests/gpu/aifs_t1tend2z_golden.py run rad_varbc --case jan2015`
  runs two cycles, and `compare` checks them against `main`'s. There is no
  frozen golden file for it.
