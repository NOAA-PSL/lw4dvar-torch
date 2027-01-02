#!/bin/bash
# diagnostics/forecast_verif.py on a GPU node; submit from the repo root, arguments are passed on, e.g.
#   sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf -t 01:00:00 \
#     slurm/run_forecast_verif.sh CONFIG OUT --runs NAME=RUNDIR --cycles 2025-12-09T06
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/aifs3_env.sh
"$PY" -u diagnostics/forecast_verif.py "$@"
