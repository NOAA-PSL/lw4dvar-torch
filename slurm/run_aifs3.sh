#!/bin/bash
#SBATCH -J lw4dvar_aifs3
#SBATCH -o lw4dvar_aifs3.out
#SBATCH -e lw4dvar_aifs3.err
#SBATCH --account=gpu-ai4wp
#SBATCH -t 01:00:00
#SBATCH --partition=u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96g
#SBATCH --qos=gpu

# Resolve the repo root regardless of where `sbatch` was run from: SLURM
# copies this script to a spool dir before executing it, so $0 points there,
# not here. scontrol's Command is what was passed to sbatch -- relative to
# the job's initial cwd (always the submission dir) when sbatch was given a
# bare relative filename -- so resolve it with readlink -f before any cd.
SCRIPT=$(readlink -f "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'Command=\S+' | cut -d= -f2)")
cd "$(dirname "$(dirname "$SCRIPT")")"

# AIFS checkpoints trained with the multi-dataset anemoi API (anemoi-models
# 0.19, anemoi-inference 0.12) -- e.g. the 1-degree aifs2-1deg-ic1 -- run in
# the aifs3 env, where get_model() picks aifs3_model.AIFS3Model. Its torch
# (2.10, CUDA 12.9) is a conda-forge build that ships its own CUDA runtime, so
# no conda activation is needed: call the env's python directly. ERA5
# ICs/verification must already be in exp.ic_cache (aifs3_ic.py only reads
# the cache).
#
# Triton (used by anemoi-models' graph-attention kernel) compiles a small
# CUDA driver-API helper with the system gcc on first use and needs cuda.h,
# which the conda env doesn't ship -- the cuda module provides it via CPATH.
# Other partitions (MI300X, GH200): slurm/aifs3_env.sh.
AIFS3_DEFAULT_PYTHON=/scratch4/BMC/gsienkf/whitaker/conda/envs/aifs3/bin/python
source slurm/aifs3_env.sh
CONFIG=${1:-configs/config_test_aifs3.yml}
# AIFS3_PYTHON: another interpreter for checkpoints that need one. The 37-level
# T1 family (aifs-r2-t1, T1-TEND2Z) pickles classes from S. Frolov's
# anemoi-core fork: use the aifs3-r2t1 venv, a frozen snapshot of that
# models/ package on top of aifs3 (--system-site-packages):
#   AIFS3_PYTHON=/scratch4/BMC/gsienkf/whitaker/conda/envs/aifs3-r2t1/bin/python sbatch slurm/run_aifs3.sh CONFIG
"$PY" -u src/long_window_4dvar.py $CONFIG
