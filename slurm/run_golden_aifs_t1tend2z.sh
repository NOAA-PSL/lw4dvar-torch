#!/bin/bash
#SBATCH -J golden_t1tend2z
#SBATCH -o golden_t1tend2z.%j.out
#SBATCH --account=gpu-ai4wp
#SBATCH -t 02:30:00
#SBATCH --partition=u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96g
#SBATCH --qos=gpu
# The T1-TEND2Z golden test (tests/gpu/aifs_t1tend2z_golden.py) on one GPU, H100 by default. check and
# regen use the golden files of the GPU they run on: H100 (also GH200) or MI300X.
#   sbatch slurm/run_golden_aifs_t1tend2z.sh check [ps|all|wc|wc_ps] # ~55 min for all variants
#   sbatch slurm/run_golden_aifs_t1tend2z.sh regen [ps|all|wc|wc_ps] # an intended change: rewrite the golden files
#   sbatch -t 15:00:00 slurm/run_golden_aifs_t1tend2z.sh ref ps --workdir DIR   # the December 2025 reference run
# Runs in the aifs3-r2t1 venv (T1-family checkpoints pickle classes from S. Frolov's anemoi-core fork).
# On an MI300X or GH200: override the #SBATCH lines (slurm/aifs3_env.sh), e.g.
#   sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf -t 24:00:00 \
#       slurm/run_golden_aifs_t1tend2z.sh ref all --workdir DIR
SCRIPT=$(readlink -f "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'Command=\S+' | cut -d= -f2)")
cd "$(dirname "$(dirname "$SCRIPT")")"
source slurm/aifs3_env.sh   # the env for this partition (H100, MI300X, GH200)
"$PY" -u tests/gpu/aifs_t1tend2z_golden.py "$@"
