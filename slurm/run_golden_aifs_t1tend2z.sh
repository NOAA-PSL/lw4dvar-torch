#!/bin/bash
#SBATCH -J golden_t1tend2z
#SBATCH -o golden_t1tend2z.%j.out
#SBATCH --account=gpu-ai4wp
#SBATCH -t 02:30:00
#SBATCH --partition=u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96g
#SBATCH --qos=gpu
# The T1-TEND2Z golden test (tests/gpu/aifs_t1tend2z_golden.py) on one H100 -- the GPU its golden files come from.
#   sbatch slurm/run_golden_aifs_t1tend2z.sh check [ps|all]          # ~30 min for both variants
#   sbatch slurm/run_golden_aifs_t1tend2z.sh regen [ps|all]          # an intended change: rewrite the golden files
#   sbatch -t 15:00:00 slurm/run_golden_aifs_t1tend2z.sh ref ps --workdir DIR   # the December 2025 reference run
# Runs in the aifs3-r2t1 venv (T1-family checkpoints pickle classes from S. Frolov's anemoi-core fork).
SCRIPT=$(readlink -f "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'Command=\S+' | cut -d= -f2)")
cd "$(dirname "$(dirname "$SCRIPT")")"
module load cuda/12.8.1
nvidia-smi -L
${AIFS3_PYTHON:-/scratch4/BMC/gsienkf/whitaker/conda/envs/aifs3-r2t1/bin/python} -u tests/gpu/aifs_t1tend2z_golden.py "$@"
