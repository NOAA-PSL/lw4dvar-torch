#!/bin/bash
#SBATCH -J lw4dvar_jcm
#SBATCH -o lw4dvar_jcm.%x.%j.out
#SBATCH --account=gpu-ai4wp
#SBATCH -t 04:00:00
#SBATCH --partition=u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96g
#SBATCH --qos=gpu

# jax-gcm backend (model_backend: jcm; docs/integrate_jax_backend.md).
#   sbatch slurm/run_jcm.sh [CONFIG.yml]                                # the solver
#   sbatch slurm/run_jcm.sh backends/jcm/smoke_test_jcm.py gradient     # any other .py
# On a CPU node (tests only):
#   JCM_DEVICE=cpu sbatch -p u1-compute -A ai4wp -q batch --gres=none -c 48 --mem=120g slurm/run_jcm.sh ...
SCRIPT=$(readlink -f "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'Command=\S+' | cut -d= -f2)")
cd "$(dirname "$(dirname "$SCRIPT")")"

# The env has jcm 3.1.0; the backend needs the bounded physics derivatives of
# jax-gcm's dev branch (f67b2c16) and that branch's jax-rrtmgp, both put ahead
# of the env's own on PYTHONPATH.
ENV=${JCM_ENV:-/scratch4/BMC/gsienkf/whitaker/conda/envs/jcm-torch}
JCM_ROOT=${JCM_ROOT:-/scratch4/BMC/gsienkf/whitaker/jcm-golden-ic}
export PATH=${ENV}/bin:${PATH}
export PYTHONNOUSERSITE=1
export PYTHONPATH=${JCM_ROOT}/jax-gcm-dev:${JCM_ROOT}/dev-deps
# DINOSAUR_ROOT (optional): a dinosaur checkout to use instead of the env's, e.g.
# branch jcm-experimental of github.com/jswhit/dinosaur (docs/integrate_jax_backend.md)
if [[ -n "${DINOSAUR_ROOT:-}" ]]; then export PYTHONPATH=${DINOSAUR_ROOT}:${PYTHONPATH}; fi
# the emulator weights and boundary conditions, cached from a login node
export HF_HOME=${JCM_ROOT}/hf HF_HUB_OFFLINE=1
# one cache directory per job: concurrent jobs must not share it
export RRTMGP_NETCDF_CACHE_DIR=/tmp/rrtmgp_${SLURM_JOB_ID}
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX and torch share the GPU
if [[ "${JCM_DEVICE:-}" == cpu ]]; then export JAX_PLATFORMS=cpu; fi

if [[ "${1:-}" == *.py ]]; then
  python -u -W ignore::DeprecationWarning "$@"
else
  python -u -W ignore::DeprecationWarning src/long_window_4dvar.py ${1:-configs/config_test_jcm.yml}
fi
