# Sourced by the AIFS3 launchers (run_aifs3.sh, run_golden_aifs_t1tend2z.sh): sets $PY, the interpreter for the
# T1 family (37-level AIFS) on whichever GPU partition the job landed on. The envs are the ones our 37-level
# cycling has run in on each partition (a37tmp/chain_job.sh on feature/lwatms):
#   u1-h100   aifs3-r2t1 venv (CUDA; flash attention)            override: AIFS3_PYTHON
#   u1-mi300x anemoi-rocm conda env (ROCm; no flash-attn, so the  override: AIFS3_ROCM_PYTHON
#             AIFS backend uses flex attention: long_window_4dvar_utils.aifs_attention)
#   u1-gh     anemoi-gh200 venv (aarch64; + zarr 2 / xarray in   override: AIFS3_GH_PYTHON
#             gh200-lwatms-extra, CUDA headers for Triton)
# Submit to another partition by overriding the launcher's #SBATCH lines, e.g.
#   sbatch -p u1-mi300x --gres=gpu:mi300x:1 -c 12 --mem=240g -A gsienkf -q gpuwf slurm/run_aifs3.sh CONFIG
#   sbatch -p u1-gh --gres=gpu:gh200:1 --mem=180g -A gpu-ai4wp -q gpuwf slurm/run_aifs3.sh CONFIG
# The T1-TEND2Z golden files are from H100, and GH200 reproduces them bit for bit: check/regen on either; ref
# runs and experiments anywhere, but compare an MI300X experiment with an MI300X baseline (docs/golden_t1tend2z.md).
SF=/scratch4/BMC/gsienkf/Sergey.Frolov
case "${SLURM_JOB_PARTITION:-}" in
  u1-mi300x)
    if [ -n "${AIFS3_ROCM_PYTHON:-}" ]; then PY=$AIFS3_ROCM_PYTHON; else
      source $SF/eagle/latent/EAGLE/conda/etc/profile.d/conda.sh; conda activate anemoi-rocm; PY=python; fi
    rocm-smi --showproductname 2>/dev/null | grep -m1 'Card SKU' || true ;;
  u1-gh)
    # an AIFS3_GH_PYTHON override brings its own packages: anemoi-gh200's PATH/PYTHONPATH only for the default
    if [ -n "${AIFS3_GH_PYTHON:-}" ]; then PY=$AIFS3_GH_PYTHON; else
      E=$SF/envs/anemoi-gh200
      export PATH=$E/bin:$PATH
      # the env's own site-packages win over ~/.local (x86 pyarrow there); do not set PYTHONNOUSERSITE=1
      # (with it Triton's flex-attention build fails, cuda.h not found)
      export PYTHONPATH=$SF/envs/gh200-lwatms-extra:$E/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}
      PY=python; fi
    module load cuda/12.9.1 >/dev/null 2>&1   # cuda.h for Triton's helper (flex-attention backward)
    CH=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || echo /x/bin/nvcc)")")}
    export CPATH=$CH/include${CPATH:+:$CPATH}
    nvidia-smi -L ;;
  *)
    # Triton (anemoi-models' graph-attention kernel) compiles a helper that needs cuda.h
    module load cuda/12.8.1
    PY=${AIFS3_PYTHON:-${AIFS3_DEFAULT_PYTHON:-/scratch4/BMC/gsienkf/whitaker/conda/envs/aifs3-r2t1/bin/python}}
    nvidia-smi -L ;;
esac
