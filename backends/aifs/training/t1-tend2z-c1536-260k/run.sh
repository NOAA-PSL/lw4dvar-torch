#!/bin/bash
# T1-TEND2Z-C1536-260K (2026-12-23): T1-TEND2Z-C1536 with the AIFS-single v1.1 recipe (260000 steps), data 1979-2024 without 2015;
# see the header of t1-tend2z-c1536-260k/training/training.yaml. Same launcher, node layout and base seed as T1-TEND2Z.
# C1536 took 22.4 h for 100k steps: ~58 h, three 24 h jobs. QOS gpuwf: one job per user, 24 h max. Resumable: resubmit the same
# script until t1-tend2z-c1536-260k/training/runscript.training.done exists.
#SBATCH --account=gpu-ai4wp
#SBATCH --qos=gpuwf
#SBATCH --partition=u1-mi300x
#SBATCH --gres=gpu:mi300x:8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --export=NONE
#SBATCH --time=24:00:00
#SBATCH -J t1_tend2z_c1536_260k
#SBATCH -o /scratch4/BMC/gsienkf/whitaker/aifs_runs/t1_tend2z_c1536_260k_%j.out
source /etc/profile.d/profile-slurm.sh
source /scratch4/BMC/gsienkf/Sergey.Frolov/eagle/latent/EAGLE/conda/etc/profile.d/conda.sh
conda activate anemoi-rocm
export MLFLOW_ALLOW_FILE_STORE=true
export SLURM_GPUS_PER_NODE=8
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
B=/scratch4/BMC/gsienkf/whitaker/aifs_runs
export PYTHONPATH=$B${PYTHONPATH:+:$PYTHONPATH}  # ace2_like_scaler
export ANEMOI_DETACH_ROLLOUT=0
export ANEMOI_BASE_SEED=28102595  # T1-TEND2Z's (its Slurm job id): same initial weights and sample order
set -x
R=t1-tend2z-c1536-260k
cd $B/$R/training || exit 1
[ -f runscript.training.done ] && { echo "$R already done"; exit 0; }
d=$(ls -td $B/$R/training/outputs/checkpoint/*/ 2>/dev/null | head -1)
RESUME=(); [ -f "${d}last.ckpt" ] && RESUME=(training.run_id=$(basename $d))
time srun --export=ALL python -u $B/detach_launch.py train --config-name=training "${RESUME[@]}" \
  > runscript.training.$SLURM_JOB_ID.out 2>&1 && touch runscript.training.done
[ -f runscript.training.done ] || { echo "$R not finished"; exit 1; }
echo "$R done"
