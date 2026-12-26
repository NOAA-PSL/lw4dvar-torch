#!/bin/bash
#SBATCH -J t1_tend_stats
#SBATCH -o /scratch4/BMC/gsienkf/whitaker/aifs_runs/logs/tendency_stats_t1.%j.out
#SBATCH --account=gsienkf
#SBATCH --partition=u1-service
#SBATCH -t 04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
source /scratch4/BMC/gsienkf/Sergey.Frolov/eagle/latent/EAGLE/conda/etc/profile.d/conda.sh
conda activate anemoi-rocm
B=/scratch4/BMC/gsienkf/whitaker/aifs_runs
python -u $B/compute_tendency_stats_t1.py $B/t1-d2/training/training.yaml $B/tendency_stats_6h_t1_37lev.yaml
