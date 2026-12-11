#!/bin/bash
# One array task per (rotation mode, surface model). 5 modes x 2 surfaces = 10 tasks.
# !! The --time/--mem/--cpus-per-task values are PLACEHOLDERS -- not measured. Time a
# !! `--test` run and adjust for your queue before submitting the real array.
#SBATCH --job-name=proxima_rot
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs

MODES=(tidally_locked resonant_3_2 sidereal_24h sidereal_8h sidereal_72h)
SURFACES=(hamster kofman)
MODE=${MODES[$((SLURM_ARRAY_TASK_ID % 5))]}
SURFACE=${SURFACES[$((SLURM_ARRAY_TASK_ID / 5))]}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate starry_sim

# per-job theano cache on node-local scratch + single-threaded BLAS (see CLUSTER_SETUP.md)
export THEANO_FLAGS="base_compiledir=${TMPDIR:-/tmp}/theano_${SLURM_JOB_ID},floatX=float64,device=cpu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$(git rev-parse --show-toplevel)"
echo "mode=$MODE surface=$SURFACE host=$(hostname) start=$(date)"
python -u starry/extensions/reflect_dev_dir/proxima_rotational_phase_grid.py \
    --rotation-mode "$MODE" --surface-model "$SURFACE"
echo "done $(date)"
