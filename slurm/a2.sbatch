#!/bin/bash
# A2 representation probes on the pilot's cached features (CPU only). Resources UNVERIFIED.
#SBATCH --job-name=conf-a2
#SBATCH --output=/home/chardiwall/programs/lsm-search/results/slurm/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=hpc
#SBATCH --exclude=spark-2c1b
#SBATCH --no-requeue
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
set -euo pipefail
ROOT=/home/chardiwall/programs/lsm-search
SRC=$ROOT/conference/snapshots/${1:?snapshot revision required}
cd "$SRC"; sha256sum -c --quiet SHA256SUMS
export PYTHONPATH=$SRC/src:$SRC/scripts PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
OUT=$ROOT/results/conference/pilot-a2-$1-$SLURM_JOB_ID
/home/chardiwall/programs/lsm-design-space/.venv-enroot/bin/python scripts/pilot_representation.py \
  --results $ROOT/results --train-root $ROOT/data/tonic/DVSGesture/ibmGestureTrain --out "$OUT"
