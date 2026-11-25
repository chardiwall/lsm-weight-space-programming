#!/bin/bash
# One arm x seed on development data (scripts/run_arm.py).
# Usage: sbatch arm.sbatch <rev> <arm> <seed> [budget, default 50] [run subdir, default runs]
# RESUME=1 (sbatch --export=ALL,RESUME=1; arm L only): continue from the existing ledger. Resources UNVERIFIED.
#SBATCH --job-name=conf-arm
#SBATCH --output=/home/chardiwall/programs/lsm-search/results/slurm/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=hpc
#SBATCH --exclude=spark-2c1b
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=24:00:00
set -euo pipefail
ROOT=/home/chardiwall/programs/lsm-search
SRC=$ROOT/conference/snapshots/${1:?snapshot revision required}
cd "$SRC"; sha256sum -c --quiet SHA256SUMS
export PYTHONPATH=$SRC/src PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
source slurm/stage.sh
echo "job $SLURM_JOB_ID node $(hostname) rev $1 arm $2 seed $3 start $(date -u +%FT%TZ)"
"$PY" -u scripts/run_arm.py --arm "$2" --seed "$3" --budget "${4:-50}" --run-root "$ROOT/results/conference/${5:-runs}" \
  --local "$LOCAL" --train-root "$DVS/DVSGesture/ibmGestureTrain" ${RESUME:+--resume}
echo "end $(date -u +%FT%TZ)"
