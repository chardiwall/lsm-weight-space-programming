#!/bin/bash
# B2 GPU smoke: simulator GPU vs CPU on 8 training recordings. Resources UNVERIFIED.
#SBATCH --job-name=conf-smoke
#SBATCH --output=/home/chardiwall/programs/lsm-search/results/slurm/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=hpc
#SBATCH --exclude=spark-2c1b
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
ROOT=/home/chardiwall/programs/lsm-search
SRC=$ROOT/conference/snapshots/${1:?snapshot revision required}
cd "$SRC"; sha256sum -c --quiet SHA256SUMS
export PYTHONPATH=$SRC/src PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
/home/chardiwall/programs/lsm-design-space/.venv-enroot/bin/python scripts/smoke_simulator.py \
  --train-root $ROOT/data/tonic/DVSGesture/ibmGestureTrain --spec protocol/reservoir.json --g-in ${2:-1.0}
