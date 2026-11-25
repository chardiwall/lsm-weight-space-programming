#!/bin/bash
# B12 representation and dynamics for one seed (scripts/run_dynamics.py), development data only.
# Usage: sbatch dynamics.sbatch <rev> <seed> [run subdir, default runs]. Resources UNVERIFIED.
#SBATCH --job-name=conf-dyn
#SBATCH --output=/home/chardiwall/programs/lsm-search/results/slurm/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=hpc
#SBATCH --exclude=spark-2c1b
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=08:00:00
set -euo pipefail
ROOT=/home/chardiwall/programs/lsm-search
SRC=$ROOT/conference/snapshots/${1:?snapshot revision required}
cd "$SRC"; sha256sum -c --quiet SHA256SUMS
export PYTHONPATH=$SRC/src:$SRC/scripts PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
source slurm/stage.sh
echo "job $SLURM_JOB_ID node $(hostname) rev $1 seed $2 start $(date -u +%FT%TZ)"
"$PY" -c "from run_arm import dev; dev('$LOCAL', '$DVS/DVSGesture/ibmGestureTrain')"   # same dev cache as the arms
"$PY" -u scripts/run_dynamics.py --seed "$2" --run-root "$ROOT/results/conference/${3:-runs}" --dev-cache "$LOCAL/dev.npz"
echo "end $(date -u +%FT%TZ)"
