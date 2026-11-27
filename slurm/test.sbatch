#!/bin/bash
# B10: score the official test once (scripts/run_test.py). Pinned to spark-c3d8, where data/tonic holds the test set.
# Usage: sbatch test.sbatch <rev>   (snapshot must carry "test_unlocked": true). Resources UNVERIFIED.
#SBATCH --job-name=conf-test
#SBATCH --output=/home/chardiwall/programs/lsm-search/results/slurm/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=hpc
#SBATCH --nodelist=spark-c3d8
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
echo "job $SLURM_JOB_ID node $(hostname) rev $1 start $(date -u +%FT%TZ)"
"$PY" -c "from run_arm import dev; dev('$LOCAL', '$DVS/DVSGesture/ibmGestureTrain')"   # same dev cache as the arms
"$PY" -u scripts/run_test.py --dvs-root "$DVS" --repo "$SRC" --run-root "$ROOT/results/conference/runs" \
  --dev-cache "$LOCAL/dev.npz" --out "$ROOT/results/conference/test" --test-archive "$DVS/DVSGesture/ibmGestureTest.tar.gz"
echo "end $(date -u +%FT%TZ)"
