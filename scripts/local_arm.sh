#!/bin/bash
# Run one arm x seed on this workstation (RTX 4070 Laptop, 30 GB RAM), then copy its outputs to the cluster run root.
# Needs <seed>/calibration.json and <seed>/T/selected.json from the cluster first (copied here automatically).
# Resource caps keep the desktop usable: 6 BLAS threads, JAX limited to 60 % of GPU memory.
# Usage: scripts/local_arm.sh <arm> <seed> [budget]
# RESUME=1 (arm L only): continue an interrupted run from its local ledger, or else the cluster's (run_arm.py --resume).
set -euo pipefail
ARM=${1:?arm}; SEED=${2:?seed}; B=${3:-50}
REPO=$(cd "$(dirname "$0")/.." && pwd); LOCAL=$REPO/../results/conference-local
REMOTE=/home/chardiwall/programs/lsm-search/results/conference/runs
mkdir -p "$LOCAL/runs/$SEED/T"
# O computes calibration itself; later arms reuse the seed's calibration and T selection from the cluster if present
scp -q nvidia-dgx:"$REMOTE/$SEED/calibration.json" "$LOCAL/runs/$SEED/" 2>/dev/null || true
scp -q nvidia-dgx:"$REMOTE/$SEED/T/selected.json" "$LOCAL/runs/$SEED/T/" 2>/dev/null || true
EXTRA=()
if [ "${RESUME:-0}" = 1 ]; then
  [ "$ARM" = L ] || { echo "RESUME is only sound for L (stateless proposer)" >&2; exit 1; }
  mkdir -p "$LOCAL/runs/$SEED/L"   # continue the local ledger if there is one, else the cluster's
  [ -e "$LOCAL/runs/$SEED/L/ledger.jsonl" ] || scp -q nvidia-dgx:"$REMOTE/$SEED/L/ledger.jsonl" "$LOCAL/runs/$SEED/L/"; EXTRA=(--resume)
else
  [ ! -e "$LOCAL/runs/$SEED/$ARM/ledger.jsonl" ] || { echo "local ledger exists; refusing to append" >&2; exit 1; }
  ssh nvidia-dgx test ! -e "$REMOTE/$SEED/$ARM/ledger.jsonl" || { echo "cluster already has $ARM seed $SEED" >&2; exit 1; }
fi
cd "$REPO"
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 XLA_PYTHON_CLIENT_MEM_FRACTION=.6
echo "local $ARM seed $SEED start $(date -u +%FT%TZ) rev $(git rev-parse --short=16 HEAD)" ${RESUME:+ resume} | tee "$LOCAL/runs/$SEED/$ARM.log"
nice -n 5 .venv/bin/python -u scripts/run_arm.py --arm "$ARM" --seed "$SEED" --budget "$B" --run-root "$LOCAL/runs" \
  --local "$LOCAL" --train-root "$LOCAL/tonic/DVSGesture/ibmGestureTrain" "${EXTRA[@]}" >> "$LOCAL/runs/$SEED/$ARM.log" 2>&1
echo "end $(date -u +%FT%TZ) host $(hostname)" >> "$LOCAL/runs/$SEED/$ARM.log"
ssh nvidia-dgx mkdir -p "$REMOTE/$SEED" && scp -q "$LOCAL/runs/$SEED/calibration.json" nvidia-dgx:"$REMOTE/$SEED/" &&
  scp -q -r "$LOCAL/runs/$SEED/$ARM" nvidia-dgx:"$REMOTE/$SEED/" && scp -q "$LOCAL/runs/$SEED/$ARM.log" nvidia-dgx:"$REMOTE/$SEED/$ARM/local-run.log"
