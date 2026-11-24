#!/bin/bash
# Copy git HEAD to an immutable cluster snapshot with SHA256SUMS (pattern of ../side_studies/dvsgesture_wsp/a2.sbatch).
# Prints the snapshot revision. Usage: slurm/snapshot.sh   (requires a clean tracked tree)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git diff --quiet HEAD -- || { echo "uncommitted tracked changes" >&2; exit 1; }
REV=$(git rev-parse --short=16 HEAD)
DEST=/home/chardiwall/programs/lsm-search/conference/snapshots/$REV
if ! ssh nvidia-dgx test -d "$DEST"; then
  git archive HEAD | ssh nvidia-dgx "mkdir -p $DEST.tmp && tar -x -C $DEST.tmp && cd $DEST.tmp && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS && chmod -R a-w . && mv $DEST.tmp $DEST"
fi
echo "$REV"
