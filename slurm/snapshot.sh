#!/bin/bash
# Copy git HEAD to an immutable cluster snapshot with SHA256SUMS (pattern of ../side_studies/dvsgesture_wsp/a2.sbatch).
# Prints the snapshot revision. Usage: slurm/snapshot.sh   (requires a clean tracked tree)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git diff --quiet HEAD -- || { echo "uncommitted tracked changes" >&2; exit 1; }
REV=$(git rev-parse --short=16 HEAD)
TAGS=$(git tag --points-at HEAD | tr "\n" " ")
git merge-base --is-ancestor freeze-v1 HEAD 2>/dev/null && TAGS="$TAGS freeze-v1"   # protocol frozen in history
DEST=/home/chardiwall/programs/lsm-search/conference/snapshots/$REV
if ! ssh nvidia-dgx test -d "$DEST"; then
  ssh nvidia-dgx "mkdir -p $DEST.tmp"
  git archive HEAD | ssh nvidia-dgx "tar -x -C $DEST.tmp"
  if [[ " $TAGS " == *" freeze-v1 "* ]]; then
    git show freeze-v1:protocol/frozen.json | ssh nvidia-dgx "cat > $DEST.tmp/protocol/freeze-v1.json"
  fi
  ssh nvidia-dgx "cd $DEST.tmp && echo \"$TAGS\" > GIT_TAGS && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS && chmod -R a-w . && mv $DEST.tmp $DEST"
fi
echo "$REV"
