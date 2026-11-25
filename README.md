# Weight-space programming in a single spiking reservoir

This repository is dedicated to the conference study in [PLAN.md](PLAN.md). The main experiment asks whether an LLM can improve held-out DVS Gesture accuracy by editing recurrent weights in one 500-neuron reservoir. The plan includes Claude's review history and the remaining decisions for the paper owner.

The `lsm_conference` package contains the reusable input and readout code, including the AEDAT reader, event timing and polarity handling, subject-grouped folds, spike feature pooling, and ridge readout. Phase A outputs are in `paper/pilot/`; Phase B is frozen at tag `freeze-v1` (`protocol/frozen.json`). Live status: `progress/progress.json`.

## Run the utility tests

```sh
python -m pip install -e '.[test]'
python -m pytest
```

The tests use synthetic examples and require no dataset or accelerator.

## Provenance

The utilities and their tests were copied from `src/lsm_search/` and `tests/` in the original `lsm-search` workspace. `EventSample` was taken from `records.py` and the group validation rule from `manifest.py`. The conference package uses its own import namespace.

Historical experiments and results remain in the original workspace. For the prior Gesture pilot, see `side_studies/dvsgesture_wsp/FINAL-SUMMARY.md` and `results/dvsgesture-wsp-phase3/` there. Use those records for the exposure audit and report any conference results separately.

## Running Phase B arms (runbook)

Every evaluation appends to `<run-root>/<seed>/<arm>/ledger.jsonl`; arms C, R, H and L need that seed's
`calibration.json` and `T/selected.json` (from O and T). The canonical run root is
`nvidia-dgx:/home/chardiwall/programs/lsm-search/results/conference/runs`.

- **DGX Spark (Slurm):** `REV=$(slurm/snapshot.sh)` then on nvidia-dgx
  `sbatch conference/snapshots/$REV/slurm/arm.sbatch $REV <O|T|C|R|H|L|input> <seed> [50]`.
  Jobs stage inputs to node-local disk over the wired link (`slurm/stage.sh`); the HTTP stage server on spark-c3d8
  (`python3 -m http.server 8765 --bind 192.168.185.20` in `conference/stage`) must be running.
- **L arm:** the Slurm job waits for patches; run `scripts/run_llm_arm.sh <seed> 50` on the workstation that holds
  the Codex login. Codex runs isolated (`--ignore-user-config --ignore-rules`, work dir under `~/.cache/lsm-conf-llm`).
- **Another GPU machine (workstation, H100 box):** create `.venv` with `jax[cuda13]==0.11.0 numpy==2.5.2 scipy==1.18.1
  cma==4.5.0`, copy and verify `ibmGestureTrain.tar.gz` (sha256 `7ca8fba7…`) to `../results/conference-local/tonic/DVSGesture/`,
  then `scripts/local_arm.sh <arm> <seed>` (copies calibration and T from the cluster, refuses to overwrite an
  existing ledger, uploads results). One job per GPU; check the queue first so an arm-seed never runs twice.

### Official test scoring

After the authorized unlock commit, run B10 from the checkout or a new checksum-verified snapshot.
Use the canonical run root and pass the original official test archive with `--test-archive`.
The scorer validates the complete selected cohort and writes `official-test-started.json` in the run root
before decoding. If scoring is interrupted after that marker exists, preserve the partial artifacts for audit.
B11 requires the paired CSV and the scoring manifest from the same run.
