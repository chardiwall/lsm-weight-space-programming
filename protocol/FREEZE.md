# Freeze record (B8)

Frozen protocol: `protocol/frozen.json`, tag `freeze-v1`. Cost basis: 26 measured evaluations (O and T, seed 1,
Slurm 4794-4795), mean 77.8 s each, t = 0.0216 GPU-hours. B8 rule: B = 50, S = 5, projected 55 GPU-hours
(derived); the L arm additionally holds its GPU idle during Codex turns (estimated about 17 GPU-hours).

B7 dry run (Slurm 4806, `results/conference/dryrun/`, 2 evaluations, charged here): turn 0 failed in the local
plumbing (no patch, charged as invalid, as the protocol requires); turn 1 was a real `gpt-6-astra` turn (patch EE x1.1,
CV 0.6017 vs T 0.6054, not kept). After the dry run the Codex turns were isolated from the user's Codex config and
project AGENTS.md files; the prompt (hash in frozen.json) did not change.

## Deviations after the freeze

- 2026-11-24 05:10Z: test-only fix in `tests/test_frozen.py` (compare the three frozen LLM keys; frozen.json also
  carries an isolation note). Gate semantics clarified in `splits.load_test_release`: freeze-v1 must be HEAD or an
  ancestor of HEAD, because PLAN B10's unlock commit necessarily follows the tag. No protocol value changed.
- 2026-11-24 05:50Z: seed 5 O and T ran on the owner's workstation from commits 52167d2 and 07f232d, made just
  before the freeze tag; between those commits and freeze-v1 only the LLM loop, NFS polling and tests changed
  (`git diff 07f232d freeze-v1 -- src/lsm_conference/{evaluate,simulator,reservoir,baselines}.py` is empty).
  Searches C, R and H for seed 5 run on the same workstation from post-freeze commits.

- 2026-11-25: hardened test preflight and B11 input validation. Scoring checks the tagged protocol, cohort,
  recorded winning weights, complete ledgers and all six candidates for every frozen seed before decoding. The
  run-root marker records the start of official scoring and blocks repeat scoring. Corrected A2/B12 diagnostics
  run on development data only. Candidate selection code, scoring hyperparameters and test unlock stay as frozen.
