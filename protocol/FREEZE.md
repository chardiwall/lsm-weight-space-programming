# Freeze record (B8)

Frozen protocol: `protocol/frozen.json`, tag `freeze-v1`. Cost basis: 26 measured evaluations (O and T, seed 1,
Slurm 4794-4795), mean 77.8 s each, t = 0.0216 GPU-hours. B8 rule: B = 50, S = 5, projected 55 GPU-hours
(derived); the L arm additionally holds its GPU idle during Codex turns (estimated about 17 GPU-hours).

B7 dry run (Slurm 4806, `results/conference/dryrun/`, 2 evaluations, charged here): turn 0 failed in the local
plumbing (no patch, charged as invalid, as the protocol requires); turn 1 was a real `gpt-6-astra` turn (patch EE x1.1,
CV 0.6017 vs T 0.6054, not kept). After the dry run the Codex turns were isolated from the user's Codex config and
project AGENTS.md files; the prompt (hash in frozen.json) did not change.

## Deviations after the freeze

(none yet)
