# Phase B report: LLM-guided recurrent weight edits on DVS Gesture

**Verdict: negative.** Under the frozen rule (PLAN.md, Phase B verdict), L − T on the official test is −0.23 points (95 % CI −0.84 to +0.36), below the +3-point threshold. L also does not beat C, H or R, so there is no LLM-specific credit. Source: `analysis.json` (derived from measured predictions, test scored once, job 5034).

## Setup (frozen, `protocol/frozen.json`, tag `freeze-v1`)

- One 500-neuron LIF reservoir (Maass 2002 Appendix B), float64 JAX, `dt = 1 ms`. Ridge readout refitted for every candidate, 5-fold subject-grouped CV on the 1,077 development recordings (23 subjects).
- **Arms.**
  - O: the source reservoir.
  - T: grid tuning of the input and recurrent gains (w_in, w_rec).
  - C, R, H: non-LLM baselines that search recurrent-magnitude edits.
  - L: Codex `gpt-6-astra`, effort high, proposing recurrent-magnitude patches.
  - Every search arm starts from T, with 50 evaluations per seed and seeds 1–5.
- **Test.** ibmGestureTest (264 recordings, users 24–29), first read in B10:
  - Download: job 5033, Tonic 1.4.3, Zenodo mirror.
  - md5: `56070e45…`, as Tonic expects.
  - sha256: `c6bfdf58…`.
  - Each arm and seed was refitted on all 23 development subjects and predicted each test recording once.

## Results

Test accuracy, %, recordings pooled over seeds (derived from measured predictions):

| Arm | Mean | Seed 1 | 2 | 3 | 4 | 5 | Dev CV mean |
|---|---|---|---|---|---|---|---|
| O | 64.02 | 60.61 | 65.15 | 64.02 | 65.53 | 64.77 | 60.13 |
| T | 66.59 | 64.39 | 66.29 | 68.94 | 66.67 | 66.67 | 63.53 |
| C | 66.89 | 64.77 | 67.42 | 67.80 | 67.05 | 67.42 | 64.12 |
| R | 66.59 | 64.39 | 66.29 | 68.56 | 66.29 | 67.42 | 63.95 |
| H | 66.59 | 64.39 | 65.91 | 68.94 | 66.29 | 67.42 | 64.14 |
| L | 66.36 | 64.02 | 65.91 | 68.56 | 66.29 | 67.05 | 64.16 |

- **Primary, L − T.** Estimate −0.23 points. Hierarchical bootstrap (10,000 resamples, seed 20261124, subjects then seeds) gives a 95 % CI of [−0.84, +0.36] and a one-sided p of 0.83.
- **Secondaries.** One-sided p values, Holm-adjusted over the three comparisons:

  | Comparison | Estimate (points) | 95 % CI | p (Holm) |
  |---|---|---|---|
  | L − C | −0.53 | [−2.40, +0.80] | 1.0 |
  | L − H | −0.23 | [−1.39, +0.63] | 1.0 |
  | L − R | −0.23 | [−1.82, +1.05] | 1.0 |

- **Descriptive comparisons.**
  - T − O: +2.58 points. Tuning the two global gains carries all of the gain over the source reservoir.
  - Per-seed exact McNemar, L vs T: p = 1.0 for every seed.
- **Dev-to-test gap.** Test accuracy is 2.2–3.9 points higher than dev CV for every arm. Two possible reasons:
  - The test refit uses all 23 subjects, against 18–19 per CV fold.
  - The six test subjects differ from the dev pool.

  The ranking of the search arms does not transfer. On dev, L ≥ H ≥ C ≥ R; on test, C is highest and L is lowest of the four. Every search-arm difference is within 0.6 points.
- **Input-only baseline.** Scored on dev only (59.98 %). It is not in the test arm set (`run_test.ARMS`), and the one-time test lock prevents adding it now. This departs from PLAN B11, which asks to compare each arm against input-only.

Per-subject test accuracy, %, averaged over seeds:

| Arm | user24 | user25 | user26 | user27 | user28 | user29 |
|---|---|---|---|---|---|---|
| O | 66.1 | 53.6 | 69.8 | 53.6 | 62.2 | 71.3 |
| T | 63.6 | 51.8 | 75.3 | 60.5 | 64.4 | 72.7 |
| C | 66.1 | 54.5 | 75.6 | 60.0 | 64.0 | 72.0 |
| R | 65.5 | 54.5 | 75.6 | 59.1 | 63.6 | 72.0 |
| H | 63.6 | 52.7 | 75.3 | 61.8 | 63.6 | 72.0 |
| L | 63.0 | 51.8 | 75.6 | 60.0 | 64.4 | 72.0 |

## What L changed

Kept edits chain multiplicatively on T's weights. Source: the L ledgers on the cluster at `results/conference/runs/<seed>/L/`. Every seed's ledger has 50/50 rows with status `ok`.

| Seed | Pick (index, dev CV) | Kept edits before the pick |
|---|---|---|
| 1 | 46, 63.97 (T 63.23) | EE ×1.1 and EI ×1.05; II ×0.95 plus 17 edges ×1.053; two later single-edge refinements |
| 2 | 2, 63.23 (T 62.95) | EE ×1.1, then EE ×0.955 (net EE ×1.05) |
| 3 | 48, 64.25 (T 63.32) | IE ×0.9; EI ×1.0375; then small EI/IE trims |
| 4 | 33, 64.07 (T 63.32) | EE ×0.9; EI ×0.9; 40 presynaptic neurons ×1.1 then ×1.09; 104 edges ×0.917 |
| 5 | 44, 65.27 (T 64.81) | EI ×0.8; II ×0.6; II ×0.997 |

L mostly made class-pair-wide gain changes of 5–40 %, plus a few sparse edge edits. The dev gains were 0.3–0.9 points per seed and did not survive on the test.

## Dynamics (B12, development data)

Descriptive, derived from `dynamics/seed{1..5}.json`; mean over the five seeds:

| Arm | E rate (Hz) | 10 ms Pearson | Jitter R | History RMS (V) | Summed-view ridge (%) | 16-window ridge (%) | P2 r² |
|---|---|---|---|---|---|---|---|
| O | 24.3 | 0.087 | 0.9964 | 0.101 | 60.1 | 55.7 | 0.643 |
| T | 55.4 | 0.125 | 0.9980 | 0.184 | 63.5 | 58.3 | 0.685 |
| C | 55.3 | 0.125 | 0.9980 | 0.190 | 64.1 | 58.3 | 0.685 |
| L | 55.4 | 0.125 | 0.9980 | 0.185 | 64.2 | 58.3 | 0.685 |

- The `w_rec = 0` control reaches a history RMS of 0.034 V for O and 0.043 V for T, C and L.
- No arm has silent neurons.
- **T versus O.** T roughly doubles the firing rate, doubles the history memory, and lifts P2 r². This matches its test gain over O.
- **C and L versus T.** Their dynamics are indistinguishable from T on every measure. The edits moved dev CV by under 1 point without a measurable change in the reservoir's dynamics.

## Costs

- **DGX Spark.** 30 Slurm GPU jobs since 20 Nov used 50.26 GPU-h (measured allocation; sacct), against a 290 GPU-h launch stop. This total includes idle time that was still charged:
  - About 7 h on job 4808 (part of it Codex usage limits, then a node failure).
  - About 2.8 h on 5020 (a stale NFS lookup).
  - About 8.6 h on 5020/5021 (the laptop Codex loops died).
- **Laptop RTX 4070.** Excluded from that total. It ran:
  - O and T for seed 5.
  - C, R and H for seeds 3–5 and part of seed 2.
  - L for seeds 4 and 5, plus the L1 tail.
  - B12 dynamics for seed 1.
- **Codex.** 250 L proposals (5 × 50). Token use was not measured.

## Deviations from PLAN.md

1. Several runs used the owner's RTX 4070 laptop instead of the DGX Spark, through the same code path. The reasons were spark-91d0 being drained, node outages, and limited cluster capacity. Results were bit-identical where checked (O1: 0.60539 on both machines; the C2 duplicate).
2. **L reruns by ledger replay.** Evaluations lost to infrastructure (Codex usage limits, a read-only resume sandbox, a node failure) were rerun from the first lost index: L5 from 19, L2 from 25, L4 from 12. L5's original run, also 65.27 %, is kept as a sensitivity result.
3. **L3 turn-002 reuse.** The proposal was complete and only its evaluation was lost (job 4924 cancelled), so it was reused rather than re-asked (`.superpowers/sdd/PLAN/progress.md`).
4. C2 ran twice by accident; the repeat was bit-identical and is kept as a determinism replicate.
5. Idle GPU time was charged to the study: about 7 h on 4808, about 2.8 h on 5020 (stale NFS lookup), and about 8.6 h on 5020/5021 (the laptop loops died with the agent session).
6. B12 dynamics: seed 1 ran on the laptop. Seeds 2–5 moved to Slurm (5028–5031) after the laptop ran out of memory.
7. Input-only was not scored on the test (see Results).
8. On 25 Nov the owner approved Codex commit 0bf6ac5 (probe leakage fixes, a hardened B10 gate, B11 input validation).

## Files

- `test_predictions.csv`: sha256 `631d7c3a…`; it matches `test_manifest.json`.
- `analysis.json`: the statistics behind the verdict.
- `search-summary.csv`: each arm's pick per seed, with dev CV.
- `dynamics/seed{1..5}.json`: the B12 dynamics outputs.
