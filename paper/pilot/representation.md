# A2 — compression or readout limit? (derived, post hoc, search-train CV)

Source: `scripts/pilot_representation.py` at snapshot `172b96ce0996ed9a` (probe fixes of commit `0bf6ac5`), Slurm 4926
(CPU, spark-91d0, 15 min); raw rows in `representation.csv` / `representation.json`. It supersedes Slurm 4807
(snapshot `33ea202048cdc2b2`), whose P1 arms used unequal input scaling, whose P2 targets crossed outer
reconstruction folds, and whose inner tuning reused the outer-fit scaler and PCA. Data: the pilot's 682 search-train
recordings (15 subjects), 5-fold subject-grouped CV (seed 20261124). A0 = pilot input winner (log1p, 8 windows, full
recording); A1:4 = random-search winner; A2:7 = LLM winner. Accuracies are % of 682 recordings. Thresholds (gain ≥ 2
points, R² ≥ 0.5, subject rise ≥ 1 point) are UNVERIFIED frozen choices.

| Probe | A0 (input) | A1:4 (random search) | A2:7 (LLM) | Reading |
|---|---|---|---|---|
| Ridge, linear | 56.3 | 59.4 | 65.3 | |
| P1 input + liquid vs input-only under the same scaling (59.97) | — | 63.8 (+3.8) | 68.6 (+8.7) | gain → (b) for both |
| P2 R² liquid → input OOF class scores | — | 0.70 | 0.72 | high → (b) for both |
| P3 kNN / RBF kernel ridge | 58.7 / 62.2 | 49.4 / 63.3 | 57.6 / 65.0 | nonlinear gain: input +5.9, A1 +4.0, A2 −0.3 → no (b) |
| P4 PCA width 16 / 64 / 128 / 512 | — | 56.7 / 56.0 / 56.5 / 60.0 | 54.1 / 61.0 / 63.8 / 65.1 | no small-k peak |
| P4 training subjects 5 / 8 / 11 / 12 | — | 54.9 / 57.5 / 59.0 / 59.4 | 57.7 / 62.0 / 63.6 / 65.3 | A2 still rising (+1.7) → (b) |
| P5 ridge on 4 windows / 1 summed window | — | 59.4 / 63.1 (+3.7) | 65.3 / 67.2 (+1.9) | one summed window is better |

Descriptive geometry (raw, unstandardised features): participation ratio A0 14.5, A1 1.5, A2 10.1; effective rank
533, 319, 405; scatter ratio 0.41, 0.50, 0.59.

**Verdict (PLAN rule).** A2:7 → **readout limit** (P1 gain, and P4 still rising). A1:4 → **unresolved** (P1 gains
but neither P3 nor P4 points to (b)). The verdicts match the superseded run; the corrected P1 gains are smaller
(+3.8 / +8.7 instead of +6.9 / +11.9) because the input-only baseline now gets the same scaling (59.97 vs 56.3).
Neither liquid is classed as compression: each retains most of the input's linearly decodable class information
(R² ≈ 0.7) and adds information that ridge can combine with the input.

**Caveats.** The A2 verdict rests on P4's +1.7-point rise from 11 to 12 subjects, close to the 1-point threshold
and from 5 subject draws; read it as weak. The 12-subject point is the full fitting set (no draw). P5 shows that
summing the 4 windows improves ridge for both liquids, so the pilot's window choice cost accuracy. All numbers are
post hoc on data the pilot's search already used for fitting; size-dependent claims belong to F2.
