# A2 — compression or readout limit? (derived, post hoc, search-train CV)

> **Superseded analysis.** The historical tables below preserve the first rerun. P1 used different input
> scaling in the two arms and P2 cross-fitting crossed outer reconstruction folds. Inner tuning also reused
> the outer-fit scaler and PCA. The historical verdict and feature estimates should not be quoted as corrected results.

Source: `scripts/pilot_representation.py` at snapshot `33ea202048cdc2b2`, Slurm 4807 (CPU, spark-91d0; supersedes 4781, whose P1 block weighting was undone by the per-fold z-score), raw rows in
`representation.csv` / `representation.json`. Data: the pilot's 682 search-train recordings (15 subjects), 5-fold
subject-grouped CV (seed 20261124), feature hashes checked against the pilot records (A1:4 `6508eaa2…`, A2:7 `8b3c51a2…`).
A0 = pilot input winner (log1p, 8 windows, full recording; the liquids see four 2 s crops, so the input block sees
more of each recording). Accuracies are % of 682 recordings. Thresholds (gain ≥ 2 points, R² ≥ 0.5, subject rise
≥ 1 point) are UNVERIFIED frozen choices.

| Probe | A0 (input) | A1:4 (random search) | A2:7 (LLM) | Reading |
|---|---|---|---|---|
| Ridge, linear | 56.3 | 59.5 | 65.3 | |
| P1 input + liquid (blocks equal weight, applied after the fit-only z-score) | — | 63.2 (+6.9 vs input) | 68.2 (+11.9) | gain → (b) for both |
| P2 R² liquid → input OOF class scores | — | 0.61 | 0.59 | high → (b) for both |
| P3 kNN / RBF kernel ridge | 58.7 / 62.2 | 49.4 / 63.5 | 56.7 / 65.0 | nonlinear gain: input +5.9, A1 +4.0, A2 −0.3 → no (b) |
| P4 PCA width 16 / 64 / 128 / 512 | — | 56.7 / 56.0 / 56.5 / 60.0 | 54.1 / 61.0 / 63.8 / 65.1 | no small-k peak |
| P4 training subjects 5 / 8 / 11 / 12 | — | 54.8 / 57.4 / 59.3 / 59.5 | 57.8 / 62.6 / 63.8 / 65.3 | A2 still rising (+1.5) → (b) |
| P5 4 windows summed to 1 | — | 62.8 (+3.2) | 67.9 (+2.6) | aggregation effect: one window is better |

Descriptive geometry (raw, unstandardised features): participation ratio A0 14.5, A1 1.5, A2 10.1; effective rank
533, 319, 405; scatter ratio 0.41, 0.50, 0.59.

**Verdict (PLAN rule).** A2:7 → **readout limit** (P1 gain, and P4 still rising). A1:4 → **unresolved** (P1 gains
but neither P3 nor P4 points to (b)). Neither liquid is classed as compression: each retains most of the input's
linearly decodable class information (R² ≈ 0.6) and adds information that ridge can combine with the input.

**Caveats.** The A2 verdict rests on P4's +1.5-point rise from 11 to 12 subjects, close to the 1-point threshold
and from 5 subject draws; read it as weak. The 12-subject point is the full fitting set (no draw). P5 shows that
summing the 4 windows improves ridge by about 3 points for both liquids, so the pilot's window choice cost accuracy.
All numbers are post hoc on data the pilot's search already used for fitting; size-dependent claims belong to F2.
