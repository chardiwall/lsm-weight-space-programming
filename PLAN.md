# Programming a spiking reservoir with an LLM: plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans (or superpowers:subagent-driven-development) to carry out this plan task by task. Tick each `- [ ]` box when its "Done when" line holds. The owner authorized autonomous execution of this plan on 24 November 2026. The per-step owner confirmation in `../AGENTS.md` is waived for tasks written here. Every other rule in `../AGENTS.md` and `AGENTS.md` applies.

**Goal:** Deliver (A) the evidence package for a NICE 2027 paper built on the completed DVS Gesture pilot by 28 November 2026, and (B) a frozen, confirmatory follow-up that tests LLM edits to the recurrent weights of one 500-neuron reservoir.

**Architecture:** Phase A only reads existing pilot results and cached features and writes tables, figures and a fact sheet. Phase B ports the tested LIF simulator into `lsm_conference`, builds one reconstructed reservoir per seed, runs six arms through one shared evaluator on the DVS Gesture training release, freezes everything, then scores the official test release once.

**Tech stack:** Python ≥ 3.11, NumPy, existing `lsm_conference` utilities, BrainPy/JAX simulator ported from `../src/lsm_search`, pycma for CMA-ES, matplotlib for figures, Slurm GPU jobs, Codex CLI with `gpt-6-astra` for the LLM arm.

**Specs:** this file. Evidence it relies on: `../side_studies/dvsgesture_wsp/FINAL-SUMMARY.md` (pilot), `../reports/lsm-paper-technical-design.md` §2 (model equations 3–6), `../research_notes/weight-space-programming-paper-plan-2026-11-14.md` §§6–8 (leakage rules and metric definitions).

---

## At a glance (owner summary)

**What we want to find out**

| | Question | Data | Status |
|---|---|---|---|
| **Paper (Phase A)** | When an LLM is allowed to program a spiking reservoir under a fixed evaluation budget, what does it change, and does that improve held-out accuracy over random search? | Completed 10,000-neuron pilot, DVS Gesture training release | Results exist. Needs analysis and figures only. |
| **Follow-up (Phase B)** | Does an LLM that may edit **only recurrent weights** improve held-out accuracy over the same reservoir at a tuned operating point, and over non-LLM search with the same edit rules and budget? | New 500-neuron reservoir, 5 seeds, official DVS Gesture test used once | Not started. |

**What the pilot already says (measured, from `FINAL-SUMMARY.md`)**
- LLM arm 139/208 = 66.8 %, random search 127/208 = 61.1 %, exact McNemar p = 0.088. This is not significant.
- The LLM's kept changes were input gain ×1.5 and τ_m 20 → 6 ms. It did not improve the recurrent structure.
- Raw input counts with ridge (no reservoir) came within 1–5 points of the random reservoir.
- The paper reports exactly this. Its claims are limited to DVS Gesture, one LLM and one seed.

**How Phase B decides the answer**
- **Primary contrast:** LLM-edited (L) minus the tuned original (T), measured as recording-level test accuracy averaged over 5 seeds.
- **Success:** the estimate is ≥ +3 points **and** the lower 95 % bound is > 0.
- **Inconclusive:** the interval includes 0 but the estimate is ≥ +3. **Negative:** the estimate is < +3.
- The study is reported whatever the outcome.
- **LLM-specific credit:** L must also beat class-gain CMA-ES (C), hill-climbing (H) and random edits (R). These are Holm-corrected over three contrasts.

**Phase B arms.** Every arm starts from the same reservoir for a given seed and uses the same evaluator.

| Arm | What changes | Search |
|---|---|---|
| O original | Nothing. The reconstructed source reservoir. | 1 evaluation (reference only) |
| T tuned original | One global input gain and one global recurrent gain | 5 × 5 grid = 25 evaluations |
| C class gains | 4 multipliers: E→E, E→I, I→E, I→I | CMA-ES, B evaluations |
| R random edits | Shared patch rules | B independent random patches, best kept |
| H hill-climber | Shared patch rules | Random patch on the incumbent, kept if better, B evaluations |
| L LLM edits | Shared patch rules | Codex `gpt-6-astra`, kept if better, B evaluations |

C, R, H and L all start from T and may change only recurrent-weight magnitudes. B = 50, reduced by the cost rule in Task B8.

```mermaid
flowchart LR
    subgraph A[Phase A — by 28 Nov]
      A1[Pilot tables] --> A3[Figures]
      A2[Representation analysis] --> A3 --> A4[Fact sheet for paper]
    end
    subgraph B[Phase B — follow-up]
      B1[Source manifest] --> B2[Simulator port] --> B3[Splits + audit]
      B3 --> B4[Evaluator] --> B5[Baselines O, T, input-only]
      B5 --> B6[Patch rules + C, R, H] --> B7[LLM arm] --> B8[Cost pilot + FREEZE]
      B8 --> B9[Search runs] --> B10[Test unlock once] --> B11[Analysis]
      B9 --> B12[Representation + dynamics]
    end
```

**Check the plan against your aim.** Each aim points to the task that delivers it:
- The paper states what the LLM changed → A1 trajectory table and A3 figure 1.
- The paper shows whether the liquid adds information over raw input → A2.
- Recurrent edits are isolated from other changes → B6 validator tests: every non-recurrent array is hash-identical.
- The LLM is compared fairly → B6 and B7 share one patch space and one budget, and failed proposals count.
- Test data cannot leak into search → B3 sealing, B8 freeze tag, B10 single unlock.
- A null result is still publishable → B11 reports every arm and every failure.
- Building from scratch is studied later → Follow-ups F1.

---

## Owner decisions (frozen 24 November 2026)

| Decision | Value |
|---|---|
| Venue | NICE 2027, regular paper, 4–8 pages, deadline 1 Dec 2026 AoE (website extension; the EasyChair page still says 11 Nov). |
| Paper framing | Route B. Exploratory paper on the existing pilot. This file's Phase B is the follow-up protocol. |
| Paper research question | The Phase A question above, with claims scoped to DVS Gesture and the 10k-neuron pilot. |
| Reservoir model | Existing current-based LIF (technical design §2, Eqs. 5–6) with Maass-style distance-dependent E/I connectivity at N = 500. It is a **documented reconstruction**, not a reproduction. Dynamic synapses are omitted and declared. |
| Controls | Tuned original T and same-budget class-gain CMA-ES C are required. |
| Official test | `ibmGestureTest` may be scored **once**, after the B8 freeze. |
| Budget | B = 50 evaluations per search arm, 5 paired seeds, one LLM run per seed, practical margin +3 points of accuracy. |
| Compute cap | 300 GPU-hours for all of Phase B. |
| LLM | Codex CLI, model `gpt-6-astra`, `model_reasoning_effort="high"`, as in the pilot. |
| Building from scratch | A follow-up arm (F1), outside Phase B. |

## Global constraints (every task)

- **Test first.** For each task: write the named tests, run them and see them fail, implement, see them pass, then commit. Run the tests with `python -m pytest -q`.
- **Files** stay under 200 lines (300 at most). Use one module per concept, dataclasses for configs, pure functions for maths, and shape comments such as `(B, T, N)`.
- **Ported code** keeps a header with the source path, the parent-repo commit or snapshot hash, and the licence. Reuse `lsm_conference.{aedat,events,features,folds,ridge,records}` unchanged.
- **Number labels.** Every number in a report or ledger is labelled `measured`, `derived` or `UNVERIFIED`, as in the pilot. Values marked UNVERIFIED in this plan are frozen choices, not cited facts.
- **Units.** Time in seconds in code. `beta = exp(-dt/tau)` with `dt = 0.001 s`. Weights are voltage-equivalent jumps. OFF events are a separate input channel, never a negative current.
- **Data.** Datasets and raw outputs live outside Git, under `$DVS_ROOT` (the directory containing `DVSGesture/`, as passed via `--root` in `../side_studies/dvsgesture_wsp/a2.sbatch`) and `$RUN_ROOT` (default `../results/conference/`). Commit summaries and small JSON/CSV only.
- **Slurm.** Copy the header style of `../side_studies/dvsgesture_wsp/a2.sbatch`: `--partition=gpu --account=hpc --gres=gpu:1 --no-requeue --exclude=spark-2c1b`. Log every job ID, wall time and GPU-hours in `../COLLABORATION.md`. Check out an immutable code snapshot per job: copy the files and verify a `SHA256SUMS`, as the pilot did.
- **Ledger.** Every evaluation, including failed, rejected or non-finite ones, appends one JSON line to `$RUN_ROOT/<seed>/<arm>/ledger.jsonl`. Each line holds: arm, seed, index, patch or parameters, weight SHA-256, CV accuracy, per-class recall, E/I rates, wall seconds, GPU seconds, status.
- **Commits.** The author is the repository owner's configured Git identity. Messages are plain and carry no co-author or tool-attribution trailers. Commit to `main` after each task.
- **Stop rule.** Stop and write `BLOCKED.md` (cause, evidence, options) **only** if one of these happens:
  1. a test-set file is opened before B10;
  2. the B8 cost rule cannot fit the cap even at B = 12 and 3 seeds;
  3. the simulator fails a B2 reference test after two fix attempts;
  4. an exposure-audit finding shows `ibmGestureTest` was previously read.

  Otherwise apply the written fallback and continue.

## Review focus

1. **Test leakage.** Any code path that lists or decodes `ibmGestureTest` before the `freeze-v1` tag must raise. Pinned by B3 `test_test_release_sealed`.
2. **Edits leaking outside recurrent magnitudes.** A patch that changes a sign, adds an edge or touches `w_in` or τ must be rejected. Pinned by B6 `test_patch_preserves_everything_else`.
3. **Unequal budgets.** Failed or invalid proposals count against B for every arm. Pinned by B6 `test_failed_proposal_consumes_budget`.
4. **Readout fitted on evaluation rows.** Adding held-out rows must not change the scaler or ridge weights. Pinned by B4 `test_heldout_rows_do_not_change_fit`.
5. **Silent or saturated reservoirs** must yield a finite score and be flagged, not crash. Pinned by B4 `test_silent_reservoir_scores_chance`.

---

## Phase A — pilot evidence for the 1 December paper

Phase A reads only existing files. It runs no new search, opens no confirmation payload and touches no official test. The pilot's confirmation set was used once already, so every Phase A analysis is **post hoc** and labelled as such. All output goes to `paper/pilot/`, with the reusable maths in `src/lsm_conference/`. `$PILOT` = `..` (the parent `lsm-search` directory).

### Task A1: Pilot result tables

**Files:** create `src/lsm_conference/stats.py`, `scripts/pilot_tables.py`, `tests/test_stats.py`, `tests/test_pilot_tables.py`.

**Interfaces:**
- `mcnemar_exact(b: int, c: int) -> float`: two-sided exact binomial p-value.
- `wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]`.
- `discordant(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int]` returns (only A correct, only B correct).
- `pilot_tables(pilot_root: Path, out: Path) -> None` writes CSVs.

**Tests (pinned values):**
- `mcnemar_exact(27, 15)` ≈ 0.08843 (abs 1e-5) and `mcnemar_exact(25, 15)` ≈ 0.15386 (abs 1e-5). These match FINAL-SUMMARY.
- `wilson(139, 208)` ≈ (0.60174, 0.72869) (abs 1e-4), matching `confirmation-A2.json`.
- `test_pilot_tables` builds a temporary `pilot_root` holding three fake `confirmation-A*.json` files and a fake `manifest.json` (4 subjects × 3 recordings). It asserts the per-subject accuracy CSV has 4 rows per arm and that the discordant counts match a hand count.

**Outputs written by running `python scripts/pilot_tables.py --pilot-root .. --out paper/pilot`:**
- `arms.csv`: one row per arm with selection, confirmation, Wilson 95 % interval, evaluations, search GPU-hours and spike rate. Sources: `results/dvsgesture-wsp-phase3/*.json`, `results/dvsgesture-wsp-a2-results/summary.json` and FINAL-SUMMARY cost lines.
- `per_subject.csv`: confirmation accuracy per subject per arm. Map clips to subjects using `manifest.json` `confirmation_paths` (the `userNN_` prefix), in the same order as `labels`.
- `paired.csv`: A2 against A1 and A2 against A0, with discordant counts and exact McNemar p. Also the re-split from `results/dvsgesture-wsp-exploratory/summary.json`, labelled exploratory.
- `trajectory_A2.csv`: one row per trial (0–11) and per follow-up run (A2x 000–003). Columns: trial, parent, kept, selection accuracy, spike rate, and `change`, a one-line description from the first paragraph of `side_studies/dvsgesture_wsp/{candidate,followup}_NNN.md`. Sources: `results/dvsgesture-wsp-a2-results/{,A2x/}evaluation-NNN.json`.
- `trajectory_A1.csv`: the same columns from `results/dvsgesture-wsp-5aa1339ab1d27e9e/evaluation-NNN.json`.

**Done when:** the tests pass, all five CSVs exist, and the `arms.csv` confirmation counts equal 129, 127 and 139 out of 208.
**Commit:** `Add pilot result tables for the conference paper`

### Task A2: Post-hoc representation analysis on development data

**Purpose:** decide between two explanations for the weak liquid.
- **(a) Compression:** the liquid lost information that distinguishes gestures.
- **(b) Readout limit:** the information is still there, but ridge cannot use it, because there are 682 training rows against 160,000 features or because the classes are not linearly separable.

Ridge already saw every recorded neuron-window feature, so neuron sampling is not tested here. Use **search-train only** (682 recordings, 15 subjects) with 5-fold subject-grouped CV, so neither the selection set nor the confirmation set is reused.

**Inputs:**
- A0: `results/dvsgesture-wsp-25081ca8fc85c105/input-frames.npz`. Keys `frames (869,16,2048)`, `labels`, `train (682,)`, `selection`.
- A1:4: `results/dvsgesture-wsp-5aa1339ab1d27e9e/features-004.npy (869,160000)`.
- A2:7: `features-007.npy`. Its `feature_sha256` is in `results/dvsgesture-wsp-a2-results/evaluation-007.json`.
  - First search the cluster copy of `results/` (see `../COLLABORATION.md` for host and paths).
  - If it is absent, rebuild it with one Slurm job from the A2 evaluator snapshot `90695498fad49946`, following the `a2.sbatch` argument order with trial 7. Accept the result only if both weight hashes and the feature SHA-256 match `evaluation-007.json`.
  - If they don't match after one retry, report A2 as "not reproduced" in A4 and continue with A0 and A1.
- Subject IDs: `group_folds` from `lsm_conference.folds` needs the subject per row. Take it from the same manifests the pilot used, via the `side_studies/dvsgesture_wsp/data.py` `discover` order.

**Files:** create `src/lsm_conference/geometry.py`, `src/lsm_conference/probes.py`, `scripts/pilot_representation.py`, `tests/test_geometry.py`, `tests/test_probes.py`.

**Feature layout:** confirm the column order of the `(869, 160000)` features (neurons × windows × views) from `side_studies/dvsgesture_wsp/harness.py` `measured_features` before reshaping. Record it in the output.

**Interfaces:**
- `participation_ratio(x: np.ndarray) -> float | None` for `x (m, d)`. Centre the data. PR = (Σλ)² / Σλ². Return `None` if total variance is 0.
- `effective_rank(x) -> float | None`: exp(−Σ p log p), with p = λ / Σλ.
- `scatter_ratio(x, y) -> float | None`: trace(S_between) / trace(S_within).
- `grouped_cv(fit_predict, x, y, groups, folds) -> float`. It returns recording-level accuracy, with every transform fitted on the fitting rows only.
- `ridge_fp(lambdas)`, `knn_fp(k)` and `rbf_kernel_ridge_fp(lambdas, gammas)` return `fit_predict` callables. Each selects its hyperparameters by inner subject-grouped CV.
- `pca_fp(k, inner)` wraps an inner `fit_predict` after train-fitted PCA to k components.
- `reconstruction_r2(x_liquid, target, groups, folds, lambdas) -> float`. It gives held-out R² for multi-output ridge from liquid features to the target.

**Probes.** All are run for A1 and A2. They are post hoc, so the agent reports their numbers without choosing anything from them.

| ID | Comparison | Supports (a) | Supports (b) |
|---|---|---|---|
| P1 | Ridge accuracy on input alone, and on input + liquid concatenated (each block standardized) | Input + liquid ≈ input | Input + liquid > input |
| P2 | `reconstruction_r2` from liquid to the out-of-fold ridge class scores of the input A0 | Low held-out R² | High R² |
| P3 | k-nearest-neighbour and RBF kernel ridge against linear ridge, on the same features, for input and liquid | No nonlinear gain for the liquid | Nonlinear gain for the liquid larger than for the input |
| P4 | Accuracy against PCA width k ∈ {16, 32, 64, 128, 256, 512} (≤ 681), and against the number of training subjects {5, 8, 11, 12} | Flat in both | Peak at small k, or still rising with more subjects |
| P5 | 4 windows summed into 1, against 4 windows | (temporal information is lost by pooling) | Reported as a separate aggregation effect |

**Interpretation rule:** report which pattern each probe shows. Claim compression only if P1 and P2 both point to (a). Claim a readout limit only if P1 shows a gain and at least one of P3 or P4 points to (b). Otherwise report the result as unresolved. PR, effective rank and scatter ratio are descriptive only.

**Tests:**
- PR of `x = diag-scaled Gaussian` with equal variances in 10 dimensions is ≈ 10 (within 0.5, m = 5,000).
- PR with one dominant direction is ≈ 1.
- A constant matrix gives `None`.
- Effective rank equals PR when the eigenvalues are equal.
- `grouped_cv` with `pca_fp` fits PCA on fitting rows only: changing a held-out row leaves the fitted components unchanged.
- On synthetic XOR data, `knn_fp` scores ≥ 0.9 and `ridge_fp` ≤ 0.6.
- `reconstruction_r2` ≈ 1 when the target is a linear map of x, and ≈ 0 for an independent target.
- No two folds share a subject.

**Run:** λ grid = `side_studies/dvsgesture_wsp/harness.py` `LAMBDAS`; k ∈ {1, 5, 15}; γ ∈ {0.1, 1, 10} / d (UNVERIFIED); subject-count subsets use 5 random draws each, seed 20261124.

**Output:** `paper/pilot/representation.csv` and `paper/pilot/representation.md`. The markdown gives the P1–P5 table with the pattern shown for each probe, the verdict from the interpretation rule, and PR, effective rank and scatter ratio for A0, A1 and A2. Every number is labelled `derived, post hoc, search-train CV`.

**Size claims:** this pilot has one size (10,000 neurons). Any claim that compression depends on size belongs to F2, with matched in-degree, matched training subjects and matched PCA widths.

**Done when:** the tests pass and both outputs exist with all three representations, or with A2 explicitly marked not reproduced.
**Commit:** `Add post-hoc compression and readout-limit probes on pilot features`

### Task A3: Paper figures

**Files:** create `scripts/pilot_figures.py`. Add `paper = ["matplotlib>=3.8"]` to `pyproject.toml` optional dependencies.

Four figures, saved as PDF and PNG in `paper/pilot/figures/`, all made from A1/A2 CSVs only:
1. `trajectory.pdf`: selection accuracy against evaluation index for A1 and A2. Kept A2 steps are labelled with their change (for example "input ×1.5", "τ_m 7.5 → 6 ms"). Rejected steps are hollow markers.
2. `confirmation.pdf`: confirmation accuracy per arm with Wilson bars, plus per-subject dots joined across arms.
3. `probes.pdf`: P1–P4 accuracies for A0, A1 and A2, with PCA-width and subject-count curves as lines.
4. `spectrum.pdf`: normalized eigenvalue spectra for A0, A1 and A2.

Use one colour per arm across all figures. Axis labels carry units. The figures are single-column width (3.5 in).

**Done when:** the script runs end to end from the CSVs, and every figure opens and is non-empty (assert file size > 5 kB in a smoke test `tests/test_pilot_figures.py`, skipped if matplotlib is missing).
**Commit:** `Add pilot figures for the conference paper`

### Task A4: Fact sheet for the manuscript

**Files:** create `paper/pilot/FACTS.md`. Writing the manuscript is the owner's job and outside this plan.

**Contents:**
1. The research question and claim scope, copied from "At a glance".
2. A claim table. Each row has the claim sentence, the number(s), the label, and the source file and field. It covers at least: the A2 vs A1 result, the A2 changes, A0 vs A1, the re-split (exploratory), the representation results and costs.
3. A limitations list copied from FINAL-SUMMARY, plus:
   - the post-hoc status of A2;
   - that the LLM changed non-weight parameters;
   - one seed per arm;
   - 4 confirmation subjects;
   - a closed LLM whose version may drift.
4. "Next study" paragraph: a five-sentence summary of Phase B.
5. Related work to cite, each as a verified link with an evidence label:
   - the [Weight-Space Programming blog](https://rikiyat.github.io/blog/weight-space-programming/) `[blog, not peer-reviewed]`;
   - Maass et al. 2002;
   - Zhou et al. 2020 (CMA-ES LSM search, Neurocomputing);
   - Schuman et al. 2020 (EONS, NICE);
   - OpenArchEvo 2026 `[preprint]`;
   - LsmGrid (GECCO 2026).

   Add OPRO, FunSearch and EvoPrompting **only** after verifying their published versions. If a version can't be verified, list the paper as "unverified, check before citing". Add each verified source to `../research_notes/` with its link.

**Done when:** every number in FACTS.md resolves to a file and field that exists, as checked by a test, `tests/test_facts_sources.py`, that parses the source column and confirms each path exists.
**Commit:** `Add pilot fact sheet for the manuscript`

---

## Phase B — confirmatory follow-up (500 neurons, recurrent edits only)

### Task B1: Source manifest for the reconstructed reservoir

**Files:** create `protocol/source-manifest.md` and `protocol/reservoir.json`.

Read Maass, Natschläger and Markram 2002, Appendix B ([author PDF](https://www.lsm.tugraz.at/papers/lsm-nc-130.pdf)). For each item, record the source value and page, the value used here, and the reason for any difference. The items are:
- column geometry and λ;
- connection probabilities C per class pair;
- weight scales per class pair and their distribution;
- E/I fraction;
- τ_m, τ_s, threshold, reset, refractory period and delays;
- input connectivity;
- readout.

Map the values onto technical design Eqs. 3–6, with class-specific `C_xy` and weight scale `A_xy` replacing the single `p_rec`, `g_E` and `rho`.

**Fixed adaptations (UNVERIFIED, frozen here):**
- N = 500 on a 10 × 10 × 5 integer grid, with 400 E and 100 I neurons assigned by a fixed position seed.
- One τ_s for all synapses.
- One delay, d = 2 ms.
- Refractory period 2 ms.
- dt = 1 ms, threshold 1, rest 0, reset 0.
- Static synapses: no short-term plasticity.
- Weights per edge: |w| ~ A_xy · Uniform(0, 2).
- Input adapter: each neuron connects to each of the 2,048 channels with probability p_in = 0.05, with weight g_in · Uniform(0, 2) · `input_scaling(rates, alpha=0.5)` from `../src/lsm_search/graph.py`.

**Class-pair notation:** `XY` means presynaptic class X → postsynaptic class Y. `EI` is excitatory onto inhibitory. The same notation is used in B2, B6 and B11.

**Weight scale:** A_xy = a0 · r_xy.
- The ratios r_xy = |A_source,xy| / |A_source,EE| come from the PDF.
- a0 = 1 / K_EE, where K_EE is the expected E→E in-degree of the generated graph. This is a derived starting scale (all E inputs arriving together ≈ threshold), UNVERIFIED. T rescales it anyway.

**Fallbacks:**
- If a source value cannot be found, mark it `Unknown` and use the following, all UNVERIFIED:
  - τ_m = 0.02 s and τ_s = 0.005 s (the pilot's `candidate_000` values);
  - C = (EE .3, EI .2, IE .4, II .1) and λ = 2 grid units. These are recalled Maass 2002 values; replace them with the PDF values and page when found.
  - r_xy = 1 for all class pairs.

**g_in calibration (training data only, charged to cost):** bisect g_in so that the median excitatory firing rate over 20 fixed training recordings lies in [5, 50] Hz (UNVERIFIED target). Record the result in `reservoir.json`.

**Done when:** every item in the manifest has a source value and page or `Unknown`, a used value, and a label. `reservoir.json` loads into `ReservoirSpec` (B2).
**Commit:** `Add reservoir source manifest`

### Task B2: Simulator port and reservoir generator

**Files:**
- Copy, with provenance headers: `../src/lsm_search/lif.py` → `src/lsm_conference/lif.py`, and `../src/lsm_search/backends/brainpy.py` → `src/lsm_conference/simulator.py`.
- Add the `Graph` and `ModelConfig` dataclasses from `../src/lsm_search/records.py` to `src/lsm_conference/records.py`.
- Create `src/lsm_conference/reservoir.py`.
- Tests: copy the matching parent tests, plus `tests/test_reservoir.py`.
- Add `sim = [...]` and `search = ["cma==4.5.0"]` to `pyproject.toml`. Pin the brainpy, jax and numpy versions recorded in `../results/dvsgesture-wsp-5aa1339ab1d27e9e/environment.json`.

**Interfaces:**
- `ReservoirSpec` (frozen dataclass): `n, grid, n_exc, lam, C (dict[str,float]), A (dict[str,float]), p_in, g_in, alpha, tau_m_s, tau_s_s, threshold, delay_s, refractory_s, step_s`. Built by `ReservoirSpec.from_json(path)`.
- `make_reservoir(spec, rates: np.ndarray (J,), seed: int) -> Graph`. The connection probability is P_ij = C_xy · exp(−(D_ij/λ)²) with no self-edges. The sign comes from the presynaptic class.
- `edge_table(graph) -> np.ndarray (E, 2)` gives (post, pre) pairs in row-major order of nonzero `w_rec`. The edge ID is the row index, which is stable for a given graph.

**Tests:**
- Same seed → identical SHA-256 of `w_rec`; a different seed → a different one.
- Every column from an I neuron is ≤ 0 and every column from an E neuron is ≥ 0. The diagonal is 0.
- The realized connection probability per class pair is within 3 standard errors of the analytic mean over the grid.
- **Simulator reference tests**, single neuron:
  - an E input spike raises v and an I spike lowers it;
  - the subthreshold v after k steps matches Eq. 6 to 1e-10;
  - when τ_s = τ_m, the result matches the limit form;
  - a recurrent spike emitted at step t arrives at step t + 2;
  - v is clamped to reset for 2 steps after a spike;
  - two runs give bit-identical replay.

**Done when:** all tests pass on CPU. One GPU smoke job simulating 8 training recordings at N = 500 completes, and its features equal the CPU result within 1e-5. Log the job.
**Commit:** `Port LIF simulator and add reconstructed reservoir generator`

### Task B3: Development splits, sealed test and exposure audit

**Files:** create `src/lsm_conference/splits.py`, `tests/test_splits.py`, `protocol/exposure-audit.md`, `protocol/splits.json`.

**Rules:**
- Development is the whole training release: 1,077 recordings, 23 subjects (measured in `../COLLABORATION.md`). `group_folds(samples, n_folds=5, seed=20261124)` defines the 5 subject-grouped folds. Every fold must contain all 11 classes; assert this.
- The test release stays sealed. `load_test_release()` raises `RuntimeError("test release sealed")` unless the Git tag `freeze-v1` exists at HEAD **and** `protocol/frozen.json` exists and contains `"test_unlocked": true`.
- Exposure audit:
  - Search `../results/**/manifest.json` and summary files for `official_test_accessed`, and `../COLLABORATION.md` for `ibmGestureTest`.
  - Record every hit. The expectation is that none show access, and that the test archive has not been downloaded yet.
  - Record that all 23 training subjects were exposed in the pilot. That is fine for development.

**Tests:**
- `test_test_release_sealed`: the loader raises without the tag.
- Folds are disjoint by subject and cover all rows.
- Each fold has all 11 classes.
- The `splits.json` hash is stable.

**Done when:** the tests pass, the audit file lists the evidence, and `splits.json` is committed (it holds IDs and hashes only, no recording data).
**Commit:** `Add development folds, sealed test loader and exposure audit`

### Task B4: Shared candidate evaluator

**Files:** create `src/lsm_conference/encode.py` (port `encode` from `../scripts/run_gesture_accuracy.py` with a provenance header), `src/lsm_conference/evaluate.py`, `tests/test_evaluate.py`.

**Fixed observation (pilot settings, UNVERIFIED, frozen):**
- downsample factor 4 → 2,048 ON/OFF channels;
- 4 views × 2,000 ms clips per recording;
- input quantum 1 ms;
- readout filter τ_r = 0.02 s with 4 windows (`lsm_conference.features`);
- ridge λ grid = pilot `LAMBDAS`;
- recording prediction = argmax of the summed ridge scores over the 4 views.

**Interface:**
- `evaluate(graph, config, data, folds, lambdas) -> Evaluation`.
- `Evaluation` (dataclass) holds: `cv_accuracy`, `per_class_recall (11,)`, `predictions (n_rec,)`, `rate_e_hz`, `rate_i_hz`, `silent_fraction`, `scatter_ratio`, `weight_sha256`, `wall_s`, `status`.
- Per fold: fit the scaler and ridge on the fitting subjects, choosing λ by inner 4-fold subject-grouped CV within the fitting subjects; then score the held-out fold. `cv_accuracy` is the mean over the 5 folds.
- Cache features under `$RUN_ROOT/cache/<weight_sha256>.npy`.

**Tests:**
- `test_heldout_rows_do_not_change_fit`.
- `test_silent_reservoir_scores_chance`: all-zero features give a finite accuracy ≤ 0.2 and `status="silent"`.
- On a synthetic two-class linearly separable feature set, the result is ≥ 0.95.
- Identical graphs give an identical `Evaluation`.

**Done when:** the tests pass, and one GPU evaluation of a seed-1 O reservoir completes and is logged with `wall_s`.
**Commit:** `Add shared reservoir evaluator`

### Task B5: Baselines O, T and input-only

**Files:** create `src/lsm_conference/baselines.py`, `scripts/run_baselines.py`, `tests/test_baselines.py`.

- **O:** for seeds s = 1…5, `make_reservoir(spec, rates, seed=s)`, then one evaluation.
- **T:** a 5 × 5 grid of input-gain multipliers {0.5, 0.75, 1, 1.5, 2} × recurrent-gain multipliers {0.5, 0.75, 1, 1.5, 2} (UNVERIFIED). Each point applies global multipliers to `w_in` and `w_rec`. Select by highest `cv_accuracy`; break ties by the point closest to (1, 1). T(s) becomes the start for C, R, H and L. Its `w_in` is frozen from here on.
- **Input-only:** binned input counts on the same views and folds. Choose the transform {count, log1p} × windows {1, 4, 8, 16} by dev CV, as the pilot's A0 did. Also run a width-matched version: train-fitted PCA to 500 dimensions.

**Tests:**
- The grid has 25 distinct points.
- The selection is deterministic under ties.
- T's `w_rec` equals O's `w_rec` × a scalar.

**Done when:** `$RUN_ROOT/<seed>/{O,T}/ledger.jsonl` exist for all 5 seeds, the input-only ledger exists, and `paper/followup/baselines.csv` summarizes them with labels.
**Commit:** `Run original, tuned and input-only baselines`

### Task B6: Patch rules and arms C, R, H

**Files:** create `src/lsm_conference/patch.py`, `src/lsm_conference/search.py`, `tests/test_patch.py`, `tests/test_search.py`.

**Patch format (JSON):**
```json
{"ops": [{"select": {"edge_ids": [3, 17]}, "mult": 1.2},
         {"select": {"class_pair": "IE"}, "mult": 0.9},
         {"select": {"post_neurons": [5, 9]}, "mult": 1.1},
         {"select": {"pre_neurons": [40]}, "mult": 0.8}],
 "rationale": "one paragraph"}
```
- Ops apply in order and multiply |w| of the selected existing edges.
- The cumulative multiplier per edge, relative to T, is clipped to **[0.5, 2.0]** (UNVERIFIED, frozen). The ledger records clipping.
- At most 64 ops per patch.

**Interfaces:**
- `validate_patch(patch: dict, n_edges: int, n: int) -> None` raises `PatchError` on: unknown keys, missing edges, `mult` that is non-finite or ≤ 0, or too many ops.
- `apply_patch(t_w_rec, cumulative (E,), patch, edges) -> tuple[w_rec, cumulative]`.
- `random_patch(rng, n_edges, n) -> dict`. Choose the selector type uniformly from {class_pair, post_neurons (random 5 %), pre_neurons (random 5 %), edge_ids (random 1 %)}, then draw `mult` log-uniform in [0.5, 2] (UNVERIFIED).
- `run_class_cma(t_graph, budget, seed)`: CMA-ES over 4 log2-multipliers in [−1, 1], σ0 = 0.3, population size = pycma default, stopping at `budget` evaluations. Every evaluation counts.
- `run_random(t_graph, budget, seed)`: independent random patches of T; keep the best.
- `run_hill(t_graph, budget, seed)`: random patch composed on the incumbent; keep it if `cv_accuracy` is strictly greater.

**Tests:**
- `test_patch_preserves_everything_else`: after any valid patch, `w_in`, the zero pattern of `w_rec`, the sign of every edge, and all `ModelConfig` fields are hash-identical.
- `test_failed_proposal_consumes_budget`: an invalid patch is logged with `status="invalid"`, and the remaining budget drops by 1.
- Cumulative clipping holds at [0.5, 2].
- A class_pair op changes only that class's edges.
- Every arm's ledger has exactly `budget` rows.
- Ties go to the earlier evaluation.

**Done when:** the tests pass, and a CPU dry run at N = 50 with budget 5 completes for all three arms.
**Commit:** `Add recurrent patch rules and class-gain, random and hill-climb arms`

### Task B7: LLM arm

**Files:** create `src/lsm_conference/inspect.py`, `scripts/run_llm_arm.sh`, `protocol/llm-prompt.md`, `tests/test_inspect.py`.

**Setup:**
- **Runner:** modelled on the `a2step` branch of `../side_studies/dvsgesture_wsp/run_codex.sh`. Each evaluation is one fresh `codex exec -m gpt-6-astra -c model_reasoning_effort="high" -s workspace-write --json` turn.
- **Working directory:** `$RUN_ROOT/<seed>/L/work/`. It contains only the prompt, the ledger so far, the inspection outputs, and the patch to be written. No dataset path is passed. The turn writes `patch_NNN.json`. The evaluator runs it as a separate Slurm job and appends the ledger line.
- **Interruptions:** if a usage limit interrupts a turn, resume it with `codex exec resume`. A turn that produces no valid patch counts as one consumed evaluation with `status="invalid"`.
- **Inspection tools:** the agent calls `python -m lsm_conference.inspect <graph.npz> {summary|neurons|edges --ids a:b}`. This is read-only.
  - `summary` gives counts and weight statistics per class pair, and in/out strength histograms.
  - `neurons` gives per-neuron in/out strength, class and last measured rate.
  - `edges` returns at most 1,000 rows.
- **Feedback per evaluation:** the same `Evaluation` fields that C, R and H log. Test data never enters this loop.
- **Prompt:** `protocol/llm-prompt.md` states:
  - the task;
  - the patch format and bounds;
  - that the budget is B and how much remains;
  - that only recurrent magnitudes may change;
  - keep-if-better from T.

  It makes no claims about which edits work.
- **Logging:** every prompt, response, patch, token count and wall time goes to the ledger.

**Tests:** `inspect` output for a fixed tiny graph matches a stored expectation; the `edges` row cap is enforced; `inspect` never opens a dataset path. Monkeypatch `open` to fail on `$DVS_ROOT`.

**Done when:** the tests pass, and a two-evaluation dry run on seed 1 completes end to end with a real Codex call. That dry run is charged to the B8 pilot, not to the L budget.
**Commit:** `Add LLM edit arm runner and read-only weight inspection`

### Task B8: Cost pilot and freeze

**Files:** create `protocol/frozen.json` and `protocol/FREEZE.md`.

1. Measure the mean `wall_s` × GPUs per evaluation (t_eval) from the B4–B7 runs.
2. Compute the projected GPU-hours: `P(B, S) = S · (1 + 25 + 4B) · t_eval + S · 6 · t_eval + 30`. The second term is an upper bound for the B10 final refits and test simulation (6 arms per seed). The 30 h are reserved for B12.
3. Choose the largest B in {50, 40, 30, 20, 12} with `P(B, 5) ≤ 300`. If none fits, use S = 3 with the largest fitting B. If still none fits, apply the stop rule.
4. Write `frozen.json`. It holds: B, S, the seeds, every UNVERIFIED value in this plan, `reservoir.json`, the splits hash, the λ grid, the patch bounds, the LLM model ID and settings, the prompt hash, the analysis rule from B11, and `"test_unlocked": false`.
5. Commit and create the annotated tag `freeze-v1`. From here on no setting changes. Any deviation is logged in `FREEZE.md` with its date and reason, and reported in B11.

**Done when:** the tag exists and `frozen.json` validates against the fields above (`tests/test_frozen.py`).
**Commit:** `Freeze follow-up protocol`

### Task B9: Search runs

For s in seeds: run C, R, H and L from T(s) with budget B, as Slurm jobs. Arms may run concurrently, and the GPU-hour running total is checked after each job. If the total reaches 290 h, stop launching and finish analysis on the completed seeds. Every arm then has the same number of completed seeds, and the cut is reported.

Each arm's selected matrix is its incumbent with the highest `cv_accuracy`, ties to the earlier evaluation. Record its hash in `$RUN_ROOT/<seed>/<arm>/selected.json`.

**Done when:** every (seed, arm) has `budget` ledger rows and `selected.json`, and `paper/followup/search-summary.csv` lists dev CV accuracy, the number of edits and the changed-edge fraction per selected matrix.
**Commit:** `Record follow-up search results`

### Task B10: Single test unlock

1. Download the official test archive through the same Tonic/Zenodo route used for the training release (`../COLLABORATION.md`, 2026-11-04 entry). Record its SHA-256.
2. Set `"test_unlocked": true` in a commit after `freeze-v1`.
3. For each seed and each arm O, T, C, R, H and L: refit the scaler and ridge on all 23 development subjects (λ by subject-grouped 5-fold CV), then predict every test recording once.
4. Save `paper/followup/test_predictions.csv` with columns: recording, subject, label, seed, arm and prediction.
5. Verify the test recording and subject counts against the Tonic documentation (expected 264 recordings, users 24–29; record the measured values).

**Done when:** the predictions file has `n_test × S × 6` rows and no test file was read before this commit (the audit log shows no earlier access).
**Commit:** `Score official test release once`

### Task B11: Analysis and report

**Files:** create `src/lsm_conference/analysis.py`, `tests/test_analysis.py`, `scripts/analyze_followup.py`, `paper/followup/REPORT.md`.

**Interfaces:**
- `paired_difference(preds, arm_a, arm_b) -> float` gives the mean over seeds of recording-level accuracy(a) − accuracy(b).
- `hierarchical_bootstrap(preds, arm_a, arm_b, n=10000, seed=20261124) -> (lo, hi)`. Each replicate resamples test subjects with replacement, then seeds with replacement, then takes the percentile 95 % interval.
- `holm(pvals: dict) -> dict`.

**Rules:**
- **Primary:** L − T.
  - **Success:** the estimate is ≥ 0.03 and lo > 0.
  - **Inconclusive:** the estimate is ≥ 0.03 and lo ≤ 0.
  - **Negative:** the estimate is < 0.03.
- **Secondary:** L − C, L − H and L − R. Use bootstrap one-sided p = the fraction of replicates ≤ 0, with Holm correction over these three.
- **Descriptive:** T − O, every arm against input-only, per-subject and per-seed differences, the dev-to-test gap, and supplementary per-seed exact McNemar tests.

**Tests:**
- Known two-arm predictions give the hand-computed difference.
- The bootstrap is deterministic under its seed.
- Holm on {0.01, 0.04, 0.03} gives {0.03, 0.06, 0.06}.

**Report contents:**
- The main table: arms × (dev CV, test accuracy, difference from T, 95 % interval).
- What L changed: class-pair multiplier summaries and the rationale excerpts.
- Costs: GPU-hours, tokens and failures per arm.
- Every deviation, with each number labelled.

**Done when:** the tests pass and REPORT.md states the verdict using exactly one of: success, inconclusive or negative.
**Commit:** `Analyze follow-up and report verdict`

### Task B12: Representation and dynamics (descriptive)

**Files:** create `src/lsm_conference/dynamics.py`, `tests/test_dynamics.py`, `scripts/run_diagnostics.py`. Reuse `geometry.py` from A2.

Run on the development data for O, T and the selected L and C matrices of every seed. None of these results feed back into selection.
- **E3:** PR, effective rank, scatter ratio, and the A2 probes P1–P5 for input-only, O, T, L and C. Add a time-resolved readout with 16 windows against the pooled 4-window readout.
- **E4:**
  - **Rates:** E/I firing rates, silent fraction, and Pearson neuron correlation in 10 ms bins.
  - **Reliability under jitter:** Gaussian input-time jitter, σ = 1 ms (UNVERIFIED), 2 repeats on 50 development recordings. Report R = Cov_j / mean Var_j, with constant features counted separately.
  - **Paired-history memory:** two different 500 ms prefixes followed by the same 1,000 ms suffix. Plot the RMS state distance against time, for each arm and for a recurrence-disabled control (`w_rec = 0`).

**Tests:**
- R = 1 for identical repeats with non-constant features.
- For one neuron with `w_rec = 0` and subthreshold input, the voltage difference between the two histories after the common suffix matches the homogeneous solution of Eq. 6 (from the voltage and current differences at suffix onset) to 1e-8.

**Done when:** `paper/followup/diagnostics.md` and its figures exist with labelled numbers.
**Commit:** `Add follow-up representation and dynamics diagnostics`

---

## Follow-ups (not started by the agent; each needs an owner go-ahead)

- [ ] **F1 Building from scratch.** The LLM writes a deterministic `build()` that returns `w_in`, `w_rec` and intrinsic parameters for N = 500, with no starting reservoir. It then refines its own build with keep-if-better on development feedback, as the pilot's A2 did. Compare it with random search over the same build space at the same budget, and report O, T and the best edited reservoir as reference points. Topology, input map and intrinsic parameters all change, so the result cannot be credited to recurrent weights. Analyse it separately from B11.
- [ ] **F2 Sizes.** Repeat Phase B at 4,000 and 10,000 neurons, preserving the expected recurrent in-degree per class pair and the weight law.
- [ ] **F3 Families and tasks.** Kaiser, Wijesinghe and Deckers ELSM reservoirs; N-MNIST and SHD. Keep the input adapter fixed within each paired comparison.
- [ ] **F4 Transfer.** Put recurrent weights edited on a source task into a target reservoir, and refit the target readout.

## Review history

- **24 Nov 2026, first draft.** Claude review. Findings covered attribution, the weight-inspection interface, test exposure, power, repeated validation, source fidelity, and feature and dynamics controls.
- **24 Nov 2026, assessment for NICE 2027.** Owner decisions recorded above. The plan was restructured into Phase A (pilot paper by 1 Dec) and Phase B (confirmatory follow-up) for autonomous execution. Changes:
  - a tuned original T is now the primary comparator, with the scalar-gain control folded into T;
  - same-budget class-gain CMA-ES was added;
  - one patch space is shared by C, R, H and L;
  - the official test is used once after `freeze-v1`;
  - building from scratch was moved to F1.
