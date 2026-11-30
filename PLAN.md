# Programming a spiking reservoir with an LLM

> **Agent:** execute task by task with superpowers:executing-plans. The owner authorized autonomous execution on 24 Nov 2026. The per-step confirmation rule in `../AGENTS.md` is waived for these tasks; all other rules apply. After every task, update the progress tracker (see Rules).

## Aim

| | Question | Evidence |
|---|---|---|
| **Paper (Phase A, due 28 Nov)** | When an LLM may program a spiking reservoir under a fixed evaluation budget, what does it change, and does that beat random search on held-out data? | Existing 10,000-neuron DVS Gesture pilot. No new search. |
| **Follow-up (Phase B)** | Do LLM edits to **recurrent weights only** beat the same reservoir at a tuned operating point, and non-LLM search with the same edit rules and budget? | New 500-neuron reservoir, 5 seeds, official test scored once. |

**Pilot facts** (measured, `../side_studies/dvsgesture_wsp/FINAL-SUMMARY.md`): LLM 139/208 = 66.8 %, random search 127/208 = 61.1 %, exact McNemar p = 0.088. The LLM's kept changes were input gain ×1.5 and τ_m 20 → 6 ms, not recurrent structure. Raw input counts came within 1–5 points of the random reservoir. Paper claims stay scoped to DVS Gesture, one LLM and one seed.

**Phase B verdict.** Primary: L − T, recording-level test accuracy averaged over seeds. **Success:** estimate ≥ +3 points and lower 95 % bound > 0. **Inconclusive:** estimate ≥ +3, bound ≤ 0. **Negative:** estimate < +3. LLM-specific credit also needs L to beat C, H and R (Holm over three). Report every outcome.

| Arm | Changes | Search |
|---|---|---|
| O original | nothing | 1 evaluation, reference |
| T tuned original | global input gain × global recurrent gain | 5 × 5 grid |
| C class gains | multipliers for EE, EI, IE, II | CMA-ES, B evaluations |
| R random | shared patch rules | B random patches, keep best |
| H hill-climb | shared patch rules | patch the incumbent, keep if better |
| L LLM | shared patch rules | Codex `gpt-6-astra`, keep if better |

C, R, H and L start from T and change only recurrent-weight magnitudes. B = 50, reduced only by the B8 cost rule.

## Owner decisions (24 Nov 2026)

- **Venue:** NICE 2027 regular paper, 4–8 pages, 1 Dec 2026 AoE (website extension; EasyChair still says 11 Nov). The owner writes the manuscript.
- **Model:** current-based LIF from `../reports/lsm-paper-technical-design.md` §2 (Eqs. 5–6), Maass-style distance-dependent E/I connectivity, N = 500. Called a documented reconstruction, not a reproduction. No dynamic synapses.
- **Official test** (`ibmGestureTest`): scored once, after the `freeze-v1` tag.
- **Budget:** B = 50 per search arm, 5 paired seeds, one LLM run per seed, 300 GPU-hours total for Phase B.
- **LLM:** Codex CLI, `gpt-6-astra`, `model_reasoning_effort="high"`.
- **Building from scratch** is follow-up F1, not Phase B.

## Rules for every task

- **Test first:** write the named tests, see them fail, implement, see them pass (`python -m pytest -q`), commit to `main`, push.
- **Code:** files under 200 lines; dataclasses for configs, pure functions for maths, shape comments. Ported code keeps a header with source path, snapshot hash and licence. Reuse `lsm_conference.{aedat,events,features,folds,ridge,records}` unchanged.
- **Numbers:** label every reported number `measured`, `derived` or `UNVERIFIED`. UNVERIFIED values in this plan are frozen choices, not facts.
- **Units:** seconds; `beta = exp(-dt/tau)`, `dt = 0.001 s`; weights are voltage-equivalent jumps. OFF events are a separate channel, never negative current. `XY` means presynaptic X → postsynaptic Y.
- **Data:** outside Git, under `$DVS_ROOT` (contains `DVSGesture/`; see `--root` in `../side_studies/dvsgesture_wsp/a2.sbatch`) and `$RUN_ROOT` (default `../results/conference/`).
- **Slurm:** copy the `a2.sbatch` header (`--partition=gpu --account=hpc --gres=gpu:1 --no-requeue --exclude=spark-2c1b`) and its snapshot-plus-`SHA256SUMS` pattern. Log job ID, wall time and GPU-hours in `../COLLABORATION.md`.
- **Ledger:** every evaluation, including failed and invalid ones, appends a JSON line to `$RUN_ROOT/<seed>/<arm>/ledger.jsonl`: arm, seed, index, patch or parameters, weight SHA-256, CV accuracy, per-class recall, E/I rates, wall s, GPU s, status.
- **Commits:** the owner's Git identity, plain messages, no co-author or tool-attribution trailers.
- **Progress tracker:** when a task starts, finishes or blocks, and at least every 6 hours during long runs, edit `progress/progress.json` (`now`, task `status` todo/doing/done/blocked with a one-line `note`, `gpu_hours_used`, a `log` entry with UTC time), then republish with the Artifact tool: `file_path` `progress/index.html`, `files` `{"progress.json": "progress/progress.json"}`, `url` https://claude.ai/artifact/J4EeLAswfZkecnCDaxgFvp. Any departure from this plan goes in `plan_changes` and in the B11 report.
- **Stop only if:** a test-set file is opened before B10; the B8 rule cannot fit the cap at B = 12 and 3 seeds; a B2 reference test still fails after two fixes; or the audit shows `ibmGestureTest` was read before. Then write `BLOCKED.md` (cause, evidence, options), mark the task `blocked`, and stop. Otherwise use the written fallback and continue.

**Review focus** (each pinned by a test): test files unreadable before the freeze (B3); patches cannot touch anything but recurrent magnitudes (B6); invalid proposals consume budget (B6); held-out rows never change a fit (B4); a silent reservoir scores at chance without crashing (B4).

---

## Phase A — pilot evidence (no new search, all post hoc)

Inputs live in the parent directory `..`. Outputs go to `paper/pilot/`.

### A1 Pilot result tables
- **Files:** `src/lsm_conference/stats.py`, `scripts/pilot_tables.py`, `tests/test_stats.py`, `tests/test_pilot_tables.py`.
- **Functions:** `mcnemar_exact(b, c) -> float`; `wilson(k, n, z=1.959964) -> (lo, hi)`; `discordant(correct_a, correct_b) -> (only_a, only_b)`; `pilot_tables(pilot_root, out)`.
- **Tests:** `mcnemar_exact(27, 15)` ≈ 0.08843 and `(25, 15)` ≈ 0.15386 (abs 1e-5); `wilson(139, 208)` ≈ (0.60174, 0.72869) (abs 1e-4); a fake pilot root (3 arms, 4 subjects × 3 recordings) gives 4 subject rows per arm and hand-counted discordants.
- **Outputs:**
  - `arms.csv`: selection, confirmation, Wilson interval, evaluations, GPU-hours and spike rate per arm.
  - `per_subject.csv`: confirmation accuracy per subject, mapping clips through the `userNN_` prefix in `results/dvsgesture-wsp-phase3/manifest.json` `confirmation_paths`.
  - `paired.csv`: A2–A1 and A2–A0, plus the re-split from `results/dvsgesture-wsp-exploratory/summary.json`, labelled exploratory.
  - `trajectory_A2.csv` and `trajectory_A1.csv`: trial, parent, kept, selection accuracy, spike rate and a one-line change. Sources: `results/dvsgesture-wsp-a2-results/{,A2x/}evaluation-NNN.json`, `results/dvsgesture-wsp-5aa1339ab1d27e9e/evaluation-NNN.json`, first paragraph of `side_studies/dvsgesture_wsp/{candidate,followup}_NNN.md`.
- **Done when:** tests pass and `arms.csv` shows 129, 127 and 139 of 208.

### A2 Compression or readout limit?
Ridge already saw every recorded feature (10,000 neurons × 4 windows × 4 views = 160,000 per recording), so the question is **(a) compression**: the liquid lost gesture information, or **(b) readout limit**: the information remains but ridge cannot use it with 682 rows. Use **search-train only** (682 recordings, 15 subjects) with 5-fold subject-grouped CV.

- **Inputs:**
  - A0: `results/dvsgesture-wsp-25081ca8fc85c105/input-frames.npz` (`frames (869,16,2048)`, `train`).
  - A1:4: `results/dvsgesture-wsp-5aa1339ab1d27e9e/features-004.npy`.
  - A2:7: `features-007.npy`. Look on the cluster first (`../COLLABORATION.md`). If absent, rebuild with one Slurm job from snapshot `90695498fad49946` using `a2.sbatch` with trial 7, and accept only if weight and feature hashes match `results/dvsgesture-wsp-a2-results/evaluation-007.json`. After one failed retry, mark A2 "not reproduced" and continue.
  - Subjects: from the `side_studies/dvsgesture_wsp/data.py` `discover` order. Confirm the feature column order from `harness.py` `measured_features` and record it.
- **Files:** `src/lsm_conference/geometry.py`, `src/lsm_conference/probes.py`, `scripts/pilot_representation.py`, `tests/test_geometry.py`, `tests/test_probes.py`.
- **Functions:** `participation_ratio(x)`, `effective_rank(x)` and `scatter_ratio(x, y)`, each `None` for zero variance; `grouped_cv(fit_predict, x, y, groups, folds)`; `ridge_fp`, `knn_fp`, `rbf_kernel_ridge_fp`, `pca_fp(k, inner)` with hyperparameters chosen by inner grouped CV; `reconstruction_r2(x, target, groups, folds, lambdas)`.

| Probe | Comparison | Points to (a) | Points to (b) |
|---|---|---|---|
| P1 | input vs input + liquid (each block standardized) | no gain | gain |
| P2 | R² from liquid to the input's out-of-fold class scores | low | high |
| P3 | kNN and RBF kernel ridge vs linear ridge, input and liquid | no nonlinear gain | larger gain for liquid |
| P4 | PCA width {16…512} and training subjects {5, 8, 11, 12} | flat | peak at small k, or still rising |
| P5 | 4 windows summed to 1 | reported as an aggregation effect | |

- **Verdict rule:** compression only if P1 and P2 both point to (a); readout limit only if P1 gains and P3 or P4 points to (b); otherwise unresolved. PR, effective rank and scatter ratio are descriptive.
- **Settings:** λ grid = pilot `LAMBDAS`; k ∈ {1, 5, 15}; γ ∈ {0.1, 1, 10}/d (UNVERIFIED); 5 subject draws, seed 20261124.
- **Tests:** PR ≈ 10 for 10 equal-variance dimensions (within 0.5, m = 5,000); PR ≈ 1 with one dominant direction; constant input gives `None`; PCA fitted on fitting rows only; kNN ≥ 0.9 and ridge ≤ 0.6 on XOR; R² ≈ 1 for a linear target and ≈ 0 for an independent one; no subject in two folds.
- **Outputs:** `representation.csv` and `representation.md`, with the probe table, the verdict, and PR, effective rank and scatter ratio for A0, A1 and A2. Label `derived, post hoc, search-train CV`. Size-dependent claims belong to F2.

### A3 Figures
`scripts/pilot_figures.py`; add `paper = ["matplotlib>=3.8"]` to `pyproject.toml`. PDF and PNG, 3.5 in wide, one colour per arm, units on axes, in `paper/pilot/figures/`: `trajectory` (selection accuracy per evaluation, kept A2 steps labelled with their change), `confirmation` (per-arm accuracy with Wilson bars and per-subject dots), `probes` (P1–P4), `spectrum` (eigenvalue spectra). **Done when** a smoke test confirms each file is over 5 kB.

### A4 Fact sheet
`paper/pilot/FACTS.md`: the question and claim scope; a claim table (sentence, number, label, source file and field); limitations (post hoc, non-weight changes, one seed, 4 confirmation subjects, closed model that may drift); a five-sentence Phase B summary; related work as verified links: [Weight-Space Programming blog](https://rikiyat.github.io/blog/weight-space-programming/) `[blog]`, Maass et al. 2002, Zhou et al. 2020, Schuman et al. 2020 (EONS, NICE), OpenArchEvo 2026 `[preprint]`, LsmGrid (GECCO 2026). Add OPRO, FunSearch and EvoPrompting only after verifying the published versions. **Done when** `tests/test_facts_sources.py` confirms every cited source file exists.

---

## Phase B — follow-up (500 neurons, recurrent edits only)

### B1 Source manifest
`protocol/source-manifest.md` and `protocol/reservoir.json`. From Maass et al. 2002 Appendix B ([PDF](https://www.lsm.tugraz.at/papers/lsm-nc-130.pdf)), record each item's source value and page, the used value, and the reason for any difference: geometry and λ, C per class pair, weight scales, E/I split, τ_m, τ_s, threshold, reset, refractory, delays, input connectivity, readout.
- **Fixed adaptations (UNVERIFIED):** 10 × 10 × 5 grid, 400 E / 100 I by fixed position seed; P_ij = C_xy · exp(−(D_ij/λ)²); one τ_s; delay 2 ms; refractory 2 ms; threshold 1, rest and reset 0; static synapses; |w| ~ A_xy · Uniform(0, 2); A_xy = a0 · r_xy with ratios r_xy from the PDF and a0 = 1/K_EE (expected E→E in-degree); input p_in = 0.05 per neuron per channel, weight g_in · Uniform(0, 2) · `input_scaling(rates, alpha=0.5)` from `../src/lsm_search/graph.py`.
- **g_in:** bisect on 20 fixed training recordings until the median E rate is in [5, 50] Hz (UNVERIFIED target), charged to cost.
- **Fallback if not found** (UNVERIFIED): τ_m 0.02 s, τ_s 0.005 s; C = EE .3, EI .2, IE .4, II .1 and λ = 2 (recalled Maass values; replace with the PDF's when found); r_xy = 1.

### B2 Simulator and generator
Port `../src/lsm_search/lif.py` → `src/lsm_conference/lif.py`, `../src/lsm_search/backends/brainpy.py` → `simulator.py`, and `Graph` and `ModelConfig` into `records.py`, with their parent tests. New: `reservoir.py` with `ReservoirSpec.from_json(path)`, `make_reservoir(spec, rates, seed) -> Graph`, and `edge_table(graph) -> (E, 2)` (post, pre) in row-major order; the row index is the edge ID. Extras: `sim` (brainpy, jax and numpy pinned from `../results/dvsgesture-wsp-5aa1339ab1d27e9e/environment.json`) and `search = ["cma==4.5.0"]`.
- **Tests:** same seed gives the same `w_rec` hash, a different seed a different one; I columns ≤ 0, E columns ≥ 0, zero diagonal; realized class-pair probability within 3 SE of analytic; E spike raises v and I spike lowers it; subthreshold v matches Eq. 6 to 1e-10, including the τ_s = τ_m limit; a spike at step t arrives at t + 2; v held at reset for 2 steps; bit-identical replay.
- **Done when:** a GPU smoke job on 8 training recordings matches the CPU features within 1e-5.

### B3 Folds, sealed test, exposure audit
`splits.py`, `protocol/splits.json`, `protocol/exposure-audit.md`. Development = the training release (1,077 recordings, 23 subjects), `group_folds(samples, 5, seed=20261124)`, all 11 classes in every fold. `load_test_release()` raises `RuntimeError("test release sealed")` unless HEAD carries tag `freeze-v1` and `protocol/frozen.json` has `"test_unlocked": true`. Audit `../results/**` manifests for `official_test_accessed` and `../COLLABORATION.md` for `ibmGestureTest`; expect no access and no test download yet.
- **Tests:** `test_test_release_sealed`; folds disjoint by subject and covering all rows; 11 classes per fold; stable `splits.json` hash.

### B4 Shared evaluator
Port `encode` from `../scripts/run_gesture_accuracy.py` into `encode.py`; write `evaluate.py`.
- **Fixed observation (pilot, UNVERIFIED):** factor 4 → 2,048 channels; 4 views × 2,000 ms; 1 ms input quantum; τ_r 0.02 s, 4 windows; pilot `LAMBDAS`; recording prediction = argmax of view-summed ridge scores.
- **`evaluate(graph, config, data, folds, lambdas) -> Evaluation`** with `cv_accuracy`, `per_class_recall`, `predictions`, `rate_e_hz`, `rate_i_hz`, `silent_fraction`, `scatter_ratio`, `weight_sha256`, `wall_s`, `status`. Per fold, fit scaler and ridge on the fitting subjects with λ from inner 4-fold grouped CV. Cache features by weight hash.
- **Tests:** `test_heldout_rows_do_not_change_fit`; `test_silent_reservoir_scores_chance` (finite, ≤ 0.2, `status="silent"`); ≥ 0.95 on separable synthetic data; identical graphs give identical results.

### B5 Baselines O, T, input-only
`baselines.py`, `scripts/run_baselines.py`. O: one evaluation per seed 1–5. T: multipliers {0.5, 0.75, 1, 1.5, 2} on `w_in` × the same on `w_rec` (UNVERIFIED); best `cv_accuracy`, ties to the point nearest (1, 1); T's `w_in` is frozen from then on. Input-only: {count, log1p} × windows {1, 4, 8, 16} chosen by CV, plus PCA to 500 dimensions.
- **Tests:** 25 distinct grid points; deterministic ties; T's `w_rec` is a scalar multiple of O's.

### B6 Patch rules; arms C, R, H
`patch.py`, `search.py`. A patch is JSON `{"ops": [{"select": {...}, "mult": m}], "rationale": "..."}`; selectors `edge_ids`, `class_pair`, `post_neurons`, `pre_neurons`; at most 64 ops, applied in order to |w| of existing edges. The cumulative per-edge multiplier against T is clipped to [0.5, 2] (UNVERIFIED) and clipping is logged.
- **Functions:** `validate_patch` (raises `PatchError`); `apply_patch`; `random_patch` (selector type uniform; 5 % of neurons or 1 % of edges; `mult` log-uniform in [0.5, 2]); `run_class_cma` (4 log2-multipliers in [−1, 1], σ0 = 0.3, pycma defaults); `run_random`; `run_hill` (keep only if strictly better).
- **Tests:** `test_patch_preserves_everything_else` (`w_in`, zero pattern, signs and config hash-identical); `test_failed_proposal_consumes_budget`; clip bounds; a class-pair op touches only that class; each ledger has exactly B rows; ties go to the earlier evaluation. Dry run at N = 50, B = 5.

### B7 LLM arm
`inspect.py`, `scripts/run_llm_arm.sh` (modelled on the `a2step` branch of `../side_studies/dvsgesture_wsp/run_codex.sh`), `protocol/llm-prompt.md`. Each evaluation is one fresh `codex exec -m gpt-6-astra -c model_reasoning_effort="high" -s workspace-write --json` turn in `$RUN_ROOT/<seed>/L/work/`, which holds only the prompt, the ledger, inspection output and the patch to write. No dataset path is passed. Read-only inspection: `python -m lsm_conference.inspect <graph.npz> summary|neurons|edges --ids a:b` (at most 1,000 edge rows). Feedback is the same `Evaluation` fields the other arms log. On a usage limit, `codex exec resume`. A turn with no valid patch costs one evaluation. The prompt states the task, patch format, bounds, remaining budget and keep-if-better, with no hints about which edits work.
- **Tests:** stored expected inspection output; row cap; inspection never opens `$DVS_ROOT`.
- **Done when:** a two-evaluation real Codex dry run works, charged to B8.

### B8 Cost pilot and freeze
From measured GPU-hours per evaluation t: `P(B, S) = S · (26 + 4B) · t + 6S · t + 30`. Choose the largest B in {50, 40, 30, 20, 12} with `P(B, 5) ≤ 300`; otherwise S = 3; otherwise stop. Write `protocol/frozen.json` (B, S, seeds, every UNVERIFIED value, `reservoir.json`, splits hash, λ grid, bounds, LLM settings, prompt hash, B11 rule, `"test_unlocked": false`), validate it with `tests/test_frozen.py`, commit, and tag `freeze-v1`. Log any later deviation in `protocol/FREEZE.md`.

### B9 Search runs
Run C, R, H and L per seed on Slurm. At 290 GPU-hours stop launching, keep an equal number of completed seeds per arm, and report the cut. Each arm's pick is its best `cv_accuracy`, ties to the earlier evaluation, saved in `selected.json`. Summary: `paper/followup/search-summary.csv`.

### B10 Test unlock, once
Download the test archive by the Tonic/Zenodo route in `../COLLABORATION.md` (2026-11-04) and record its SHA-256. Commit `"test_unlocked": true`. For each seed and arm O, T, C, R, H, L, refit on all 23 development subjects and predict each test recording once into `paper/followup/test_predictions.csv` (recording, subject, label, seed, arm, prediction). Check the counts against Tonic's documentation (expected 264 recordings, users 24–29).

### B11 Analysis
`analysis.py`: `paired_difference`; `hierarchical_bootstrap(n=10000, seed=20261124)` resampling subjects then seeds, percentile 95 %; `holm`. Apply the verdict rule above; secondaries L − C, L − H and L − R use one-sided bootstrap p with Holm. Describe T − O, each arm against input-only, per-subject and per-seed results, the dev-to-test gap and per-seed McNemar. **Tests:** a hand-computed difference; deterministic bootstrap; Holm on {0.01, 0.04, 0.03} → {0.03, 0.06, 0.06}. `paper/followup/REPORT.md` states exactly one of success, inconclusive or negative, plus what L changed, costs and deviations.

### B12 Representation and dynamics (descriptive, development data)
For O, T and the selected L and C per seed: A2 probes P1–P5 and a 16-window readout. Also E/I rates, silent fraction and 10 ms-bin Pearson correlation; reliability under Gaussian input jitter σ = 1 ms (UNVERIFIED), 2 repeats on 50 recordings; paired-history memory (two different 500 ms prefixes, the same 1,000 ms suffix, RMS state distance) against a `w_rec = 0` control. **Tests:** R = 1 for identical repeats; for one neuron with `w_rec = 0` and subthreshold input, the post-suffix voltage difference matches the homogeneous Eq. 6 solution to 1e-8.

---

## Follow-ups (need owner go-ahead)

- **F1 Building from scratch:** the LLM writes `build()` for N = 500 with no starting reservoir and refines it keep-if-better, against random search over the same build space and budget. It changes topology, input map and intrinsic parameters, so it is analysed apart from B11.
- **F2 Sizes:** 4,000 and 10,000 neurons, same class-pair in-degree and weight law.
- **F3 Families and tasks:** Kaiser, Wijesinghe, Deckers ELSM; N-MNIST and SHD.
- **F4 Transfer:** recurrent weights edited on one task, used on another with a refitted readout.

## Phase C — diagnose, attribute, rewrite

Separate study, planned in [PLAN-phase-c.md](PLAN-phase-c.md).

## History

- **24 Nov 2026:** first draft reviewed by Claude.
- **24 Nov 2026:** owner decisions recorded; split into Phase A and Phase B. T became the primary comparator (absorbing the scalar-gain arm); class-gain CMA-ES added; one patch space shared by C, R, H and L; building from scratch moved to F1.
- **24 Nov 2026:** A2 replaced with compression-versus-readout probes; plan shortened; progress tracker added.
- **30 Nov 2026:** Phase C moved to `PLAN-phase-c.md` and rewritten for 500 neurons.
