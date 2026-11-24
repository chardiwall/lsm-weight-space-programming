# Weight-space programming for a single spiking reservoir

> Review draft for Claude and the paper owner. Each unchecked item is planned work. The experiment settings will be frozen before confirmation.

**Question.** Can an LLM improve held-out DVS Gesture accuracy by directly editing the recurrent weights of one 500-neuron liquid state machine?

**Confirmed scope.** The main contrast is LLM-edited versus original weights. A simple recurrent gain control checks whether uniform scaling suffices. The larger sizes, other reservoir families, N-MNIST, SHD and cross-task transfer are follow-ups. Scaling preserves average recurrent in-degree. Improvement means better performance on unseen examples of the same task.

**Proposed for review.** Prioritize the best-documented original source, allow bounded changes in selected weight magnitudes, and return validation accuracy, firing rates and class separation to the LLM. The family, edit bounds, evaluator budget and final split require decisions below. The earlier Gesture pilot also changed input gain and membrane settings, so its score cannot isolate recurrent edits.

## How the experiment fits together

```mermaid
flowchart LR
    R[Published reservoir] --> P[Validate simulator and split]
    P --> A[Original and edited reservoirs]
    A --> D[Refit ridge and score development data]
    D -. Validation feedback .-> A
    D --> F[Freeze candidates and analysis]
    F --> T[Score held-out subjects once]
    F --> H[Compare input and liquid features]
```

The loop uses development data. The held-out score is a terminal step. Each condition uses the same event encoder, training recordings, class labels and readout fitting rule. The input-only baseline sends preprocessed events directly to ridge using the same observation windows.

## Experiments and acceptance checks

| ID | Experiment | Comparison | Evidence to save |
|---|---|---|---|
| E0 | Source fidelity | Simulator versus published equations and available reference traces | Parameter provenance, signed impulse tests, delay and reset tests, replay hashes |
| E1 | Value of the liquid | Input-only ridge versus original reservoir ridge | Subject and recording IDs, paired predictions, accuracy and macro-F1 |
| E2 | Weight-space programming | Paired original, scalar gain, random edits, adaptive non-LLM search and LLM edits | Candidate ledgers, bounds checks, selected weight hashes, test accuracy differences |
| E3 | What the readout sees | Input, original liquid and edited liquid. Compare all neurons, random subsets and full-state PCA at matched feature counts | PCA spectrum, participation ratio, separation and decoding curves |
| E4 | Dynamics | Original versus edited, with recurrence disabled as a filter control for the memory probe | Rate and synchrony summaries, repeat reliability and memory curves |

### E0. Qualify one reservoir and one split

- [ ] Audit the Maass, Kaiser and Wijesinghe source configurations. Record native size, neuron and synapse equations, integration and units, delays, E/I identity, topology, initial weight laws, observation and reference evidence. Compare the original papers with the summary table. Among single-liquid configurations, rank exact-size candidates with sufficient dynamics detail first, then rank by available reference evidence. If no native 500-neuron configuration qualifies, choose a well-specified single-liquid source and document the 500-neuron graph as an adaptation. Record the Gesture input adapter separately. Use released weights or seeds where applicable. Choose before collecting new accuracy results and disclose prior pilot exposure. If source traces are unavailable, validate analytic cases and label the model reconstructed. [Maass](https://www.lsm.tugraz.at/papers/lsm-nc-130.pdf), [Kaiser](https://anandsubramoney.com/files/pdfs/kaiser_biom2017.pdf), [Wijesinghe](https://doi.org/10.3389/fnins.2019.00504)
- [ ] Write discrete-time updates with units and event ordering. For a linear decay integrated exactly between impulses, `beta = exp(-dt/tau)` with `dt` and `tau` in seconds. Test the relevant synaptic responses, delay timing, sign, reset and deterministic replay against a reference calculation. Reuse the existing simulator only if it passes the source checks. The current exponential-current backend needs an audit against the selected equations.
- [ ] Verify exposure across previous Gesture runs. Group recordings, crops and windows by subject. Keep separate training, development selection and final test roles. Use the official test once if an exposure audit verifies it remains untouched and its use is approved for this study. Otherwise require a genuinely unused cohort for confirmation or report the analysis as exploratory. Publish split rules and hashes with no recording data. [DVS Gesture source](https://openaccess.thecvf.com/content_cvpr_2017/papers/Amir_A_Low_Power_CVPR_2017_paper.pdf), [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

### E1. Fit input-only and original-reservoir baselines

- [ ] Freeze ON/OFF channels, time binning, input adapter, state variable, observation windows and a recording-level prediction rule using training and development data. Use matching time windows for input-only counts and liquid features. Count each held-out recording once.
- [ ] For each reservoir seed, save `W_in`, `W_rec` and topology hashes. Fit one-hot ridge with a train-fitted scaler. Keep the same ridge rule across arms. Use fixed subject-grouped development folds for candidate ranking. Tune ridge only within each fold's fitting subjects, or fix its penalty in the pilot. Fit every candidate's readout from its own states. Verify zero subject overlap and that adding evaluation rows cannot change fitted preprocessing or readout parameters. [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html)
- [ ] Save recording ID, subject ID, true label, predicted class, model seed and arm. An input-only win is an interpretable result. Compare the baseline diagnostics and confirm class coverage before editing weights.

### E2. Edit recurrent weights and confirm the result

- [ ] Use a deterministic patch format with existing edge IDs and positive magnitude multipliers. Bounds apply to total change from the original. Freeze edge selectors, changed fraction, gains, shared folds and candidate budget after a training-only pilot. Reject missing edges and nonfinite or out-of-bound multipliers. Test that the input map, signs, graph, delays, neuron parameters and short-term plasticity parameters are identical across arms.
- [ ] Run five paired reservoir arms. **Original** uses unchanged weights. **Scalar gain** applies one multiplier to the full matrix. **Random edits** sample independently from the frozen patch rules. **Adaptive non-LLM search** uses a proposed hill-climber that samples legal changes of the incumbent and keeps the better development result. **LLM edits** use the same patch rules and candidate evaluator, with no reservoir gradient training. Include the original as the fallback incumbent. Use the same candidate allowance across edit arms. Count failed proposals. Add a secondary E/I connection-class gain control by matching total magnitude change per class to the selected LLM edit. [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
- [ ] Freeze a weight inspection schema with connection-class summaries, per-neuron strengths and bounded edge-ID lookup. Let the LLM emit patches for a trusted evaluator with fixed tools and no arbitrary code execution. Give both adaptive arms access to the same weight summaries and permitted development feedback. Record model ID, date, sampling settings, all prompts and patches, evaluation counts, resource use and the permitted feedback fields. Estimate token and simulation cost in the pilot.
- [ ] Fit ridge on each candidate's fitting folds and rank candidates by mean grouped validation accuracy using a deterministic tie break. Give neither search process access to held-out subjects. Record the development-to-test accuracy gap. Before unlocking test, freeze the selected matrices, run count and exact final fitting pool. Refit ridge on all eligible development subjects using the same fitting rule for every final matrix. Score the held-out subjects once.
- [ ] Estimate the edited-minus-original gain in recording-level accuracy, averaged over independent paired reservoir seeds and edit runs. Predefine the practical margin and clustered uncertainty method. Use pilot variation to estimate sensitivity at the available subject count. Show subject-level and seed-level results. Check the assumptions and resolution of any subject-level paired test. A positive estimate with a lower confidence bound above zero supports improvement. Control multiplicity across prespecified secondary contrasts and require positive evidence against adaptive search and connection-class gain before attributing a benefit to LLM-specific editing. Treat wide intervals as inconclusive.

### E3. Separate loss of usable features from readout sampling

- [ ] Test the hypothesis that the liquid reduces usable feature dimension. Use matched recordings and windows. Measure within- and between-class Euclidean distances under prespecified scaling, the covariance spectrum and participation ratio, `PR = (sum eigenvalues)^2 / sum(eigenvalues^2)`. Report the finite-sample rank cap, compare native and matched widths for both input and liquid, and flag undefined PR for constant features. Label any separation measure returned as feedback as an optimized diagnostic.
- [ ] Fit ridge using all observed neurons, repeated random neuron subsets, and full-state PCA at the same feature width as each subset. Fit each transform on training data. Also compare time-resolved and pooled features with matched input history. Save accuracy-versus-width curves and variation over subset seeds. [PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [ ] Evidence for harmful compression requires both lower effective dimension and weaker held-out decoding under the defined probes. Recovery with all neurons supports a sampling limit. Recovery with time-resolved features supports an aggregation limit. Recovery after weight editing supports the proposed mechanism, while an accuracy gain alone leaves the mechanism unresolved.

### E4. Measure reliability, correlation and fading memory

- [ ] Replay selected inputs with independent input-event time jitter. Freeze the jitter distribution, physical magnitude and boundary handling in the pilot. Hold network and initial-state policy fixed. Measure repeat covariance divided by mean repeat variance across inputs, paired RMSE and mean bias. Report undefined constant features. Record Pearson neuron correlation, synchrony, firing rates and silent fraction on matched windows.
- [ ] Use controlled independent inputs for lag decoding and different past histories followed by an identical suffix for state decay. Compare original and edited reservoirs with a recurrence-disabled control using the same input and observation filters. Report rates alongside the comparison because removing recurrence can change firing. Plot lag decoding and per-neuron RMS state difference over the common suffix. Freeze probe duration, distance cutoff and lag grid before evaluation.

## Follow-ups

- [ ] Repeat the paired study at 4,000 and 10,000 neurons, preserving expected recurrent in-degree and the initial weight law. Record connection-class degrees, geometry, rates, resource use and the effect of edits at each size. Interpret size effects with the same feature and readout probes.
- [ ] Run the other eligible single-reservoir families and the N-MNIST and SHD tasks, including the Deckers ELSM for SHD. Keep the input adapter fixed within each paired comparison. Use verified source readouts plus ridge, ANN, SNN and Bayesian softmax on the same cached states where compatible. Fit each readout independently. [Deckers](https://doi.org/10.3389/fnins.2022.1023470)
- [ ] Test transfer by replacing the target reservoir's recurrent weights with compatible weights edited on the source task. Compare source weights before and after the edit, plus target-optimized weights. Keep the target input adapter fixed and refit each target readout.

## Work and review handoff

| Work | Proposed artifact | Acceptance |
|---|---|---|
| Source and split | `protocol/source-and-split.md` and split manifest | Source discrepancies and prior test exposure are resolved or named |
| Simulator and readout | Source-specific backend tests plus audited event, grouped fold and ridge reuse | Impulse, sign, timing, replay and train-only fitting checks pass |
| Edit evaluator | Patch validator, per-run ledger and selection tests | Forbidden edits fail, paired starts match and candidate counts reconcile |
| Analysis | Frozen configuration, paired predictions, metrics and figures | Test is scored after freeze and all runs, including failures, enter the report |

Existing reuse candidates include `lsm_search.aedat.read_ibm_aedat`, `lsm_search.folds.group_folds`, `lsm_search.features.pool_spikes` and `lsm_search.ridge.fit_ridge`. Verify the pinned environment before implementation.

1. **Claude review.** Completed on the first draft. Findings covered attribution, the weight inspection interface, independent test exposure and power, repeated validation, source fidelity, and feature and dynamics controls.
2. **Owner review.** Confirm the source choice rule, allowed edits and feedback, and the adaptive non-LLM control. Later review the frozen split, effect size, repeats and budget using E0 and pilot evidence.
3. **Paper outputs.** Main table with paired arm differences and uncertainty, one dimension and decoding figure, one sampling curve, and an appendix with dynamics, costs, failures and provenance. Report the result even if weights fail to improve performance.

**Review history.** 24 November 2026. Claude reviewed the first draft. The revised plan records the adaptive control, inspection limits, grouped validation, exposure audit, native-size rule and matched feature probes. Source selection, test availability and pilot thresholds remain open for owner review.
