# Pilot fact sheet (A4) — NICE 2027 paper

**Question.** When an LLM may program a spiking reservoir under a fixed evaluation budget, what does it change,
and does that beat random search on held-out data?
**Claim scope.** DVS Gesture training release only (official test never opened), one 10,000-neuron current-based
LIF reservoir family, one LLM (Codex CLI, `gpt-6-astra`), one search seed, 12 evaluations per arm, 4 confirmation
subjects. No claim about other tasks, sizes, models or seeds.

Paths are relative to this repository (`conference-paper/`); `../` is the parent `lsm-search` workspace.

## Claims

| Sentence | Number | Label | Source (file → field) |
|---|---|---|---|
| The LLM arm's single winner scored 139 of 208 confirmation clips. | 66.8 % [60.2, 72.9] | measured; interval derived | `../results/dvsgesture-wsp-phase3/summary.json` → `A2.correct`, `A2.wilson_95` |
| Random search's winner scored 127 of 208. | 61.1 % [54.3, 67.4] | measured; interval derived | `../results/dvsgesture-wsp-phase3/summary.json` → `A1.correct` |
| Input counts with a ridge readout scored 129 of 208. | 62.0 % [55.3, 68.3] | measured | `../results/dvsgesture-wsp-phase3/summary.json` → `A0.correct` |
| LLM vs random on confirmation: 27 clips only LLM correct, 15 only random. | p = 0.088 (exact McNemar) | derived | `paper/pilot/paired.csv` → row `A2-A1`, confirmation |
| LLM vs input only on confirmation (post hoc). | +4.8 points, p = 0.220 | derived | `paper/pilot/paired.csv` → row `A2-A0`, confirmation |
| Exploratory re-split (held subjects fitted phase-2 readouts): LLM 92/154 vs random 82/154. | p = 0.154 | derived, exploratory | `paper/pilot/paired.csv` → row `A2-A1`, exploratory |
| The LLM's kept changes were input gain ×1.5 and τ_m 20 → 10 → 7.5 → 6 ms; no kept change edited recurrent structure. | 5 kept of 12 | measured | `paper/pilot/trajectory_A2.csv` → `kept`, `change`; `../side_studies/dvsgesture_wsp/FINAL-SUMMARY.md` |
| The LLM winner fired less than random search's winner. | 72.3 Hz vs 105.7 Hz | measured (derived from counts) | `paper/pilot/arms.csv` → `spike_rate_hz` |
| Search cost was similar: 12 evaluations per arm. | 9.9 vs 11.5 GPU-hours | derived | `paper/pilot/arms.csv` → `gpu_hours` |
| Both liquids keep most linearly decodable input information. | R² 0.59 (A2), 0.61 (A1) | derived, post hoc | `paper/pilot/representation.json` → probe `P2` |
| Adding the LLM liquid to the input features raises ridge CV accuracy on search-train. | 56.3 → 67.6 % | derived, post hoc | `paper/pilot/representation.json` → probes `P1`, `P3` |
| A2's verdict under the A2 rule is "readout limit", resting on a weak +1.5-point subject-count rise. | 63.8 → 65.3 % | derived, post hoc | `paper/pilot/representation.json` → `summary.A2` |
| Summing the 4 feature windows to 1 improves ridge for both liquids. | +2.6 (A2), +3.2 (A1) points | derived, post hoc | `paper/pilot/representation.json` → probe `P5` |
| The official test set was never accessed in this lineage. | — | measured | `protocol/exposure-audit.md`; `../results/dvsgesture-wsp-phase3/manifest.json` → `official_test_accessed` |

Figures: `paper/pilot/figures/{trajectory,confirmation,probes,spectrum}.{pdf,png}` (`scripts/pilot_figures.py`).

## Limitations

- **Post hoc.** Everything beyond the pre-specified A2-vs-A1 McNemar test was chosen after seeing the results.
- **Not weight-space edits.** The LLM's gains came from input gain and membrane time constant, not recurrent weights.
- **One seed, one LLM run, 12 evaluations;** the confirmation set has 4 subjects (208 clips), so intervals are wide.
- **Closed model.** `gpt-6-astra` behaviour may drift and cannot be audited; the run's prompts and outputs are logged.
- **Pre-specified verdict was "no evidence of improvement"** (p = 0.088 ≥ 0.05).

## Phase B in five sentences

Phase B asks whether LLM edits restricted to recurrent-weight magnitudes improve a 500-neuron Maass-style reservoir
(`protocol/source-manifest.md`) beyond the same reservoir at a tuned global operating point (T). Every search arm —
class-gain CMA-ES (C), random patches (R), hill-climbing (H) and the LLM (L) — starts from T, shares one patch
language and spends the same budget of B = 50 evaluations per seed over 5 seeds. Selection uses 5-fold
subject-grouped CV on the 1,077-recording training release, and the official test is scored once after the
protocol is frozen and tagged. The primary outcome is L − T test accuracy averaged over seeds, with a hierarchical
bootstrap interval; success needs at least +3 points with a lower 95 % bound above zero. LLM-specific credit
additionally needs L to beat C, H and R after Holm correction.

## Related work (links verified 2026-11-24, `../research_notes/conference-related-work-2026-11-24.md`)

- [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) `[blog]`.
- Maass, Natschläger & Markram 2002, *Neural Computation* 14:2531–2560 ([author PDF](https://www.lsm.tugraz.at/papers/lsm-nc-130.pdf)).
- Zhou, Jin & Ding 2020, *Neurocomputing* 406:12–23 ([DOI](https://doi.org/10.1016/j.neucom.2020.04.079)).
- Schuman et al. 2020, EONS, NICE '20 ([DOI](https://doi.org/10.1145/3381755.3381758)).
- OpenArchEvo 2026 ([arXiv 2609.40258](https://arxiv.org/html/2609.40258)) `[preprint]`.
- Romo, Otero & Lanza-Gutiérrez 2026, LsmGrid, GECCO 2026 ([accepted papers](http://sigevo.hosting.acm.org/gecco-2026/Accepted+Papers)).
- OPRO, FunSearch, EvoPrompting: not yet verified; add only after checking published versions.
