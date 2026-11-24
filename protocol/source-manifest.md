# Reservoir source manifest (B1)

Source: Maass, Natschläger & Markram (2002), *Real-time computing without stable states*, Neural Computation 14:2531–2560.
Read from the authors' PDF ([lsm-nc-130.pdf](https://www.lsm.tugraz.at/papers/lsm-nc-130.pdf)) on 2026-11-24 via `pdftotext`.
Page numbers are the PDF's manuscript pages (Appendix B is pp. 26–27), not journal pages.
Used values are in `reservoir.json`. The model is a **documented reconstruction**, not a reproduction: static synapses,
one synaptic time constant, a 500-neuron grid and dimensionless voltage (threshold = 1).

Voltage scaling: source threshold 15 mV over rest 0 → used threshold 1, so 1 unit = 15 mV (derived).
Weights are voltage-equivalent jumps (design Eq. 5); the source's nA amplitudes enter only as ratios r_xy = A_xy / A_EE.

| Item | Source value (quoted) | Page | Used | Reason for difference |
|---|---|---|---|---|
| Size, geometry | 135 neurons "on the integer points of a 15×3×3 column" | 26 | 500 on a 10×10×5 integer grid | N = 500 fixed by owner (UNVERIFIED shape) |
| E/I split | "20% of which were randomly chosen to be inhibitory" | 26 | 400 E / 100 I, chosen by fixed position seed 20261124 | same fraction |
| Connection probability | "C · e^−(D(a,b)/λ)²", D Euclidean | 26 | P_ij = C_xy · exp(−(D_ij/λ)²), no self-connections | same law |
| λ | "degree of connectivity λ = 2" (Fig. 2 caption; Figs. 5–9 use λ = 2, one use of λ = 8) | 8, 15 | 2 | — |
| C per class pair (pre → post) | "0.3 (EE), 0.2 (EI), 0.4 (IE), 0.1 (II)" | 27 | same | — |
| Weight scale A | "mean of the scaling parameter A (in nA) … 30 (EE), 60 (EI), -19 (IE), -19 (II)" | 27 | ratios r = 1, 2, 0.633, 0.633; a0 = 1/K_EE | dimensionless; overall scale set by arm T's grid |
| Weight distribution | "SD of the A parameter was chosen to be 100% of its mean … gamma distribution" | 27 | a0 · r_xy · Uniform(0, 2) (CV 0.58) | design Eq. 4 generator (owner-fixed, UNVERIFIED) |
| τ_m | "membrane time constant 30ms" | 26 | 0.030 s | — |
| τ_s | "τs=3ms (τs=6ms) for excitatory (inhibitory) synapses" | 27 | one τ_s = 0.003 s (excitatory value) | design §2 uses one shared τ_s; 80 % of synapses are excitatory |
| Threshold | "threshold 15mV (for a resting membrane potential assumed to be 0)" | 26 | 1 (= 15 mV) | dimensionless |
| Reset | "reset voltage 13.5mV" | 26 | 0 (= rest) | design §2 hard reset to E_L (owner decision) |
| Background current | "constant nonspecific background current Ib =13.5nA, input resistance 1 MΩ" (13.5 mV) | 26 | none | design Eq. 5 has no bias; activity comes from input |
| Refractory | "3ms (excitatory neurons), 2ms (inhibitory neurons)" | 26 | 0.002 s for all | one value fixed in plan; must be integer steps |
| Delays | "1.5 ms (EE), and 0.8 for the other connections" | 27 | 0.002 s for all | integer steps at dt = 1 ms; one delay resolves event ordering (design §2) |
| Dynamic synapses | Markram et al. 1998 model, U, D, F per class pair | 27 | none (static) | owner decision |
| Initial state | v(0) ~ Uniform[13.5, 15] mV | 27 | v(0) = 0, I(0) = 0 | deterministic replay; noise not part of this study |
| Input connections | input "inject current into 30% randomly chosen liquid neurons"; A_input 18 nA (→E), 9 nA (→I), SD 100 % | 7, 27 | p_in = 0.05 per neuron per channel; w = g_in · Uniform(0,2) · a_j(α=0.5), same for E and I | 2,048 event channels instead of a few spike trains; `input_scaling` from `../src/lsm_search/graph.py` (design Eq. 8) |
| g_in | — | — | bisected on 20 training recordings to a median E rate in [5, 50] Hz | UNVERIFIED target; charged to cost |
| Readout | p-delta rule on I&F readouts; linear regression for single perceptrons | 27 | ridge on filtered spike features (τ_r 0.02 s, 4 windows) | fixed observation (B4) |
| Time step | not stated in Appendix B | — | dt = 0.001 s, exact subthreshold update (design Eq. 6) | — |

Fallback values in PLAN.md B1 were not needed: every source item above was found.
