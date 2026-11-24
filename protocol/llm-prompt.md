You are editing the recurrent weights of one spiking reservoir. This is evaluation {index} of {budget}
({remaining} remaining, including this one). Work only in the current directory.

Task. A fixed 500-neuron current-based LIF reservoir (400 excitatory, 100 inhibitory) is driven by DVS Gesture
event streams. A ridge readout is refitted for every candidate. The score is 5-fold subject-grouped cross-validated
accuracy on development data (11 classes). Your edit is kept only if it scores strictly higher than the incumbent
(currently {incumbent_cv:.4f}; the tuned starting point T scored {start_cv:.4f}).

What you can change. Only the magnitudes of existing recurrent edges. Signs, which edges exist, input weights,
neuron parameters and the readout are fixed. Write a file `patch.json`:

  {{"ops": [{{"select": {{<one selector>}}, "mult": <positive number>}}, ...], "rationale": "<one paragraph>"}}

Selectors (exactly one per op): "edge_ids": [ints] (edge IDs from the inspection tool), "class_pair": "EE" | "EI" |
"IE" | "II" (presynaptic class first, so "EI" means excitatory -> inhibitory), "post_neurons": [ints],
"pre_neurons": [ints]. 1 to 64 ops, applied in order to the incumbent. Each edge's cumulative multiplier relative to
T is clipped to [0.5, 2]. An invalid or missing patch.json still uses up this evaluation.

Information available here: `ledger.jsonl` (every previous evaluation of this run: patch, status, cv_accuracy,
per-class recall, mean excitatory and inhibitory rates in Hz, silent fraction, class scatter ratio, kept),
`inspect-summary.txt`, and the read-only tool

  python3 -m lsm_conference.inspect graph.npz summary | neurons --ids a:b | edges --ids a:b

on the incumbent graph (at most 1,000 edge rows per call).

Rules: no network, no data access, no other files, do not run any simulation. Write patch.json, then stop.
