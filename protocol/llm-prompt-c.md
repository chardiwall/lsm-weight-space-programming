=== common ===
You are programming one spiking neural network of 500 neurons that classifies DVS Gesture recordings (11 classes).
This is turn {turn} of a run with turns 0 to {budget}; {remaining} turns remain after this one. Each turn is a fresh
session with no memory: everything you can know is in this directory. Work only in this directory.

{situation}

## Files here

- `data-card.md`: the dataset, the classes, the input encoding and pooled statistics.
- `ledger.jsonl`: one line per earlier candidate of this run: turn, diagnosis, status, error, accuracy, kept, and
  whether its predicted effect held (computed by a script from the diagnostics, never from your text).
- From turn 1: `incumbent/` and `last/`, each with `program.py` and `diagnostics.json` (incumbent = best program so
  far, accuracy {incumbent}; last = the previous candidate). Inspect the incumbent's recurrent graph with
  `python3 -m lsm_conference.inspect incumbent/graph.npz summary | neurons --ids a:b | edges --ids a:b`
  (at most 1,000 edge rows per call; its `mult` column is 1 for every edge and its clip line does not apply).
- Turn 0 of arms M and W: `start/program.py`.

## What you write

One file, `program.py`, in Python with numpy and math only. It defines:

1. `build(seed) -> dict` with these keys (any other keys your `init` and `step` use may be added):
   - `dt`: 0.00025, 0.0005, 0.001 or 0.002 (seconds). Input events are binned at dt.
   - `pool`: 4 (2,048 channels) or 2 (8,192 channels); the channel layout is in data-card.md.
   - `populations`: a list of 1 to 8 dicts, each with `name` (str), `excitatory` (bool), `refractory_s`
     (float > 0) and any neuron constants your `step` uses.
   - `population`: integer array (500,), the population index of each neuron; at least 20 neurons per population.
   - `w_in`: (500, channels), all entries >= 0.
   - `w_rec`: (500, 500), row = postsynaptic neuron, column = presynaptic neuron. Dale's law: columns of
     excitatory neurons >= 0, columns of inhibitory neurons <= 0.
   - `delays`: (500, 500) integers >= 0, in steps. In the start programs a spike in step k reaches its target at
     the start of step k + 1 + delay.
   - `readout`: `{{"tau_r_s": float > 0, "windows": 1..8, "views": 1..4, "view_ms": integer 1..4000}}`;
     view_ms must be a whole number of steps.
   - `w_out`: (11, windows * 500) and `b_out`: (11,).
   - `positions` (optional): (500, 3).
2. `init(network, batch) -> state`. `network` is the dict from `build(seed)`. For a memory control the runner
   replaces `network["w_rec"]` with zeros before `init`, so recurrent input must come from `network["w_rec"]`.
3. `step(state, input_t) -> (state, spikes)`. `input_t` is a (batch, channels) float array of event counts in one dt
   bin; `spikes` is (batch, 500) with values 0 or 1.
4. A module-level literal
   `DIAGNOSIS = {{"observation": str, "component": str, "intervention": str,
   "predicted_effect": {{"metric": str, "direction": "up" or "down", "min_change": float >= 0}}}}`.
   `metric` is a path in diagnostics.json: keys and list indices joined by dots. Required from turn 1.

Readout. For each view the runner keeps a trace z per neuron: after each step z <- exp(-dt / tau_r) z + spikes. The
feature of neuron i in window w is the mean of z_i over window w (the windows split the view into equal parts),
at index w * 500 + i. A recording's class is the argmax over classes of the sum over its views of
w_out @ features + b_out. Spikes of the last step of a view are not counted.

Rules. numpy and math only; no files, network, subprocess, eval or exec. The same seed must give the same network
and the same output. The runner calls `build({seed})`. Write w_out from your own reasoning or rules in code; no
weight may be fitted to data (no regression, gradient descent, search or optimisation over recordings or over numbers
from the diagnostics). Wall-time cap: {cap_s} s per evaluation. An invalid or missing program.py still uses this turn.

Free check: `python3 -m lsm_conference.check program.py` (from turn 1 add `--diagnosis`) runs every validity check on
synthetic input and estimates the run time. Run it as often as you like; it does not use a turn.

Scoring. program.py is run on the 220 pilot recordings and becomes the incumbent only if its accuracy is strictly
higher than the incumbent's.

Write program.py, run the free check, then stop.
=== S0 ===
Arm S, turn 0. Design the whole network from the data card: neuron model, dt, topology, weights, delays, input map,
readout windows and w_out. There is no incumbent yet.
=== start0 ===
Arm {arm}, turn 0. `start/program.py` is a published reservoir ({paper}) in the runner interface, with w_out and b_out
set to zero. Write program.py: this network unchanged, with your own w_out and b_out. Any other change makes the
candidate invalid at this turn. You have the same information as a design from scratch at turn 0: the data card.
There is no incumbent yet.
=== rewrite ===
Arm {arm}, turn {turn}. Read the incumbent's diagnostics, state how it fails, attribute the failure to a part of the
network, and write a targeted rewrite of program.py. Anything in program.py may change.
