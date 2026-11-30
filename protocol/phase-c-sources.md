# Phase C sources, equations and choices

The Phase C code has no comments or docstrings (owner decision, 30 Nov 2026). This file holds what would otherwise
be in them: provenance, units, discrete updates, event ordering, and every value that is not cited (UNVERIFIED).
Units are seconds unless stated; `beta = exp(-dt/tau)`.

## P1 `scripts/make_pilot_data.py`, `protocol/data-card.md`, `protocol/pilot-c.json`

- Pilot subset: `numpy.random.default_rng(20261124)` (the `splits.SEED`), 20 recordings drawn without replacement
  per class from the 1,077 development recordings (`splits.development_records`, sorted paths), then sorted.
  `sha256` = SHA-256 of the sorted-key JSON of `{seed, per_class, recordings}`. Not stratified by subject (deferred
  review item).
- L1 statistics from the other 857 recordings; raw `.npy` rows are (x, y, p, t_ms). Duration = t_last - t_first +
  1 ms (the same +1 ms as `encode.encode`). Event rate: events per 50 ms bin from the first event, mean over the
  recordings that reach the bin, up to the median duration. Occupancy: 4 x 4 pooled pixel (x // 4, y // 4), per
  10,000 of that polarity's events. All derived; no labels used.
- Data card prose: written from the plan's description of the card approved on 30 Nov 2026; class names follow the
  DVS Gesture README order (label = README class number - 1). The owner checks the prose against the approved draft.

## P3 `src/lsm_conference/program.py`, `src/lsm_conference/check.py`

- Input binning (`bin_views`) generalises `encode.encode` (Phase B) to any dt: event time t (us, truncated from
  t_ms * 1000 as `encode` does) arrives at step k = ceil((t - view_start) / dt); events with k >= view steps are
  dropped. Channel = p * W^2 + y_pool * W + x_pool, W = 128 / pool (data-card layout; Phase B used
  2 (y W + x) + OFF). View starts: `encode`'s rule. Departure from Phase B: every view has exactly view_ms; a view
  past the end of a short recording receives no events (Phase B shortened the observation instead).
- Interface: `build(seed) -> network`, `init(network, batch) -> state`, `step(state, input_t) -> (state, spikes)`.
  `init` is an addition to the plan, which lists only `build` and `step`; without it `step` would need to create its
  own state. `population` is a per-neuron index array, so populations may interleave (the Maass start's E/I
  identity is a random permutation).
- Features: `features.FilterAccumulator` on the flattened (batch x 500) spikes, one `advance((k + 1) dt, s_k)` per
  step: area_w += integral over step k of z, then z <- z + s_k unless step k ends at the view end. This is the
  Phase B simulator's rule (`simulator.py`: feature area before the step's spikes; spikes of the last step not
  counted). Feature index = window * 500 + neuron. Decision: argmax_c sum_views (w_out @ f + b_out).
- Checks: shapes, finite values, Dale's law on `w_rec` columns, `w_in >= 0` (the Phase B `Graph` rule, an addition
  to the plan's list), integer `delays >= 0`, population count and sizes, readout caps; spikes 0/1 each step; finite
  state at the end; `build(seed)` hash equal in two calls and in every batch subprocess; the first batch (32 views)
  reproduced exactly in a second run.
- Caps: <= 8 populations, >= 20 neurons each, <= 8 windows, <= 4 views (plan, UNVERIFIED); view_ms <= 4000 and
  default wall-time cap 3,600 s per evaluation (UNVERIFIED, to be set in the pilot).
- Sandbox: AST check (imports numpy and math only; no dunder names or attributes, no attribute starting with `_`;
  no `open`, `eval`, `exec`, `compile`, `getattr` and similar; no numpy file I/O such as `load`, `save`,
  `fromfile`, `memmap`, `lib`); `exec` with a restricted builtins dict whose `__import__` admits numpy and math
  only; one subprocess per batch of 32 views (batches run in parallel, one per 2 allocated cores), `python -I`, an environment holding only BLAS thread counts (2), empty temporary working directory,
  no data path (input arrives on stdin). Not an OS sandbox: there is no network namespace; the import allow-list is
  what blocks network access.
- Self-check (`check.py`): synthetic Poisson events, 40 events per ms over all channels (UNVERIFIED, about the
  order of DVS Gesture rates), 2 views, seed 0; prints the weight hash, per-population rates, silent fraction and a
  run-time estimate for 220 recordings.

## Full study, arm S: `scripts/make_full_data.py`, `protocol/confirm-c.json`

- Confirmation set: `numpy.random.default_rng(20261124).choice` of 4 of the 23 sorted development subjects, without
  replacement; all their recordings. `sha256` as for the pilot file. Measured (30 Nov 2026): user04, user05, user21,
  user23; 187 recordings (17 per class); 890 development recordings remain for scoring.
- Scored set: `protocol/scored-c.json`, the development recordings outside the confirmation set (890, measured),
  passed to the runner as `--pilot` / `PILOT_JSON`; it carries the confirmation file's hash.
- Runner: `--seed k` (default 1) is the `build` seed, shown in the prompt and in each ledger row; one run folder per
  seed. `noise --arm A` rebuilds `A/turn-000` with seed k + 1 (`NOISE_ARM` in the shell script, default M). Full
  study: the pilot M turn-0 program (Astra's W_out) scored at seeds 1 and 2 on the scored set in `c-full/noise`;
  each `seed-k/noise.json` links to it. An S program can ignore its seed (the pilot S turn 0 did: all 620 metrics
  0), so S is not used for the floor. `confirm --arm A --pilot
  protocol/confirm-c.json` scores the incumbent once with its own seed, writes `A/confirm/` and a ledger row of kind
  `confirm` (never copied into a work folder), and refuses a second run. Wall-time cap 600 s per evaluation
  (UNVERIFIED; S measured 8.5 s on 220 recordings, the pilot cap was 3,600 s).
- Exposure: 36 pilot recordings come from these subjects (pilot diagnostics only; full-study chains start fresh);
  the data card's L1 statistics include them, pooled over classes with no labels. Accepted and stated.

## P2 `src/lsm_conference/diagnose.py`

- 1 Performance: accuracy, per-class recall, 11 x 11 confusion (rows true), top 5 off-diagonal cells, per-subject
  accuracy.
- 1b Class responses: mean rate (Hz) per class x population (view rate = counted spikes / view_ms); feature mean
  and SD per population and window.
- 2 Activity health: per-population rate in 50 ms bins (from 10 ms spike bins, mean over views); silent fraction
  (no counted spike); saturated fraction (mean rate > 0.5 / refractory_s); recurrent drive sum_post sum_pre
  w_+ nu_pre and sum |w_-| nu_pre with their ratio; synchrony = `dynamics.pairwise_correlation` on 10 ms bins, mean
  over views.
- 3 Memory: one view per class (the first recording of each class, first view) with 500 ms of silence appended;
  decay time = first 10 ms bin after the view in which the population's spike count falls below 10 % of its mean
  over the last 100 ms of the view (None if that mean is 0; "> 0.5" if never). History difference: pairs
  [prefix of class c | suffix of class c + 2] vs [prefix of class c + 1 | same suffix], prefix and suffix 500 ms
  (or half the view), mean over pairs of sum over suffix 10 ms bins of |spike-count difference| per neuron, for the
  network and for the same program with `w_rec = 0`. Departure: `dynamics.history_difference` compares membrane
  voltages of the Phase B simulator; a candidate's state is opaque, so spikes are compared instead. Window
  ablation: accuracy with that window's `w_out` columns set to zero (cached features).
- 4 Representation: `geometry.participation_ratio`, `effective_rank`, `scatter_ratio` on view-mean features.
- 5 Attribution: top 50 neurons by the Euclidean norm of their `w_out` columns, population, class with the largest
  summed `w_out`, receptive field = argmax of the neuron's `w_in` row as (x, y, polarity); population ablation.
- Structure (plan section "What Astra sees"): per population block (pre -> post) edge count, mean in-degree, weight
  sum, |w| quantiles (0, 25, 50, 75, 100 %) and median delay; per population mean input in-degree and row sum.
- Every float is rounded to 4 significant digits; non-finite values become null. Bins, thresholds and probe sizes
  are UNVERIFIED choices.

## P4 `starts/maass.py`, `starts/wijesinghe.py`, `scripts/make_starts.py`

- Maass start: `reservoir.make_reservoir` and `protocol/reservoir.json` (Maass, Natschlaeger & Markram 2002,
  Neural Computation 14:2531-2560, Appendix B; documented reconstruction, see `protocol/source-manifest.md`)
  rewritten in numpy with the same random draws. Current-based LIF (design Eqs. 5-6, `lif.decay_coefficients`):
  per step, I <- I + w_in x_k + queue[k]; v <- rest + beta_m (v - rest) + c I (rest while refractory);
  I <- beta_s I; fire if v >= threshold, v <- reset, refractory for round(refractory_s / dt) steps; a spike in step
  k reaches its targets at the start of step k + 1 + delay (Phase B delay = 2 steps). c = tau_s / (tau_s - tau_m)
  (beta_s - beta_m), limit (dt / tau) beta for equal constants. `SCALE` = `reservoir.input_scaling(rates, 0.5)`
  with the Phase B label-free development rates (`dev.npz`); `G_IN` = the Phase B seed-1 calibrated value (B1 rule,
  `calibration.json`). Columns are reordered from the Phase B channel layout to the data-card layout.
- Wijesinghe start: `side_studies/dvsgesture_conv/wijesinghe.py` (Wijesinghe et al. 2019, Front. Neurosci.
  13:504; values left out of the paper from Diehl & Cook's code; see
  `research_notes/kaiser-wijesinghe-source-audit-2026-11-26.md`) rewritten in numpy with the same random draws
  (float32 weights, as in the side study). dt = 1 ms with two 0.5 ms substeps inside `step`, inputs at the first
  substep, recurrent spikes at the next substep (`delays` = 0); spikes of a step = OR over its substeps. `G_IN`
  calibrated by the B1 rule (median E rate in [5, 50] Hz on the 20 Phase B calibration recordings) through the
  Phase C runner.
- Turn-0 readout of both: 4 windows, tau_r = 20 ms, 4 views x 2,000 ms (Phase B observation), `w_out = 0`.
- Tests (synthetic input, 2 views): Maass weights equal to `make_reservoir` exactly; features within 1e-5 of
  `simulator.run_clips` (measured 1.3e-15) and spike counts equal; Wijesinghe features within 1e-5 of the side
  study (measured 2.2e-16), spike counts equal. `make_starts.py` repeats the comparison on 8 pilot recordings and
  the Phase B weight hash.

## P5 `protocol/llm-prompt-c.md`, `scripts/run_arm_c.py`, `scripts/run_llm_arm_c.sh`

- Loop: `prepare` writes the work folder (prompt, data card, start program or incumbent and last candidate with
  diagnostics and `graph.npz`, projected ledger); Codex (`gpt-6-astra`, reasoning effort high, flags and
  usage-limit resume from `scripts/run_llm_arm.sh`) writes `program.py`; `evaluate` scores it on the pilot set,
  writes `turn-NNN/` and the ledger, keeps the candidate if its accuracy is strictly higher (turn 0 is kept if
  valid), and updates `incumbent/` and `last/`. After M turn 0 the script runs the noise-floor build (seed 2).
- Turn-0 M and W: the candidate's network must equal the start program's in every key except `w_out` and `b_out`,
  and its spikes on the first 2 views must equal the start program's; otherwise it is invalid.
- `predicted_effect` held: the metric (dot path in diagnostics.json) moved from the incumbent's value in the
  predicted direction by more than both `min_change` and the noise floor (absolute difference between the seed-1
  and seed-2 diagnostics of M turn 0). Computed by script; null when the metric is missing.
- Usage limits: Codex reports `turn.failed` with "You've hit your usage limit ... try again at <time>". The runner
  waits `LIMIT_WAIT_S` (1,800 s) and resumes the same thread with `-c sandbox_mode="workspace-write"`, up to
  `LIMIT_TRIES` (24) times. A turn with no `turn.completed` event is never evaluated: the script exits with code 3,
  and a relaunch redoes that turn from `prepare`, keeping the unfinished attempt as `turn-NNN.lost-<epoch>` for the
  audit. Tested with a fake `codex` (limit then resume; limit that never clears).
- `PILOT_JSON` overrides the pilot list (used for the smoke test with a fake `codex`).
- Codex isolation (after the pilot, which loaded `~/.codex/skills` and opened two of them): `CODEX_HOME` and, for
  the Codex process only, `HOME` point to an otherwise empty folder holding a link to `~/.codex/auth.json`; flags
  `-c skills.include_instructions=false -c features.plugins=false -c features.apps=false`. Checked on 30 Nov 2026
  (codex-cli 0.171.0): Astra listed no skill, plugin, app or instruction file. Without the `HOME` change it listed
  `~/.agents/skills`.
