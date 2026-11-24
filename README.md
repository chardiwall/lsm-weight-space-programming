# Weight-space programming in a single spiking reservoir

This repository is dedicated to the conference study in [PLAN.md](PLAN.md). The main experiment asks whether an LLM can improve held-out DVS Gesture accuracy by editing recurrent weights in one 500-neuron reservoir. The plan includes Claude's review history and the remaining decisions for the paper owner.

The `lsm_conference` package contains the reusable input and readout code, including the AEDAT reader, event timing and polarity handling, subject-grouped folds, spike feature pooling, and ridge readout. The source-specific reservoir and edit evaluator are planned work. The next milestone is the source and split audit in E0.

## Run the utility tests

```sh
python -m pip install -e '.[test]'
python -m pytest
```

The tests use synthetic examples and require no dataset or accelerator.

## Provenance

The utilities and their tests were copied from `src/lsm_search/` and `tests/` in the original `lsm-search` workspace. `EventSample` was taken from `records.py` and the group validation rule from `manifest.py`. The conference package uses its own import namespace.

Historical experiments and results remain in the original workspace. For the prior Gesture pilot, see `side_studies/dvsgesture_wsp/FINAL-SUMMARY.md` and `results/dvsgesture-wsp-phase3/` there. Use those records for the exposure audit and report any conference results separately.
