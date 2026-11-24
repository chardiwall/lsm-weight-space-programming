# Official-test exposure audit (B3), 2026-11-24

Scope (PLAN.md B3): `../results/**` manifests, `../COLLABORATION.md`, and the cluster copy of the study data.

| Check | Result (measured) |
|---|---|
| Local `../results/**/*.json` with `official_test_accessed` | 47 files, all `false` |
| Cluster `/home/chardiwall/programs/lsm-search/results/**/*.json` | 49 files, all `false` |
| `../COLLABORATION.md` mentions of `ibmGestureTest` | 1 line (2026-11-07, Phase 3): "ibmGestureTest not opened" |
| Study data root `programs/lsm-search/data/tonic/DVSGesture/` | only `ibmGestureTrain` and its archive; no test release |
| Development listing | 1,077 training recordings, 23 subjects (`protocol/splits.json`, sha256 in file) |

**Verdict:** no evidence that this study's lineage (`lsm-search`, including the 10,000-neuron pilot) read
`ibmGestureTest`. The stop condition in PLAN.md is not met.

**Disclosure.** A sibling project on the same cluster, `programs/lsm-design-space`, downloaded the DVS Gesture test
release on 2026-08-07 (`data/raw/DVSGesture/ibmGestureTest{,.tar.gz}`) and its docs name it as part of its data
layout. That project is outside this study and its results were not used here; whether it reported test accuracy
was not checked (its result files were not opened). While auditing, the agent listed the names of that directory's
24 subject folders (`ls`); no recording was opened. This study's B10 will download its own copy by the Tonic/Zenodo
route and record its SHA-256; it will not use the sibling copy.
