# Research reproducibility corrections

Date: 2026-12-07

This note records two defects found while re-auditing the experiments before
continuing mixed-precision research. It distinguishes results that remain
usable from comparisons that must not be interpreted as labeled.

## Pairwise planner confidence interval label

In `research_pairwise_validate.py`, the field
`spearman_delta_vs_pairwise_planned_bootstrap_95pct` was calculated using the
FP32 scores as its baseline. The field therefore described candidate-minus-
FP32, despite its name. This affects the stored field in:

- `reports/pairwise_validate_440_seed441.json`
- `reports/pairwise_validate_440_seed441_ci.json`
- `reports/pairwise_validate_442_seed443.json`
- `reports/pairwise_validate_442_seed444_1024.json`
- `reports/pairwise_validate_442_sixlayer_seed445_1024.json`
- `reports/pairwise_validate_442_biosses_seed445.json`

Do not use that mislabeled field to claim that the planner beat another
allocation. The reports' actual `labeled_spearman` values and their separately
labeled candidate-minus-FP32 intervals are unaffected by this particular bug.
The evaluator now forms the two intervals from explicit, separately named
score vectors. A regression test supplies intentionally different FP32 and
planned score rankings and checks both fields against their intended baselines.

`reports/pairwise_validate_442_biosses_seed445_corrected.json` reruns the
frozen 100-pair BIOSSES evaluation with the corrected evaluator, seed 445, the
same six-layer budget and the recorded STS-B-train calibration reports. It is
still a dense FP32 weight intervention: it does not establish packed runtime,
latency, deployed memory, or a production feature. Bootstrap intervals for
that small biomedical set remain descriptive because pairs can be related.

On that rerun, reference Spearman was 0.81438. At equal measured candidate-array
bytes (2,156,544), the pairwise plan scored 0.81202 and the independent
first-order allocation scored 0.81457. The corrected independent-minus-plan
95% interval was [-0.00261, 0.00906], which includes zero. Thus the corrected
run does not show that pairwise allocation improved this task score. These
bytes cover only the six candidate arrays and the intervention still runs
dense FP32 layers; this is not a model-size or deployment result.

## Fused-kernel baseline after the default changed

`research_fused_int4_io_gpu.py` used to rely on the constructor default when
loading its `openquant` baseline. Once bias fusion became the constructor
default, rerunning the script could compare a bias-fused treatment against a
bias-fused baseline. The harness now explicitly sets both fusion flags off on
all 37 baseline packed Linear modules, records this in each report, and builds
each treatment from that configured baseline. A unit test verifies all 37
modules have both flags disabled.

The corrected GPU run is
`reports/research_fused_int4_io_seed220_corrected.json`; its measured outcomes
and deliberately narrow interpretation are in `RESEARCH_FUSED_INT4_IO.md`.
Earlier runs remain historical artifacts; the corrected run is the
reproduction to use when discussing the current harness.

## Verification performed

The focused planner and fusion test modules passed after the fixes. The
corrected seed-220 run used the RTX 5060 Ti, STS-B validation, 256 pairs,
40 repeated CUDA Graph measurements per shape, and component-bootstrap
quality analysis. The corrected BIOSSES rerun used CUDA and the frozen
100-pair evaluation. The complete repository suite passed: 385 passed,
9 skipped, in 16.72 seconds on the current Windows/Python/CUDA environment.
After the optional Rust checkpoint backend and its tests were added, the
complete suite passed again: 395 passed, 9 skipped.
