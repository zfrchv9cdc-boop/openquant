# Executable mixed-precision layer-selection experiment

## What this experiment tested

The calibration planner had ranked individual MiniLM linear layers by how
much keeping one layer in FP32 reduced pair-score error. This package takes
those choices out of a report and puts them into loadable checkpoints. Each
candidate keeps one query projection in FP32 and stores the other eligible
matrices as OpenQuant groupwise INT4. Three same-size candidates were tested:

| Candidate | Matrix kept in FP32 | Why it was included |
|---|---|---|
| `pairwise_planned` | `encoder.layer.0.attention.self.query` | Selected by the pairwise planner |
| `independent_absolute_sum` | `encoder.layer.5.attention.self.query` | Selected by an independent single-layer error heuristic |
| `unmeasured_query3` | `encoder.layer.3.attention.self.query` | Same-shape layer identity control not measured by that planner |

This is a direct test of a useful systems question: does a sensitivity score
measured on a layer in isolation still select the right layer after the rest
of the model has also been quantized?

## Result: the current layer planner did not pass

The run used MiniLM on an NVIDIA GeForce RTX 5060 Ti, PyTorch 2.14.1+cu130,
batch size 8, sequence length 64, and the same frozen 100-pair BIOSSES sample
used by the earlier dense-intervention validation. The 100 rows formed 81
connected components after exact normalized-sentence reuse was grouped.
Spearman and Pearson confidence intervals below use a 2,000-draw component
bootstrap. CUDA Graph results use 40 interleaved measurements per variant.

| Model | BIOSSES Spearman | Spearman change vs INT4 (95% CI) | Tensor storage | CUDA Graph median at 8x64 |
|---|---:|---:|---:|---:|
| FP32 | 0.814380 | +0.008524 `[-0.011465, +0.029589]` | 90,861,056 B | 2.105360 ms |
| FP16 | 0.814049 | +0.008193 `[-0.011855, +0.029048]` | 45,434,624 B | 0.981296 ms |
| Uniform INT4 | 0.805856 | baseline | 14,311,520 B | 1.185120 ms |
| Pairwise planned | 0.805073 | -0.000783 `[-0.004663, +0.002372]` | 14,809,184 B | 1.208480 ms |
| Independent heuristic | 0.805440 | -0.000416 `[-0.004821, +0.004177]` | 14,809,184 B | 1.204768 ms |
| Unmeasured layer control | 0.801494 | -0.004362 `[-0.011866, +0.000235]` | 14,809,184 B | 1.205888 ms |

All mixed-model Spearman intervals include zero. The planner therefore did not
show that it recovers semantic ranking quality. The three mixed models each
use 497,664 more tensor bytes than uniform INT4, a 3.48% increase. Their CUDA
Graph runs are consistently slower than uniform INT4 by 0.023264 ms, 0.018896
ms, and 0.020784 ms respectively; the paired 95% intervals are
`[0.021920, 0.024848]`, `[0.017776, 0.021408]`, and
`[0.017918, 0.021536]` ms. That is a small but measurable slowdown, with no
measurable task-quality gain.

The complete text-to-ready-embedding timing includes tokenization, transfer,
encoder execution, synchronization, and copying output back to CPU. Its
candidate-minus-INT4 median deltas were +0.067 ms for the planned model,
-0.001 ms for the independent heuristic, and +0.276 ms for the control; all
paired intervals include zero. Eager CUDA-event intervals also include zero.
Those measurements do not establish an end-to-end latency change. The
single-pass full-evaluation wall-clock values are deliberately not used for
latency conclusions because they were not repeated or interleaved.

### Scientific limits

This is an **exploratory negative result**, not an untouched confirmation:

* The BIOSSES sample was already used in the dense-intervention research.
* It contains only 100 pairs, and the 81 sentence-connected components limit
  independent resampling.
* The planner's calibration came from STS-B train, while every non-raw matrix
  in the evaluated mixed checkpoints was quantized together. Isolated layer
  errors cannot account for all multi-layer interactions.
* No task-quality gain passed the bootstrap criterion; the mixed models also
  cost extra memory and graph latency.

**Decision: fail the current sensitivity planner as a deployment feature.**
The generic raw-matrix preservation option and evaluation scripts remain
research tools only. They are not evidence that mixed precision improves
OpenQuant's production quality–memory–latency frontier.

The next evaluation must choose candidate settings using calibration data,
then test on a dataset split that has not been inspected in these experiments.
The mixed format should only become a user-facing capability if it improves
task quality at a declared storage budget and does not exceed the agreed
latency limit. A successful layer score on its own is not sufficient.

## Reproduce on Windows CMD

These commands assume the model, calibration report, and frozen BIOSSES audit
already exist locally. They write new files under `reports`; choose different
output names if those files already exist.

```cmd
cd /d C:\Users\ahaya\OpenQuant
cargo test --manifest-path research\rust_groupwise\Cargo.toml
cargo build --release --manifest-path research\rust_groupwise\Cargo.toml
.venv\Scripts\python.exe research_pack_mixed_plan.py --calibration-report reports\pairwise_validate_442_biosses_seed445_corrected.json --output reports\repro_pairwise_planned.safetensors --variant pairwise_planned --backend rust
.venv\Scripts\python.exe research_pack_mixed_plan.py --calibration-report reports\pairwise_validate_442_biosses_seed445_corrected.json --output reports\repro_independent_absolute_sum.safetensors --variant independent_absolute_sum --backend rust
.venv\Scripts\python.exe research_pack_mixed_plan.py --calibration-report reports\pairwise_validate_442_biosses_seed445_corrected.json --output reports\repro_unmeasured_query3.safetensors --variant unmeasured_query3 --backend rust
.venv\Scripts\python.exe research_mixed_checkpoint_eval.py --validation-report reports\pairwise_validate_442_biosses_seed445_corrected.json --pairwise-checkpoint reports\repro_pairwise_planned.safetensors --independent-checkpoint reports\repro_independent_absolute_sum.safetensors --unmeasured-checkpoint reports\repro_unmeasured_query3.safetensors --output reports\repro_mixed_eval.json --batch-size 8 --max-length 64 --graph-repeats 40 --text-repeats 25 --draws 2000 --seed 445
.venv\Scripts\python.exe -m pytest -q
```

The recorded local result is in the ignored runtime artifact
`reports/research_mixed_checkpoint_eval_442_biosses_seed445.json`; the scripts
and this decision report are the reproducible project artifacts.
