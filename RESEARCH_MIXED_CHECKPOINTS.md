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

## External replication: STS12 test

I then ran the same six model variants on all 3,108 examples in the pinned
[`mteb/sts12-sts` test split](https://huggingface.co/datasets/mteb/sts12-sts/tree/3a51344839ec620dd3b753e0945bdf6c7e37af3e).
The data was not used by earlier OpenQuant model evaluations. The run removed
zero exact overlaps with the 64 STS-B train calibration pairs and formed 2,063
sentence-connected components. It used batch size 32, maximum length 64, and
2,000 paired component-bootstrap draws.

| Model | STS12 Spearman | Spearman change vs uniform INT4 (95% CI) | Pearson change vs uniform INT4 (95% CI) | Tensor storage |
|---|---:|---:|---:|---:|
| FP32 | 0.723708 | +0.007127 `[+0.001965, +0.012725]` | +0.009270 `[+0.005611, +0.013220]` | 90,861,056 B |
| FP16 | 0.723636 | +0.007054 `[+0.001932, +0.012599]` | +0.009268 `[+0.005603, +0.013224]` | 45,434,624 B |
| Uniform INT4 | 0.716582 | baseline | baseline | 14,311,520 B |
| Pairwise planned | 0.716670 | +0.000088 `[-0.000294, +0.000491]` | -0.000048 `[-0.000305, +0.000242]` | 14,809,184 B |
| Independent heuristic | 0.716475 | -0.000107 `[-0.000660, +0.000396]` | -0.000521 `[-0.000840, -0.000153]` | 14,809,184 B |
| Unmeasured layer control | 0.717404 | +0.000822 `[+0.000301, +0.001338]` | +0.000615 `[+0.000250, +0.000975]` | 14,809,184 B |

At equal mixed-model size, the layer chosen by the pairwise planner scored
0.000734 Spearman below the unmeasured layer control; its paired 95% interval
was `[-0.001332, -0.000138]`. The independent heuristic scored 0.000929
below the control, interval `[-0.001604, -0.000295]`. On this split the
unmeasured control itself gained a small, statistically detectable amount
over uniform INT4, but every mixed candidate costs 497,664 extra tensor bytes
(3.48%). The prior batch-8 CUDA Graph screen measured the control 0.020784 ms
slower than uniform INT4; text-to-embedding timing did not resolve a change.
The STS12 run did not repeat latency tests.

This result is more informative than the earlier 100-pair BIOSSES sample: it
shows that the current planner's selected layers do not transfer well to an
unseen sentence-similarity dataset, while a same-size control can do slightly
better. That is evidence against the current selection rule, not evidence for
a breakthrough. The planner has already been explored on BIOSSES, so this is
an external replication rather than a pristine prospective study. Dataset
card license metadata is `unknown`; the evaluation report records the pinned
revision, fingerprint, exact model hashes, score vectors, and bootstrap seed.

## Prior-art boundary

Adding low-rank factors to repair quantization error is established work. For
example, [QERA (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/21718991f6acf19a42376b5c7a8668c5-Abstract-Conference.html)
derives an analytical reconstruction framework, while [SVDQuant (2024)](https://arxiv.org/abs/2411.05007)
co-designs a low-rank branch with fused low-bit kernels. [ResCom (arXiv, 2026)](https://arxiv.org/abs/2610.35955)
uses activation-rounding residuals for low-rank output correction. OpenQuant
must not claim the correction formula itself as original. A defensible future
contribution would have to be a measured quality–storage–latency allocator
that selects among established choices and beats equal-cost controls.

The next planner experiment must fix its candidate ranking using calibration
data, then use a different frozen external dataset for evaluation. More tuning
on STS12 would consume that test split. A mixed format should only become a
user-facing feature if it improves task quality at a declared storage budget
and stays within a measured latency limit. A layer score on its own is not
sufficient.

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

The external replication can be rerun with a new output name:

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe research_mixed_sts12_eval.py --calibration-report reports\pairwise_validate_442_biosses_seed445_corrected.json --pairwise-checkpoint reports\minilm_mixed_pairwise_planned.safetensors --independent-checkpoint reports\minilm_mixed_independent_absolute_sum.safetensors --unmeasured-checkpoint reports\minilm_mixed_unmeasured_query3.safetensors --output reports\repro_mixed_sts12.json --batch-size 32 --max-length 64 --draws 2000 --seed 1207
```

The local runtime report is `reports/research_mixed_sts12_seed1209.json` and
is not committed; it contains the per-pair model scores needed to audit the
paired component bootstrap.
