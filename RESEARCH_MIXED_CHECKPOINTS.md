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

## Full packed-checkpoint validation on filtered STS13

The dense-layer proxy had suggested that retaining encoder.layer.0.intermediate.dense was a better choice than retaining the equal-size encoder.layer.5.intermediate.dense. This follow-up packed both alternatives with the existing Rust groupwise packer, loaded them through OpenQuant's real checkpoint loader, and ran the entire MiniLM model. The comparison included FP32, FP16, uniform group-32 INT4, the planner-selected mixed checkpoint, and a same-storage layer-swap control.

The task set was the frozen mteb/sts13-sts test split at revision 7e90230a92c190f1bf69ae9002b8cea547a64cca, after the project's exact normalized-sentence overlap filter. It contained 794 pairs in 585 connected sentence components. Confidence intervals use 2,000 component-bootstrap draws. The filtered STS13 set was already examined in previous dense-intervention planner evaluations, so this packed-checkpoint run is a follow-up on the same task set, not an untouched holdout or independent confirmation. The report stores the labels and per-pair scores for every variant at research_results/mixed_budget_sts13_realmodel_seed20261218_paired_scores.json; a first same-seed run is preserved at research_results/mixed_budget_sts13_realmodel_seed20261218.json. The second invocation reproduced all quality metrics exactly. Its timing measurements are a repeat of the same run protocol, not an independent dataset or seed replication.

| Variant | STS13 Spearman | Cosine-score MAE vs FP32 | Model tensor bytes | Peak PyTorch allocated bytes | CUDA Graph 8x64 median |
|---|---:|---:|---:|---:|---:|
| FP32 | 0.799055 | 0.000000 | 90,861,056 | 136,750,592 | 2.1049 ms |
| FP16 | 0.799040 | 0.000174 | 45,434,624 | 85,460,480 | 0.9813 ms |
| Uniform INT4 | 0.803398 | 0.023653 | 14,311,520 | 59,677,184 | 1.1914 ms |
| Planner-selected mixed | 0.803684 | 0.022659 | 16,302,176 | 61,944,320 | 1.2177 ms |
| Equal-byte layer swap | 0.802825 | 0.023512 | 16,302,176 | 61,944,320 | 1.2173 ms |

### What the data says

At the same mixed-checkpoint size, the planner-selected matrix lowered cosine-score MAE by 0.000853 versus the layer-swap control (component-bootstrap 95% CI [-0.001423, -0.000298]). It also lowered MAE by 0.000994 versus uniform INT4 (95% CI [-0.001477, -0.000443]). This reproduces the direction of the earlier dense-intervention result on the same STS13 set. It supports a reduction in this benchmark's cosine-score error, not broader generalization.

That error reduction did not produce a resolved task-ranking improvement. Planned mixed minus uniform INT4 Spearman was +0.000286 with 95% CI [-0.001881, +0.002940]. Planned mixed minus the equal-byte layer swap was +0.000859 with CI [-0.001658, +0.003928]. Both intervals include zero. The task-level result therefore does not establish better semantic similarity quality.

The planned mixed model stores 16,302,176 tensor bytes versus 14,311,520 for uniform INT4, an increase of 1,990,656 bytes (13.9%). Its peak PyTorch allocation while one model was resident was 2,267,136 bytes higher. On CUDA Graph replay, the planned model took 1.21770 ms versus 1.19144 ms for uniform INT4; the paired slowdown was +0.02610 ms (95% CI [+0.02411, +0.02827]). One-pair request latency and full-held-out wall time did not resolve a difference; their paired intervals include zero. Eager CUDA-event timing also did not resolve a difference.

Decision: keep the adaptive layer choice experimental; it does not pass a deployment quality-memory-latency gate. The current allocator optimizes isolated-layer cosine-score error, but the product goal is task quality at a declared memory and latency budget. The proxy gain shrank after full checkpoint packing and did not move the task-ranking metric. This is a concrete reason to change the next planner: score joint packed configurations against the task objective, and require a same-size control before accepting a selected layer. The feature we ultimately want is an inspectable model builder that chooses per-layer precision under a real storage/latency budget, builds the checkpoint, and shows held-out evidence for every recommendation. This experiment is not that finished feature and is not a breakthrough claim.

### Reproduce on Windows CMD

These commands use the existing MiniLM sensitivity report and write fresh outputs. If an output already exists, choose another name because research reports are not overwritten.

```cmd
cd /d C:\Users\ahaya\OpenQuant
cargo test --manifest-path research\rust_groupwise\Cargo.toml
cargo build --release --manifest-path research\rust_groupwise\Cargo.toml
.venv\Scripts\python.exe research_budget_planner.py --input reports\research_minilm_sensitivity_128.json --budget-bytes 2912256 --output reports\repro_sts13_budget_plan.json
.venv\Scripts\python.exe research_pack_budget_plan.py --plan reports\repro_sts13_budget_plan.json --source models\minilm\model.safetensors --output reports\repro_sts13_planned.safetensors --backend rust
.venv\Scripts\python.exe research_pack_budget_plan.py --plan reports\repro_sts13_budget_plan.json --source models\minilm\model.safetensors --output reports\repro_sts13_equal_swap.safetensors --backend rust --preserve-layer encoder.layer.5.intermediate.dense
.venv\Scripts\python.exe research_budget_plan_checkpoint_eval.py --planned-checkpoint reports\repro_sts13_planned.safetensors --equal-byte-checkpoint reports\repro_sts13_equal_swap.safetensors --output research_results\repro_sts13_packed_scores.json --batch-size 8 --max-length 64 --forward-repeats 5 --event-repeats 30 --request-repeats 25 --bootstrap-draws 2000 --seed 20261218 --min-free-mb 2048 --max-gpu-utilization 20
.venv\Scripts\python.exe -m pytest -q
```


## Lower-cost budget point: one query projection retained raw

To see whether a smaller dense exception could be useful, the budget planner was rerun with a 1,419,264-byte budget for the four measured matrices. It selected encoder.layer.5.attention.self.query as the only raw matrix. The equal-tensor-size control instead retained encoder.layer.0.attention.self.query. Both checkpoints were packed with the Rust backend and loaded into the full model.

This again uses the same previously examined filtered STS13 set: 794 pairs and 585 sentence components, with 2,000 component-bootstrap draws. The complete score vectors and timing samples are in research_results/mixed_budget_sts13_smallbudget_seed20261219.json. This is a second budget-point experiment, not independent task validation.

| Comparison | Planned result | Paired change vs uniform INT4 | 95% component-bootstrap CI |
|---|---:|---:|---:|
| Pair cosine-score MAE vs FP32 | 0.023513 | -0.000141 | [-0.000276, +0.000016] |
| STS13 Spearman | 0.803860 | +0.000462 | [-0.000525, +0.001294] |
| CUDA Graph 8x64 median | 1.2088 ms | +0.02026 ms | [+0.01875, +0.02141] ms |

Against the equal-tensor-size layer-swap control, the planned layer changed pair-score MAE by -0.0000565 (CI [-0.000233, +0.000149]) and task Spearman by +0.000503 (CI [-0.000595, +0.001373]); both intervals include zero. The model tensor storage is 14,809,184 bytes, which is 497,664 bytes (3.48%) above uniform INT4. Peak PyTorch allocation rose by the same 497,664 bytes. The safetensors checkpoint payload differs by 8 bytes between the two layer identities because the serialized header differs; the tensor payload inventory is equal, and the report records checkpoint and manifest sizes separately. The evaluator's equal-storage check therefore requires equal tensor storage and exposes serialized overhead instead of silently treating files as identical.

**Decision: this lower-cost planner choice also fails the deployment gate.** Its task-quality interval does not show a gain, while its CUDA Graph replay is slower. Across both tested budgets, the larger exception lowered score reconstruction error but did not improve task ranking; the smaller exception did not resolve either error or task-ranking improvement. The current isolated-layer budget heuristic should not be exposed as an automatic production feature.

The engineering direction remains a model-level budget compiler, but the next planner must choose among joint packed configurations using the task metric and measured latency, with a new score-blind evaluation set frozen before configuration search. Do not tune on STS13 again; it has served as a repeated diagnostic set.

### Reproduce the lower-cost point on Windows CMD

```cmd
cd /d C:\Users\ahaya\OpenQuant
cargo test --manifest-path research\rust_groupwise\Cargo.toml
cargo build --release --manifest-path research\rust_groupwise\Cargo.toml
.venv\Scripts\python.exe research_budget_planner.py --input reports\research_minilm_sensitivity_128.json --budget-bytes 1419264 --output reports\repro_sts13_smallbudget_plan.json
.venv\Scripts\python.exe research_pack_budget_plan.py --plan reports\repro_sts13_smallbudget_plan.json --source models\minilm\model.safetensors --output reports\repro_sts13_smallbudget_planned.safetensors --backend rust
.venv\Scripts\python.exe research_pack_budget_plan.py --plan reports\repro_sts13_smallbudget_plan.json --source models\minilm\model.safetensors --output reports\repro_sts13_smallbudget_swap.safetensors --backend rust --preserve-layer encoder.layer.0.attention.self.query
.venv\Scripts\python.exe research_budget_plan_checkpoint_eval.py --planned-checkpoint reports\repro_sts13_smallbudget_planned.safetensors --equal-byte-checkpoint reports\repro_sts13_smallbudget_swap.safetensors --output research_results\repro_sts13_smallbudget_eval.json --batch-size 8 --max-length 64 --forward-repeats 5 --event-repeats 30 --request-repeats 25 --bootstrap-draws 2000 --seed 20261219 --min-free-mb 2048 --max-gpu-utilization 20
.venv\Scripts\python.exe -m pytest -q
```
