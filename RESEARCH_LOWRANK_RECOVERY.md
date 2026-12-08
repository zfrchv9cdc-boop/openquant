# Activation weighted low rank correction: research result

## The idea tested

For a linear layer with source weight `W` and OpenQuant INT4 reconstruction
`Wq`, define the lost information as `R = W - Wq`. Ordinary truncated SVD
chooses a rank-`r` matrix `Rhat` that minimizes `||R - Rhat||F`. That treats
every input direction as equally important. A transformer does not: its
calibration activations occupy a nonuniform distribution.

This experiment estimates the activation second moment `C = X^T X / N` from
non-padding MiniLM layer inputs, then minimizes the activation-weighted error

`|| (R - Rhat) C^(1/2) ||F^2`.

The implementation takes a truncated SVD of `R C^(1/2)`. If that SVD is
`U S V^T`, the factors are `B = U S^(1/2)` and
`A = S^(1/2) V^T C^(-1/2)`, so `Rhat = B A`. Eigenvalues are floored at
`1e-4` times their mean to stabilize the inverse square root. In inference,
the layer computes `x Wq^T + (x A^T) B^T`; `A` and `B` are stored as FP16.
Calibration uses only 256 pinned STS-B training pairs and no optimizer steps.

Activation weighted error reconstruction is established prior art, not an
OpenQuant originality claim. Related work includes [LQER (ICML 2024)](https://proceedings.mlr.press/v235/zhang24j.html),
[QERA (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/21718991f6acf19a42376b5c7a8668c5-Abstract-Conference.html),
and [ResCom (2026 preprint)](https://arxiv.org/abs/2610.35955). [SVDQuant and
Nunchaku](https://github.com/nunchux-ai/nunchaku) also combine quantized
weights with low-rank outlier paths, in a different model and execution
setting. OpenQuant's question here is narrower: does activation weighting
improve a small residual branch for its packed MiniLM INT4 runtime, and does
that gain justify the actual storage and latency cost?

## First measured result

The real model was `sentence-transformers/all-MiniLM-L6-v2`, targeting
`encoder.layer.0.intermediate.dense` with a `[1536, 384]` weight matrix,
group-size-32 packed INT4, batch size 8, sequence length 64, on an NVIDIA
GeForce RTX 5060 Ti 16 GB. The task evaluation used all 794 overlap-filtered
STS13 pairs, grouped into 585 connected components by exact normalized
sentence reuse. Quality intervals use 2,000 component-bootstrap draws.
There were 7,587 valid calibration tokens from the 256 STS-B training pairs.

| Variant | Added FP16 factor bytes | Total unique tensor bytes | STS13 Spearman | Pair-score MAE vs FP32 | CUDA Graph median at 8x64 |
|---|---:|---:|---:|---:|---:|
| FP32 | 0 | 90,861,056 | 0.799055 | 0 | 2.106 ms |
| FP16 | 0 | 45,434,624 | 0.799040 | 0.000174 | 0.979 ms |
| Uniform INT4 | 0 | 14,311,520 | 0.803398 | 0.023653 | 1.186 ms |
| Weight SVD rank 16 | 61,440 | 14,372,960 | 0.802706 | 0.023572 | 1.208 ms |
| Activation weighted rank 8 | 30,720 | 14,342,240 | 0.804125 | 0.023325 | 1.208 ms |
| Activation weighted rank 16 | 61,440 | 14,372,960 | 0.804905 | 0.023190 | 1.209 ms |
| Activation weighted rank 32 | 122,880 | 14,434,400 | 0.804227 | 0.023075 | 1.209 ms |

At equal rank and storage, activation weighting beat ordinary weight SVD:
rank-16 pair-score MAE improved by `0.0003822` (component-bootstrap 95% CI
`[-0.0007095, -0.0000325]`), while task Spearman improved by `0.002198`
(95% CI `[+0.000360, +0.004635]`). This is evidence that the activation
metric is more useful than unweighted residual SVD for this one tested layer
and dataset.

Against uniform INT4, rank 16 reduced the pair-score MAE relative to FP32 by
`0.0004633`, about 1.96% of the original INT4 error (95% CI for the reduction
`[0.0001143, 0.0007745]`). Its STS13 Spearman change was `+0.001507`, but the
95% interval `[-0.000231, +0.003821]` includes zero. The measured CUDA Graph
cost was `+0.02254 ms` per fixed-shape encoder call (95% paired interval
`[+0.02029, +0.02426]`), about 1.9% slower than uniform INT4. The FP16
correction adds 61,440 model bytes (0.43% over the INT4 model); the measured
one-model peak allocation increased by 1,241,088 bytes. A repeated-inference
check made 25 warmed calls per variant and observed zero live-allocation drift
for uniform INT4 and ranks 8, 16, and 32.

Rank 8 showed a smaller score-error reduction and the same approximate graph
latency tax. Rank 32 reduced score MAE slightly further, but did not improve
task Spearman over rank 16 and stored twice as many factors. There is no
evidence from this result that rank 32 is the best quality/size choice.

### Second calibration seed

I repeated the whole run with a second 256-pair STS-B training sample
(calibration seed `20261209`; 7,117 valid tokens). The STS13 evaluation rows
were unchanged, so this checks sensitivity to the calibration sample, not
independent task replication.

| Comparison for rank 16 | Seed `20261208` | Seed `20261209` |
|---|---:|---:|
| Score-MAE change vs ordinary weight SVD | -0.000382 `[-0.000710, -0.000033]` | -0.000406 `[-0.000758, -0.000054]` |
| Task Spearman change vs ordinary weight SVD | +0.002198 `[+0.000360, +0.004635]` | +0.001911 `[+0.000090, +0.004244]` |
| Score-MAE change vs uniform INT4 | -0.000463 `[-0.000775, -0.000114]` | -0.000487 `[-0.000815, -0.000139]` |
| Task Spearman change vs uniform INT4 | +0.001507 `[-0.000231, +0.003821]` | +0.001219 `[-0.000600, +0.003628]` |
| CUDA Graph latency change vs uniform INT4 | +0.02254 ms `[+0.02029, +0.02426]` | +0.02034 ms `[+0.01878, +0.02285]` |

Both calibration seeds favor activation-weighted rank 16 over same-size
ordinary SVD on pair-score error and STS13 task Spearman. Against uniform
INT4, both task Spearman intervals still include zero. Both runs show the
same roughly 2% graph-latency penalty. The second run's 25-call memory check
also reported zero live-allocation drift.

## Decision: research pass, deployment fail

The method passed two limited research checks: the activation-weighted fit
beats same-size ordinary SVD on the evaluated STS13 sample, and its measured
factor storage is small. It does **not** pass deployment. The task-ranking
confidence interval versus INT4 includes zero, every corrected graph path is
slower, and this STS13 set was already used in earlier planner evaluations.
The current branch uses two separate FP16 linear operations, has no fused
correction kernel, supports only one fixed MiniLM layer, and is stored as a
research sidecar rather than a production checkpoint format.

This is a useful engineering finding, not a breakthrough claim: activation
weighting improves the residual approximation, but this test does not yet
show a reliable semantic task gain at a better quality-latency-memory point.
Keep the feature experimental and do not expose it as a production option.

## Reproduction

Both commands are Windows CMD. Each block starts in the repository folder.
The output filenames must be fresh because the script preserves prior runs.

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe research_lowrank_residual_correction.py --output research_results\lowrank_residual_sts13_seed20261208_memcheck.json --calibration-pairs 256 --calibration-seed 20261208 --batch-size 8 --max-length 64 --forward-repeats 5 --event-repeats 30 --request-repeats 25 --bootstrap-draws 2000 --seed 20261208 --min-free-mb 2048 --max-gpu-utilization 20
```

The second-seed output was `research_results\lowrank_residual_sts13_seed20261209_memcheck.json`, with the same settings and both `--seed` and `--calibration-seed` set to `20261209`. The reports store all pair scores, component-bootstrap comparisons, model storage, first-forward timing, eager CUDA-event timing, CUDA Graph timing, request/full-pass wall time, peak allocator readings, and repeated-inference memory stability readings. `research_lowrank_residual_correction.py` writes
an accompanying SafeTensors factor sidecar for the evaluated ranks. The
sidecar is an experimental artifact; OpenQuant's production checkpoint
loader does not load correction factors.

Run the focused tests with:

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -m pytest tests\test_research_lowrank_residual_correction.py -q
```

## Next experiment

Before using this correction in a planner, evaluate it on a task dataset not
used by the earlier planner studies. If the task-level change persists,
compare the two-FP16-GEMM path with a fused low-rank correction kernel. The fused kernel must preserve
the INT4 baseline path and win under measured latency; otherwise the residual
branch remains an accuracy-for-speed tradeoff rather than an engine advantage.
