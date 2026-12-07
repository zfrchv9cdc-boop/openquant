# Fused INT4 input/output experiment

## Question

Can OpenQuant lower real MiniLM inference latency by removing the separate
FP32-to-FP16 activation conversion and bias-add operation around each packed
INT4 Linear, while preserving sentence similarity quality?

This is an engineering hypothesis, not a novelty or performance claim. Fusing
conversions and bias into GPU kernels is an established optimization pattern.
The experiment asks whether this implementation helps OpenQuant's supported
MiniLM workload on the target GPU.

## Implementation

`PackedInt4Linear` has two independent controls:

- `fuse_output=True` adds the FP32 bias before the Triton kernel stores the
  output, using the requested output dtype. After the ablation below, this is
  the default.
- `fuse_activation_cast=True` passes a contiguous FP32 activation to Triton and
  converts its values to FP16 as the kernel loads them. This remains disabled
  by default because it regressed larger CUDA Graph workloads.

The flags do not change checkpoint contents or the `PackedInt4Linear`
constructor's existing positional arguments. The experiment covers legacy
GEMM, GEMV, packed GEMM, and batched GEMV. The direct no-bias `_int4_gemv`
entry point retains its original call signature for local research scripts.

## Reproducible checks

CPU test and pass/fail logic:

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -m pytest -q tests\test_research_fused_int4_io.py
```

The real GPU run is guarded: it exits if a known game is running, GPU
utilization exceeds 20% during preflight, or less than 2048 MB is free. Start
it only when the GPU is available:

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe research_fused_int4_io_gpu.py --output reports\research_fused_int4_io_seed217.json --pairs 256 --seed 217 --batch 8 --max-length 64 --draws 2000 --repeats 40 --min-free-mb 2048
```

The run uses a fixed STS-B validation sample and the same packed checkpoint for
ordinary and fused OpenQuant. It compares bias fusion alone, activation casting
alone, and both together. It records FP32-reference quality, task-score change
between OpenQuant treatments, model tensor storage, per-forward peak allocated
memory, first-call time, eager latency, and CUDA Graph latency for three shapes.
Graph and eager numbers are kept separate.

## Decision rule

The recorded exploratory screen passes only if all three graph shapes are
valid, the lower end of the sentence-component bootstrap interval for Spearman
change is at least -0.01, every fused/OpenQuant graph median ratio is at most
1.05, and at least one shape is at least 10% faster with its paired
median-difference interval entirely below zero. The measured bias-only gain is
smaller than this predeclared speed threshold, so that ambitious screen remains
`fail`; the narrower bias-fusion result is reported separately below.

## Current evidence

Two GPU sessions (seeds 218 and 219), each with 256 STS-B validation pairs and
40 interleaved CUDA Graph timings per shape, produced the following bias-only
results. Intervals are paired bootstrap 95% intervals for candidate-minus-
OpenQuant latency in milliseconds:

| Shape | Seed 218 speed ratio | Seed 218 latency interval (ms) | Seed 219 speed ratio | Seed 219 latency interval (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1x16 | 0.948 | [-0.0430, -0.0285] | 0.957 | [-0.0322, -0.0271] |
| 4x32 | 0.952 | [-0.0423, -0.0250] | 0.949 | [-0.0425, -0.0327] |
| 8x64 | 0.933 | [-0.0876, -0.0820] | 0.934 | [-0.0862, -0.0829] |

Full raw reports are `reports/research_fused_int4_io_seed217.json`,
`reports/research_fused_int4_io_seed218.json`, and
`reports/research_fused_int4_io_seed219.json`. Seed 217 was the initial
combined-treatment run; seeds 218 and 219 contain the treatment ablation.

Across both sampled sets, bias-only STS-B score deltas versus ordinary
OpenQuant were exactly zero. Model tensor storage was unchanged at 14,311,520
bytes. Peak forward allocation was lower by 12,288, 98,304, and 393,216 bytes
for the three shapes. These are measured single-GPU improvements on MiniLM,
not evidence of originality or independent multi-model validation.

Activation casting alone produced graph latency ratios of 1.039 and 1.038 at
4x32, and 1.311 and 1.311 at 8x64. Combining activation casting and bias
fusion produced ratios of 1.254 and 1.259 at 8x64. The cast-inside-kernel path
therefore stays experimental and off by default.

The harness's syntax/help checks and its CPU screen tests pass. After enabling
bias fusion by default, the complete CUDA-enabled repository suite passed 379
tests with 9 skipped. A first full-suite attempt encountered a sticky CUDA
illegal-address error and cascaded; a fresh-process full rerun passed. The
modified CUDA paths also passed 26 targeted correctness tests, including odd
dimensions and the direct GEMV caller. The screen did not meet its predeclared
10% gain gate.
It does support the narrower conclusion that bias fusion gives a repeatable
4-7% CUDA Graph latency reduction, unchanged task scores, and slightly lower
temporary peak allocation in this MiniLM experiment. Another model and an
independent task are still needed before calling this broadly validated.

## Corrected-baseline repeat (2026-12-07)

After `fuse_output` became the `PackedInt4Linear` default, simply loading the
OpenQuant checkpoint no longer recreated the original unfused comparator. The
GPU harness now explicitly disables both fusion flags on all 37 packed Linear
layers in its baseline and records those settings in its report. The fused
treatments are then made from copies of that baseline.

The corrected repeat used seed 220, the same 256-pair STS-B validation
protocol, 40 interleaved CUDA Graph samples per treatment and shape, and
component-bootstrap quality comparisons. Results for bias fusion alone:

| Shape | Baseline median (ms) | Bias-fused median (ms) | Candidate/baseline | Paired latency interval (ms) | Peak allocation saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1x16 | 0.7562 | 0.7099 | 0.9387 | [-0.0451, -0.0307] | 12,288 B |
| 4x32 | 0.7781 | 0.7405 | 0.9516 | [-0.0413, -0.0352] | 98,304 B |
| 8x64 | 1.2758 | 1.1886 | 0.9317 | [-0.0891, -0.0860] | 393,216 B |

Bias fusion produced exactly zero change in the measured STS-B Spearman and
Pearson scores. Unique tensor storage remained 14,311,520 bytes for every
INT4 treatment (FP32 reference: 90,861,056 bytes; FP16 reference: 45,434,624
bytes). Those are model tensor-storage counts, not total process or peak VRAM.
The ratios reproduce the earlier 4-7% direction. The predeclared 10% speed
gate still fails, so this is a small, measured kernel improvement rather than
a breakthrough or a new compression-quality operating point.

The raw run is `reports/research_fused_int4_io_seed220_corrected.json`; its
report records the checkpoint hashes, dataset fingerprint, chosen sentence
indices, exact execution flags, and raw timing samples. The pairwise planner's
separately discovered interval-labeling issue is documented in
`RESEARCH_REPRODUCIBILITY_CORRECTIONS.md`.

After these reproducibility fixes and regression tests, the full repository
suite passed: 385 passed, 9 skipped. After the optional Rust checkpoint
backend and its compatibility tests were added, the complete suite passed
again: 395 passed, 9 skipped.
