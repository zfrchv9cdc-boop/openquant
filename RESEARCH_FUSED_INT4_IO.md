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

`PackedInt4Linear` has two opt-in flags:

- `fuse_activation_cast=True` passes a contiguous FP32 activation to Triton and
  converts its values to FP16 as the kernel loads them.
- `fuse_output=True` adds the FP32 bias before the Triton kernel stores the
  output, using the requested output dtype.

Both flags default to `False`; checkpoint contents and the existing public
inference path do not change. The experiment covers legacy GEMM, GEMV, packed
GEMM, and batched GEMV. The direct no-bias `_int4_gemv` entry point retains its
original call signature for local research scripts.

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
ordinary and fused OpenQuant. It records FP32-reference quality, task-score
change between the two OpenQuant paths, model tensor storage, per-forward peak
allocated memory, first-call time, eager latency, and CUDA Graph latency for
three shapes. Graph and eager numbers are kept separate.

## Decision rule

The exploratory screen passes only if all three graph shapes are valid, the
lower end of the sentence-component bootstrap interval for Spearman change is
at least -0.01, every fused/OpenQuant graph median ratio is at most 1.05, and
at least one shape is at least 10% faster with its paired median-difference
interval entirely below zero. A failed or inconclusive screen does not justify
enabling the flags by default.

## Current evidence

The harness's syntax/help checks and its four CPU screen tests pass. The
repository's CPU-visible test run passed 283 tests and skipped 102 GPU tests.
The odd-dimension Triton CPU interpreter check passed for all four kernel
paths, including the legacy direct GEMV API. CUDA correctness and real GPU
timings are still pending; the game-aware GPU preflight correctly defers while
ROB RUN is active. No latency or quality improvement has been established.
