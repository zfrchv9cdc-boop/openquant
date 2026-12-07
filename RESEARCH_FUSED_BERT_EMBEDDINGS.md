# Packed BERT embedding and LayerNorm fusion

## What the experiment does

`openquant/research_fused_bert_embeddings.py` contains an opt-in Triton kernel
for the OpenQuant INT4 MiniLM checkpoint. One GPU program handles each token
and performs these steps without first expanding either compressed table:

1. Read and decode the packed INT4 word-embedding row and its group scales.
2. Read and decode the packed INT4 position row and its group scales.
3. Add the FP32 token-type row in Hugging Face BERT's addition order.
4. Compute FP32 LayerNorm and write the final embedding row.

The reference operation is

`LayerNorm((word_embedding + token_type_embedding) + position_embedding)`.

The wrapper falls back to Hugging Face's original embedding module for training,
`inputs_embeds`, missing `input_ids`, and non-absolute position modes. A caller
must validate IDs before enabling trusted-index mode for CUDA Graph capture.
Invalid IDs are masked against out-of-bounds reads and yield NaNs. The research
adapter is not connected to the production checkpoint loader or public API.
Checkpoint bytes and the compressed representation are unchanged.

## Prior art and novelty boundary

This work is an OpenQuant-specific execution experiment, not a claim that
fusing these operations is a new algorithm. NVIDIA TensorRT documented a BERT
embedding-plus-LayerNorm plugin in its 8.5.3 release notes, and PinFM's 2025
RecSys paper describes a Triton kernel that combines packed embedding bit
unpacking and dequantization, reporting a 7% API latency reduction in its own
serving setup. FBGEMM also provides GPU table-batched INT2/INT4 lookup APIs.
[TensorRT 8.5.3 release notes](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Release-Notes.pdf#page=150),
[PinFM, ACM RecSys 2025](https://doi.org/10.1145/3705328.3748050),
[FBGEMM GPU embedding operators](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/cpp-api/embedding_ops.html).

`fbgemm_gpu` was not installed in this Windows environment, so there is no
direct FBGEMM timing in this report. The comparisons are against OpenQuant's
current packed INT4 path, the earlier single-table fused lookup, and the same
checkpoint in FP16 and FP32. The measured result is specific to MiniLM on the
RTX 5060 Ti; it should not be generalized to other GPUs or architectures.

## Validation and measurements

The full-model benchmark checks the exact loaded MiniLM checkpoint, output
finiteness, pre-LayerNorm and final sentence-output error, CUDA Graph replay
with changed token IDs, text-request latency, and STS task quality. Quality
confidence intervals use connected components of exact sentence reuse. The
full text-request clock covers tokenization, host-to-device transfers, encoder
execution, synchronization, and copying embeddings back to CPU. Graph latency
is reported separately and is not compared as though it were ordinary eager
execution.

Both source runs used the same RTX 5060 Ti, PyTorch `2.14.1+cu130`, 40
interleaved CUDA Graph repetitions, and 25 interleaved text-request repetitions
per shape. The SICK-R run used 1,000 component-bootstrap draws. Report files
include the paired samples, confidence intervals, pinned dataset revisions,
model hashes, and per-variant tensor storage.

| Dataset and batch × length | CUDA Graph median, OpenQuant → fused (ms) | Text request median, OpenQuant → fused (ms) | Paired text delta, 95% CI (ms) | Derived text rate, OpenQuant → fused (sentences/s) |
| --- | ---: | ---: | ---: | ---: |
| STS-B validation, 1×16 | 0.722 → 0.659 | 8.447 → 7.676 | −0.972 [−1.055, −0.788] | 118.4 → 130.3 |
| STS-B validation, 4×32 | 0.792 → 0.759 | 12.207 → 11.366 | −0.934 [−1.374, −0.418] | 327.7 → 351.9 |
| STS-B validation, 8×64 | 1.271 → 1.230 | 12.454 → 11.484 | −1.340 [−2.032, −0.147] | 642.3 → 696.7 |
| SICK-R test, 1×16 | 0.723 → 0.657 | 8.243 → 7.638 | −0.632 [−0.760, −0.457] | 121.3 → 130.9 |
| SICK-R test, 4×32 | 0.793 → 0.756 | 12.389 → 11.545 | −1.058 [−1.712, −0.776] | 322.9 → 346.5 |
| SICK-R test, 8×64 | 1.190 → 1.155 | 12.650 → 11.257 | −1.527 [−2.319, −1.324] | 632.4 → 710.7 |

The text rate is the batch size divided by median serial request latency. It is
a derived rate for these synchronous requests, not a claim of concurrent server
saturation throughput. All six paired text-latency intervals exclude zero in
favor of fusion. The fixed 10% screen failed on STS-B because no STS-B median
reached 10%; it passed on SICK-R because the 8×64 text-request median was more
than 10% faster with a negative paired interval. No measured shape was more
than 5% slower.

Task-quality deltas versus ordinary OpenQuant INT4 were effectively zero:

| Dataset | Pairs / sentence components | OpenQuant Spearman | Fused Spearman | Fused − OpenQuant, 95% component-bootstrap CI |
| --- | ---: | ---: | ---: | ---: |
| STS-B validation | 1,500 / 1,413 | 0.864209 | 0.864227 | +0.000017 [−0.000011, +0.000058] |
| SICK-R test | 9,927 / 613 | 0.778263 | 0.778265 | +0.000002 [−0.000003, +0.000009] |

The maximum measured pre-LayerNorm absolute difference was below `1.5e-6`;
final normalized sentence vectors had minimum cosine similarity above
`0.9999998` across the tested shapes. The largest final absolute element error
was below `6.2e-5`. These bounds are specific to the tested model and data.

| Runtime variant | Model tensor storage |
| --- | ---: |
| OpenQuant INT4 | 14,311,520 bytes |
| Single-table fused INT4 lookup | 14,311,520 bytes |
| Full fused packed BERT embeddings | 14,311,520 bytes |
| FP16 reference | 45,434,624 bytes |
| FP32 reference | 90,861,056 bytes |

The full fused path adds no model tensor storage. Peak allocated CUDA memory in
the two reports was 336,421,888 and 455,549,952 bytes, respectively, with all
five comparison variants resident together; those figures are combined-process
peaks, not isolated per-model VRAM measurements. The opt-in GPU test also ran 25
repeated calls and verified that live allocated memory returned to its prior
level.

## Decision

This is a reproducible, small Pareto improvement over OpenQuant's current INT4
implementation on the tested MiniLM workloads: same weights, same tensor
storage, task scores within a tight non-inferiority interval, and lower latency.
The SICK-R 8×64 request crossed the 10% exploratory threshold. It does not meet
the 30% ambition, does not beat the faster but larger FP16/FP32 references on
latency, and does not establish novelty. Keep it research-only until it is
tested on more model families and compared with an installable third-party
low-bit embedding runtime.

## Reproduce on Windows CMD

Use fresh output names because the benchmark refuses to overwrite reports.

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -m pytest tests\test_research_fused_bert_embeddings.py -q
cmd /c "set OPENQUANT_RUN_GPU_RESEARCH=1&& .venv\Scripts\python.exe -m pytest tests\test_research_fused_bert_embeddings.py -q"
.venv\Scripts\python.exe research_fused_bert_embedding_benchmark.py --output reports\fused_bert_stsb_reproduction.json --dataset stsb-validation --repeats 40 --text-repeats 25 --quality-batch 32 --quality-draws 1000 --seed 782
.venv\Scripts\python.exe research_fused_bert_embedding_benchmark.py --output reports\fused_bert_sickr_reproduction.json --dataset sickr-test --repeats 40 --text-repeats 25 --quality-batch 64 --quality-draws 1000 --seed 783
.venv\Scripts\python.exe -m pytest -q
```

The recorded JSON reports are [STS-B validation](research_results/fused_bert_embeddings_stsb_validation_seed20261207.json)
and [SICK-R test](research_results/fused_bert_embeddings_sickr_test_seed20261209.json).

## Reviewed staging commands

The original dirty files in this checkout must remain unstaged. To publish only
this research package, use these explicit paths:

```cmd
cd /d C:\Users\ahaya\OpenQuant
git add openquant\research_fused_bert_embeddings.py research_fused_bert_embedding_benchmark.py research_fused_embedding_benchmark.py tests\test_research_fused_bert_embeddings.py tests\triton_fused_bert_embeddings_interpreter_check.py RESEARCH_FUSED_BERT_EMBEDDINGS.md research_results\fused_bert_embeddings_stsb_validation_seed20261207.json research_results\fused_bert_embeddings_sickr_test_seed20261209.json
git diff --cached --check
git commit -m "Add fused packed BERT embedding research"
git push origin development/v0.7
```
