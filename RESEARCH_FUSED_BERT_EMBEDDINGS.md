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
adapter is available through an explicit opt-in on the existing loader:
`load_packed_model(archive, fuse_embeddings=True)`. The default loader path and
checkpoint bytes remain unchanged. With the default `trusted_indices=False`,
eager CUDA calls validate index ranges and graph capture falls back to the
ordinary embedding path. The faster graph-replay measurements below use
`trusted_indices=True` only after the benchmark validates its input IDs. The
safe and trusted paths have now been benchmarked separately. Safe mode checks
CUDA indices on eager calls and uses the ordinary embedding module during graph
capture; trusted mode validates tokenizer outputs on CPU before transfer and can
keep the fused path inside graph capture. Their timing results are reported
separately below.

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

## Cross-model replication: MiniLM L3

The research runner `research_fused_bert_cross_model.py` tests a second real
checkpoint, `sentence-transformers/paraphrase-MiniLM-L3-v2`, pinned to model
revision `4ca70771034acceecb2e72475f72050fcdde4ddc`. Its configuration is BERT
with 3 layers, 384 hidden dimensions, absolute positions, and a 512-row
position table. Sentence-Transformers metadata specifies masked mean pooling;
the benchmark evaluates cosine similarity, for which normalizing pooled vectors
does not change pair scores.

This runner constructs the normal OpenQuant groupwise INT4 model in memory,
quantizing 19 linear matrices plus the word and position tables at group size
32. It compares that model to the same weights with fused embeddings, plus
FP16 and FP32 controls. Token-type embeddings, biases, and LayerNorm weights
remain at their original precision, following the current OpenQuant INT4
checkpoint policy. The fused path changes neither the quantized arrays nor
their storage.

Three complete runs passed the predeclared screen: two timing/quality runs on
STS-B validation with different seeds, and one on the separate SICK-R test set.
Each run used 40 interleaved CUDA Graph repetitions and 25 interleaved text
request repetitions per shape. The text request includes tokenization, device
transfer, the encoder, synchronization, and copying output embeddings back to
CPU. Every paired latency confidence interval in these reports favored the
fused path.

| Dataset / numeric seed | CUDA Graph latency reduction at 1×16 / 4×32 / 8×64 | Full text-request latency reduction at 1×16 / 4×32 / 8×64 | Screen |
| --- | ---: | ---: | --- |
| STS-B validation / 20261208 | 16.8% / 7.8% / 5.6% | 16.0% / 10.1% / 8.1% | Pass |
| STS-B validation / 20261209 | 16.9% / 8.0% / 5.8% | 14.4% / 12.4% / 11.5% | Pass |
| SICK-R test / 20261210 | 16.6% / 8.1% / 5.8% | 14.9% / 12.0% / 11.2% | Pass |

“Latency reduction” is calculated from the paired median ratio in each raw
report. The screen requires quality non-inferiority within 0.002 Spearman,
numerical output tolerance, no tested shape more than 5% slower, and at least
one 10% latency win with a paired interval below zero. All three runs met those
conditions.

| Dataset | Pairs / connected components | INT4 Spearman | Fused INT4 Spearman | Fused − INT4, 95% component-bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| STS-B validation | 1,500 / 1,413 | 0.866533 | 0.866531 | −0.0000019; intervals across two seeds: [−0.0000268, +0.0000197] and [−0.0000269, +0.0000190] |
| SICK-R test | 9,927 / 613 | 0.762199 | 0.762201 | +0.0000019 [−0.0000018, +0.0000070] |

The L3 INT4 and fused INT4 tensor storage is 10,933,856 bytes in both cases,
versus 34,787,840 bytes for FP16 and 69,567,488 bytes for FP32. That is about
6.36× smaller than its FP32 tensor storage, but fusion itself saves no more
weight memory. Combined peak allocated VRAM was 282,540,032 bytes in the STS-B
run and 401,668,096 bytes in the SICK-R run, with all four model variants
resident together; these are not per-model memory figures. The task scores
versus FP32 are also included in each report. On SICK-R, for example, the INT4
baseline is about 0.004 Spearman below FP32, while fusion preserves the INT4
score within a few millionths.

The tracked raw data are [STS-B seed 20261208](research_results/fused_bert_embeddings_minilm_l3_stsb_validation_seed20261208.json),
[STS-B seed 20261209](research_results/fused_bert_embeddings_minilm_l3_stsb_validation_seed20261209.json),
and [SICK-R seed 20261210](research_results/fused_bert_embeddings_minilm_l3_sickr_test_seed20261210.json).
These are numeric random seeds, not dates of publication. The reports include
model and dataset revisions, hashes, per-run samples, bootstrap intervals,
storage, and graph replay checks.

The three L3 benchmark runs executed on the RTX 5060 Ti and asserted the fused
stage output, sentence-vector finiteness, and changed-token CUDA Graph replay.
The fused-loader GPU opt-in test passed 3/3 cases, including both graph modes
and invalid-ID handling. The full repository suite on this source revision
reported 426 passed and 11 skipped; the skipped tests retain their existing
opt-in/platform conditions.

## Safe and trusted loader audit: MiniLM L6

Two corrected runs compare `fuse_embeddings=False`, safe fused mode, and
prevalidated trusted mode on the full `sentence-transformers/all-MiniLM-L6-v2`
checkpoint. Each used 40 interleaved graph replays and 25 interleaved end-to-end
text requests at 1×16, 4×32, and 8×64. The request timer includes tokenization,
validation, host-to-device transfer, encoding, synchronization, and copying the
embedding back to CPU. Trusted mode includes CPU range checks in this timer.

The quality run covers the full 1,500-pair STS-B validation split and 1,413
sentence-reuse components. It validates all 94 CPU token batches before any
trusted-mode transfer, then reuses the exact same token batches across the
three model variants. Both fused modes reached Spearman 0.864227 against 0.864209
for OpenQuant INT4; the delta was +0.000017 with component-bootstrap 95% ranges
of [−0.0000143, +0.0000554] and [−0.0000151, +0.0000608] in the two runs. The
maximum embedding difference from OpenQuant was below 6.4×10⁻⁵. All three
variants use 14,311,520 bytes of model tensors. Peak allocation with all three
resident was 197,258,752 bytes, not a per-model VRAM figure.

| Shape | Safe text latency reduction, seeds 952 / 953 | Trusted text latency reduction, seeds 952 / 953 |
| --- | ---: | ---: |
| 1×16 | 3.50% / 2.90%; both paired intervals below zero | 8.41% / 6.46%; both intervals below zero |
| 4×32 | 1.75% / 1.73%; both paired intervals below zero | 4.80% / 7.30%; both intervals below zero |
| 8×64 | 2.15% / 7.04%; both intervals include zero | 7.06% / 9.54%; both intervals below zero |

The paired trusted-mode latency intervals were computed from interleaved
request samples; exact millisecond intervals and all raw timings are in the
[seed 952 report](research_results/fused_loader_modes_minilm_l6_stsb_seed952.json)
and [seed 953 report](research_results/fused_loader_modes_minilm_l6_stsb_seed953.json).
The all-input quality confidence interval crosses zero, so there is no claim of
better semantic quality.

The graph results explain when the fusion helps. Safe mode falls back to the
ordinary embedding path while capturing, and its replay latency was
indistinguishable from OpenQuant in all shapes. Trusted mode kept the fused
kernel in the graph and reduced replay time by about 0.049 ms at 1×16 and
0.034–0.036 ms at 8×64 in both runs; the 4×32 result was favorable in one run
but noisy in the other. A benchmark validation bug was also fixed: safe graph
fallback output is compared with the baseline eager output, rather than its
different-order fused eager result. The strict 1×10⁻⁵ replay gate was retained.

This establishes a repeatable request-latency improvement for this one L6 model
and setup, not a general Rust or quantization speedup. Safe mode is modest and
misses a gain on the largest tested text shape; the trusted path requires the
caller to validate IDs before it is used. The implementation remains opt-in.
The follow-up source passed the full suite (434 passed, 11 skipped) and the
GPU-enabled packed-loader tests (3 passed).

## Decision

This is a reproducible, small Pareto improvement over OpenQuant's current INT4
implementation on two MiniLM BERT checkpoints and two STS datasets: same weights,
same tensor storage, task scores within the predeclared non-inferiority interval,
and lower latency. It does not meet the 30% ambition, does not beat the faster
but larger FP16/FP32 references on latency, and does not establish novelty.
Both checkpoints share the BERT architecture, and no installable third-party
low-bit embedding runtime was available for a fair comparison. Safe and trusted
loader modes are now characterized on MiniLM L6, including their distinct graph
behavior, but both remain opt-in until another architecture family and a direct
third-party comparison are tested.

## Reproduce on Windows CMD

Use fresh output names because the benchmark refuses to overwrite reports.

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -m pytest tests\test_research_fused_bert_embeddings.py -q
cmd /c "set OPENQUANT_RUN_GPU_RESEARCH=1&& .venv\Scripts\python.exe -m pytest tests\test_research_fused_bert_embeddings.py -q"
.venv\Scripts\python.exe research_fused_bert_embedding_benchmark.py --output reports\fused_bert_stsb_reproduction.json --dataset stsb-validation --repeats 40 --text-repeats 25 --quality-batch 32 --quality-draws 1000 --seed 782
.venv\Scripts\python.exe research_fused_bert_embedding_benchmark.py --output reports\fused_bert_sickr_reproduction.json --dataset sickr-test --repeats 40 --text-repeats 25 --quality-batch 64 --quality-draws 1000 --seed 783
.venv\Scripts\python.exe research_fused_loader_modes.py --output reports\fused_loader_modes_seed952.json --repeats 40 --text-repeats 25 --quality-batch 32 --quality-draws 1000 --seed 952
.venv\Scripts\python.exe research_fused_loader_modes.py --output reports\fused_loader_modes_seed953.json --repeats 40 --text-repeats 25 --quality-batch 32 --quality-draws 1000 --seed 953
.venv\Scripts\python.exe -m pytest -q
```

The recorded JSON reports are [STS-B validation](research_results/fused_bert_embeddings_stsb_validation_seed20261207.json)
and [SICK-R test](research_results/fused_bert_embeddings_sickr_test_seed20261209.json).

The cross-model runner uses the pinned L3 model snapshot in the Hugging Face
cache and pinned STS dataset revisions. On a new machine, first cache the model
revision with the command below; then run the benchmark and the full tests.

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id='sentence-transformers/paraphrase-MiniLM-L3-v2', revision='4ca70771034acceecb2e72475f72050fcdde4ddc'))"
.venv\Scripts\python.exe research_fused_bert_cross_model.py --dataset stsb-validation --output reports\l3_stsb_seed08.json --repeats 40 --text-repeats 25 --quality-batch 32 --quality-draws 1000 --seed 20261208
.venv\Scripts\python.exe research_fused_bert_cross_model.py --dataset stsb-validation --output reports\l3_stsb_seed09.json --repeats 40 --text-repeats 25 --quality-batch 32 --quality-draws 1000 --seed 20261209
.venv\Scripts\python.exe research_fused_bert_cross_model.py --dataset sickr-test --output reports\l3_sickr_seed10.json --repeats 40 --text-repeats 25 --quality-batch 64 --quality-draws 1000 --seed 20261210
.venv\Scripts\python.exe -m pytest tests\test_research_fused_bert_cross_model.py tests\test_research_fused_bert_embeddings.py -q
cmd /c "cd /d C:\Users\ahaya\OpenQuant&&set OPENQUANT_RUN_GPU_RESEARCH=1&&.venv\Scripts\python.exe -m pytest tests\test_fused_packed_loader.py -q"
.venv\Scripts\python.exe -m pytest -q
```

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

To stage only the cross-model validation package, use these reviewed paths:

```cmd
cd /d C:\Users\ahaya\OpenQuant
git add openquant\inference_v07.py openquant\research_fused_bert_embeddings.py research_fused_bert_cross_model.py tests\test_fused_packed_loader.py tests\test_research_fused_bert_cross_model.py RESEARCH_FUSED_BERT_EMBEDDINGS.md research_results\fused_bert_embeddings_minilm_l3_stsb_validation_seed20261208.json research_results\fused_bert_embeddings_minilm_l3_stsb_validation_seed20261209.json research_results\fused_bert_embeddings_minilm_l3_sickr_test_seed20261210.json
git diff --cached --check
git commit -m "Add opt-in fused embedding loader path"
git push origin development/v0.7
```
