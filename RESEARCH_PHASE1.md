# OpenQuant phase 1: evidence and experimental design

Research snapshot: 2026-11-09. This is an experimental proposal, not a production capability or a novelty claim. The source links are primary papers, project repositories, or vendor documentation; they do not establish results on this machine. The literature search is representative, not proof that every relevant publication has been found.

## Existing architecture and constraints

At Git commit `95d17fa` on `development/v0.7`, `openquant.groupwise` implements symmetric signed INT4 with groupwise FP32 scales and padding; `openquant.inference_v07` loads the existing MiniLM INT4 format into packed linear/embedding modules. Linear dispatch chooses GEMV for small M and a packed path otherwise. The embedding code decodes selected rows. `encoder_v07` supplies fixed-shape CUDA Graphs, caching, and admission controls. INT8 checkpoint code is separate. The stable loader cannot consume the new hypothetical mixed format; changing it or the kernels is outside this experiment. There were pre-existing untracked files, which this package does not alter.

In this environment Python 3.12.10, PyTorch 2.14.1+cu130, Triton 3.8.0, and RTX 5060 Ti SM 12.0 were observed. Existing local `reports/stsb_quality_v07.json` records 1,500 STS-B validation pairs and Spearman 0.86710 FP32 versus 0.86421 INT4. This is a historical report, not a fresh independent reproduction or a speed comparison. Local source and packed checkpoint sizes are 90,868,376 and 14,319,528 bytes respectively; the latter excludes its JSON manifest and is not total VRAM.

## Prior art and implications

For a linear layer `Y=XW^T`, a common symmetric group quantizer uses `s=max(abs(W_g))/(2^(b-1)-1)`, `q=clip(round(W_g/s))`, and `W_hat=s*q`; scales, padding, indices, and codebooks count toward actual storage. For calibration activations X, output perturbation is `X(W-W_hat)^T`; its squared norm uses the Gram/Hessian proxy `X^T X`. This is not an end-to-end task metric.

| Method and primary source | Mechanism, cost, limitation, and implication |
|---|---|
| [GPTQ, 2022](https://arxiv.org/abs/2210.17323) | Approximate second-order curvature and sequential rounding/error compensation minimize a local quadratic proxy. Calibration and Hessian storage/factorization cost time and memory; local loss is not task quality. Implementations already exist; compare rather than rebrand. |
| [AWQ, 2023](https://arxiv.org/abs/2306.00978) | Activation-informed equivalent channel scaling protects salient channels before quantization. Calibration is cheap relative to training, but scaling and quantization choices remain model/workload dependent. Useful baseline, not new. |
| [LLM.int8(), 2022](https://arxiv.org/abs/2208.07339); [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Vector-wise INT8 and a higher-precision outlier feature path; extra extraction/matmul has a cost. The exact outlier mechanism is not an INT4 equivalent-bit comparison. |
| [HQQ](https://github.com/mobiusml/hqq) | Half-quadratic optimization alternates quantizer variables without calibration. Quantization cost and available backends vary by bit width; calibration-free does not mean optimization-free. Strong calibrated and uncalibrated control. |
| [torchao](https://github.com/pytorch/ao), [PyTorch announcement, 2024](https://pytorch.org/blog/pytorch-native-architecture-optimization/) | Framework-integrated quantization, sparsity, and hardware-specific layouts/kernels. Available dtype/kernel/backend support is version and architecture dependent. An autotuned choice itself is established prior art. |
| [llama.cpp/GGUF](https://github.com/ggml-org/llama.cpp) | Multiple packed block formats and optimized inference; metadata, scale overhead, supported architectures, and backend determine actual operating point. GGUF is a container plus tensor types, not one quantizer. |
| [EXL2](https://github.com/turboderp-org/exllamav2#exl2-quantization), 2023 | Measures candidate quantization errors, mixes 2/3/4/5/6/8 bits within layers, and solves allocation under a bitrate. Conversion evaluates matrices repeatedly; model and kernel support are constraints. Adaptive precision and calibration-based selection already exist. |
| [Marlin, 2024](https://github.com/IST-DASLab/marlin) | Offline reshuffling, asynchronous loads, overlapped decode and Tensor Core compute for FP16 x INT4. Tile/shape and GPU architecture matter; use matched layouts and models, not advertised headline speed. |
| [BitBLAS](https://github.com/microsoft/BitBLAS), 2024; [FLUTE, 2024](https://arxiv.org/abs/2407.10960) | Hardware-aware layouts/mixed GEMM and LUT quantized execution respectively. Offline reordering and table/decode overhead can erase theoretical savings. BitBLAS was archived February 2026 and its listed wheels target Linux; Windows/SM120 compatibility needs proof. |
| [AQLM, 2024](https://arxiv.org/abs/2401.06118) | Approximates weight vectors by sums of learned codebook vectors and optimizes transformer blocks. Codes plus codebooks compress at low bits but training/search and lookup cost are substantial. |
| [QuIP, 2023](https://arxiv.org/abs/2307.13304); [QuIP#, 2024](https://arxiv.org/abs/2402.04396) | Orthogonal incoherence transforms improve quadratic rounding; QuIP# adds randomized Hadamard transforms, lattice codebooks and fine-tuning. Transforms and lookup must be paid for in runtime and storage. |
| [SmoothQuant, 2022](https://arxiv.org/abs/2211.10438) | An invertible diagonal rescaling moves activation outlier difficulty into weights for W8A8. It changes both weight and activation quantization and requires calibration; do not compare its storage as weight-only INT4. |
| [SpQR, 2023](https://arxiv.org/abs/2306.03078); [SqueezeLLM, 2023](https://arxiv.org/abs/2306.07629) | Sparse high-precision outliers plus low-bit dense weights. Sparse values and indices, irregular access and correction kernels consume bandwidth; the concept is established. |
| [SVDQuant, 2024](https://arxiv.org/abs/2411.05007); [LoftQ, 2023](https://arxiv.org/abs/2310.08659) | Low-rank terms can absorb quantization error/outliers. A rank-r correction stores `r*(K+N)` values and adds roughly `2*M*r*(K+N)` FLOPs; a separate branch may be bandwidth/launch bound. LoftQ additionally targets LoRA fine-tuning. |
| [OmniQuant, 2023](https://arxiv.org/abs/2308.13137) | Learns clipping and equivalent transformations through block reconstruction; extra calibration and optimization time is the tradeoff. Learning scales/clipping is established. |
| [HAWQ-V3, 2020](https://arxiv.org/abs/2011.10680) | Hessian sensitivity and integer programming select mixed precision under hardware constraints. Constrained precision planning is established, so any contribution needs a new demonstrated benefit. |
| [Recent embedder analysis, 2026](https://arxiv.org/abs/2609.16391) | Examines failure modes of PTQ in embedding models, including sensitivity and ranking-oriented objectives. Semantic-aware calibration is not an original claim; compare on independent retrieval data. |
| [NVIDIA Blackwell GeForce FP4, 2025](https://developer.nvidia.com/blog/nvidia-tensorrt-unlocks-fp4-image-generation-for-nvidia-blackwell-geforce-rtx-50-series-gpus/) | GeForce RTX 50 supports block-scaled FP4 Tensor Core compute. FP4 is not the same as OpenQuant's weight-only integer INT4; actual supported instructions, libraries, and alignment on SM120 need separate measurement. FP8 similarly requires appropriate formats, scales, hardware and kernels. |
| [CUDA Graph constraints](https://docs.nvidia.com/dl-cuda-graph/cuda-graph-basics/constraints.html) | Replay uses fixed captured topology, shapes, and addresses unless explicitly updated. Captured buffers and graph pools add memory. Cached plans must key these properties and invalidate safely. |

For group size 32 and FP32 scale, existing INT4 costs 4 + 32/32 = 5 bits per padded weight before metadata. The corresponding idealized INT3 and INT5 with one FP32 scale are 4 and 6 bits per weight, a 20% reduction or increase relative to this INT4 payload, not 25%; odd dimensions add padding. INT3/5 crossing byte/word boundaries also incur alignment and decode cost. Neither storage arithmetic nor native FP4 proves an SM120 speedup for a new kernel.

## Seven candidates and decision gates

All tracks target the 16 GB device and compact models first. Training very large models or full Hessians may exceed this budget; bounded batches, sampled calibration and measured free VRAM are prerequisites.

| Candidate | Novelty assessment / expected effect | Difficulty and biggest risk | Prerequisite and success gate |
|---|---|---|---|
| A. Semantic plus latency-budgeted mixed precision | Combined task/sensitivity/hardware objective is a research hypothesis; adaptive bits already exist. Could improve real retrieval quality at equal memory and latency. | High; correlated layer errors make independent estimates misleading. | Candidate measurements and executable formats; held-out ranking and STS on multiple seeds/models, equal full storage and execution mode, improve Pareto frontier. |
| B. Task-weighted sparse/low-rank correction | Residual/sparse/low-rank correction is established; selection based on measured semantic benefit per byte and per microsecond is testable. | High; extra reads, launches and index/factor bytes may erase gain. | A and an executable correction path; beat equally sized INT4/INT8 mix on held-out task quality without unacceptable latency. |
| C. Shape-aware compressed execution | Existing Marlin, FLUTE and others already do fusion/reordering; a new kernel is justified only by a measured SM120 gap. | Very high; decode, alignment, compiler and Tensor Core support. | Profiling and roofline; beat current INT4 and relevant external baseline across target shapes including model inference, with correctness and memory checks. |
| D. Profile-driven graph-aware dispatch | Profiling/autotuning already exists; potential contribution is stable joint choice including graph cost and memory. | Medium/high; noisy measurements, stale cache and graph lifetimes. | C or existing kernels, device+version+shape keys, repeated trials; beat fixed dispatch end-to-end within a VRAM budget. |
| E. Retrieval-aware calibration | Task-aware quantization and ranking losses are prior art; this tests transfer to compact embedding workloads. | Medium; leakage/overfitting and teacher-metric bias. | Disjoint calibration and held-out retrieval datasets; improve labeled retrieval at matched cost across seeds. |
| F. Low-data calibration uncertainty | Sampling/uncertainty are established; use uncertainty to decide which layer measurement to acquire next. | Medium/high; bootstrap bias and selection effects. | A and independent validation; achieve equivalent held-out allocation with fewer examples and report uncertainty. |
| G. Shareable multi-profile model | Multiple profiles and runtime switching exist; test whether shared tensors save total resident storage and switch cost. | High; profile compatibility, cache/graph invalidation, duplicate weights. | Stable format and D; measured dual-profile footprint, safe switch latency, correct graph lifecycle. |

Prioritize A, B, and E together: A allocates measured resources, B competes for the same byte and latency budget, and E supplies an objective aligned with embeddings. C/D are necessary execution enablers, but do not independently constitute novel research. F is a useful follow-up if calibration expense becomes a demonstrated bottleneck. The hypothesis is that their joint allocation may outperform appropriate controls; nothing here proves it.

## First experiment and interpretation

`research_minilm_sensitivity.py` uses the real pretrained checkpoint, STS-B train for calibration and validation for holdout, and the actual OpenQuant groupwise INT4 quantizer. Each candidate temporarily replaces exactly one FP32 linear weight with its dequantized INT4 values; it then restores the original. For pair i, calculate absolute change in cosine similarity of normalized mean-pooled embeddings. Rank the four layers by calibration mean drift and compare against the weight-error ranking and a held-out oracle. It reports sampled indices, dataset fingerprints, model hash, absolute and relative errors, individual array bytes, pair-bootstrap interval, and GPU allocation peaks.

The intervention executes dense FP32 matrices, not packed inference. Array bytes omit other tensors, metadata, memory alignment, runtime memory, and any duplicate copies; the experiment cannot show actual memory savings. It does not implement an allocation solver, multiple precision, correction, or a compressed checkpoint. Single-layer effects do not predict joint layer effects reliably. The oracle is descriptive and is not a deployable selection rule. Bootstrap intervals are over sampled pairs and do not account for repeated/related sentences, layer selection or dataset shift. STS Spearman on a small sample is unstable. Task scores are measured for inspection, but are not selection labels in this experiment. Selection must be assessed on unseen datasets, seeds, and models before any claim.

### Observed local run, 2026-11-09

The full suite passed 203 tests with an isolated pytest temporary directory, including seven tests from this package. A previous run reached 100% but failed on pytest temporary-directory cleanup with Windows access denied; it was not counted as a pass. GPU activity from another running application makes this session unsuitable for a performance claim.

On 128 sampled training and 128 separately sampled validation pairs, group size 32 and four layer candidates, the mean held-out absolute pair-score drift was 0.001248 for layer 0 query, 0.004203 for layer 0 intermediate, 0.002324 for layer 5 query, and 0.002859 for layer 5 intermediate. The 95% pair-bootstrap interval for the most sensitive candidate was [0.003601, 0.004862]. Both the calibration task metric and relative weight error ranked layer 0 intermediate highest, as did the held-out oracle. Therefore this limited test does not demonstrate improved selection over weight error. The FP32 reference held-out Spearman was 0.890512. Peak PyTorch allocated/reserved memory in this dense intervention process was 141,520,384 / 174,063,616 bytes, excluding other processes and not representing compressed-model memory. Full data, sample indices, hash and caveats are in the generated `reports/research_minilm_sensitivity_128.json`.

Separately, the existing packed INT4 encoder was freshly compared with FP32 using `benchmark_stsb_v07.py` on its own seed-42 sample of 128 validation pairs: Spearman 0.854674 FP32 and 0.858095 INT4, similarity MAE 0.026661. That sample is not the intervention experiment's seed-43 validation sample; a small positive difference does not establish improved quality. The report is `reports/research_baseline_stsb_128.json`. No performance benchmark with repeated uncertainty estimates or third-party comparison was performed in this phase; the complete requested quality-latency-memory baseline remains outstanding.

## Equal-storage activation-weighted clipping study, 2026-11-20

This experiment is exploratory and is not a new algorithm or a production capability. The existing groupwise INT4 format remains unchanged. For each group, candidate clipping scales are searched over `[1.00, .95, .90, .85, .80, .75]`; the group chooses the scale minimizing squared weight error, either unweighted or weighted by the mean squared input activation per channel. The 1.00 candidate is the existing max-absolute quantizer. Squared activation weighting is a diagonal approximation, omitting cross-channel correlations. Existing research such as [OmniQuant](https://arxiv.org/abs/2308.13137) and [AWQ](https://arxiv.org/abs/2306.00978) already explores learned clipping or activation-aware quantization. No novelty claim is made.

The four tested layers are MiniLM intermediate dense layers 0, 2, 4, 5. Calibration uses 128 sampled STS-B train pairs and nonpadding activations; evaluation filters exact normalized sentence overlaps against the calibration sample. Each method uses 1,474,560 bytes of packed arrays/scales for those layers, and each packed mixed model has 82,898,432 bytes of unique model tensor storage. This is not total VRAM or checkpoint size. The methods execute with the existing packed CUDA kernel. Embeddings and all other model layers remain FP32.

Validation results (score drift is mean absolute difference from FP32 on sentence-pair cosine; lower is closer to the teacher):

| seed / held-out pairs | baseline drift | weight-only clipping drift | activation-weighted drift | baseline STS Spearman | activation-weighted STS Spearman |
|---|---:|---:|---:|---:|---:|
| 81 / 256 | 0.011481 | 0.009940 | 0.007248 | 0.869940 | 0.870137 |
| 82 / 512 | 0.011942 | 0.009803 | 0.007519 | 0.876095 | 0.875650 |
| 83 / 512 | 0.011289 | 0.009447 | 0.007260 | 0.855030 | 0.854443 |

After these exploratory validation runs, the candidate ratios and layers were fixed; seed 81 was evaluated on 1,000 STS-B test pairs after exact-sentence overlap filtering. Baseline, weight-only, and activation-weighted drift were 0.012411, 0.009951, and 0.008228 respectively. Relative to baseline, activation weighting reduced mean teacher score drift by about 33.7%; the paired bootstrap interval for absolute drift reduction was [0.003442, 0.004910]. Labeled Spearman was 0.819327 baseline, 0.818068 weight-only, and 0.815868 activation-weighted. The paired bootstrap interval for activation-minus-baseline Spearman was [-0.006098, -0.000995]. The new code only selected ratios on train and validation, but the test split is no longer untouched. Intervals resample pairs, do not capture dataset or model generalization, and exact text filtering does not remove paraphrases or all data leakage.

**Decision: reject promotion as a task-quality improvement.** Lower teacher drift did not produce better STS-B ranking; the test result instead favors the baseline on labeled Spearman. This is evidence against treating teacher similarity as the sole quality objective. Results do not establish a breakthrough, a Pareto win, or improvement over strong external quantizers. The comparisons use three settings of one method on one model, and the experiment was selected after exploratory validation.

For the test run, calibration took 1.23 seconds; quantization took about 0.010 seconds baseline versus 0.101 seconds activation-weighted (local CPU, one run). Eager GPU medians were 4.865 ms baseline versus 4.963 ms activation-weighted. Timings used a fixed execution order, retained original layers, a shared GPU and one short batch; do not interpret these as a speed improvement or equivalence. Reports are ignored by Git: `reports/research_clipping_ablation_seed81.json`, `...seed82.json`, `...seed83.json`, and `reports/research_clipping_test_seed81_paired.json`. Run the CLI with a new output filename to avoid overwriting previous results.

## Next packages and explicit integration gates

1. Extend `openquant/research_sensitivity.py` and the MiniLM harness to many layers, disjoint seeds and retrieval tasks; collect activation Gram/proxy statistics and confidence intervals. Compare task ranking with weight MSE and activation-weighted MSE, test multiple simultaneous interventions and record failures of additivity. Output a versioned plan, but do not claim executable plans yet.
2. Add an exact or bounded multiple-choice constrained optimizer over measured candidate bytes and latency, with deterministic tie handling, budget infeasibility and dominance tests. Use only formats with real conversion and execution implementations; evaluate uniform, equal-byte and equal-latency controls.
3. Implement separately switchable sparse and low-rank corrections in an experimental module, counting indices, factors, padding and launch cost. Benchmark against equally sized precision promotion; keep only independently verified Pareto improvements.
4. Measure existing FP16, INT8, INT4 fused and decode-every-call paths using CUDA events, warmup, repeated trials and confidence intervals over MiniLM layer shapes and batches. Compare identical eager/eager or graph/graph modes, and report compilation separately. Only then prototype a kernel with a realistic roofline case and correctness tests for odd dimensions.
5. Add profile-based dispatch with hardware/software/cache keys, revalidation, graph ownership and memory budget tests. Compare against the original fixed dispatch and FP16 fallback.
6. Connect successful features into a versioned experimental conversion and inference flow; test old checkpoints/APIs unchanged, correct graph reuse, memory stability and clean packaging. Third-party comparisons require matched model, tokenizer, dataset, bytes, modes and compatible builds.
7. Test more than one real model and task, multiple seeds, held-out quality, peak allocated/reserved VRAM, kernel and end-to-end latency, first-run overhead, throughput, and uncertainty. Promote only on measured Pareto improvement, not a random-matrix microbenchmark. Negative results are results.

## Windows CMD reproduction

Run each block in Windows CMD. `reports/` and `models/` are git-ignored. Use a new, nonexistent pytest basetemp path per run; pytest removes its specified basetemp before use. The model and tokenizer/dataset caches or network access, PyTorch, Triton, transformers, datasets, SciPy and existing checkpoint are required. Set a different output path to retain earlier reports.

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -m pytest -q --basetemp=reports\pytest-research-new-run
```

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe research_minilm_sensitivity.py --pairs 128 --batch 8 --output reports\research_minilm_sensitivity_128.json
```

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -c "from pathlib import Path; import benchmark_stsb_v07 as b; b.OUTPUT=Path('reports/research_baseline_stsb_128_new.json'); b.main()" --limit 128 --batch 8 --max-length 64
```

```cmd
cd /d C:\Users\ahaya\OpenQuant
git status --short
git add -- RESEARCH_PHASE1.md openquant/research_sensitivity.py research_minilm_sensitivity.py tests/test_research_sensitivity.py
git diff --cached --stat
git diff --cached
git commit -m "Add experimental MiniLM layer sensitivity study"
git push origin development/v0.7
```

The last block is for the user to run after review. It stages only these four files and does not include reports, datasets, model files, or pre-existing untracked work. A commit or push has not been performed.
