# Task-trained low-rank sentence-embedding adapter

## Prior-art boundary

Low-rank adaptation is established work. LQ-LoRA combines a low-rank term with
a quantized matrix decomposition, and Matryoshka-Adaptor trains embedding
models for useful lower-dimensional representations. Sentence Transformers
also documents post-training scalar and binary embedding quantization. This
experiment does not claim those ideas as original, nor claim the particular
post-embedding adapter is novel.

References:

- [LQ-LoRA, ICLR 2024](https://openreview.net/pdf?id=xw29VvOMmU)
- [Matryoshka-Adaptor, 2024](https://arxiv.org/abs/2407.20243)
- [Sentence Transformers inference efficiency and embedding compression](https://www.sbert.net/docs/sentence_transformer/usage/efficiency.html)

## Experiment

For normalized quantized sentence vector `x`, the experiment learns a rank-8
map `normalize(x + (x @ R.T) @ L.T)`. The train objective combines normalized
STS-B train labels, a small FP32-teacher score term, and a correction-size
penalty. Exact normalized sentence overlap is removed from STS-B validation
and SICK-R test before evaluation. The adapter is saved separately as
SafeTensors; this is not a converter checkpoint or an inference API.

The script measures actual additional factor storage, complete encoder plus
adapter eager latency, and CUDA Graph latency. The deployment benchmark guard
refuses to run while known games are active, GPU utilization exceeds 20%, or
free VRAM is below the configured limit.

## Result: do not deploy this configuration

Seed 223, rank 8, 400 optimization steps produced a bad task correction:

| Evaluation | FP32 Spearman | OpenQuant Spearman | Adapter Spearman | Adapter minus OpenQuant 95% component interval |
| --- | ---: | ---: | ---: | ---: |
| STS-B validation (1,248 pairs) | 0.8592 | 0.8555 | 0.6016 | [-0.2882, -0.2211] |
| SICK-R test (9,922 pairs) | 0.7758 | 0.7783 | 0.5558 | [-0.2480, -0.1933] |

The pointwise score MAE decreased on STS-B but the rank correlations collapsed;
on SICK-R, both MAE and rank quality became worse. The saved factors have large
Frobenius norms (left 16.96, right 15.87), consistent with the learned map
distorting the embedding geometry. The extra factor storage is only 12,288
bytes, but it does not compensate for the quality loss.

CUDA Graph latency increased from 0.589 to 0.598 ms at 1x16, 0.668 to 0.678 ms
at 4x32, and 1.180 to 1.192 ms at 8x64. This is a small but consistent added
cost, with no quality justification. Do not integrate this adapter into
OpenQuant inference.

This is one model, rank, seed, and training objective. The result rejects this
configuration; it does not establish that every task-aware embedding
correction is ineffective. The SICK-R test has now been used for exploratory
analysis and must not be described as an untouched final test for later tuned
variants.

## Reproduction

CPU helper tests:

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe -m pytest -q tests\test_research_task_embedding_adapter.py
```

The original GPU run used:

```cmd
cd /d C:\Users\ahaya\OpenQuant
.venv\Scripts\python.exe research_task_embedding_adapter.py --output reports\research_task_embedding_adapter_seed223.json --rank 8 --steps 400 --batch-size 512 --learning-rate 0.01 --teacher-weight 0.05 --correction-weight 0.01 --seed 223 --draws 2000 --repeats 40 --min-free-mb 2048
```

Raw metrics, timing samples, dataset fingerprints, indices, hashes, and the
adapter factors are in `reports/research_task_embedding_adapter_seed223.json`
and `reports/research_task_embedding_adapter_seed223.safetensors`.
