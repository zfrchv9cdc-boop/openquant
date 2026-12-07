# Optional Rust INT4 checkpoint packer

## What is implemented

OpenQuant now has an experimental, opt-in Rust backend for the CPU groupwise
INT4 packing step. The existing NumPy backend remains the default. Both write
the existing `openquant-int4-checkpoint-v1` format, and the current checkpoint
loader executes the Rust-produced file without a migration.

The Rust library uses Rayon to process matrix rows in parallel through a small
C ABI. It preserves OpenQuant's scale rule, zero-group behavior, signed nibble
layout, column padding, and round-to-nearest-even rule. The generated model
weights are expected to be byte-identical to the NumPy implementation; this is
checked over all eligible matrices in the actual MiniLM source checkpoint.

## Measured result

Two fresh Windows processes compared the NumPy reference with the optimized
Rust build over all 39 eligible matrices in `sentence-transformers/all-MiniLM-L6-v2`:
22,681,344 weights in total. The files and packed arrays are identified in the
reports under `reports/research_rust_groupwise_minilm_seed20261208.json` and
`reports/research_rust_groupwise_minilm_seed20261209.json`.

In the seed-20261209 run, nine paired whole-model passes gave median CPU
quantization times of 104.8 ms for NumPy and 17.5 ms for Rust, a 5.99x
speedup. The paired bootstrap 95% interval for median speedup was [5.66x,
6.44x]. The seed-20261208 run also favored Rust, at 6.48x across nine paired
passes. Every packed byte and every FP32 scale matched exactly across all 39
matrices. The resulting INT4 data and scale arrays occupied 14,175,840 bytes
in either implementation.

A further nine-pass run (`reports/research_rust_groupwise_minilm_20261212.json`)
measured 114.64 ms for NumPy and 18.76 ms for Rust, a 6.11x speedup with a
paired bootstrap 95% interval of [5.83x, 6.38x]. Exact byte and scale parity
again held for all 39 matrices. This confirms the CPU packing improvement; it
is not an inference-latency result.

A separate end-to-end checkpoint creation was measured once per backend:
0.279 s with NumPy and 0.112 s with Rust (2.49x in this one run). The output
tensor arrays and manifest entries matched; the Rust manifest adds a 48-byte
backend marker. Both files loaded through `load_packed_model`, and their GPU
embeddings exactly matched the existing OpenQuant INT4 checkpoint (maximum
absolute difference 0). The raw comparison is
`reports/rust_checkpoint_compare_20261207/comparison.json`. This single timing
pair is exploratory; the repeated result supports the packing-kernel speedup,
not a 2.49x claim for every conversion or inference workload.

The accelerated path is available as `pack_checkpoint(..., backend="rust")`
and as `python -m openquant.checkpoint pack --backend rust`. Existing callers
remain on NumPy by default, and their result fields and checkpoint content
remain unchanged.

## Scope and prior-art boundary

This result is an implementation and measurement of a faster CPU packing
backend. It is not a new quantization algorithm and does not make INT4 model
inference faster by itself. PyTorch notes that its Python interface calls into
C++/GPU for expensive tensor work, so rewriting the whole runtime in Rust does
not guarantee faster inference ([PyTorch C++ Frontend](https://docs.pytorch.org/cppdocs/frontend.html)).
The existing inference still uses PyTorch and Triton. A complete Rust runtime
would need a separate end-to-end comparison against OpenQuant's cached CUDA
Graph path, including text tokenization and output handling.

The backend remains opt-in because the Rust library must be built for the
machine. It is not included in the existing wheel, and no inference-speed
claim or production readiness claim is made for it.

## Reproduce on Windows CMD

```cmd
cd /d C:\Users\ahaya\OpenQuant
cargo test --manifest-path research\rust_groupwise\Cargo.toml
cargo build --release --manifest-path research\rust_groupwise\Cargo.toml
.venv\Scripts\python.exe -m openquant.checkpoint pack --input models\minilm\model.safetensors --output reports\minilm_rust_int4.safetensors --group-size 32 --min-elements 4096 --backend rust
.venv\Scripts\python.exe research_rust_groupwise.py --output reports\research_rust_groupwise_minilm_new_run.json --group-size 32 --min-elements 4096 --repeats 9 --seed 20261210
.venv\Scripts\python.exe research_rust_checkpoint_compare.py --output-dir reports\rust_checkpoint_compare_new_run --device cuda
.venv\Scripts\python.exe -m pytest tests\test_checkpoint.py tests\test_research_rust_groupwise.py -q
.venv\Scripts\python.exe -m pytest -q
```

The report commands require fresh output paths. The end-to-end checkpoint
equivalence experiment, including a real GPU load check, is run with
`research_rust_checkpoint_compare.py` and writes the input/output checkpoint
artifacts into a new directory without overwriting prior experiment files.
