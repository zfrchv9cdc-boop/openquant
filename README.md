# OpenQuant

Experimental AI weight quantization and GPU benchmarking toolkit.

## Native Rust toolchain

OpenQuant's CPU-side quantization, SafeTensors checkpoint pack/unpack,
checkpoint inspection, model analysis, CPU benchmark, and CPU report commands
are implemented as a pure-Rust binary and library under [`rust/`](rust/README.md):

```powershell
cargo test --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml
rust\target\release\openquant.exe --help
```

The native `openquant` binary implements the CPU and checkpoint CLI commands,
and its packed checkpoints load through the existing Python loader unchanged.
The Python package remains for CUDA/Triton/PyTorch inference, sentence encoding,
autotuning, and research scripts. See [`rust/README.md`](rust/README.md) for the
exact command mapping and real MiniLM parity results (39 quantized matrices,
all 143 archive tensors exact).

## Features
- Symmetric INT8 and packed INT4 quantization
- Groupwise INT4 compression
- Fused Triton INT4 GPU matrix multiplication
- GPU benchmarking and kernel configuration testing

## Requirements
- Python 3.11 or newer
- NumPy
- NVIDIA CUDA GPU and compatible PyTorch/Triton for GPU features

## Commands
- openquant --version
- openquant cpu
- openquant gpu
- openquant tune

## Limitations
This is an experimental prototype, not a complete LLM inference
engine. Numerical quality and performance depend on the workload.
GPU benchmarks exclude initial weight quantization and transfers.


## Sentence encoding (experimental v0.7)

Install the optional inference dependencies and prepare the
compressed MiniLM checkpoint before using this command.

Encode one sentence:

```text
openquant encode --text "Hello world" --output reports/embedding.json
```

Encode a UTF-8 file containing one sentence per line:

```text
openquant encode --input sentences.txt --output reports/batch.json
```

Use `--graphs` to enable CUDA Graphs for repeated input shapes.
One-shot encoding runs eagerly by default to avoid unnecessary
capture overhead. Outputs contain text and embeddings, so handle
the JSON files according to your data privacy requirements.



## Portable INT8 PyTorch checkpoints (experimental)

OpenQuant can convert standard PyTorch `nn.Linear` layers to
symmetric, weight-only INT8 and save the compressed model state
using SafeTensors.

Supported:
- Nested standard linear layers
- Inference on CPU or CUDA
- Per-output-channel INT8 scales
- Preserved biases
- Mixed compressed/uncompressed modules
- Checkpoint SHA-256 integrity validation
- Restoration into a compatible architecture

Important limitations:
- A compatible PyTorch model architecture is required.
- Arbitrary model Python code is not serialized.
- Training and optimizer state are not supported.
- Other layer types are preserved but not automatically quantized.
- Complex parameter sharing between distinct modules is not
  guaranteed to survive conversion.
- The checkpoint checksum detects corruption, not malicious
  replacement of both the file and its manifest.

Create and validate a portable checkpoint locally:

    python demo_checkpoint_roundtrip_v07.py

Run the checkpoint tests:

    python -m pytest -q tests/test_int8_checkpoint_v07.py

The saved checkpoint contains INT8 weights for converted layers
and retains ordinary tensors for unconverted modules.



## Inspect portable INT8 checkpoints

Check a compressed checkpoint without loading a model:

```text
openquant checkpoint-info --input reports/demo_portable_int8.safetensors
```

Machine-readable information:

```text
openquant checkpoint-info --input reports/demo_portable_int8.safetensors --json
```

The inspector verifies the tensor file against the manifest's
SHA-256 checksum and validates basic metadata.

The checksum is not a cryptographic signature.
Only load checkpoints from trusted sources.

## Experimental groupwise INT4 checkpoint packing

The checkpoint packer can use an optional Rust and Rayon implementation for
CPU weight packing. With `backend="auto"`, it selects Rust when the native
library is installed and falls back to the existing NumPy implementation when
it is not. Use `backend="numpy"` to force the reference implementation or
`backend="rust"` to require Rust. The Rust backend preserves the same packed
INT4 tensors; it does not change model inference execution.

The checkpoint command-line tool defaults to `auto`; the Python
`pack_checkpoint` API keeps its `numpy` default for compatibility.

On the local MiniLM checkpoint, seven paired measurements found a 1.85x
median speedup for full checkpoint packing (95% bootstrap interval 1.79x to
2.24x) with byte-identical packed tensor data. This is a conversion-time
result, not an inference-latency claim. The Rust backend is optional because
its wheel includes a platform-specific library.
