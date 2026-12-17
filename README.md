# OpenQuant

[![CI](https://github.com/zfrchv9cdc-boop/openquant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zfrchv9cdc-boop/openquant/actions/workflows/ci.yml)

OpenQuant is a Rust-native AI weight quantization and SafeTensors checkpoint toolkit. It provides a reusable library (`openquant`) and a single `openquant` command-line binary for CPU quantization, INT4 checkpoint packing/restoration, checkpoint inspection, portable INT8 manifest verification, model analysis, and reproducible CPU reports.

Every source file on `main` is Rust. The earlier Python implementation and its CUDA/Triton/PyTorch research experiments are preserved on the `development/v0.7` branch.

## Features

- Symmetric per-row INT4 and INT8 quantization with round-to-nearest-even and zero-row handling
- Groupwise INT4 compression with Rayon-parallel row packing
- Native SafeTensors reader/writer with strict header, shape, dtype, and offset validation
- `openquant-int4-checkpoint-v1` pack/unpack, including mixed checkpoints that keep selected matrices raw
- Native INT4 checkpoint inspection and portable INT8 `checkpoint-info` verification
- `inspect-model`, `analyze-model`, `cpu`, and `report` commands
- Compatible with the Python loader: native checkpoints load without conversion

## Install and build

```sh
cargo test --locked
cargo build --release --locked
cargo install --path . --locked
```

The release binary is written to `target/release/openquant` (`target\release\openquant.exe` on Windows).

## Commands

```sh
# Pack a SafeTensors checkpoint into groupwise INT4
openquant pack \
  --input models/minilm/model.safetensors \
  --output reports/minilm_int4.safetensors \
  --group-size 32 --min-elements 4096

# Keep selected eligible matrices raw
openquant pack \
  --input models/minilm/model.safetensors \
  --output reports/minilm_mixed.safetensors \
  --keep-raw pooler.dense.weight

# Inspect a packed checkpoint (text or JSON)
openquant inspect --input reports/minilm_int4.safetensors
openquant inspect --input reports/minilm_int4.safetensors --json

# Restore a packed checkpoint
openquant unpack \
  --input reports/minilm_int4.safetensors \
  --output reports/minilm_restored.safetensors

# Verify a portable INT8 checkpoint manifest and payload hash
openquant checkpoint-info --input path/to/int8_checkpoint.safetensors --json

# Analyze pretrained weights
openquant inspect-model --input models/minilm/model.safetensors --limit 12
openquant analyze-model \
  --input models/minilm/model.safetensors \
  --max-layers 6 --batch-size 8 --group-size 32 --seed 42 \
  --output reports/real_model_rust.json

# CPU benchmark and reproducible report
openquant cpu --rows 1024 --cols 1024
openquant report --rows 1024 --cols 1024 --seed 42 --group-size 32 \
  --output reports/openquant_cpu.json
```

Run `openquant --help` or `openquant <command> --help` for every option.

## Real-checkpoint parity

The native implementation was verified against the Python/NumPy reference on the real `sentence-transformers/all-MiniLM-L6-v2` checkpoint (104 tensors, 90,868,376 bytes, group size 32, minimum 4,096 elements):

- 39 matrices quantized
- All 143 archive tensors (`raw`, `data`, `scales`) matched NumPy exactly, including dtype and shape
- 104 restored tensors matched exactly in both directions: Python loaded the Rust checkpoint and Rust loaded the NumPy checkpoint
- Mixed checkpoints with an eligible matrix kept raw matched in both backends
- Packed size with manifest: 14,338,502 bytes in Rust versus 14,339,175 bytes in Python; the 673-byte difference is JSON header formatting only, every tensor payload is identical

Quantization, groupwise scale rules, ties-to-even rounding, nibble order, padding, and dequantization are byte-exact with the original implementation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/quant.rs` | Symmetric INT4/INT8 and groupwise INT4 kernels |
| `src/safetensors.rs` | SafeTensors parser, validator, and writer |
| `src/checkpoint.rs` | `pack`, `unpack`, and `inspect` for `openquant-int4-checkpoint-v1` |
| `src/checkpoint_info.rs` | Portable INT8 manifest verification (`openquant-torch-int8-v1`) |
| `src/model.rs` | `inspect-model` and `analyze-model` |
| `src/report.rs` | `cpu` benchmark and CPU quantization report |
| `src/main.rs` | `openquant` command-line entry point |
| `tests/` | Contract and CLI integration tests |

## Formats and compatibility

- INT4 checkpoints use `"format": "openquant-int4-checkpoint-v1"` and record `"quantization_backend": "rust-native-v1"` in the manifest. The existing Python loader ignores the optional backend marker and loads native checkpoints unchanged.
- `pack` accepts FP16/FP32 2D floating matrices meeting `--min-elements`; all other tensors are copied raw. `--group-size` must be even and at least 2.
- `cpu`, `report`, and `analyze-model` use Rust's `ChaCha8Rng` / `rand_distr` for synthetic values instead of NumPy's PCG64 generator. Schemas, deterministic seeding, and metric definitions are preserved, but synthetic samples and their decimal metrics are not expected to equal NumPy bit-for-bit.

## Scope

`main` contains the complete Rust CPU and checkpoint toolchain. The GPU/Triton/PyTorch experiments from the earlier Python line of work — CUDA kernel benchmarking, Triton autotuning, CUDA graph capture, MiniLM sentence encoding, and research scripts — remain on the `development/v0.7` branch alongside the original Python package.

## License

MIT. See [LICENSE](LICENSE).
