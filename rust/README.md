# OpenQuant native Rust toolchain

`openquant-rs` is the pure-Rust reimplementation of OpenQuant's CPU-side
quantization, SafeTensors, checkpoint, and reporting commands. It builds a
single native binary (`openquant`) and a reusable library (`openquant_rs`).

The Python package remains in the repository for its CUDA/Triton/PyTorch
inference and research paths. Everything that operates on plain CPU tensors or
the SafeTensors checkpoint format is implemented here without Python.

## What moved to Rust

| Capability | Python source | Rust module | Status |
| --- | --- | --- | --- |
| Symmetric per-row INT4/INT8 quantization | `openquant/quantization.py` | `src/quant.rs` | Complete |
| Groupwise INT4 quantization/dequantization | `openquant/groupwise.py` | `src/quant.rs` | Complete |
| SafeTensors reader/writer | `safetensors` dependency | `src/safetensors.rs` | Complete |
| INT4 checkpoint `pack` / `unpack` | `openquant/checkpoint.py` | `src/checkpoint.rs` | Complete |
| Native checkpoint inspection | — | `src/checkpoint.rs` | Complete |
| Portable INT8 `checkpoint-info` | `openquant/checkpoint_info_v07.py` | `src/checkpoint_info.rs` | Complete |
| `inspect-model` / `analyze-model` | `openquant/model_eval.py`, `model_cli.py` | `src/model.rs` | Complete |
| `cpu` benchmark | `openquant/benchmark.py` | `src/report.rs` | Complete |
| `report` | `openquant/report.py` | `src/report.rs` | Complete |
| CLI entrypoints | `openquant/cli.py` (CPU commands) | `src/main.rs` | Complete |
| `gpu`, `tune`, `encode`, inference | `encoder_v07.py`, `inference_v07.py`, `triton_*.py`, `tune_*.py`, `torch_int8.py` | — | Stays Python (CUDA/Triton/PyTorch required) |
| Research experiment scripts | `openquant/research_*.py`, root `research_*.py` | — | Stays Python (experiment harnesses) |

The old `research/rust_groupwise` C-ABI crate is intentionally left untouched so
existing `backend="rust"` callers keep working. Its quantization kernel is
superseded by `src/quant.rs` for native callers.

## Build and test

```powershell
cargo test --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml
```

The binary is written to `rust/target/release/openquant.exe` on Windows and
`rust/target/release/openquant` elsewhere. Cargo tests are fast and cover the
quantization kernels, SafeTensors validation, checkpoint round trips,
keep-raw mixed checkpoints, INT8 manifest validation, model analysis, CPU
reports, and every CLI command.

Python-side compatibility tests live in `tests/test_rust_cli_checkpoint.py`.
They are skipped automatically when the binary has not been built; set
`OPENQUANT_RUST_BIN` to point at a binary outside `rust/target/{debug,release}`.

```powershell
python -m pytest tests/test_rust_cli_checkpoint.py -q
```

## Commands

The binary keeps the existing command names and flags and adds `pack`,
`unpack`, and `inspect` as top-level commands (the Python module exposes
`pack`/`unpack` under `python -m openquant.checkpoint`):

```powershell
# Pack a checkpoint (equivalent to `python -m openquant.checkpoint pack --backend rust`)
rust\target\release\openquant.exe pack `
  --input models\minilm\model.safetensors `
  --output reports\minilm_int4_native.safetensors `
  --group-size 32 --min-elements 4096

# Optional: keep selected eligible matrices raw
rust\target\release\openquant.exe pack `
  --input models\minilm\model.safetensors `
  --output reports\minilm_mixed_native.safetensors `
  --keep-raw pooler.dense.weight

# Restore a packed checkpoint and verify its manifest/archive
rust\target\release\openquant.exe unpack `
  --input reports\minilm_int4_native.safetensors `
  --output reports\minilm_restored_rust.safetensors
rust\target\release\openquant.exe inspect `
  --input reports\minilm_int4_native.safetensors --json

# CPU-only commands migrated from the Python CLI
rust\target\release\openquant.exe cpu --rows 1024 --cols 1024
rust\target\release\openquant.exe report --rows 1024 --cols 1024 --seed 42 `
  --group-size 32 --output reports\openquant_cpu_rust.json
rust\target\release\openquant.exe inspect-model `
  --input models\minilm\model.safetensors --limit 12
rust\target\release\openquant.exe analyze-model `
  --input models\minilm\model.safetensors --max-layers 6 --batch-size 8 `
  --group-size 32 --seed 42 --output reports\real_model_v06_rust.json
rust\target\release\openquant.exe checkpoint-info `
  --input path\to\int8_checkpoint.safetensors --json
```

## Real-checkpoint parity

`rust/tests/python_parity.py` compares both implementations on the real
`sentence-transformers/all-MiniLM-L6-v2` checkpoint (104 tensors,
90,868,376 bytes, group size 32, minimum 4096 elements):

```powershell
.venv\Scripts\python.exe rust\tests\python_parity.py `
  --model models\minilm\model.safetensors
```

Result on 2026-12-16:

- 39 matrices quantized, 104 tensors total.
- All 143 stored archive tensors (`raw`, `data`, `scales`) matched the NumPy
  reference exactly, including dtype and shape.
- 104 restored model tensors matched exactly when Python unpacked the
  Rust-produced checkpoint and when Rust unpacked the NumPy-produced checkpoint.
- Mixed checkpoints with one eligible matrix kept raw matched in both backends.
- Total packed size with manifest: 14,338,502 bytes in Rust versus 14,339,175
  bytes in Python. The 673-byte difference is only JSON header formatting in
  the SafeTensors container; every tensor payload is identical.
- Rust used 16 Rayon threads on this machine.

The raw checkpoint quantization, groupwise scale rule, ties-to-even rounding,
nibble order, padding, and dequantization are byte-exact with the Python
implementation. This does not claim identical byte layout for the JSON header;
only the tensor contents and manifest fields are equivalent.

## Intentional differences and limits

- The manifest written by the native toolchain records
  `"quantization_backend": "rust-native-v1"` (the existing C-ABI backend
  records `"rust-rayon-abi-v1"`; the NumPy backend omits the field). The Python
  loader ignores this optional marker and loads native checkpoints unchanged.
- `cpu`, `report`, and `analyze-model` generate synthetic random values with
  Rust's `ChaCha8Rng`/`rand_distr` instead of NumPy's PCG64 generator. Report
  schemas, deterministic seeding, and metric definitions are preserved, but
  synthetic sample values (and therefore those reports' decimal metrics) are
  not expected to equal NumPy's bit-for-bit.
- The native binary is not yet packaged into the Python wheel. The Python CLI
  and `openquant.checkpoint` entry points continue to work as before.
- GPU kernels, CUDA graph capture, Triton autotuning, and MiniLM sentence
  encoding remain Python because they call PyTorch, Triton, and CUDA.
