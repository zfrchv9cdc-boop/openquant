//! Native Rust components for OpenQuant.
//!
//! The crate currently owns the CPU quantization kernels, a SafeTensors
//! reader/writer, and the `openquant-int4-checkpoint-v1` pack/unpack pipeline.
//! It is designed both as a library and as the `openquant` command-line binary.

pub mod checkpoint;
pub mod checkpoint_info;
pub mod error;
mod metrics;
pub mod model;
pub mod quant;
pub mod report;
pub mod safetensors;
pub mod util;

pub use error::{OpenQuantError, Result};
