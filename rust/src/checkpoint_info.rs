//! Port of `openquant.checkpoint_info_v07` for portable INT8 checkpoints.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{OpenQuantError, Result};
use crate::util::{absolute_path, file_sha256};

/// Format identifier for portable Torch INT8 checkpoints.
pub const INT8_CHECKPOINT_FORMAT: &str = "openquant-torch-int8-v1";

/// One compressed linear layer declared in an INT8 manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Int8Layer {
    pub path: String,
    pub out_features: u64,
    pub in_features: u64,
    pub has_bias: bool,
}

/// Verified INT8 checkpoint metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Int8CheckpointInfo {
    pub format: String,
    pub checkpoint: String,
    pub payload_bytes: u64,
    pub manifest_bytes: u64,
    pub sha256: String,
    pub sha256_verified: bool,
    pub tensor_keys_declared: usize,
    pub compressed_module_paths: usize,
    pub unique_compressed_layers: usize,
    pub layers: Vec<Int8Layer>,
    pub metadata_validation: String,
}

fn invalid(message: impl Into<String>) -> OpenQuantError {
    OpenQuantError::InvalidFormat(message.into())
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_manifest(
    metadata: &Value,
    source_name: &str,
    actual_hash: &str,
) -> Result<(usize, usize, Vec<Int8Layer>)> {
    let object = metadata
        .as_object()
        .ok_or_else(|| invalid("Manifest must be a JSON object"))?;

    if object.get("format").and_then(Value::as_str) != Some(INT8_CHECKPOINT_FORMAT) {
        return Err(invalid("Unsupported checkpoint format"));
    }
    if object.get("tensor_file").and_then(Value::as_str) != Some(source_name) {
        return Err(invalid("Checkpoint filename mismatch"));
    }
    let expected_hash = object
        .get("tensor_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("Invalid SHA-256 field"))?;
    if !is_sha256_hex(expected_hash) {
        return Err(invalid("Invalid SHA-256 field"));
    }
    if !expected_hash.eq_ignore_ascii_case(actual_hash) {
        return Err(invalid("SHA-256 mismatch: checkpoint bytes were modified"));
    }

    let keys = object
        .get("tensor_keys")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("Invalid checkpoint tensor key list"))?;
    if keys.is_empty() {
        return Err(invalid("Invalid checkpoint tensor key list"));
    }
    let mut unique_keys = HashSet::with_capacity(keys.len());
    for key in keys {
        let key = key
            .as_str()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| invalid("Invalid checkpoint tensor key list"))?;
        if !unique_keys.insert(key) {
            return Err(invalid("Invalid checkpoint tensor key list"));
        }
    }

    let raw_layers = object
        .get("layers")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("No compressed layers in manifest"))?;
    if raw_layers.is_empty() {
        return Err(invalid("No compressed layers in manifest"));
    }
    let mut paths: HashSet<&str> = HashSet::with_capacity(raw_layers.len());
    let mut layers = Vec::with_capacity(raw_layers.len());
    for entry in raw_layers {
        let layer = entry
            .as_object()
            .ok_or_else(|| invalid("Invalid layer entry"))?;
        let path = layer
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("Invalid layer path"))?;
        if !paths.insert(path) {
            return Err(invalid("Duplicate layer path"));
        }
        let out_features = layer.get("out_features").and_then(Value::as_u64);
        let in_features = layer.get("in_features").and_then(Value::as_u64);
        let has_bias = layer.get("has_bias").and_then(Value::as_bool);
        let (out_features, in_features, has_bias) = match (out_features, in_features, has_bias) {
            (Some(rows), Some(cols), Some(bias)) if rows >= 1 && cols >= 1 => (rows, cols, bias),
            _ => {
                return Err(invalid(format!("Invalid layer dimensions or bias: {path}")));
            }
        };
        layers.push(Int8Layer {
            path: path.to_string(),
            out_features,
            in_features,
            has_bias,
        });
    }

    let unique_count = object
        .get("unique_compressed_layers")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("Invalid unique layer count"))?;
    if unique_count < 1 || unique_count > layers.len() as u64 {
        return Err(invalid("Invalid unique layer count"));
    }
    let compressed_paths = object
        .get("compressed_paths")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("Compressed path count mismatch"))?;
    if compressed_paths != layers.len() as u64 {
        return Err(invalid("Compressed path count mismatch"));
    }

    Ok((keys.len(), unique_count as usize, layers))
}

/// Inspect and verify a portable INT8 checkpoint without loading model code.
pub fn inspect_int8_checkpoint(source: &Path) -> Result<Int8CheckpointInfo> {
    let source = absolute_path(source)?;
    if source.extension().and_then(|value| value.to_str()) != Some("safetensors") {
        return Err(OpenQuantError::InvalidArgument(
            "Expected a .safetensors checkpoint".to_string(),
        ));
    }
    if !source.is_file() {
        return Err(OpenQuantError::NotFound(format!(
            "Checkpoint not found: {}",
            source.display()
        )));
    }
    let manifest_path = source.with_extension("json");
    if !manifest_path.is_file() {
        return Err(OpenQuantError::NotFound(format!(
            "Checkpoint manifest not found: {}",
            manifest_path.display()
        )));
    }
    let manifest_bytes = fs::read(&manifest_path)?;
    let manifest_slice = manifest_bytes
        .strip_prefix(&[0xEF, 0xBB, 0xBF])
        .unwrap_or(&manifest_bytes);
    let metadata: Value = serde_json::from_slice(manifest_slice)
        .map_err(|error| invalid(format!("Invalid checkpoint manifest JSON: {error}")))?;
    let source_name = source
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    let actual_hash = file_sha256(&source)?;
    let (tensor_keys_declared, unique_compressed_layers, layers) =
        validate_manifest(&metadata, source_name, &actual_hash)?;

    Ok(Int8CheckpointInfo {
        format: INT8_CHECKPOINT_FORMAT.to_string(),
        checkpoint: source.to_string_lossy().into_owned(),
        payload_bytes: fs::metadata(&source)?.len(),
        manifest_bytes: manifest_bytes.len() as u64,
        sha256: actual_hash,
        sha256_verified: true,
        tensor_keys_declared,
        compressed_module_paths: layers.len(),
        unique_compressed_layers,
        layers,
        metadata_validation: "PASS".to_string(),
    })
}

/// Human-readable output matching `openquant checkpoint-info`.
pub fn render_text(info: &Int8CheckpointInfo) -> String {
    let mut output = String::new();
    output.push_str("OPENQUANT INT8 CHECKPOINT\n");
    output.push_str("------------------------------------------------\n");
    output.push_str(&format!("File: {}\n", info.checkpoint));
    output.push_str(&format!("Payload: {} bytes\n", info.payload_bytes));
    output.push_str(&format!(
        "Declared tensors: {}\n",
        info.tensor_keys_declared
    ));
    output.push_str(&format!(
        "Unique compressed layers: {}\n",
        info.unique_compressed_layers
    ));
    output.push_str(&format!(
        "Compressed module paths: {}\n",
        info.compressed_module_paths
    ));
    output.push_str("SHA-256: PASS\n");
    output.push_str("Manifest structure: PASS\n");
    for layer in &info.layers {
        let label = if layer.path.is_empty() {
            "<root>"
        } else {
            layer.path.as_str()
        };
        output.push_str(&format!(
            "  {label}: {} -> {}\n",
            layer.in_features, layer.out_features
        ));
    }
    output
}
