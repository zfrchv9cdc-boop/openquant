//! Native port of `openquant.checkpoint` (the `openquant-int4-checkpoint-v1`
//! pack/unpack format).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{OpenQuantError, Result};
use crate::quant::{dequantize_groupwise_int4, layout, quantize_groupwise_int4, Groupwise4};
use crate::safetensors::{Dtype, SafeTensors, Tensor};
use crate::util::{absolute_path, file_sha256};

/// Format identifier written into every `openquant-int4-checkpoint-v1` manifest.
pub const INT4_CHECKPOINT_FORMAT: &str = "openquant-int4-checkpoint-v1";
/// Manifest marker emitted by this pure-Rust checkpoint implementation.
pub const NATIVE_BACKEND_MARKER: &str = "rust-native-v1";

/// Options for [`pack_checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackOptions {
    pub group_size: usize,
    pub min_elements: usize,
    /// Eligible matrices to preserve without quantization.
    pub keep_raw_names: Vec<String>,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            group_size: 32,
            min_elements: 4096,
            keep_raw_names: Vec::new(),
        }
    }
}

/// Summary returned by [`pack_checkpoint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackStats {
    pub quantized_tensors: usize,
    pub total_tensors: usize,
    pub original_bytes: u64,
    pub packed_bytes_with_manifest: u64,
    pub reduction_pct: f64,
    pub packed_file: String,
    pub quantization_backend: String,
    pub rust_rayon_threads: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserved_raw_weight_count: Option<usize>,
}

/// Summary returned by [`unpack_checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnpackStats {
    pub restored_tensors: usize,
    pub restored_file: String,
}

/// Verified manifest summary returned by [`inspect_checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointInspection {
    pub format: String,
    pub source_filename: String,
    pub source_sha256: String,
    pub source_bytes: u64,
    pub quantized_count: usize,
    pub total_tensors: usize,
    pub archive_tensors: usize,
    pub archive_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization_backend: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub preserved_raw_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestEntry {
    name: String,
    key: String,
    dtype: String,
    mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    shape: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    group_size: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Manifest {
    format: String,
    source_filename: String,
    source_sha256: String,
    source_bytes: u64,
    quantized_count: usize,
    total_tensors: usize,
    entries: Vec<ManifestEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quantization_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preserved_raw_names: Option<Vec<String>>,
}

fn validate_safetensors_suffix(path: &Path, label: &str) -> Result<()> {
    if path.extension().and_then(|value| value.to_str()) != Some("safetensors") {
        return Err(OpenQuantError::InvalidArgument(format!(
            "{label} must be a .safetensors file"
        )));
    }
    Ok(())
}

fn manifest_path_for(checkpoint_path: &Path) -> PathBuf {
    checkpoint_path.with_extension("json")
}

fn tensor_element_count(tensor: &Tensor) -> Result<usize> {
    tensor.element_count()
}

fn is_eligible_matrix(tensor: &Tensor, min_elements: usize) -> Result<bool> {
    if tensor.shape.len() != 2 || !matches!(tensor.dtype, Dtype::F16 | Dtype::F32) {
        return Ok(false);
    }
    Ok(tensor_element_count(tensor)? >= min_elements)
}

fn read_manifest(path: &Path) -> Result<Manifest> {
    let bytes = fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|error| {
        OpenQuantError::InvalidFormat(format!("Invalid OpenQuant checkpoint manifest: {error}"))
    })
}

fn encode_f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Pack an eligible SafeTensors checkpoint into OpenQuant's groupwise INT4 format.
///
/// The output archive and JSON manifest are compatible with the Python loader.
/// The manifest records `quantization_backend = "rust-native-v1"`.
pub fn pack_checkpoint(source: &Path, output: &Path, options: &PackOptions) -> Result<PackStats> {
    let source = absolute_path(source)?;
    let output = absolute_path(output)?;
    let manifest_path = manifest_path_for(&output);

    validate_safetensors_suffix(&source, "Input")?;
    validate_safetensors_suffix(&output, "Output")?;
    if !source.is_file() {
        return Err(OpenQuantError::NotFound(format!(
            "Source checkpoint not found: {}",
            source.display()
        )));
    }
    if source == output || output.exists() || manifest_path.exists() {
        return Err(OpenQuantError::AlreadyExists(
            "Choose a new, unused output filename".to_string(),
        ));
    }
    if options.group_size < 2 || options.group_size % 2 != 0 || options.min_elements < 1 {
        return Err(OpenQuantError::InvalidArgument(
            "Group size must be even >= 2; min_elements >= 1".to_string(),
        ));
    }

    let keep_raw_set: BTreeSet<String> = options.keep_raw_names.iter().cloned().collect();
    if keep_raw_set.len() != options.keep_raw_names.len() {
        return Err(OpenQuantError::InvalidArgument(
            "keep_raw_names must not contain duplicates".to_string(),
        ));
    }
    if keep_raw_set.iter().any(|name| name.is_empty()) {
        return Err(OpenQuantError::InvalidArgument(
            "keep_raw_names must contain nonempty strings".to_string(),
        ));
    }

    let archive = SafeTensors::read_file(&source)?;
    let source_bytes = fs::metadata(&source)?.len();
    let source_sha256 = file_sha256(&source)?;

    let all_names: BTreeSet<&str> = archive.tensors.keys().map(String::as_str).collect();
    let unknown_raw: Vec<&str> = keep_raw_set
        .iter()
        .map(String::as_str)
        .filter(|name| !all_names.contains(name))
        .collect();
    if !unknown_raw.is_empty() {
        return Err(OpenQuantError::InvalidArgument(format!(
            "keep_raw_names contains unknown tensors: {}",
            unknown_raw.join(", ")
        )));
    }

    let mut eligible_names: BTreeSet<String> = BTreeSet::new();
    for (name, tensor) in &archive.tensors {
        if is_eligible_matrix(tensor, options.min_elements)? {
            eligible_names.insert(name.clone());
        }
    }
    let noneligible_raw: Vec<&str> = keep_raw_set
        .iter()
        .map(String::as_str)
        .filter(|name| !eligible_names.contains(*name))
        .collect();
    if !noneligible_raw.is_empty() {
        return Err(OpenQuantError::InvalidArgument(format!(
            "only quantizable matrices can be kept raw: {}",
            noneligible_raw.join(", ")
        )));
    }

    let mut encoded = SafeTensors::new();
    let mut entries = Vec::with_capacity(archive.tensors.len());
    let mut quantized_count = 0usize;
    let mut preserved_raw = 0usize;

    for (index, (name, tensor)) in archive.tensors.iter().enumerate() {
        let key = format!("tensor_{index:05}");
        let eligible = eligible_names.contains(name);
        let mut entry = ManifestEntry {
            name: name.clone(),
            key: key.clone(),
            dtype: tensor.dtype.numpy_name().to_string(),
            mode: "raw".to_string(),
            shape: None,
            group_size: None,
        };

        if eligible && !keep_raw_set.contains(name) {
            let rows = tensor.shape[0];
            let cols = tensor.shape[1];
            let layout_info = layout(rows, cols, options.group_size)?;
            let weights = tensor.to_f32()?;
            let quantized = quantize_groupwise_int4(&weights, rows, cols, options.group_size)?;
            encoded.insert(
                format!("{key}.data"),
                Tensor::new(Dtype::U8, vec![quantized.data.len()], quantized.data)?,
            )?;
            let scales = Tensor::new(
                Dtype::F32,
                vec![rows, layout_info.groups_per_row],
                encode_f32_bytes(&quantized.scales),
            )?;
            encoded.insert(format!("{key}.scales"), scales)?;
            entry.mode = "int4_groupwise".to_string();
            entry.shape = Some(vec![rows, cols]);
            entry.group_size = Some(options.group_size);
            quantized_count += 1;
        } else {
            encoded.insert(format!("{key}.raw"), tensor.clone())?;
            if eligible {
                preserved_raw += 1;
            }
        }
        entries.push(entry);
    }

    let manifest = Manifest {
        format: INT4_CHECKPOINT_FORMAT.to_string(),
        source_filename: source
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_string(),
        source_sha256,
        source_bytes,
        quantized_count,
        total_tensors: entries.len(),
        entries,
        quantization_backend: Some(NATIVE_BACKEND_MARKER.to_string()),
        preserved_raw_names: if keep_raw_set.is_empty() {
            None
        } else {
            Some(keep_raw_set.into_iter().collect())
        },
    };

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    encoded.write_file(&output)?;
    let manifest_json = serde_json::to_string_pretty(&manifest)? + "\n";
    fs::write(&manifest_path, manifest_json)?;

    let packed_bytes = fs::metadata(&output)?.len() + fs::metadata(&manifest_path)?.len();
    let reduction_pct =
        (100.0 * (1.0 - packed_bytes as f64 / source_bytes as f64) * 1000.0).round() / 1000.0;

    Ok(PackStats {
        quantized_tensors: quantized_count,
        total_tensors: manifest.total_tensors,
        original_bytes: source_bytes,
        packed_bytes_with_manifest: packed_bytes,
        reduction_pct,
        packed_file: output.to_string_lossy().into_owned(),
        quantization_backend: "rust".to_string(),
        rust_rayon_threads: rayon::current_num_threads(),
        preserved_raw_weight_count: if keep_raw_set_empty(&options.keep_raw_names) {
            None
        } else {
            Some(preserved_raw)
        },
    })
}

fn keep_raw_set_empty(names: &[String]) -> bool {
    names.is_empty()
}

/// Restore a packed OpenQuant INT4 checkpoint to a SafeTensors file.
pub fn unpack_checkpoint(source: &Path, output: &Path) -> Result<UnpackStats> {
    let source = absolute_path(source)?;
    let output = absolute_path(output)?;
    let manifest_path = manifest_path_for(&source);

    if output.extension().and_then(|value| value.to_str()) != Some("safetensors")
        || source == output
        || output.exists()
    {
        return Err(OpenQuantError::InvalidArgument(
            "Choose a new .safetensors output filename".to_string(),
        ));
    }

    let manifest = read_manifest(&manifest_path)?;
    if manifest.format != INT4_CHECKPOINT_FORMAT {
        return Err(OpenQuantError::InvalidArgument(
            "Unrecognized OpenQuant checkpoint format".to_string(),
        ));
    }
    let archive = SafeTensors::read_file(&source)?;
    let mut restored = SafeTensors::new();

    for entry in &manifest.entries {
        let tensor = match entry.mode.as_str() {
            "raw" => archive
                .tensor(&format!("{}.raw", entry.key))
                .cloned()
                .ok_or_else(|| {
                    OpenQuantError::InvalidFormat(format!(
                        "Checkpoint tensor '{}.raw' is missing",
                        entry.key
                    ))
                })?,
            "int4_groupwise" => {
                let data_tensor =
                    archive
                        .tensor(&format!("{}.data", entry.key))
                        .ok_or_else(|| {
                            OpenQuantError::InvalidFormat(format!(
                                "Checkpoint tensor '{}.data' is missing",
                                entry.key
                            ))
                        })?;
                let scales_tensor = archive
                    .tensor(&format!("{}.scales", entry.key))
                    .ok_or_else(|| {
                        OpenQuantError::InvalidFormat(format!(
                            "Checkpoint tensor '{}.scales' is missing",
                            entry.key
                        ))
                    })?;
                if data_tensor.dtype != Dtype::U8 {
                    return Err(OpenQuantError::InvalidFormat(format!(
                        "Checkpoint tensor '{}.data' must be U8",
                        entry.key
                    )));
                }
                if scales_tensor.dtype != Dtype::F32 {
                    return Err(OpenQuantError::InvalidFormat(format!(
                        "Checkpoint tensor '{}.scales' must be F32",
                        entry.key
                    )));
                }
                let shape = entry.shape.clone().ok_or_else(|| {
                    OpenQuantError::InvalidFormat(format!(
                        "INT4 entry '{}' is missing its shape",
                        entry.name
                    ))
                })?;
                if shape.len() != 2 {
                    return Err(OpenQuantError::InvalidFormat(format!(
                        "INT4 entry '{}' must have a 2D shape",
                        entry.name
                    )));
                }
                let group_size = entry.group_size.ok_or_else(|| {
                    OpenQuantError::InvalidFormat(format!(
                        "INT4 entry '{}' is missing its group_size",
                        entry.name
                    ))
                })?;
                let weights = Groupwise4 {
                    data: data_tensor.data.clone(),
                    scales: scales_tensor.to_f32()?,
                    shape: (shape[0], shape[1]),
                    group_size,
                };
                let restored_values = dequantize_groupwise_int4(&weights)?;
                let output_dtype = match entry.dtype.as_str() {
                    "float32" => Dtype::F32,
                    "float16" => Dtype::F16,
                    other => {
                        return Err(OpenQuantError::InvalidFormat(format!(
                            "Unsupported INT4 checkpoint dtype '{other}' for '{}'",
                            entry.name
                        )));
                    }
                };
                Tensor::from_f32(output_dtype, shape, &restored_values)?
            }
            other => {
                return Err(OpenQuantError::InvalidFormat(format!(
                    "Unknown encoding mode '{other}' for '{}'",
                    entry.name
                )));
            }
        };
        restored.insert(entry.name.clone(), tensor)?;
    }

    restored.write_file(&output)?;
    Ok(UnpackStats {
        restored_tensors: restored.tensors.len(),
        restored_file: output.to_string_lossy().into_owned(),
    })
}

/// Inspect and structurally validate a packed INT4 checkpoint.
pub fn inspect_checkpoint(source: &Path) -> Result<CheckpointInspection> {
    let source = absolute_path(source)?;
    validate_safetensors_suffix(&source, "Checkpoint")?;
    if !source.is_file() {
        return Err(OpenQuantError::NotFound(format!(
            "Checkpoint not found: {}",
            source.display()
        )));
    }
    let manifest_path = manifest_path_for(&source);
    if !manifest_path.is_file() {
        return Err(OpenQuantError::NotFound(format!(
            "Checkpoint manifest not found: {}",
            manifest_path.display()
        )));
    }
    let manifest = read_manifest(&manifest_path)?;
    if manifest.format != INT4_CHECKPOINT_FORMAT {
        return Err(OpenQuantError::InvalidFormat(
            "Unrecognized OpenQuant checkpoint format".to_string(),
        ));
    }
    if manifest.total_tensors != manifest.entries.len() {
        return Err(OpenQuantError::InvalidFormat(format!(
            "Manifest total_tensors is {} but entries has {} items",
            manifest.total_tensors,
            manifest.entries.len()
        )));
    }
    let archive = SafeTensors::read_file(&source)?;
    let mut quantized = 0usize;
    for entry in &manifest.entries {
        match entry.mode.as_str() {
            "raw" => {
                if archive.tensor(&format!("{}.raw", entry.key)).is_none() {
                    return Err(OpenQuantError::InvalidFormat(format!(
                        "Raw tensor '{}.raw' is missing for '{}'",
                        entry.key, entry.name
                    )));
                }
            }
            "int4_groupwise" => {
                if archive.tensor(&format!("{}.data", entry.key)).is_none()
                    || archive.tensor(&format!("{}.scales", entry.key)).is_none()
                {
                    return Err(OpenQuantError::InvalidFormat(format!(
                        "INT4 tensors for '{}' are incomplete",
                        entry.name
                    )));
                }
                quantized += 1;
            }
            other => {
                return Err(OpenQuantError::InvalidFormat(format!(
                    "Unknown encoding mode '{other}' for '{}'",
                    entry.name
                )));
            }
        }
    }
    if quantized != manifest.quantized_count {
        return Err(OpenQuantError::InvalidFormat(format!(
            "Manifest quantized_count is {} but found {quantized} INT4 entries",
            manifest.quantized_count
        )));
    }
    Ok(CheckpointInspection {
        format: manifest.format,
        source_filename: manifest.source_filename,
        source_sha256: manifest.source_sha256,
        source_bytes: manifest.source_bytes,
        quantized_count: manifest.quantized_count,
        total_tensors: manifest.total_tensors,
        archive_tensors: archive.tensors.len(),
        archive_bytes: fs::metadata(&source)?.len(),
        quantization_backend: manifest.quantization_backend,
        preserved_raw_names: manifest.preserved_raw_names.unwrap_or_default(),
    })
}
