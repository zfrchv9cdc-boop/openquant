//! Port of `openquant.model_eval` (`inspect-model` and `analyze-model`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{OpenQuantError, Result};
use crate::metrics::{
    generate_activations, matmul_bt, relative_error_pct, round_to, utc_timestamp,
};
use crate::quant::{
    dequantize_groupwise_int4, dequantize_symmetric, quantize_groupwise_int4, quantize_symmetric,
};
use crate::safetensors::{SafeTensors, Tensor};
use crate::util::file_sha256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelLayerSummary {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub parameters: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInspection {
    pub total_tensors: usize,
    pub eligible_matrices: usize,
    pub layers: Vec<ModelLayerSummary>,
}

/// Options for [`analyze_model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzeOptions {
    pub max_layers: usize,
    pub batch_size: usize,
    pub group_size: usize,
    pub seed: u64,
    pub contains: String,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self {
            max_layers: 6,
            batch_size: 8,
            group_size: 32,
            seed: 42,
            contains: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MethodMetrics {
    pub storage_bytes: u64,
    pub compression_ratio: f64,
    pub memory_reduction_pct: f64,
    pub weight_error_pct: f64,
    pub output_error_pct: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyzedLayer {
    pub name: String,
    pub shape: Vec<usize>,
    pub source_dtype: String,
    pub parameters: usize,
    pub methods: BTreeMap<String, MethodMetrics>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisSource {
    pub filename: String,
    pub file_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisEnvironment {
    pub engine: String,
    pub openquant: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisExperiment {
    pub seed: u64,
    pub batch_size: usize,
    pub group_size: usize,
    pub input_distribution: String,
    pub reference: String,
    pub scope: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisReport {
    pub schema_version: u32,
    pub project: String,
    pub version: String,
    pub generated_at_utc: String,
    pub source: AnalysisSource,
    pub environment: AnalysisEnvironment,
    pub experiment: AnalysisExperiment,
    pub total_checkpoint_tensors: usize,
    pub eligible_matrices: usize,
    pub analyzed_matrices: usize,
    pub layers: Vec<AnalyzedLayer>,
}

fn load_safetensors_model(path: &Path) -> Result<SafeTensors> {
    let is_safetensors = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.eq_ignore_ascii_case("safetensors"))
        .unwrap_or(false);
    if !is_safetensors {
        return Err(OpenQuantError::InvalidArgument(
            "Expected a .safetensors checkpoint".to_string(),
        ));
    }
    if !path.is_file() {
        return Err(OpenQuantError::NotFound(format!(
            "Model checkpoint not found: {}",
            path.display()
        )));
    }
    SafeTensors::read_file(path)
}

/// Select 2D nonempty floating-point matrices, excluding embeddings by default.
fn selected_layers<'a>(
    file: &'a SafeTensors,
    contains: &str,
) -> Result<Vec<(&'a str, &'a Tensor, usize)>> {
    let needle = contains.to_lowercase();
    let mut selected = Vec::new();
    for (name, tensor) in &file.tensors {
        if tensor.shape.len() != 2 || !tensor.dtype.is_floating() {
            continue;
        }
        let elements = tensor.element_count()?;
        if elements == 0 {
            continue;
        }
        let lower_name = name.to_lowercase();
        if !needle.is_empty() && !lower_name.contains(&needle) {
            continue;
        }
        if lower_name.contains("embedding") {
            continue;
        }
        selected.push((name.as_str(), tensor, elements));
    }
    selected.sort_by(|left, right| right.2.cmp(&left.2).then_with(|| left.0.cmp(right.0)));
    Ok(selected)
}

/// Inspect eligible matrices in a pretrained SafeTensors checkpoint.
pub fn inspect_model(path: &Path, limit: usize, contains: &str) -> Result<ModelInspection> {
    if limit < 1 {
        return Err(OpenQuantError::InvalidArgument(
            "Limit must be positive".to_string(),
        ));
    }
    let file = load_safetensors_model(path)?;
    let selected = selected_layers(&file, contains)?;
    let layers = selected
        .iter()
        .take(limit)
        .map(|(name, tensor, elements)| ModelLayerSummary {
            name: (*name).to_string(),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype.numpy_name().to_string(),
            parameters: *elements,
        })
        .collect();
    Ok(ModelInspection {
        total_tensors: file.tensors.len(),
        eligible_matrices: selected.len(),
        layers,
    })
}

#[allow(clippy::too_many_arguments)]
fn method_metrics(
    activations: &[f32],
    batch: usize,
    cols: usize,
    rows: usize,
    weights: &[f32],
    reference_output: &[f32],
    restored: &[f32],
    baseline_bytes: usize,
    stored_bytes: usize,
) -> MethodMetrics {
    let output = matmul_bt(activations, batch, cols, restored, rows);
    MethodMetrics {
        storage_bytes: stored_bytes as u64,
        compression_ratio: round_to(baseline_bytes as f64 / stored_bytes as f64, 5),
        memory_reduction_pct: round_to(
            100.0 * (1.0 - stored_bytes as f64 / baseline_bytes as f64),
            5,
        ),
        weight_error_pct: round_to(relative_error_pct(weights, restored), 6),
        output_error_pct: round_to(relative_error_pct(reference_output, &output), 6),
    }
}

/// Compare FP32, symmetric INT8, symmetric INT4, and groupwise INT4 on real
/// checkpoint weights using synthetic standard-normal activations.
pub fn analyze_model(path: &Path, options: &AnalyzeOptions) -> Result<AnalysisReport> {
    if options.max_layers < 1 || options.batch_size < 1 {
        return Err(OpenQuantError::InvalidArgument(
            "Limits and batch size must be positive".to_string(),
        ));
    }
    if options.group_size < 2 || options.group_size % 2 != 0 {
        return Err(OpenQuantError::InvalidArgument(
            "Group size must be even and >= 2".to_string(),
        ));
    }
    let file = load_safetensors_model(path)?;
    let selected = selected_layers(&file, &options.contains)?;
    if selected.is_empty() {
        return Err(OpenQuantError::InvalidArgument(
            "No eligible 2D weight matrices found".to_string(),
        ));
    }

    let mut analyzed = Vec::new();
    for (index, (name, tensor, elements)) in selected.iter().take(options.max_layers).enumerate() {
        let weights = tensor.to_f32()?;
        if weights.iter().any(|value| !value.is_finite()) {
            return Err(OpenQuantError::NonFinite(format!(
                "Non-finite weights in {name}"
            )));
        }
        let rows = tensor.shape[0];
        let cols = tensor.shape[1];
        let activations = generate_activations(
            options.batch_size,
            cols,
            options.seed.wrapping_add(index as u64),
        );
        let reference_output = matmul_bt(&activations, options.batch_size, cols, &weights, rows);
        let baseline_bytes = weights.len() * std::mem::size_of::<f32>();

        let mut methods = BTreeMap::new();
        methods.insert(
            "FP32".to_string(),
            method_metrics(
                &activations,
                options.batch_size,
                cols,
                rows,
                &weights,
                &reference_output,
                &weights,
                baseline_bytes,
                baseline_bytes,
            ),
        );

        for bits in [8u8, 4u8] {
            let quantized = quantize_symmetric(&weights, rows, cols, bits)?;
            let restored = dequantize_symmetric(&quantized)?;
            methods.insert(
                format!("INT{bits}"),
                method_metrics(
                    &activations,
                    options.batch_size,
                    cols,
                    rows,
                    &weights,
                    &reference_output,
                    &restored,
                    baseline_bytes,
                    quantized.stored_bytes(),
                ),
            );
        }

        let quantized = quantize_groupwise_int4(&weights, rows, cols, options.group_size)?;
        let restored = dequantize_groupwise_int4(&quantized)?;
        methods.insert(
            format!("INT4_GROUP_{}", options.group_size),
            method_metrics(
                &activations,
                options.batch_size,
                cols,
                rows,
                &weights,
                &reference_output,
                &restored,
                baseline_bytes,
                quantized.stored_bytes(),
            ),
        );

        analyzed.push(AnalyzedLayer {
            name: (*name).to_string(),
            shape: vec![rows, cols],
            source_dtype: tensor.dtype.numpy_name().to_string(),
            parameters: *elements,
            methods,
        });
    }

    let source_bytes = fs::metadata(path)?.len();
    Ok(AnalysisReport {
        schema_version: 1,
        project: "OpenQuant".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        generated_at_utc: utc_timestamp(),
        source: AnalysisSource {
            filename: path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_string(),
            file_bytes: source_bytes,
            sha256: file_sha256(path)?,
        },
        environment: AnalysisEnvironment {
            engine: "rust".to_string(),
            openquant: env!("CARGO_PKG_VERSION").to_string(),
        },
        experiment: AnalysisExperiment {
            seed: options.seed,
            batch_size: options.batch_size,
            group_size: options.group_size,
            input_distribution: "standard_normal".to_string(),
            reference: "FP32 matrix multiplication".to_string(),
            scope: "Real weights with synthetic activations".to_string(),
        },
        total_checkpoint_tensors: file.tensors.len(),
        eligible_matrices: selected.len(),
        analyzed_matrices: analyzed.len(),
        layers: analyzed,
    })
}

/// Render the layer-by-layer `analyze-model` console output.
pub fn render_analysis_text(report: &AnalysisReport) -> String {
    let mut output = String::new();
    let group_method = format!("INT4_GROUP_{}", report.experiment.group_size);
    for layer in &report.layers {
        output.push_str(&format!("\nLAYER: {}\n", layer.name));
        output.push_str(&format!("SHAPE: {:?}\n", layer.shape));
        let order = ["FP32", "INT8", "INT4", group_method.as_str()];
        for method in order {
            if let Some(metrics) = layer.methods.get(method) {
                output.push_str(&format!(
                    "{method:<16}saved={:>7.2}% weight_error={:>8.3}% output_error={:>8.3}%\n",
                    metrics.memory_reduction_pct,
                    metrics.weight_error_pct,
                    metrics.output_error_pct
                ));
            }
        }
    }
    output
}
