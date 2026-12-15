//! Port of `openquant.report` and `openquant.benchmark` CPU commands.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{OpenQuantError, Result};
use crate::metrics::{
    comma_separated, generate_weights, relative_error_pct, round_to, utc_timestamp,
};
use crate::quant::{
    dequantize_groupwise_int4, dequantize_symmetric, quantize_groupwise_int4, quantize_symmetric,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormatMetrics {
    pub storage_bytes: u64,
    pub compression_ratio: f64,
    pub memory_reduction_pct: f64,
    pub relative_weight_error_pct: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSpec {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub distribution: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuReport {
    pub schema_version: u32,
    pub project: String,
    pub version: String,
    pub generated_at_utc: String,
    pub device: String,
    pub engine: String,
    pub openquant_rs: String,
    pub seed: u64,
    pub weights: WeightSpec,
    pub formats: BTreeMap<String, FormatMetrics>,
}

fn format_metrics(
    weights: &[f32],
    restored: &[f32],
    stored_bytes: usize,
    baseline_bytes: usize,
) -> FormatMetrics {
    FormatMetrics {
        storage_bytes: stored_bytes as u64,
        compression_ratio: round_to(baseline_bytes as f64 / stored_bytes as f64, 4),
        memory_reduction_pct: round_to(
            100.0 * (1.0 - stored_bytes as f64 / baseline_bytes as f64),
            4,
        ),
        relative_weight_error_pct: round_to(relative_error_pct(weights, restored), 6),
    }
}

fn validate_report_args(rows: usize, cols: usize, group_size: usize) -> Result<()> {
    if rows < 1 || cols < 1 {
        return Err(OpenQuantError::InvalidArgument(
            "Dimensions must be positive".to_string(),
        ));
    }
    if group_size < 2 || group_size % 2 != 0 {
        return Err(OpenQuantError::InvalidArgument(
            "Group size must be even and >= 2".to_string(),
        ));
    }
    Ok(())
}

/// Build a reproducible CPU quantization report with synthetic normal weights.
pub fn make_cpu_report(
    rows: usize,
    cols: usize,
    seed: u64,
    group_size: usize,
) -> Result<CpuReport> {
    validate_report_args(rows, cols, group_size)?;
    let weights = generate_weights(rows, cols, seed);
    let baseline_bytes = weights.len() * std::mem::size_of::<f32>();
    let mut formats = BTreeMap::new();

    formats.insert(
        "FP32".to_string(),
        format_metrics(&weights, &weights, baseline_bytes, baseline_bytes),
    );

    for bits in [8u8, 4u8] {
        let quantized = quantize_symmetric(&weights, rows, cols, bits)?;
        let restored = dequantize_symmetric(&quantized)?;
        formats.insert(
            format!("INT{bits}"),
            format_metrics(
                &weights,
                &restored,
                quantized.stored_bytes(),
                baseline_bytes,
            ),
        );
    }

    let quantized = quantize_groupwise_int4(&weights, rows, cols, group_size)?;
    let restored = dequantize_groupwise_int4(&quantized)?;
    formats.insert(
        format!("INT4_GROUP_{group_size}"),
        format_metrics(
            &weights,
            &restored,
            quantized.stored_bytes(),
            baseline_bytes,
        ),
    );

    Ok(CpuReport {
        schema_version: 1,
        project: "OpenQuant".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        generated_at_utc: utc_timestamp(),
        device: "cpu".to_string(),
        engine: "rust".to_string(),
        openquant_rs: env!("CARGO_PKG_VERSION").to_string(),
        seed,
        weights: WeightSpec {
            shape: vec![rows, cols],
            dtype: "float32".to_string(),
            distribution: "normal(0, 0.2)".to_string(),
        },
        formats,
    })
}

/// Format the summary printed by `openquant report` after saving the JSON file.
pub fn render_report_summary(report: &CpuReport) -> String {
    let mut output = String::new();
    let mut names: Vec<&String> = report.formats.keys().collect();
    names.sort_by_key(|name| match name.as_str() {
        "FP32" => 0,
        "INT8" => 1,
        "INT4" => 2,
        _ => 3,
    });
    for name in names {
        let metrics = &report.formats[name];
        output.push_str(&format!(
            "{name:<16}{:>8.2}% saved  error: {:.3}%\n",
            metrics.memory_reduction_pct, metrics.relative_weight_error_pct
        ));
    }
    output
}

/// Text printed by `openquant cpu` (migrated from `openquant.benchmark`).
pub fn benchmark_text(rows: usize, cols: usize) -> Result<String> {
    if rows < 1 || cols < 1 {
        return Err(OpenQuantError::InvalidArgument(
            "Dimensions must be positive".to_string(),
        ));
    }
    let weights = generate_weights(rows, cols, 42);
    let baseline_bytes = weights.len() * std::mem::size_of::<f32>();
    let norm = weights
        .iter()
        .map(|value| (*value as f64) * (*value as f64))
        .sum::<f64>()
        .sqrt();
    let mut output = format!("Original FP32: {} bytes\n", comma_separated(baseline_bytes));

    for bits in [8u8, 4u8] {
        let quantized = quantize_symmetric(&weights, rows, cols, bits)?;
        let restored = dequantize_symmetric(&quantized)?;
        let stored_bytes = quantized.stored_bytes();
        let error = if norm == 0.0 {
            0.0
        } else {
            let diff_norm = weights
                .iter()
                .zip(&restored)
                .map(|(a, b)| {
                    let diff = *a as f64 - *b as f64;
                    diff * diff
                })
                .sum::<f64>()
                .sqrt();
            diff_norm / norm
        };
        let savings = 100.0 * (1.0 - stored_bytes as f64 / baseline_bytes as f64);
        output.push_str(&format!(
            "\nINT{bits}\nStorage: {} bytes\nMemory saved: {savings:.2}%\nRelative weight error: {:.4}%\n",
            comma_separated(stored_bytes),
            error * 100.0
        ));
    }
    Ok(output)
}
