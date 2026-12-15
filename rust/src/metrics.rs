//! Shared numeric helpers for the CPU report and model-analysis commands.

use chrono::{SecondsFormat, Utc};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

/// Round half away from zero to `decimals` decimal places.
pub(crate) fn round_to(value: f64, decimals: i32) -> f64 {
    let factor = 10f64.powi(decimals);
    (value * factor).round() / factor
}

/// Relative L2 error in percent, matching `openquant.model_eval.relative_error_pct`.
pub(crate) fn relative_error_pct(reference: &[f32], actual: &[f32]) -> f64 {
    debug_assert_eq!(reference.len(), actual.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut any_diff = false;
    for (&r, &a) in reference.iter().zip(actual) {
        let r = r as f64;
        let a = a as f64;
        let diff = r - a;
        if diff != 0.0 || diff.is_nan() {
            any_diff = true;
        }
        diff_sq += diff * diff;
        ref_sq += r * r;
    }
    let denominator = ref_sq.sqrt();
    if denominator == 0.0 {
        if any_diff {
            100.0
        } else {
            0.0
        }
    } else {
        100.0 * diff_sq.sqrt() / denominator
    }
}

/// Compute `activations @ weights^T` for row-major FP32 buffers.
///
/// `activations` is `batch x cols`, `weights` is `rows x cols`, and the
/// returned buffer is `batch x rows`. Accumulation uses f64 for stability
/// before being stored as FP32.
pub(crate) fn matmul_bt(
    activations: &[f32],
    batch: usize,
    cols: usize,
    weights: &[f32],
    rows: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; batch * rows];
    for b in 0..batch {
        let a_row = &activations[b * cols..(b + 1) * cols];
        for o in 0..rows {
            let w_row = &weights[o * cols..(o + 1) * cols];
            let mut sum = 0.0f64;
            for (&a, &w) in a_row.iter().zip(w_row) {
                sum += a as f64 * w as f64;
            }
            output[b * rows + o] = sum as f32;
        }
    }
    output
}

/// Deterministic synthetic FP32 weights with distribution `normal(0, 0.2)`.
pub(crate) fn generate_weights(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let count = rows * cols;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        let sample: f64 = rng.sample(StandardNormal);
        values.push((sample * 0.2) as f32);
    }
    values
}

/// Synthetic standard-normal activations for one analyzed layer.
pub(crate) fn generate_activations(batch: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let count = batch * cols;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        let sample: f64 = rng.sample(StandardNormal);
        values.push(sample as f32);
    }
    values
}

pub(crate) fn utc_timestamp() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false)
}

/// Format an unsigned integer with comma thousands separators.
pub(crate) fn comma_separated(value: usize) -> String {
    let digits = value.to_string();
    let mut output = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            output.push(',');
        }
        output.push(ch);
    }
    output
}
