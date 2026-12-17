//! Quantization kernels migrated from `openquant.quantization` and
//! `openquant.groupwise`.

use rayon::prelude::*;

use crate::error::{OpenQuantError, Result};

/// Quantized symmetric weights stored in OpenQuant's existing CPU layouts.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedWeights {
    pub data: QuantizedData,
    pub scales: Vec<f32>,
    pub bits: u8,
    pub shape: (usize, usize),
}

/// Storage produced by [`quantize_symmetric`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedData {
    /// Row-major signed INT8 matrix, one byte per weight.
    Int8(Vec<i8>),
    /// Packed signed INT4 values, two nibbles per byte, low nibble first.
    Int4(Vec<u8>),
}

impl QuantizedWeights {
    /// Number of payload bytes (quantized data plus FP32 scales).
    pub fn stored_bytes(&self) -> usize {
        let data_bytes = match &self.data {
            QuantizedData::Int8(values) => values.len(),
            QuantizedData::Int4(values) => values.len(),
        };
        data_bytes + self.scales.len() * std::mem::size_of::<f32>()
    }
}

/// Groupwise symmetric INT4 weights.
///
/// `data` is one flat row-major buffer of packed nibbles. `scales` has
/// `rows * groups_per_row` entries in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct Groupwise4 {
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
    pub shape: (usize, usize),
    pub group_size: usize,
}

/// Layout information for a row-major matrix quantized in groups of `group_size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupwiseLayout {
    pub padded_cols: usize,
    pub groups_per_row: usize,
    pub data_per_row: usize,
    pub data_len: usize,
    pub scales_len: usize,
}

impl Groupwise4 {
    pub fn stored_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub fn groups_per_row(&self) -> usize {
        layout(self.shape.0, self.shape.1, self.group_size)
            .map(|value| value.groups_per_row)
            .unwrap_or(0)
    }
}

/// Validate matrix dimensions and compute OpenQuant's groupwise buffer sizes.
pub fn layout(rows: usize, cols: usize, group_size: usize) -> Result<GroupwiseLayout> {
    if rows == 0 || cols == 0 {
        return Err(OpenQuantError::InvalidArgument(
            "weights must have nonempty dimensions".to_string(),
        ));
    }
    if group_size < 2 || group_size % 2 != 0 {
        return Err(OpenQuantError::InvalidArgument(
            "Group size must be even and >= 2".to_string(),
        ));
    }
    let padded_cols = cols
        .checked_add(group_size - 1)
        .ok_or_else(|| OpenQuantError::InvalidArgument("matrix shape overflow".to_string()))?
        / group_size
        * group_size;
    let groups_per_row = padded_cols / group_size;
    let data_per_row = padded_cols / 2;
    let data_len = rows
        .checked_mul(data_per_row)
        .ok_or_else(|| OpenQuantError::InvalidArgument("matrix shape overflow".to_string()))?;
    let scales_len = rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| OpenQuantError::InvalidArgument("matrix shape overflow".to_string()))?;
    Ok(GroupwiseLayout {
        padded_cols,
        groups_per_row,
        data_per_row,
        data_len,
        scales_len,
    })
}

fn validate_matrix(input: &[f32], rows: usize, cols: usize) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(OpenQuantError::InvalidArgument(
            "Expected nonempty 2D weights".to_string(),
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| OpenQuantError::InvalidArgument("matrix shape overflow".to_string()))?;
    if input.len() != expected {
        return Err(OpenQuantError::InvalidArgument(format!(
            "weight buffer has {} values, expected {expected}",
            input.len()
        )));
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(OpenQuantError::NonFinite(
            "Weights must be finite".to_string(),
        ));
    }
    Ok(())
}

/// Quantize a row-major FP32 matrix with symmetric per-row INT4 or INT8 scales.
///
/// This matches `openquant.quantization.quantize`: scales are `max(abs(row)) /
/// qmax` (or `1.0` for all-zero rows), rounding is round-to-nearest-even, and
/// INT4 values are packed two nibbles per byte with the low nibble first.
pub fn quantize_symmetric(
    input: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
) -> Result<QuantizedWeights> {
    if bits != 4 && bits != 8 {
        return Err(OpenQuantError::InvalidArgument(
            "Only INT4 and INT8 supported".to_string(),
        ));
    }
    validate_matrix(input, rows, cols)?;
    let qmax: i32 = (1 << (bits - 1)) - 1;
    let qmax_f32 = qmax as f32;

    let scales: Vec<f32> = input
        .par_chunks(cols)
        .map(|row| {
            let maximum = row.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
            if maximum == 0.0 {
                1.0
            } else {
                maximum / qmax_f32
            }
        })
        .collect();

    if bits == 8 {
        let mut data = vec![0i8; rows * cols];
        data.par_chunks_mut(cols)
            .zip(input.par_chunks(cols))
            .zip(scales.par_iter())
            .for_each(|((out_row, in_row), &scale)| {
                for (out, &value) in out_row.iter_mut().zip(in_row) {
                    let quantized =
                        (value / scale).round_ties_even().clamp(-qmax_f32, qmax_f32) as i8;
                    *out = quantized;
                }
            });
        return Ok(QuantizedWeights {
            data: QuantizedData::Int8(data),
            scales,
            bits,
            shape: (rows, cols),
        });
    }

    // INT4: flatten the signed values, pad an odd element count with a zero
    // nibble, then pack low nibble first.
    let values_len = rows * cols;
    let packed_len = values_len.div_ceil(2);
    let mut flat = vec![0i8; packed_len * 2];
    flat.par_chunks_mut(cols)
        .zip(input.par_chunks(cols))
        .zip(scales.par_iter())
        .for_each(|((out_row, in_row), &scale)| {
            for (out, &value) in out_row.iter_mut().zip(in_row) {
                *out = (value / scale).round_ties_even().clamp(-qmax_f32, qmax_f32) as i8;
            }
        });
    let mut packed = vec![0u8; packed_len];
    packed.par_iter_mut().enumerate().for_each(|(index, byte)| {
        let low = (flat[index * 2] as u8) & 0x0f;
        let high = (flat[index * 2 + 1] as u8) & 0x0f;
        *byte = low | (high << 4);
    });
    Ok(QuantizedWeights {
        data: QuantizedData::Int4(packed),
        scales,
        bits,
        shape: (rows, cols),
    })
}

/// Dequantize symmetric INT8 or INT4 weights back to a row-major FP32 matrix.
pub fn dequantize_symmetric(weights: &QuantizedWeights) -> Result<Vec<f32>> {
    let (rows, cols) = weights.shape;
    validate_matrix_shape(rows, cols)?;
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| OpenQuantError::InvalidArgument("matrix shape overflow".to_string()))?;
    if weights.scales.len() != rows {
        return Err(OpenQuantError::InvalidArgument(format!(
            "scale buffer has {} values, expected {rows}",
            weights.scales.len()
        )));
    }
    let mut output = vec![0.0f32; len];
    match (&weights.data, weights.bits) {
        (QuantizedData::Int8(values), 8) => {
            if values.len() != len {
                return Err(OpenQuantError::InvalidArgument(format!(
                    "INT8 buffer has {} values, expected {len}",
                    values.len()
                )));
            }
            output
                .par_chunks_mut(cols)
                .zip(values.par_chunks(cols))
                .zip(weights.scales.par_iter())
                .for_each(|((out_row, in_row), &scale)| {
                    for (out, &value) in out_row.iter_mut().zip(in_row) {
                        *out = value as f32 * scale;
                    }
                });
        }
        (QuantizedData::Int4(packed), 4) => {
            let expected_bytes = len.div_ceil(2);
            if packed.len() != expected_bytes {
                return Err(OpenQuantError::InvalidArgument(format!(
                    "INT4 buffer has {} bytes, expected {expected_bytes}",
                    packed.len()
                )));
            }
            let mut unpacked = Vec::with_capacity(packed.len() * 2);
            for byte in packed {
                for nibble in [byte & 0x0f, byte >> 4] {
                    let signed = if nibble < 8 {
                        nibble as i8
                    } else {
                        nibble as i8 - 16
                    };
                    unpacked.push(signed);
                }
            }
            output
                .par_chunks_mut(cols)
                .enumerate()
                .for_each(|(row, out_row)| {
                    let scale = weights.scales[row];
                    let start = row * cols;
                    for (out, &value) in out_row.iter_mut().zip(&unpacked[start..start + cols]) {
                        *out = value as f32 * scale;
                    }
                });
        }
        _ => {
            return Err(OpenQuantError::InvalidArgument(
                "Unsupported quantization format".to_string(),
            ));
        }
    }
    Ok(output)
}

fn validate_matrix_shape(rows: usize, cols: usize) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(OpenQuantError::InvalidArgument(
            "weights must have nonempty dimensions".to_string(),
        ));
    }
    Ok(())
}

fn quantize_row_group(
    input_row: &[f32],
    cols: usize,
    group_size: usize,
    info: GroupwiseLayout,
    data_row: &mut [u8],
    scale_row: &mut [f32],
) {
    for (group, scale_slot) in scale_row.iter_mut().enumerate().take(info.groups_per_row) {
        let column_start = group * group_size;
        let column_end = (column_start + group_size).min(cols);
        let maximum = if column_start < cols {
            input_row[column_start..column_end]
                .iter()
                .fold(0.0f32, |acc, value| acc.max(value.abs()))
        } else {
            0.0
        };
        let scale = if maximum == 0.0 { 1.0 } else { maximum / 7.0 };
        *scale_slot = scale;

        let output_group_start = group * (group_size / 2);
        for pair in 0..(group_size / 2) {
            let first_col = column_start + pair * 2;
            let second_col = first_col + 1;
            let first = if first_col < cols {
                input_row[first_col]
            } else {
                0.0
            };
            let second = if second_col < cols {
                input_row[second_col]
            } else {
                0.0
            };
            let first_q = (first / scale).round_ties_even().clamp(-7.0, 7.0) as i8;
            let second_q = (second / scale).round_ties_even().clamp(-7.0, 7.0) as i8;
            let low = (first_q as u8) & 0x0f;
            let high = (second_q as u8) & 0x0f;
            data_row[output_group_start + pair] = low | (high << 4);
        }
    }
}

/// Quantize a row-major FP32 matrix into OpenQuant's groupwise INT4 layout.
///
/// This is the native Rust port of `openquant.groupwise.quantize_int4_groupwise`
/// and produces byte-identical data and FP32 scales to the existing NumPy and
/// C-ABI Rust packers.
pub fn quantize_groupwise_int4(
    input: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<Groupwise4> {
    validate_matrix(input, rows, cols)?;
    let info = layout(rows, cols, group_size)?;
    if input.len() != rows * cols {
        return Err(OpenQuantError::InvalidArgument(
            "input length mismatch".to_string(),
        ));
    }
    let mut data = vec![0u8; info.data_len];
    let mut scales = vec![0.0f32; info.scales_len];
    data.par_chunks_mut(info.data_per_row)
        .zip(scales.par_chunks_mut(info.groups_per_row))
        .zip(input.par_chunks(cols))
        .for_each(|((data_row, scale_row), input_row)| {
            quantize_row_group(input_row, cols, group_size, info, data_row, scale_row);
        });
    Ok(Groupwise4 {
        data,
        scales,
        shape: (rows, cols),
        group_size,
    })
}

/// Dequantize OpenQuant groupwise INT4 weights back to row-major FP32.
pub fn dequantize_groupwise_int4(weights: &Groupwise4) -> Result<Vec<f32>> {
    let (rows, cols) = weights.shape;
    let info = layout(rows, cols, weights.group_size)?;
    if weights.data.len() != info.data_len {
        return Err(OpenQuantError::InvalidArgument(format!(
            "groupwise data has {} bytes, expected {}",
            weights.data.len(),
            info.data_len
        )));
    }
    if weights.scales.len() != info.scales_len {
        return Err(OpenQuantError::InvalidArgument(format!(
            "groupwise scales has {} values, expected {}",
            weights.scales.len(),
            info.scales_len
        )));
    }
    let mut output = vec![0.0f32; rows * cols];
    output
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(|(row, out_row)| {
            let data_row = &weights.data[row * info.data_per_row..(row + 1) * info.data_per_row];
            let scale_row =
                &weights.scales[row * info.groups_per_row..(row + 1) * info.groups_per_row];
            for (col, out) in out_row.iter_mut().enumerate() {
                let byte = data_row[col / 2];
                let nibble = if col % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let signed = if nibble < 8 {
                    nibble as i8
                } else {
                    nibble as i8 - 16
                };
                *out = signed as f32 * scale_row[col / weights.group_size];
            }
        });
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_layout_edge_cases() {
        assert!(layout(1, 2, 3).is_err());
        assert!(layout(0, 2, 2).is_err());
        assert!(layout(1, 2, 2).is_ok());
    }

    #[test]
    fn groupwise_round_trip_is_stable_for_zero_groups() {
        let input = [0.0f32; 128];
        let q = quantize_groupwise_int4(&input, 2, 64, 32).unwrap();
        assert_eq!(q.data.len(), 64);
        assert_eq!(q.scales, vec![1.0; 4]);
        let restored = dequantize_groupwise_int4(&q).unwrap();
        assert!(restored.iter().all(|value| *value == 0.0));
    }
}
