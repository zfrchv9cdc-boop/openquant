use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

const OK: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const NON_FINITE: i32 = 2;
const SIZE_OVERFLOW: i32 = 3;
const PANIC: i32 = 4;

fn layout(rows: usize, cols: usize, group_size: usize) -> Result<(usize, usize, usize), i32> {
    if rows == 0 || cols == 0 || group_size < 2 || group_size % 2 != 0 {
        return Err(INVALID_ARGUMENT);
    }
    let padded_cols =
        cols.checked_add(group_size - 1).ok_or(SIZE_OVERFLOW)? / group_size * group_size;
    let data_per_row = padded_cols / 2;
    let groups_per_row = padded_cols / group_size;
    let data_len = rows.checked_mul(data_per_row).ok_or(SIZE_OVERFLOW)?;
    let scales_len = rows.checked_mul(groups_per_row).ok_or(SIZE_OVERFLOW)?;
    Ok((padded_cols, data_len, scales_len))
}

fn quantize_into(
    input: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    data: &mut [u8],
    scales: &mut [f32],
) -> Result<(), i32> {
    let (padded_cols, expected_data_len, expected_scales_len) = layout(rows, cols, group_size)?;
    let expected_input_len = rows.checked_mul(cols).ok_or(SIZE_OVERFLOW)?;
    if input.len() != expected_input_len
        || data.len() != expected_data_len
        || scales.len() != expected_scales_len
    {
        return Err(INVALID_ARGUMENT);
    }
    if !input.par_iter().all(|value| value.is_finite()) {
        return Err(NON_FINITE);
    }

    let data_per_row = padded_cols / 2;
    let groups_per_row = padded_cols / group_size;
    data.par_chunks_mut(data_per_row)
        .zip(scales.par_chunks_mut(groups_per_row))
        .zip(input.par_chunks(cols))
        .for_each(|((data_row, scale_row), input_row)| {
            for group in 0..groups_per_row {
                let column_start = group * group_size;
                let column_end = (column_start + group_size).min(cols);
                let maximum = input_row[column_start.min(cols)..column_end]
                    .iter()
                    .fold(0.0f32, |current, value| current.max(value.abs()));
                let scale = if maximum == 0.0 { 1.0 } else { maximum / 7.0 };
                scale_row[group] = scale;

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
        });
    Ok(())
}

#[no_mangle]
pub extern "C" fn oq_groupwise_abi_version() -> u32 {
    1
}

#[no_mangle]
pub extern "C" fn oq_rayon_thread_count() -> u32 {
    rayon::current_num_threads() as u32
}

/// Quantize a row-major FP32 matrix into OpenQuant's existing groupwise INT4 layout.
///
/// The caller owns all buffers. Input, output bytes, and scales must not overlap.
/// Return codes: 0 success, 1 invalid shape/buffer, 2 non-finite input,
/// 3 size overflow, 4 caught Rust panic.
#[no_mangle]
pub unsafe extern "C" fn oq_quantize_groupwise_int4(
    input_ptr: *const f32,
    input_len: usize,
    rows: usize,
    cols: usize,
    group_size: usize,
    data_ptr: *mut u8,
    data_capacity: usize,
    scales_ptr: *mut f32,
    scales_capacity: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let (padded_cols, data_len, scales_len) = match layout(rows, cols, group_size) {
            Ok(value) => value,
            Err(error) => return error,
        };
        let _ = padded_cols;
        if input_ptr.is_null()
            || data_ptr.is_null()
            || scales_ptr.is_null()
            || input_len
                != match rows.checked_mul(cols) {
                    Some(value) => value,
                    None => return SIZE_OVERFLOW,
                }
            || data_capacity < data_len
            || scales_capacity < scales_len
        {
            return INVALID_ARGUMENT;
        }

        let input = unsafe { slice::from_raw_parts(input_ptr, input_len) };
        let data = unsafe { slice::from_raw_parts_mut(data_ptr, data_len) };
        let scales = unsafe { slice::from_raw_parts_mut(scales_ptr, scales_len) };
        match quantize_into(input, rows, cols, group_size, data, scales) {
            Ok(()) => OK,
            Err(error) => error,
        }
    }));
    result.unwrap_or(PANIC)
}

/// Pack group-64 INT4 plus a deterministic activation-weighted sparse residual
/// under the corresponding group-32 byte budget. Residual values are returned
/// as f32 so the stable Python format layer can perform its existing FP16 cast.
/// Return codes match oq_quantize_groupwise_int4.
#[no_mangle]
pub unsafe extern "C" fn oq_pack_sparse_residual_g64(
    input_ptr: *const f32,
    input_len: usize,
    rows: usize,
    cols: usize,
    group32: usize,
    group64: usize,
    entries: usize,
    importance_ptr: *const f32,
    importance_len: usize,
    data_ptr: *mut u8,
    data_capacity: usize,
    scales_ptr: *mut f32,
    scales_capacity: usize,
    indices_ptr: *mut u16,
    indices_capacity: usize,
    residuals_ptr: *mut f32,
    residuals_capacity: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if group64 <= group32 || cols == 0 || cols - 1 > u16::MAX as usize {
            return INVALID_ARGUMENT;
        }
        let (_, data32, scales32) = match layout(rows, cols, group32) {
            Ok(value) => value,
            Err(error) => return error,
        };
        let (pad64, data64, scales64) = match layout(rows, cols, group64) {
            Ok(value) => value,
            Err(error) => return error,
        };
        let scales32_bytes = match scales32.checked_mul(4) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        let scales64_bytes = match scales64.checked_mul(4) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        let budget_bytes = match data32.checked_add(scales32_bytes) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        let used_bytes = match data64.checked_add(scales64_bytes) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        let entry_count = match rows.checked_mul(entries) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        let entry_bytes = match entry_count.checked_mul(4) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        let expected_input_len = match rows.checked_mul(cols) {
            Some(value) => value,
            None => return SIZE_OVERFLOW,
        };
        if entries > cols
            || used_bytes > budget_bytes
            || entry_bytes > budget_bytes - used_bytes
            || input_ptr.is_null()
            || importance_ptr.is_null()
            || data_ptr.is_null()
            || scales_ptr.is_null()
            || (entries > 0 && (indices_ptr.is_null() || residuals_ptr.is_null()))
            || input_len != expected_input_len
            || importance_len != cols
            || data_capacity < data64
            || scales_capacity < scales64
            || indices_capacity < entry_count
            || residuals_capacity < entry_count
        {
            return INVALID_ARGUMENT;
        }

        let input = unsafe { slice::from_raw_parts(input_ptr, input_len) };
        let importance = unsafe { slice::from_raw_parts(importance_ptr, importance_len) };
        if !importance
            .par_iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        {
            return NON_FINITE;
        }
        let data = unsafe { slice::from_raw_parts_mut(data_ptr, data64) };
        let scales = unsafe { slice::from_raw_parts_mut(scales_ptr, scales64) };
        if let Err(error) = quantize_into(input, rows, cols, group64, data, scales) {
            return error;
        }
        if entries == 0 {
            return OK;
        }

        let indices = unsafe { slice::from_raw_parts_mut(indices_ptr, entry_count) };
        let residuals = unsafe { slice::from_raw_parts_mut(residuals_ptr, entry_count) };
        let data_per_row = pad64 / 2;
        let groups_per_row = pad64 / group64;
        data.par_chunks(data_per_row)
            .zip(scales.par_chunks(groups_per_row))
            .zip(indices.par_chunks_mut(entries))
            .zip(residuals.par_chunks_mut(entries))
            .zip(input.par_chunks(cols))
            .for_each(
                |((((packed_row, scale_row), index_row), residual_row), input_row)| {
                    let mut candidates: Vec<(f32, usize, f32)> = Vec::with_capacity(cols);
                    for column in 0..cols {
                        let byte = packed_row[column / 2];
                        let nibble = if column % 2 == 0 {
                            byte & 0x0f
                        } else {
                            byte >> 4
                        };
                        let signed = if nibble < 8 {
                            nibble as i8
                        } else {
                            nibble as i8 - 16
                        };
                        let restored = (signed as f32) * scale_row[column / group64];
                        let residual = input_row[column] - restored;
                        let score = (residual * residual) * importance[column];
                        candidates.push((score, column, residual));
                    }
                    candidates.sort_unstable_by(|left, right| {
                        match (left.0.is_nan(), right.0.is_nan()) {
                            (true, false) => std::cmp::Ordering::Greater,
                            (false, true) => std::cmp::Ordering::Less,
                            _ => right
                                .0
                                .total_cmp(&left.0)
                                .then_with(|| left.1.cmp(&right.1)),
                        }
                    });
                    for (offset, &(_, column, residual)) in
                        candidates.iter().take(entries).enumerate()
                    {
                        index_row[offset] = column as u16;
                        residual_row[offset] = residual;
                    }
                },
            );
        if residuals
            .iter()
            .any(|value| !value.is_finite() || value.abs() > 65504.0)
        {
            return NON_FINITE;
        }
        OK
    }));
    result.unwrap_or(PANIC)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_odd_column_count_and_zero_groups() {
        let input = [0.0f32, 0.0, 0.0, 0.0, 0.0];
        let mut data = [0u8; 4];
        let mut scales = [0.0f32; 2];
        quantize_into(&input, 1, 5, 4, &mut data, &mut scales).unwrap();
        assert_eq!(data, [0, 0, 0, 0]);
        assert_eq!(scales, [1.0, 1.0]);
    }

    #[test]
    fn uses_ties_to_even_and_signed_nibbles() {
        let input = [0.875f32, -0.875, 0.4375, -0.4375];
        let mut data = [0u8; 2];
        let mut scales = [0.0f32; 1];
        quantize_into(&input, 1, 4, 4, &mut data, &mut scales).unwrap();
        assert_eq!(scales, [0.125]);
        assert_eq!(data, [0x97, 0xc4]);
    }

    #[test]
    fn rejects_non_finite_input_and_bad_layout() {
        let input = [0.0f32, f32::NAN];
        let mut data = [0u8; 1];
        let mut scales = [0.0f32; 1];
        assert_eq!(
            quantize_into(&input, 1, 2, 2, &mut data, &mut scales),
            Err(NON_FINITE)
        );
        assert_eq!(layout(1, 2, 3), Err(INVALID_ARGUMENT));
        assert_eq!(layout(0, 2, 2), Err(INVALID_ARGUMENT));
    }

    #[test]
    fn sparse_residual_respects_budget_and_stable_ties() {
        let input = [0.0f32; 128];
        let importance = [1.0f32; 64];
        let mut data = [0u8; 64];
        let mut scales = [0.0f32; 2];
        let mut indices = [u16::MAX; 2];
        let mut residuals = [f32::NAN; 2];
        let status = unsafe {
            oq_pack_sparse_residual_g64(
                input.as_ptr(),
                input.len(),
                2,
                64,
                32,
                64,
                1,
                importance.as_ptr(),
                importance.len(),
                data.as_mut_ptr(),
                data.len(),
                scales.as_mut_ptr(),
                scales.len(),
                indices.as_mut_ptr(),
                indices.len(),
                residuals.as_mut_ptr(),
                residuals.len(),
            )
        };
        assert_eq!(status, OK);
        assert_eq!(indices, [0, 0]);
        assert_eq!(residuals, [0.0, 0.0]);
        assert_eq!(scales, [1.0, 1.0]);
    }
}
