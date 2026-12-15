use openquant_rs::quant::{
    dequantize_groupwise_int4, dequantize_symmetric, quantize_groupwise_int4, quantize_symmetric,
    QuantizedData, QuantizedWeights,
};

#[test]
fn symmetric_int8_matches_rowwise_reference() {
    let input = [1.0f32, -1.0, 0.5, -0.5, 2.0, 1.0, -1.0, 0.0];
    let q = quantize_symmetric(&input, 2, 4, 8).unwrap();
    assert_eq!(q.shape, (2, 4));
    assert_eq!(q.bits, 8);
    // Row 0 max is 1.0 -> scale 1/127; row 1 max is 2.0 -> scale 2/127.
    match &q.data {
        QuantizedData::Int8(values) => {
            // -0.5 / (1/127) = -63.5, which rounds to -64 under ties-to-even.
            assert_eq!(values, &[127, -127, 64, -64, 127, 64, -64, 0]);
        }
        other => panic!("unexpected INT8 data: {other:?}"),
    }
    assert_eq!(q.scales.len(), 2);
    assert!((q.scales[0] - 1.0 / 127.0).abs() < 1e-9);
    assert!((q.scales[1] - 2.0 / 127.0).abs() < 1e-9);
    let restored = dequantize_symmetric(&q).unwrap();
    assert_eq!(restored.len(), 8);
    assert!((restored[0] - 1.0).abs() < 1e-6);
    assert!((restored[4] - 2.0).abs() < 1e-6);
}

#[test]
fn symmetric_int4_pads_odd_element_counts_and_rounds_ties_to_even() {
    // 3x3 has an odd element count, so the final high nibble is padding.
    // Row 0 scale is 0.125; 0.4375 / 0.125 = 3.5 -> 4 (ties to even).
    let input = [0.875f32, -0.875, 0.4375, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0];
    let q = quantize_symmetric(&input, 3, 3, 4).unwrap();
    assert_eq!(q.shape, (3, 3));
    assert_eq!(q.bits, 4);
    match &q.data {
        QuantizedData::Int4(packed) => {
            // Flat nibbles: 7, -7, 4, 0, 7, 0, 0, 0, 0, pad(0)
            assert_eq!(packed, &[0x97, 0x04, 0x07, 0x00, 0x00]);
        }
        other => panic!("unexpected INT4 data: {other:?}"),
    }
    let restored = dequantize_symmetric(&q).unwrap();
    assert_eq!(restored.len(), 9);
    assert!((restored[0] - 0.875).abs() < 1e-6);
    assert!((restored[1] + 0.875).abs() < 1e-6);
    assert!((restored[2] - 0.5).abs() < 1e-6);
    assert!((restored[4] - 0.25).abs() < 1e-6);
    assert_eq!(restored[8], 0.0);
}

#[test]
fn zero_rows_use_scale_one() {
    let input = [0.0f32; 4];
    let q = quantize_symmetric(&input, 1, 4, 8).unwrap();
    assert_eq!(q.scales, vec![1.0]);
    let g = quantize_groupwise_int4(&input, 1, 4, 4).unwrap();
    assert_eq!(g.scales, vec![1.0]);
    assert_eq!(g.data, vec![0, 0]);
    assert_eq!(g.stored_bytes(), 6);
}

#[test]
fn groupwise_int4_handles_odd_columns_and_ties() {
    let input = [0.875f32, -0.875, 0.4375, -0.4375, 0.0];
    let q = quantize_groupwise_int4(&input, 1, 5, 4).unwrap();
    assert_eq!(q.shape, (1, 5));
    assert_eq!(q.group_size, 4);
    assert_eq!(q.scales.len(), 2);
    assert_eq!(q.scales[0], 0.125);
    assert_eq!(q.scales[1], 1.0);
    assert_eq!(q.data, vec![0x97, 0xc4, 0x00, 0x00]);
    let restored = dequantize_groupwise_int4(&q).unwrap();
    assert_eq!(restored.len(), 5);
    assert!((restored[0] - 0.875).abs() < 1e-6);
    assert!((restored[1] + 0.875).abs() < 1e-6);
    assert!((restored[2] - 0.5).abs() < 1e-6);
    assert!((restored[3] + 0.5).abs() < 1e-6);
    assert_eq!(restored[4], 0.0);
}

#[test]
fn rejects_bad_shapes_groups_and_non_finite_values() {
    assert!(quantize_symmetric(&[1.0], 1, 1, 8).is_ok());
    assert!(quantize_symmetric(&[1.0], 1, 2, 8).is_err());
    assert!(quantize_symmetric(&[1.0, 2.0], 1, 2, 6).is_err());
    assert!(quantize_symmetric(&[f32::NAN, 0.0], 1, 2, 8).is_err());
    assert!(quantize_groupwise_int4(&[0.0; 3], 1, 3, 3).is_err());
    assert!(quantize_groupwise_int4(&[0.0; 4], 1, 4, 4).is_ok());
    let q = QuantizedWeights {
        data: QuantizedData::Int8(vec![1]),
        scales: vec![1.0],
        bits: 7,
        shape: (1, 1),
    };
    assert!(dequantize_symmetric(&q).is_err());
}
