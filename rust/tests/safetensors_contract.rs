use std::collections::BTreeMap;
use std::fs;

use openquant_rs::safetensors::{Dtype, SafeTensors, Tensor};

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("openquant_rs_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| half::f16::from_f32(*value).to_le_bytes())
        .collect()
}

#[test]
fn round_trips_mixed_dtype_tensors_through_a_file() {
    let dir = temp_dir("roundtrip");
    let path = dir.join("mixed.safetensors");

    let mut file = SafeTensors::default();
    file.insert(
        "b.float32".to_string(),
        Tensor::new(Dtype::F32, vec![2, 2], f32_bytes(&[1.0, -2.0, 0.5, 4.0])).unwrap(),
    )
    .unwrap();
    file.insert(
        "a.float16".to_string(),
        Tensor::new(Dtype::F16, vec![3], f16_bytes(&[1.5, -0.25, 3.0])).unwrap(),
    )
    .unwrap();
    file.insert(
        "c.int64".to_string(),
        Tensor::new(
            Dtype::I64,
            vec![1, 2],
            [7i64, -9].iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap(),
    )
    .unwrap();
    file.insert(
        "empty.matrix".to_string(),
        Tensor::new(Dtype::U8, vec![0, 3], Vec::new()).unwrap(),
    )
    .unwrap();
    let mut metadata = BTreeMap::new();
    metadata.insert("format".to_string(), "test".to_string());
    file.metadata = Some(metadata);

    file.write_file(&path).unwrap();
    let loaded = SafeTensors::read_file(&path).unwrap();

    assert_eq!(loaded.tensors.len(), 4);
    assert_eq!(loaded.metadata.as_ref().unwrap()["format"], "test");
    assert_eq!(loaded.tensors["b.float32"].shape, vec![2, 2]);
    assert_eq!(
        loaded.tensor_f32("b.float32").unwrap(),
        vec![1.0, -2.0, 0.5, 4.0]
    );
    assert_eq!(
        loaded.tensor_f32("a.float16").unwrap(),
        vec![1.5, -0.25, 3.0]
    );
    assert_eq!(loaded.tensors["c.int64"].data.len(), 16);
    assert_eq!(loaded.tensors["empty.matrix"].data.len(), 0);
    assert_eq!(loaded.tensors["c.int64"].dtype.numpy_name(), "int64");

    // The header length must be 8-byte aligned and offsets must fit the file.
    let bytes = fs::read(&path).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    assert_eq!(header_len % 8, 0);
    assert!(8 + header_len <= bytes.len());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn parses_python_writer_style_header_with_arbitrary_key_order() {
    // Header keys in non-alphabetical order, offsets deliberately laid out in
    // that same non-alphabetical order, as the Python safetensors writer emits.
    let header = r#"{"z.tensor":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"a.tensor":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
    let mut header_bytes = header.as_bytes().to_vec();
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&[1, 2]);
    bytes.extend_from_slice(&6.0f32.to_le_bytes());

    let parsed = SafeTensors::from_bytes(&bytes).unwrap();
    assert_eq!(parsed.tensors["z.tensor"].data, vec![1, 2]);
    assert_eq!(parsed.tensor_f32("a.tensor").unwrap(), vec![6.0]);
}

#[test]
fn rejects_malformed_headers_and_offsets() {
    assert!(SafeTensors::from_bytes(&[0u8; 4]).is_err());
    assert!(SafeTensors::from_bytes(&[1, 0, 0, 0, 0, 0, 0, 0, b'x']).is_err());

    let bad_json = b"not json";
    let mut bytes = (bad_json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(bad_json);
    assert!(SafeTensors::from_bytes(&bytes).is_err());

    // Offset extends past the data region.
    let header = r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0u8; 4]);
    assert!(SafeTensors::from_bytes(&bytes).is_err());

    // Byte length does not match dtype * shape.
    let header = r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0u8; 8]);
    assert!(SafeTensors::from_bytes(&bytes).is_err());

    // Overlapping ranges are rejected.
    let header = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0u8; 3]);
    assert!(SafeTensors::from_bytes(&bytes).is_err());
}

#[test]
fn tensor_constructors_validate_sizes_and_convert_types() {
    assert!(Tensor::new(Dtype::F32, vec![2], vec![0u8; 4]).is_err());
    assert!(Tensor::new(Dtype::F32, vec![2], vec![0u8; 8]).is_ok());
    assert!(Tensor::new(Dtype::I64, vec![usize::MAX, 2], Vec::new()).is_err());

    let values = vec![0.5f32, -0.25, 1.0];
    let f16_tensor = Tensor::from_f32(Dtype::F16, vec![3], &values).unwrap();
    assert_eq!(f16_tensor.data.len(), 6);
    let f32_tensor = Tensor::from_f32(Dtype::F32, vec![3], &values).unwrap();
    assert_eq!(f32_tensor.data.len(), 12);
    assert!(Tensor::from_f32(Dtype::I64, vec![3], &values).is_err());

    assert_eq!(Dtype::parse("F8_E4M3").unwrap().size(), 1);
    assert_eq!(Dtype::parse("BF16").unwrap().size(), 2);
    assert!(Dtype::parse("NOPE").is_err());
    assert!(Dtype::parse("F32").unwrap().is_floating());
    assert!(!Dtype::I64.is_floating());
    assert!(Dtype::F64.is_floating());
}
