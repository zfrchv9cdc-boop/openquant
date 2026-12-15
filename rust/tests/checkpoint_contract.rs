use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use openquant_rs::checkpoint::{
    inspect_checkpoint, pack_checkpoint, unpack_checkpoint, PackOptions, INT4_CHECKPOINT_FORMAT,
    NATIVE_BACKEND_MARKER,
};
use openquant_rs::safetensors::{Dtype, SafeTensors, Tensor};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "openquant_checkpoint_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_tensors() -> SafeTensors {
    let rows = 16usize;
    let cols = 16usize;
    let mut weight = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let value = ((r * 13 + c * 7) % 29) as f32 / 10.0 - 1.4;
            weight.push(value);
        }
    }
    let mut other = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let value = ((r * 5 + c * 11) % 23) as f32 / 9.0 - 1.1;
            other.push(value);
        }
    }
    let mut file = SafeTensors::new();
    file.insert(
        "layer.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![rows, cols], &weight).unwrap(),
    )
    .unwrap();
    file.insert(
        "other.weight".to_string(),
        Tensor::from_f32(Dtype::F16, vec![rows, cols], &other).unwrap(),
    )
    .unwrap();
    file.insert(
        "layer.bias".to_string(),
        Tensor::from_f32(Dtype::F32, vec![rows], &vec![0.25; rows]).unwrap(),
    )
    .unwrap();
    let ids: Vec<u8> = (0i64..16).flat_map(|value| value.to_le_bytes()).collect();
    file.insert(
        "position_ids".to_string(),
        Tensor::new(Dtype::I64, vec![1, 16], ids).unwrap(),
    )
    .unwrap();
    file
}

fn write_sample(dir: &Path) -> PathBuf {
    let source = dir.join("source.safetensors");
    sample_tensors().write_file(&source).unwrap();
    source
}

fn relative_error(reference: &[f32], actual: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (a, b) in reference.iter().zip(actual) {
        let a = *a as f64;
        let b = *b as f64;
        diff_sq += (a - b) * (a - b);
        ref_sq += a * a;
    }
    (diff_sq.sqrt() / ref_sq.sqrt()) * 100.0
}

#[test]
fn packs_and_unpacks_mixed_checkpoint_with_manifest_contract() {
    let dir = temp_dir("roundtrip");
    let source = write_sample(&dir);
    let packed = dir.join("packed.safetensors");
    let options = PackOptions {
        group_size: 16,
        min_elements: 1,
        keep_raw_names: Vec::new(),
    };

    let stats = pack_checkpoint(&source, &packed, &options).unwrap();
    assert_eq!(stats.quantized_tensors, 2);
    assert_eq!(stats.total_tensors, 4);
    assert_eq!(stats.quantization_backend, "rust");
    assert!(stats.rust_rayon_threads >= 1);
    assert_eq!(stats.preserved_raw_weight_count, None);
    assert!(stats.packed_file.ends_with("packed.safetensors"));
    assert!(stats.reduction_pct > 0.0);

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(packed.with_extension("json")).unwrap()).unwrap();
    assert_eq!(manifest["format"], INT4_CHECKPOINT_FORMAT);
    assert_eq!(manifest["source_filename"], "source.safetensors");
    assert_eq!(manifest["source_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        manifest["source_bytes"],
        fs::metadata(&source).unwrap().len()
    );
    assert_eq!(manifest["quantized_count"], 2);
    assert_eq!(manifest["total_tensors"], 4);
    assert_eq!(manifest["quantization_backend"], NATIVE_BACKEND_MARKER);
    assert!(manifest.get("preserved_raw_names").is_none());

    let entries = manifest["entries"].as_array().unwrap();
    let names: Vec<_> = entries
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec!["layer.bias", "layer.weight", "other.weight", "position_ids"]
    );
    // Entries are assigned keys from the sorted tensor order.
    assert_eq!(entries[0]["key"], "tensor_00000");
    assert_eq!(entries[0]["mode"], "raw");
    assert_eq!(entries[1]["key"], "tensor_00001");
    assert_eq!(entries[1]["mode"], "int4_groupwise");
    assert_eq!(entries[1]["shape"], serde_json::json!([16, 16]));
    assert_eq!(entries[1]["group_size"], 16);
    assert_eq!(entries[1]["dtype"], "float32");
    assert_eq!(entries[2]["dtype"], "float16");
    assert_eq!(entries[3]["dtype"], "int64");
    assert_eq!(entries[3]["mode"], "raw");

    let archive = SafeTensors::read_file(&packed).unwrap();
    assert_eq!(archive.tensors.len(), 6);
    assert_eq!(archive.tensors["tensor_00001.data"].shape, vec![128]);
    assert_eq!(archive.tensors["tensor_00001.scales"].shape, vec![16, 1]);
    assert_eq!(archive.tensors["tensor_00001.data"].dtype, Dtype::U8);
    assert_eq!(archive.tensors["tensor_00001.scales"].dtype, Dtype::F32);

    let info = inspect_checkpoint(&packed).unwrap();
    assert_eq!(info.format, INT4_CHECKPOINT_FORMAT);
    assert_eq!(info.quantized_count, 2);
    assert_eq!(info.total_tensors, 4);
    assert_eq!(info.archive_tensors, 6);
    assert_eq!(
        info.quantization_backend.as_deref(),
        Some(NATIVE_BACKEND_MARKER)
    );
    assert_eq!(info.archive_bytes, fs::metadata(&packed).unwrap().len());

    let restored_path = dir.join("restored.safetensors");
    let unpacked = unpack_checkpoint(&packed, &restored_path).unwrap();
    assert_eq!(unpacked.restored_tensors, 4);
    assert!(unpacked.restored_file.ends_with("restored.safetensors"));
    let restored = SafeTensors::read_file(&restored_path).unwrap();
    assert_eq!(restored.tensors.len(), 4);
    assert_eq!(restored.tensors["layer.bias"].dtype, Dtype::F32);
    assert_eq!(restored.tensors["position_ids"].dtype, Dtype::I64);
    assert_eq!(
        restored.tensors["position_ids"].data,
        sample_tensors().tensors["position_ids"].data
    );
    assert_eq!(restored.tensors["other.weight"].dtype, Dtype::F16);

    let original = sample_tensors();
    let layer_weight = restored.tensor_f32("layer.weight").unwrap();
    let reference_weight = original.tensor_f32("layer.weight").unwrap();
    assert!(relative_error(&reference_weight, &layer_weight) < 12.0);
    let other_weight = restored.tensor_f32("other.weight").unwrap();
    let reference_other = original.tensor_f32("other.weight").unwrap();
    assert!(relative_error(&reference_other, &other_weight) < 12.0);
    assert_eq!(restored.tensor_f32("layer.bias").unwrap(), vec![0.25; 16]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn keep_raw_preserves_selected_matrices_exactly() {
    let dir = temp_dir("keep_raw");
    let source = write_sample(&dir);
    let packed = dir.join("mixed.safetensors");
    let restored_path = dir.join("restored.safetensors");
    let options = PackOptions {
        group_size: 16,
        min_elements: 1,
        keep_raw_names: vec!["other.weight".to_string(), "layer.weight".to_string()],
    };
    let stats = pack_checkpoint(&source, &packed, &options).unwrap();
    assert_eq!(stats.quantized_tensors, 0);
    assert_eq!(stats.preserved_raw_weight_count, Some(2));
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(packed.with_extension("json")).unwrap()).unwrap();
    assert_eq!(
        manifest["preserved_raw_names"],
        serde_json::json!(["layer.weight", "other.weight"])
    );
    let entries = manifest["entries"].as_array().unwrap();
    let by_name: BTreeMap<_, _> = entries
        .iter()
        .map(|entry| (entry["name"].as_str().unwrap(), entry))
        .collect();
    assert_eq!(by_name["layer.weight"]["mode"], "raw");
    assert_eq!(by_name["other.weight"]["mode"], "raw");

    unpack_checkpoint(&packed, &restored_path).unwrap();
    let restored = SafeTensors::read_file(&restored_path).unwrap();
    let original = sample_tensors();
    assert_eq!(
        restored.tensors["layer.weight"].data,
        original.tensors["layer.weight"].data
    );
    assert_eq!(
        restored.tensors["other.weight"].data,
        original.tensors["other.weight"].data
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn odd_column_matrices_and_all_raw_checkpoints_round_trip() {
    let dir = temp_dir("odd");
    let source = dir.join("odd.safetensors");
    let mut file = SafeTensors::new();
    let values: Vec<f32> = (0..35).map(|i| (i as f32 * 0.37).sin()).collect();
    file.insert(
        "odd.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![5, 7], &values).unwrap(),
    )
    .unwrap();
    file.write_file(&source).unwrap();

    let packed = dir.join("odd_packed.safetensors");
    let options = PackOptions {
        group_size: 4,
        min_elements: 1,
        keep_raw_names: Vec::new(),
    };
    let stats = pack_checkpoint(&source, &packed, &options).unwrap();
    assert_eq!(stats.quantized_tensors, 1);
    let archive = SafeTensors::read_file(&packed).unwrap();
    // 7 cols padded to 8 -> 4 bytes/row -> 20 data bytes; 2 scales/row -> 10 scales.
    assert_eq!(archive.tensors["tensor_00000.data"].shape, vec![20]);
    assert_eq!(archive.tensors["tensor_00000.scales"].shape, vec![5, 2]);
    let restored_path = dir.join("odd_restored.safetensors");
    unpack_checkpoint(&packed, &restored_path).unwrap();
    let restored = SafeTensors::read_file(&restored_path).unwrap();
    let roundtrip = restored.tensor_f32("odd.weight").unwrap();
    assert_eq!(roundtrip.len(), 35);
    assert!(relative_error(&values, &roundtrip) < 12.0);

    let all_raw_packed = dir.join("raw_only.safetensors");
    let all_raw_options = PackOptions {
        group_size: 4,
        min_elements: 100_000,
        keep_raw_names: Vec::new(),
    };
    let raw_stats = pack_checkpoint(&source, &all_raw_packed, &all_raw_options).unwrap();
    assert_eq!(raw_stats.quantized_tensors, 0);
    let raw_restored = dir.join("raw_only_restored.safetensors");
    unpack_checkpoint(&all_raw_packed, &raw_restored).unwrap();
    assert_eq!(
        SafeTensors::read_file(&raw_restored).unwrap().tensors["odd.weight"].data,
        SafeTensors::read_file(&source).unwrap().tensors["odd.weight"].data
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rejects_overwrites_bad_options_and_unknown_raw_names() {
    let dir = temp_dir("errors");
    let source = write_sample(&dir);
    let target = dir.join("packed.safetensors");
    let options = PackOptions {
        group_size: 16,
        min_elements: 1,
        keep_raw_names: Vec::new(),
    };
    pack_checkpoint(&source, &target, &options).unwrap();
    assert!(pack_checkpoint(&source, &target, &options).is_err());
    assert!(pack_checkpoint(
        &source,
        &dir.join("new.safetensors"),
        &PackOptions {
            group_size: 3,
            ..options.clone()
        }
    )
    .is_err());
    assert!(pack_checkpoint(
        &source,
        &dir.join("new2.safetensors"),
        &PackOptions {
            keep_raw_names: vec!["missing.weight".to_string()],
            ..options.clone()
        }
    )
    .is_err());
    assert!(pack_checkpoint(
        &source,
        &dir.join("new3.safetensors"),
        &PackOptions {
            keep_raw_names: vec!["layer.bias".to_string()],
            ..options.clone()
        }
    )
    .is_err());
    assert!(pack_checkpoint(
        &dir.join("missing.safetensors"),
        &dir.join("new4.safetensors"),
        &options
    )
    .is_err());
    assert!(pack_checkpoint(&source, &dir.join("new5.bin"), &options).is_err());
    // Unpack requires a fresh output name.
    assert!(unpack_checkpoint(&target, &target).is_err());
    let existing = dir.join("existing.safetensors");
    fs::write(&existing, b"x").unwrap();
    assert!(unpack_checkpoint(&target, &existing).is_err());
    let _ = fs::remove_dir_all(dir);
}
