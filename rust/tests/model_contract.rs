use std::fs;
use std::path::PathBuf;

use openquant_rs::model::{analyze_model, inspect_model, render_analysis_text, AnalyzeOptions};
use openquant_rs::safetensors::{Dtype, SafeTensors, Tensor};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("openquant_model_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_model() -> SafeTensors {
    let mut file = SafeTensors::new();
    let mut big = Vec::new();
    let mut small = Vec::new();
    for i in 0..24 {
        big.push((i as f32 * 0.29).sin());
    }
    for i in 0..16 {
        small.push((i as f32 * 0.41).cos());
    }
    file.insert(
        "encoder.layer.1.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![6, 4], &big).unwrap(),
    )
    .unwrap();
    file.insert(
        "encoder.layer.0.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![4, 4], &small).unwrap(),
    )
    .unwrap();
    file.insert(
        "embeddings.word_embeddings.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![8, 4], &vec![0.1; 32]).unwrap(),
    )
    .unwrap();
    file.insert(
        "encoder.layer.0.bias".to_string(),
        Tensor::from_f32(Dtype::F32, vec![4], &[0.5; 4]).unwrap(),
    )
    .unwrap();
    file.insert(
        "position_ids".to_string(),
        Tensor::new(Dtype::I64, vec![2, 4], vec![0u8; 64]).unwrap(),
    )
    .unwrap();
    file
}

fn write_model(dir: &PathBuf) -> PathBuf {
    let path = dir.join("model.safetensors");
    sample_model().write_file(&path).unwrap();
    path
}

#[test]
fn inspect_model_filters_sorts_and_limits_layers() {
    let dir = temp_dir("inspect");
    let path = write_model(&dir);
    let info = inspect_model(&path, 12, "").unwrap();
    assert_eq!(info.total_tensors, 5);
    assert_eq!(info.eligible_matrices, 2);
    assert_eq!(info.layers.len(), 2);
    assert_eq!(info.layers[0].name, "encoder.layer.1.weight");
    assert_eq!(info.layers[0].shape, vec![6, 4]);
    assert_eq!(info.layers[0].dtype, "float32");
    assert_eq!(info.layers[0].parameters, 24);
    assert_eq!(info.layers[1].name, "encoder.layer.0.weight");

    let limited = inspect_model(&path, 1, "").unwrap();
    assert_eq!(limited.layers.len(), 1);
    assert_eq!(limited.eligible_matrices, 2);

    let filtered = inspect_model(&path, 12, "LAYER.0").unwrap();
    assert_eq!(filtered.eligible_matrices, 1);
    assert_eq!(filtered.layers[0].name, "encoder.layer.0.weight");

    assert!(inspect_model(&path, 0, "").is_err());
    assert!(inspect_model(&dir.join("missing.safetensors"), 1, "").is_err());
    let bad = dir.join("model.pt");
    fs::write(&bad, b"x").unwrap();
    assert!(inspect_model(&bad, 1, "").is_err());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn analyze_model_reports_all_methods_and_errors() {
    let dir = temp_dir("analyze");
    let path = write_model(&dir);
    let options = AnalyzeOptions {
        max_layers: 1,
        batch_size: 2,
        group_size: 4,
        seed: 42,
        contains: String::new(),
    };
    let report = analyze_model(&path, &options).unwrap();
    assert_eq!(report.total_checkpoint_tensors, 5);
    assert_eq!(report.eligible_matrices, 2);
    assert_eq!(report.analyzed_matrices, 1);
    assert_eq!(report.layers.len(), 1);
    let layer = &report.layers[0];
    assert_eq!(layer.name, "encoder.layer.1.weight");
    assert_eq!(layer.shape, vec![6, 4]);
    for method in ["FP32", "INT8", "INT4", "INT4_GROUP_4"] {
        assert!(
            layer.methods.contains_key(method),
            "missing method {method}"
        );
    }
    let fp32 = &layer.methods["FP32"];
    assert_eq!(fp32.weight_error_pct, 0.0);
    assert_eq!(fp32.output_error_pct, 0.0);
    assert_eq!(fp32.storage_bytes, 96);
    let int8 = &layer.methods["INT8"];
    assert_eq!(int8.storage_bytes, 48); // 24 data bytes + 6 FP32 scales
    assert!(int8.weight_error_pct > 0.0 && int8.weight_error_pct < 10.0);
    assert!(int8.output_error_pct >= 0.0 && int8.output_error_pct < 20.0);
    let group = &layer.methods["INT4_GROUP_4"];
    assert_eq!(group.storage_bytes, 36); // 12 data bytes + 6 FP32 scales
    let text = render_analysis_text(&report);
    assert!(text.contains("LAYER: encoder.layer.1.weight"));
    assert!(text.contains("INT4_GROUP_4"));
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["experiment"]["seed"], 42);
    assert_eq!(
        json["layers"][0]["methods"]["FP32"]["compression_ratio"],
        1.0
    );

    let mut bad_options = options.clone();
    bad_options.group_size = 3;
    assert!(analyze_model(&path, &bad_options).is_err());
    bad_options = options.clone();
    bad_options.contains = "does-not-exist".to_string();
    assert!(analyze_model(&path, &bad_options).is_err());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn analyze_model_rejects_non_finite_weights() {
    let dir = temp_dir("nonfinite");
    let mut file = SafeTensors::new();
    file.insert(
        "bad.weight".to_string(),
        Tensor::new(
            Dtype::F32,
            vec![2, 2],
            [1.0f32, f32::NAN, 0.0, 0.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )
        .unwrap(),
    )
    .unwrap();
    let path = dir.join("bad.safetensors");
    file.write_file(&path).unwrap();
    let options = AnalyzeOptions {
        max_layers: 1,
        batch_size: 1,
        group_size: 2,
        seed: 1,
        contains: String::new(),
    };
    assert!(analyze_model(&path, &options).is_err());
    let _ = fs::remove_dir_all(dir);
}
