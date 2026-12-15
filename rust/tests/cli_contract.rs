use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use openquant_rs::safetensors::{Dtype, SafeTensors, Tensor};
use openquant_rs::util::file_sha256;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("openquant_cli_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_openquant")
}

fn run(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().unwrap()
}

fn run_ok(args: &[&str]) -> String {
    let output = run(args);
    assert!(
        output.status.success(),
        "command {args:?} failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn write_model_and_checkpoint(dir: &Path) -> (PathBuf, PathBuf) {
    let model_path = dir.join("model.safetensors");
    let mut file = SafeTensors::new();
    let a: Vec<f32> = (0..128).map(|i| (i as f32 * 0.17).sin() * 0.8).collect();
    let b: Vec<f32> = (0..64).map(|i| (i as f32 * 0.31).cos() * 0.6).collect();
    file.insert(
        "encoder.layer.1.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![16, 8], &a).unwrap(),
    )
    .unwrap();
    file.insert(
        "encoder.layer.0.weight".to_string(),
        Tensor::from_f32(Dtype::F16, vec![8, 8], &b).unwrap(),
    )
    .unwrap();
    file.insert(
        "embeddings.word_embeddings.weight".to_string(),
        Tensor::from_f32(Dtype::F32, vec![8, 8], &vec![0.1; 64]).unwrap(),
    )
    .unwrap();
    file.write_file(&model_path).unwrap();

    let ckpt_path = dir.join("int8.safetensors");
    fs::write(&ckpt_path, b"int8-payload").unwrap();
    let manifest = serde_json::json!({
        "format": "openquant-torch-int8-v1",
        "tensor_file": "int8.safetensors",
        "tensor_sha256": file_sha256(&ckpt_path).unwrap(),
        "tensor_keys": ["t0.weight", "t0.scale"],
        "layers": [{"path": "", "out_features": 8, "in_features": 16, "has_bias": true}],
        "unique_compressed_layers": 1,
        "compressed_paths": 1
    });
    fs::write(
        ckpt_path.with_extension("json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    (model_path, ckpt_path)
}

#[test]
fn version_and_help_work() {
    let version = run_ok(&["--version"]);
    assert!(version.to_lowercase().contains("openquant"));
    assert!(version.contains("0.7.0"));
    let help = run_ok(&["--help"]);
    for command in [
        "pack",
        "unpack",
        "inspect",
        "checkpoint-info",
        "inspect-model",
        "analyze-model",
        "cpu",
        "report",
    ] {
        assert!(help.contains(command), "help is missing {command}");
    }
}

#[test]
fn pack_inspect_unpack_via_cli_with_keep_raw() {
    let dir = temp_dir("pack");
    let (model, _) = write_model_and_checkpoint(&dir);
    let packed = dir.join("packed.safetensors");
    let restored = dir.join("restored.safetensors");
    let model_s = model.to_str().unwrap();
    let packed_s = packed.to_str().unwrap();
    let restored_s = restored.to_str().unwrap();

    let pack_out = run_ok(&[
        "pack",
        "--input",
        model_s,
        "--output",
        packed_s,
        "--group-size",
        "16",
        "--min-elements",
        "1",
        "--keep-raw",
        "encoder.layer.0.weight",
    ]);
    let stats: serde_json::Value = serde_json::from_str(&pack_out).unwrap();
    assert_eq!(stats["quantized_tensors"], 2);
    assert_eq!(stats["total_tensors"], 3);
    assert_eq!(stats["preserved_raw_weight_count"], 1);
    assert_eq!(stats["quantization_backend"], "rust");

    let inspect_json = run_ok(&["inspect", "--input", packed_s, "--json"]);
    let inspection: serde_json::Value = serde_json::from_str(&inspect_json).unwrap();
    assert_eq!(inspection["format"], "openquant-int4-checkpoint-v1");
    assert_eq!(inspection["quantized_count"], 2);
    assert_eq!(
        inspection["preserved_raw_names"],
        serde_json::json!(["encoder.layer.0.weight"])
    );
    let inspect_text = run_ok(&["inspect", "--input", packed_s]);
    assert!(inspect_text.contains("OPENQUANT INT4 CHECKPOINT"));
    assert!(inspect_text.contains("Quantized tensors: 2 / 3"));

    let unpack_out = run_ok(&["unpack", "--input", packed_s, "--output", restored_s]);
    let unpacked: serde_json::Value = serde_json::from_str(&unpack_out).unwrap();
    assert_eq!(unpacked["restored_tensors"], 3);
    let actual = SafeTensors::read_file(&restored).unwrap();
    let source = SafeTensors::read_file(&model).unwrap();
    assert_eq!(
        actual.tensors["encoder.layer.0.weight"].data,
        source.tensors["encoder.layer.0.weight"].data
    );
    assert_eq!(
        actual.tensors["embeddings.word_embeddings.weight"].data,
        source.tensors["embeddings.word_embeddings.weight"].data
    );
    assert_eq!(actual.tensors["encoder.layer.1.weight"].dtype, Dtype::F32);

    // Runtime errors exit non-zero with a readable message.
    let failed = run(&["pack", "--input", model_s, "--output", packed_s]);
    assert!(!failed.status.success());
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("error:"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn checkpoint_info_model_and_analysis_commands() {
    let dir = temp_dir("inspect");
    let (model, ckpt) = write_model_and_checkpoint(&dir);
    let model_s = model.to_str().unwrap();
    let ckpt_s = ckpt.to_str().unwrap();

    let text = run_ok(&["checkpoint-info", "--input", ckpt_s]);
    assert!(text.contains("SHA-256: PASS"));
    assert!(text.contains("  <root>: 16 -> 8"));
    let json_out = run_ok(&["checkpoint-info", "--input", ckpt_s, "--json"]);
    let info: serde_json::Value = serde_json::from_str(&json_out).unwrap();
    assert_eq!(info["sha256_verified"], true);
    assert_eq!(info["compressed_module_paths"], 1);

    let inspected = run_ok(&["inspect-model", "--input", model_s, "--limit", "1"]);
    assert!(inspected.contains("Checkpoint tensors: 3"));
    assert!(inspected.contains("Eligible matrices: 2"));
    assert!(inspected.contains("encoder.layer.1.weight [16, 8] float32"));
    assert!(!inspected.contains("embeddings"));

    let report_path = dir.join("reports").join("analysis.json");
    let analysis = run_ok(&[
        "analyze-model",
        "--input",
        model_s,
        "--max-layers",
        "1",
        "--batch-size",
        "2",
        "--group-size",
        "8",
        "--output",
        report_path.to_str().unwrap(),
    ]);
    assert!(analysis.contains("LAYER: encoder.layer.1.weight"));
    assert!(analysis.contains("INT4_GROUP_8"));
    assert!(analysis.contains("Report saved:"));
    let report: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(report["analyzed_matrices"], 1);
    assert_eq!(
        report["layers"][0]["methods"]["FP32"]["weight_error_pct"],
        0.0
    );

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn cpu_report_and_cpu_commands() {
    let dir = temp_dir("report");
    let report_path = dir.join("nested").join("cpu.json");
    let out = run_ok(&[
        "report",
        "--rows",
        "16",
        "--cols",
        "32",
        "--seed",
        "7",
        "--group-size",
        "8",
        "--output",
        report_path.to_str().unwrap(),
    ]);
    assert!(out.contains("Report saved:"));
    assert!(out.contains("INT4_GROUP_8"));
    assert!(out.contains("% saved"));
    let report: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(report["seed"], 7);
    assert_eq!(report["formats"]["FP32"]["storage_bytes"], 2048);
    assert_eq!(report["formats"]["INT8"]["storage_bytes"], 576);

    let cpu_out = run_ok(&["cpu", "--rows", "8", "--cols", "16"]);
    assert!(cpu_out.contains("Original FP32: 512 bytes"));
    assert!(cpu_out.contains("INT8"));
    assert!(cpu_out.contains("INT4"));
    let _ = fs::remove_dir_all(dir);
}
