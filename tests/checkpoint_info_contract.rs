use std::fs;
use std::path::{Path, PathBuf};

use openquant::checkpoint_info::{inspect_int8_checkpoint, render_text, INT8_CHECKPOINT_FORMAT};
use openquant::util::file_sha256;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("openquant_int8_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_checkpoint(dir: &Path) -> (PathBuf, serde_json::Value) {
    let payload = dir.join("model.safetensors");
    fs::write(&payload, b"payload-bytes-for-int8-checkpoint").unwrap();
    let manifest = serde_json::json!({
        "format": INT8_CHECKPOINT_FORMAT,
        "tensor_file": "model.safetensors",
        "tensor_sha256": file_sha256(&payload).unwrap(),
        "tensor_keys": ["t0.weight", "t0.scale", "t2.weight", "t2.scale"],
        "layers": [
            {"path": "0", "out_features": 32, "in_features": 16, "has_bias": true},
            {"path": "2", "out_features": 8, "in_features": 32, "has_bias": false}
        ],
        "unique_compressed_layers": 2,
        "compressed_paths": 2
    });
    fs::write(
        payload.with_extension("json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    (payload, manifest)
}

fn rewrite_manifest(path: &Path, manifest: &serde_json::Value) {
    fs::write(
        path.with_extension("json"),
        serde_json::to_string(manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn validates_int8_checkpoint_and_renders_both_outputs() {
    let dir = temp_dir("valid");
    let (path, _) = write_checkpoint(&dir);
    let info = inspect_int8_checkpoint(&path).unwrap();
    assert_eq!(info.format, INT8_CHECKPOINT_FORMAT);
    assert!(info.sha256_verified);
    assert_eq!(info.metadata_validation, "PASS");
    assert_eq!(info.tensor_keys_declared, 4);
    assert_eq!(info.compressed_module_paths, 2);
    assert_eq!(info.unique_compressed_layers, 2);
    assert_eq!(info.payload_bytes, 33);
    assert_eq!(info.layers[0].path, "0");
    assert_eq!(info.layers[0].out_features, 32);
    assert!(!info.layers[1].has_bias);

    let text = render_text(&info);
    assert!(text.contains("OPENQUANT INT8 CHECKPOINT"));
    assert!(text.contains("SHA-256: PASS"));
    assert!(text.contains("Manifest structure: PASS"));
    assert!(text.contains("Compressed module paths: 2"));
    assert!(text.contains("  0: 16 -> 32"));
    assert!(text.contains("  2: 32 -> 8"));

    let json = serde_json::to_value(&info).unwrap();
    assert_eq!(json["sha256_verified"], true);
    assert_eq!(json["layers"][0]["in_features"], 16);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rejects_bad_extension_missing_files_and_corruption() {
    let dir = temp_dir("corrupt");
    let (path, manifest) = write_checkpoint(&dir);

    let bad_ext = dir.join("model.pt");
    fs::write(&bad_ext, b"x").unwrap();
    assert!(inspect_int8_checkpoint(&bad_ext).is_err());
    assert!(inspect_int8_checkpoint(&dir.join("missing.safetensors")).is_err());

    let mut with_trailing = fs::OpenOptions::new().append(true).open(&path).unwrap();
    use std::io::Write;
    with_trailing.write_all(b"modified").unwrap();
    drop(with_trailing);
    assert!(inspect_int8_checkpoint(&path).is_err());

    fs::create_dir_all(dir.join("sub")).unwrap();
    let (path2, _) = write_checkpoint(&dir.join("sub"));
    fs::remove_file(path2.with_extension("json")).unwrap();
    assert!(inspect_int8_checkpoint(&path2).is_err());

    // Restore a fresh valid checkpoint for manifest mutation tests below.
    let _ = manifest;
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rejects_every_invalid_manifest_case() {
    type ManifestMutation<'a> = (&'a str, Box<dyn Fn(&mut serde_json::Value)>);
    let mutations: Vec<ManifestMutation> = vec![
        ("wrong_format", Box::new(|m| m["format"] = "invalid".into())),
        (
            "wrong_filename",
            Box::new(|m| m["tensor_file"] = "other.safetensors".into()),
        ),
        (
            "wrong_digest",
            Box::new(|m| m["tensor_sha256"] = "0".repeat(64).into()),
        ),
        (
            "short_digest",
            Box::new(|m| m["tensor_sha256"] = "abc".into()),
        ),
        (
            "duplicate_paths",
            Box::new(|m| {
                let first = m["layers"][0].clone();
                m["layers"].as_array_mut().unwrap().push(first);
                m["compressed_paths"] = 3.into();
            }),
        ),
        (
            "invalid_dimensions",
            Box::new(|m| m["layers"][0]["in_features"] = (-1).into()),
        ),
        (
            "zero_dimensions",
            Box::new(|m| m["layers"][0]["out_features"] = 0.into()),
        ),
        (
            "non_bool_bias",
            Box::new(|m| m["layers"][0]["has_bias"] = "yes".into()),
        ),
        (
            "invalid_count",
            Box::new(|m| m["compressed_paths"] = 999.into()),
        ),
        (
            "invalid_unique",
            Box::new(|m| m["unique_compressed_layers"] = 3.into()),
        ),
        (
            "empty_tensor_keys",
            Box::new(|m| m["tensor_keys"] = serde_json::json!([])),
        ),
        (
            "duplicate_tensor_keys",
            Box::new(|m| {
                let first = m["tensor_keys"][0].clone();
                m["tensor_keys"].as_array_mut().unwrap().push(first);
            }),
        ),
        (
            "non_object",
            Box::new(|m| *m = serde_json::json!([1, 2, 3])),
        ),
    ];

    for (index, (name, mutate)) in mutations.into_iter().enumerate() {
        let dir = temp_dir(&format!("mutation_{index}"));
        let (path, mut manifest) = write_checkpoint(&dir);
        mutate(&mut manifest);
        rewrite_manifest(&path, &manifest);
        assert!(
            inspect_int8_checkpoint(&path).is_err(),
            "case {name} should have been rejected"
        );
        let _ = fs::remove_dir_all(dir);
    }
}
