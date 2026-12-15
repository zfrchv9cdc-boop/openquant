use openquant_rs::report::{benchmark_text, make_cpu_report, render_report_summary};

#[test]
fn cpu_report_contains_all_formats_and_is_deterministic() {
    let first = make_cpu_report(32, 64, 42, 16).unwrap();
    let second = make_cpu_report(32, 64, 42, 16).unwrap();
    assert_eq!(first.schema_version, 1);
    assert_eq!(first.seed, 42);
    assert_eq!(first.weights.shape, vec![32, 64]);
    assert_eq!(first.formats.len(), 4);
    assert_eq!(first.formats["FP32"].storage_bytes, 32 * 64 * 4);
    assert_eq!(first.formats["FP32"].relative_weight_error_pct, 0.0);
    assert_eq!(first.formats["INT8"].storage_bytes, 32 * 64 + 32 * 4);
    assert_eq!(first.formats["INT4"].storage_bytes, 32 * 64 / 2 + 32 * 4);
    assert_eq!(
        first.formats["INT4_GROUP_16"].storage_bytes,
        32 * 32 + 32 * 4 * 4
    );
    assert_eq!(
        first.formats["INT8"].relative_weight_error_pct,
        second.formats["INT8"].relative_weight_error_pct
    );
    assert_eq!(
        first.formats["INT4_GROUP_16"].relative_weight_error_pct,
        second.formats["INT4_GROUP_16"].relative_weight_error_pct
    );
    assert!(
        first.formats["INT4"].relative_weight_error_pct
            > first.formats["INT8"].relative_weight_error_pct
    );

    let json = serde_json::to_value(&first).unwrap();
    assert_eq!(json["device"], "cpu");
    assert_eq!(json["weights"]["dtype"], "float32");
    assert!(
        json["formats"]["INT4_GROUP_16"]["compression_ratio"]
            .as_f64()
            .unwrap()
            > 5.0
    );

    let summary = render_report_summary(&first);
    assert!(summary.contains("INT4_GROUP_16"));
    assert!(summary.contains("FP32"));
    assert!(summary.contains("0.00% saved"));

    assert!(make_cpu_report(0, 4, 1, 4).is_err());
    assert!(make_cpu_report(4, 4, 1, 3).is_err());
    assert!(make_cpu_report(4, 4, 1, 0).is_err());
}

#[test]
fn cpu_benchmark_text_matches_python_command_shape() {
    let text = benchmark_text(16, 32).unwrap();
    assert!(text.contains("Original FP32: 2,048 bytes"));
    assert!(text.contains("INT8"));
    assert!(text.contains("INT4"));
    assert!(text.contains("Storage:"));
    assert!(text.contains("Memory saved:"));
    assert!(text.contains("Relative weight error:"));
    assert!(benchmark_text(0, 1).is_err());
}
