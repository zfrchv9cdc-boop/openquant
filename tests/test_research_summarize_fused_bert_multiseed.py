import pytest

from research_summarize_fused_bert_multiseed import summarize_reports


def report(seed, graph_deltas, request_deltas, *, audit="audit-sha"):
    shape = [1, 16]
    return {
        "model_id": "test/minilm",
        "model_revision": "revision-1",
        "dataset": "mteb/sts13-sts",
        "dataset_revision": "dataset-revision",
        "dataset_overlap_audit_sha256": audit,
        "seed": seed,
        "results": [{
            "shape": shape,
            "graph_delta_vs_openquant": {"fused_full_embeddings": {
                "paired_delta_samples_ms": graph_deltas}},
            "cuda_graph": {
                "openquant": {"median_ms": 1.0},
                "fused_full_embeddings": {"median_ms": 0.8},
            },
            "text_to_ready_embedding_wall": {
                "paired_delta_vs_openquant": {"fused_full_embeddings": {
                    "paired_delta_samples_ms": request_deltas}},
                "results": {
                    "openquant": {"median_ms": 2.0},
                    "fused_full_embeddings": {"median_ms": 1.8},
                },
            },
        }],
        "quality": {
            "baseline_task_spearman": 0.8,
            "candidate_task_spearman": 0.8001,
            "component_bootstrap_candidate_minus_baseline": {
                "spearman_delta": 0.0001,
                "spearman_delta_component_bootstrap_95pct": [-0.001, 0.0012],
            },
        },
    }


def test_summary_uses_seeded_paired_samples_and_is_reproducible(tmp_path):
    first = tmp_path / "seed-a.json"
    second = tmp_path / "seed-b.json"
    first.write_text(__import__("json").dumps(report(11, [-0.2, -0.1, -0.3],
                                                       [-0.4, -0.2, -0.3])))
    second.write_text(__import__("json").dumps(report(12, [-0.4, -0.3, -0.2],
                                                        [-0.5, -0.4, -0.3])))

    left = summarize_reports([first, second], seed=5, bootstrap_draws=1000)
    right = summarize_reports([first, second], seed=5, bootstrap_draws=1000)
    graph = left["models"][0]["shapes"][0]["timing"]["full_encoder_cuda_graph"]
    request = left["models"][0]["shapes"][0]["timing"]["text_to_cpu_request"]

    assert left == right
    assert left["models"][0]["seeds"] == [11, 12]
    assert graph["median_paired_delta_ms"] == -0.25
    assert graph["all_seed_medians_faster"] is True
    assert graph["median_latency_reduction_percent_across_seeds"] == pytest.approx(20.0)
    assert request["median_paired_delta_ms"] == -0.35
    assert request["hierarchical_bootstrap_95pct_ms"][1] < 0


def test_summary_rejects_duplicate_seeds_and_nonfinite_samples(tmp_path):
    one = tmp_path / "one.json"
    two = tmp_path / "two.json"
    import json

    one.write_text(json.dumps(report(1, [-0.2, -0.1, -0.3], [-0.2, -0.1, -0.3])))
    two.write_text(json.dumps(report(1, [-0.2, -0.1, -0.3], [-0.2, -0.1, -0.3])))
    with pytest.raises(ValueError, match="duplicate"):
        summarize_reports([one, two], bootstrap_draws=1000)

    two.write_text(json.dumps(report(2, [-0.2, float("nan"), -0.3],
                                     [-0.2, -0.1, -0.3])))
    with pytest.raises(ValueError, match="non-finite"):
        summarize_reports([one, two], bootstrap_draws=1000)
