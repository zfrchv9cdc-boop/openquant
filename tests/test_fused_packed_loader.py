import os
from pathlib import Path

import pytest
import torch

from openquant.inference_v07 import load_packed_model
from openquant.research_fused_bert_embeddings import ResearchFusedBertEmbeddings


ARCHIVE = Path(__file__).resolve().parents[1] / "models" / "minilm" / "minilm_int4_g32.safetensors"


def test_loader_rejects_invalid_fusion_options_before_opening_checkpoint(tmp_path):
    missing = tmp_path / "missing.safetensors"
    with pytest.raises(ValueError, match="trusted_indices=True requires"):
        load_packed_model(missing, trusted_indices=True)
    with pytest.raises(ValueError, match="must be booleans"):
        load_packed_model(missing, fuse_embeddings=1)


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="local MiniLM INT4 archive is not installed")
def test_loader_default_is_unchanged_and_opt_in_falls_back_on_cpu():
    original, original_counts = load_packed_model(ARCHIVE)
    fused, fused_counts = load_packed_model(ARCHIVE, fuse_embeddings=True)
    assert original_counts == fused_counts == {"linear": 37, "embedding": 2}
    assert not isinstance(original.embeddings, ResearchFusedBertEmbeddings)
    assert isinstance(fused.embeddings, ResearchFusedBertEmbeddings)
    assert fused.embeddings.trusted_indices is False

    input_ids = torch.tensor([[101, 2023, 2003, 102, 0]], dtype=torch.long)
    token_type_ids = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.long)
    with torch.inference_mode():
        expected = original.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        actual = fused.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
    assert fused.embeddings.last_dispatch == "fallback"
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("OPENQUANT_RUN_GPU_RESEARCH") != "1",
    reason="loader CUDA Graph checks require explicit opt-in and an idle GPU",
)
@pytest.mark.skipif(not ARCHIVE.is_file(), reason="local MiniLM INT4 archive is not installed")
def test_loader_fused_cuda_graph_and_safe_untrusted_graph_fallback():
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    baseline, _ = load_packed_model(ARCHIVE)
    trusted, _ = load_packed_model(ARCHIVE, fuse_embeddings=True, trusted_indices=True)
    safe, _ = load_packed_model(ARCHIVE, fuse_embeddings=True)
    baseline = baseline.cuda().eval()
    trusted = trusted.cuda().eval()
    safe = safe.cuda().eval()
    static_ids = torch.tensor([[101, 2023, 2003, 102]], device="cuda")
    type_ids = torch.tensor([[0, 0, 1, 1]], device="cuda")

    with torch.inference_mode():
        expected = baseline.embeddings(input_ids=static_ids, token_type_ids=type_ids)
        actual = trusted.embeddings(input_ids=static_ids, token_type_ids=type_ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)

        for _ in range(3):
            trusted.embeddings(input_ids=static_ids, token_type_ids=type_ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = trusted.embeddings(input_ids=static_ids, token_type_ids=type_ids)
        changed_ids = static_ids.clone()
        changed_ids[0, 1] = 2004
        static_ids.copy_(changed_ids)
        graph.replay()
        torch.cuda.synchronize()
        expected_changed = baseline.embeddings(input_ids=static_ids, token_type_ids=type_ids)
        torch.testing.assert_close(captured, expected_changed, rtol=0, atol=1e-4)

        safe_static = static_ids.clone()
        for _ in range(3):
            safe.embeddings(input_ids=safe_static, token_type_ids=type_ids)
        safe_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(safe_graph):
            safe_captured = safe.embeddings(input_ids=safe_static, token_type_ids=type_ids)
        assert safe.embeddings.last_dispatch == "fallback"
        safe_graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(safe_captured, expected_changed, rtol=0, atol=0)

        invalid_ids = static_ids.clone()
        invalid_ids[0, 0] = safe.embeddings.base.word_embeddings.num_embeddings
        with pytest.raises(ValueError, match="input_ids values"):
            safe.embeddings(input_ids=invalid_ids, token_type_ids=type_ids)
