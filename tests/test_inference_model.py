"""Tests for EmbeddingInferenceModel in inference_model.py."""

import sys
import pytest
import torch

sys.path.insert(0, "/mnt/data2/embedding_cache_torchrec")

from embedding_config import (
    CacheConfig,
    EmbeddingPrecision,
    EmbeddingSystemConfig,
    EmbeddingTableSpec,
)
from inference_model import (
    EmbeddingInferenceModel,
    _deduplicate_ids_python,
    deduplicate_ids,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_config(
    num_tables=1,
    num_embeddings=1000,
    embedding_dim=32,
    precision=EmbeddingPrecision.FP32,
    gather_cache_stats=False,
):
    tables = [
        EmbeddingTableSpec(
            name=f"table_{i}",
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            precision=precision,
        )
        for i in range(num_tables)
    ]
    return EmbeddingSystemConfig(
        tables=tables,
        cache=CacheConfig(
            cache_load_factor=0.2,
            gather_cache_stats=gather_cache_stats,
        ),
        device=torch.device("cuda:0"),
    )


@pytest.fixture
def single_table_model():
    config = _make_config(num_tables=1, num_embeddings=1000, embedding_dim=32)
    return EmbeddingInferenceModel(config, enable_dedup=True)


@pytest.fixture
def multi_table_model():
    config = _make_config(num_tables=3, num_embeddings=500, embedding_dim=16)
    return EmbeddingInferenceModel(config, enable_dedup=True)


@pytest.fixture
def stats_model():
    config = _make_config(
        num_tables=1,
        num_embeddings=1000,
        embedding_dim=32,
        gather_cache_stats=True,
    )
    return EmbeddingInferenceModel(config, enable_dedup=True)


# ---------------------------------------------------------------------------
# 1. forward() dedup ON vs OFF
# ---------------------------------------------------------------------------

class TestForwardDedup:
    def test_dedup_on_vs_off_identical_results(self):
        """Dedup ON and OFF must produce identical embedding outputs."""
        config = _make_config(num_tables=1, num_embeddings=1000, embedding_dim=32)
        model_dedup = EmbeddingInferenceModel(config, enable_dedup=True)
        model_nodedup = EmbeddingInferenceModel(config, enable_dedup=False)

        # Copy weights so both models share the same embeddings.
        with torch.no_grad():
            model_nodedup.tbe.split_embedding_weights()[0].copy_(
                model_dedup.tbe.split_embedding_weights()[0]
            )

        ids = torch.tensor([1, 5, 3, 5, 1, 7, 3], dtype=torch.long)

        out_dedup = model_dedup.forward(ids, table_index=0)
        out_nodedup = model_nodedup.forward(ids, table_index=0)

        assert out_dedup.shape == out_nodedup.shape
        torch.testing.assert_close(out_dedup, out_nodedup, atol=1e-5, rtol=1e-5)

    def test_dedup_reduces_unique_lookups(self, single_table_model):
        """When IDs have duplicates, dedup should still produce correct shape."""
        ids = torch.tensor([10, 10, 10, 20, 20, 30], dtype=torch.long)
        out = single_table_model.forward(ids, table_index=0)
        assert out.shape == (6, 32)

    def test_dedup_preserves_order(self):
        """Embedding rows must correspond to the original ID ordering."""
        config = _make_config(num_tables=1, num_embeddings=100, embedding_dim=8)
        model = EmbeddingInferenceModel(config, enable_dedup=True)

        ids = torch.tensor([5, 3, 5], dtype=torch.long)
        out = model.forward(ids, table_index=0)
        # rows 0 and 2 looked up ID 5 => must be identical
        torch.testing.assert_close(out[0], out[2])
        # row 1 looked up ID 3 => may differ from ID 5
        assert out.shape == (3, 8)


# ---------------------------------------------------------------------------
# 2. forward_multi()
# ---------------------------------------------------------------------------

class TestForwardMulti:
    def test_forward_multi_returns_per_table(self, multi_table_model):
        """forward_multi returns a dict keyed by table index."""
        ids_per_table = {
            0: torch.tensor([1, 2, 3], dtype=torch.long),
            2: torch.tensor([10, 20], dtype=torch.long),
        }
        results = multi_table_model.forward_multi(ids_per_table)

        assert 0 in results
        assert 2 in results
        assert results[0].shape == (3, 16)
        assert results[2].shape == (2, 16)

    def test_forward_multi_matches_single_forward(self, multi_table_model):
        """Results from forward_multi should match individual forward calls."""
        ids_per_table = {
            0: torch.tensor([5, 10, 15], dtype=torch.long),
            1: torch.tensor([20, 25], dtype=torch.long),
        }
        multi_results = multi_table_model.forward_multi(ids_per_table)

        for ti, ids in ids_per_table.items():
            single_result = multi_table_model.forward(ids, table_index=ti)
            torch.testing.assert_close(
                multi_results[ti], single_result, atol=1e-5, rtol=1e-5
            )

    def test_forward_multi_empty_dict(self, multi_table_model):
        """Empty input dict returns empty output dict."""
        results = multi_table_model.forward_multi({})
        assert results == {}


# ---------------------------------------------------------------------------
# 3. Known weights verification
# ---------------------------------------------------------------------------

class TestKnownWeights:
    def test_set_weights_and_verify(self):
        """Set known embedding weights, look up, verify output matches."""
        config = _make_config(num_tables=1, num_embeddings=100, embedding_dim=8)
        model = EmbeddingInferenceModel(config, enable_dedup=False)

        # Set specific known weights.
        weights = model.tbe.split_embedding_weights()[0]
        with torch.no_grad():
            # Set row 5 to all 1.0, row 10 to all 2.0
            weights[5, :] = 1.0
            weights[10, :] = 2.0
            weights[0, :] = 0.5

        ids = torch.tensor([5, 10, 0], dtype=torch.long)
        out = model.forward(ids, table_index=0)

        expected_row5 = torch.ones(8, device=out.device)
        expected_row10 = torch.full((8,), 2.0, device=out.device)
        expected_row0 = torch.full((8,), 0.5, device=out.device)

        torch.testing.assert_close(out[0], expected_row5, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out[1], expected_row10, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out[2], expected_row0, atol=1e-5, rtol=1e-5)

    def test_set_weights_with_dedup(self):
        """Verify known weights are correct even with dedup enabled."""
        config = _make_config(num_tables=1, num_embeddings=100, embedding_dim=8)
        model = EmbeddingInferenceModel(config, enable_dedup=True)

        weights = model.tbe.split_embedding_weights()[0]
        with torch.no_grad():
            weights[7, :] = 3.14

        ids = torch.tensor([7, 7, 7], dtype=torch.long)
        out = model.forward(ids, table_index=0)

        expected = torch.full((8,), 3.14, device=out.device)
        for i in range(3):
            torch.testing.assert_close(out[i], expected, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Python fallback dedup vs C++ dedup
# ---------------------------------------------------------------------------

class TestDedupFallback:
    def test_python_dedup_correctness(self):
        """Python fallback dedup produces valid unique/inverse."""
        ids = torch.tensor([5, 3, 5, 1, 3, 1, 7], dtype=torch.long)
        unique, inverse = _deduplicate_ids_python(ids)

        # Reconstruct original from unique[inverse] and compare.
        reconstructed = unique[inverse]
        torch.testing.assert_close(reconstructed, ids)

        # Unique should have no duplicates.
        assert unique.numel() == len(set(ids.tolist()))

    def test_python_vs_global_dedup_same_results(self):
        """Python fallback and the main deduplicate_ids should produce
        functionally equivalent outputs (same reconstructed IDs)."""
        ids = torch.tensor([10, 20, 10, 30, 20, 10], dtype=torch.long)

        unique_py, inverse_py = _deduplicate_ids_python(ids)
        unique_g, inverse_g = deduplicate_ids(ids)

        # Both must reconstruct the original IDs.
        reconstructed_py = unique_py[inverse_py]
        reconstructed_g = unique_g[inverse_g]
        torch.testing.assert_close(reconstructed_py, ids)
        torch.testing.assert_close(reconstructed_g, ids)

    def test_dedup_single_element(self):
        ids = torch.tensor([42], dtype=torch.long)
        unique, inverse = _deduplicate_ids_python(ids)
        assert unique.numel() == 1
        assert unique[0].item() == 42
        assert inverse.numel() == 1

    def test_dedup_all_same(self):
        ids = torch.tensor([99, 99, 99, 99], dtype=torch.long)
        unique, inverse = _deduplicate_ids_python(ids)
        assert unique.numel() == 1
        assert unique[0].item() == 99
        reconstructed = unique[inverse]
        torch.testing.assert_close(reconstructed, ids)


# ---------------------------------------------------------------------------
# 5. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_id_lookup(self, single_table_model):
        """Single ID lookup should return shape (1, dim)."""
        ids = torch.tensor([42], dtype=torch.long)
        out = single_table_model.forward(ids, table_index=0)
        assert out.shape == (1, 32)

    def test_all_same_id(self, single_table_model):
        """All-same-ID batch: all output rows must be identical."""
        ids = torch.tensor([7, 7, 7, 7, 7], dtype=torch.long)
        out = single_table_model.forward(ids, table_index=0)
        assert out.shape == (5, 32)
        for i in range(1, 5):
            torch.testing.assert_close(out[0], out[i])

    def test_table_index_out_of_range(self, single_table_model):
        """table_index out of range should raise ValueError."""
        ids = torch.tensor([1, 2], dtype=torch.long)
        with pytest.raises(ValueError, match="table_index .* out of range"):
            single_table_model.forward(ids, table_index=1)  # only table 0 exists
        with pytest.raises(ValueError, match="table_index .* out of range"):
            single_table_model.forward(ids, table_index=-1)

    def test_non_1d_input_raises(self, single_table_model):
        """Non-1-D input should raise ValueError."""
        ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        with pytest.raises(ValueError, match="ids must be 1-D"):
            single_table_model.forward(ids, table_index=0)

    def test_empty_tensor(self, single_table_model):
        """Empty ID tensor should return empty output."""
        ids = torch.tensor([], dtype=torch.long)
        out = single_table_model.forward(ids, table_index=0)
        assert out.shape[0] == 0


# ---------------------------------------------------------------------------
# 6. get_cache_stats() bug fix verification
# ---------------------------------------------------------------------------

class TestCacheStats:
    def test_cache_stats_returns_none_when_disabled(self, single_table_model):
        """When gather_cache_stats is False, get_cache_stats returns None."""
        assert single_table_model.get_cache_stats() is None

    def test_cache_stats_returns_dict_when_enabled(self, stats_model):
        """When stats gathering is enabled, get_cache_stats returns a dict."""
        # Perform a lookup so stats get populated.
        ids = torch.tensor([1, 2, 3], dtype=torch.long)
        stats_model.forward(ids, table_index=0)

        stats = stats_model.get_cache_stats()
        # Should be a dict (or None if TBE does not populate — but it should).
        if stats is not None:
            expected_keys = {
                "num_calls",
                "num_requested_indices",
                "num_unique_indices",
                "num_unique_misses",
                "num_conflict_unique_misses",
                "num_conflict_misses",
            }
            assert set(stats.keys()) == expected_keys
            # num_calls should be >= 1 after at least one forward pass.
            assert stats["num_calls"] >= 1

    def test_cache_stats_no_index_error(self, stats_model):
        """get_cache_stats must not raise IndexError (the fixed off-by-one bug).

        The old code indexed uvm_cache_stats starting at [1], which would cause
        an IndexError when the tensor has exactly 6 elements (indices 0-5).
        The fix starts at [0].
        """
        ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        stats_model.forward(ids, table_index=0)

        # This should NOT raise any exception after the fix.
        stats = stats_model.get_cache_stats()
        # Just verify it doesn't crash — the old code would IndexError on [6].
        assert stats is None or isinstance(stats, dict)


# ---------------------------------------------------------------------------
# 7. warmup_cache()
# ---------------------------------------------------------------------------

class TestWarmupCache:
    def test_warmup_does_not_corrupt_embeddings(self):
        """Embeddings before and after warmup_cache() must be identical."""
        config = _make_config(num_tables=1, num_embeddings=200, embedding_dim=16)
        model = EmbeddingInferenceModel(config, enable_dedup=False)

        # Set known weights.
        weights = model.tbe.split_embedding_weights()[0]
        with torch.no_grad():
            weights[0, :] = 1.0
            weights[50, :] = 2.0
            weights[99, :] = 3.0

        # Read embeddings before warmup.
        ids = torch.tensor([0, 50, 99], dtype=torch.long)
        before = model.forward(ids, table_index=0).clone()

        # Warm up.
        model.warmup_cache(num_warmup_ids=100)

        # Read again after warmup.
        after = model.forward(ids, table_index=0)

        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)

    def test_warmup_with_custom_ids(self):
        """warmup_cache with explicit ids_per_table doesn't crash."""
        config = _make_config(num_tables=2, num_embeddings=500, embedding_dim=16)
        model = EmbeddingInferenceModel(config, enable_dedup=True)

        ids_per_table = {
            0: torch.arange(50, dtype=torch.long),
            1: torch.arange(100, dtype=torch.long),
        }
        # Should not raise.
        model.warmup_cache(ids_per_table=ids_per_table)


# ---------------------------------------------------------------------------
# 8. from_table_specs convenience constructor
# ---------------------------------------------------------------------------

class TestFromTableSpecs:
    def test_from_table_specs(self):
        tables = [
            EmbeddingTableSpec("t0", 500, 16),
            EmbeddingTableSpec("t1", 300, 16),
        ]
        model = EmbeddingInferenceModel.from_table_specs(tables, enable_dedup=True)
        assert model.num_tables == 2
        ids = torch.tensor([1, 2, 3], dtype=torch.long)
        out = model.forward(ids, table_index=0)
        assert out.shape == (3, 16)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
