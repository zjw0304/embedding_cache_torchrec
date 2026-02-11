"""Tests verifying CPU/GPU memory placement and UVM cache behavior.

Validates that MANAGED_CACHING embeddings reside in CPU memory (via UVM)
with only an LRU/LFU GPU cache consuming GPU VRAM, and that cache hit/miss
behaviour is correct.
"""

import gc
import sys

import pytest
import torch

sys.path.insert(0, "/mnt/data2/embedding_cache_torchrec")

from embedding_config import (
    CacheConfig,
    EmbeddingPrecision,
    EmbeddingSystemConfig,
    EmbeddingTableSpec,
    create_managed_caching_embeddings,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    CacheAlgorithm,
    EmbeddingLocation,
    PoolingMode,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.split_embedding_configs import SparseType
from inference_model import EmbeddingInferenceModel


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(
    num_embeddings=10_000,
    embedding_dim=64,
    precision=EmbeddingPrecision.FP32,
    cache_load_factor=0.2,
    gather_cache_stats=True,
):
    return EmbeddingSystemConfig(
        tables=[
            EmbeddingTableSpec(
                name="test_table",
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                precision=precision,
            )
        ],
        cache=CacheConfig(
            cache_load_factor=cache_load_factor,
            cache_algorithm=CacheAlgorithm.LRU,
            gather_cache_stats=gather_cache_stats,
        ),
    )


def _cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


# ===================================================================
# 1. Embedding placement: MANAGED_CACHING uses UVM, not pure GPU
# ===================================================================

class TestEmbeddingPlacement:
    """Ensure weight storage uses MANAGED_CACHING (UVM) not device memory."""

    def test_weights_physical_placement_is_managed_caching(self):
        """weights_physical_placements should report MANAGED_CACHING."""
        config = _make_config()
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        placements = tbe.weights_physical_placements
        assert len(placements) == 1
        assert placements[0] == EmbeddingLocation.MANAGED_CACHING

    def test_weights_stored_in_uvm_not_dev(self):
        """The bulk embedding data should be in weights_uvm; weights_dev should be empty."""
        config = _make_config(num_embeddings=10_000, embedding_dim=64)
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)

        # weights_uvm holds the actual table data
        assert tbe.weights_uvm.numel() > 0, "weights_uvm should hold the table data"

        # weights_dev should be empty (no pure-GPU storage)
        assert tbe.weights_dev.numel() == 0, "weights_dev should be empty for MANAGED_CACHING"

    def test_weights_uvm_size_matches_table(self):
        """weights_uvm element count should match num_embeddings * dim."""
        num_embeddings, dim = 20_000, 128
        config = _make_config(num_embeddings=num_embeddings, embedding_dim=dim)
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        expected_numel = num_embeddings * dim
        assert tbe.weights_uvm.numel() == expected_numel

    def test_lxu_cache_weights_on_gpu(self):
        """The GPU cache tensor (lxu_cache_weights) should be on cuda."""
        config = _make_config()
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        assert tbe.lxu_cache_weights.is_cuda, "GPU cache should be on CUDA device"


# ===================================================================
# 2. GPU memory scales with cache size, NOT table size
# ===================================================================

class TestGPUMemoryScaling:
    """GPU VRAM usage should be proportional to cache, not the full table."""

    def test_gpu_memory_less_than_table_size(self):
        """GPU memory delta should be much less than the full table size."""
        _cleanup()
        num_embeddings, dim = 50_000, 64
        table_bytes = num_embeddings * dim * 4  # FP32

        before = torch.cuda.memory_allocated()
        config = _make_config(
            num_embeddings=num_embeddings, embedding_dim=dim, cache_load_factor=0.2,
        )
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        after = torch.cuda.memory_allocated()
        delta = after - before

        # GPU delta should be well under 50% of table size for 20% cache
        assert delta < table_bytes * 0.5, (
            f"GPU delta {delta} is too close to table size {table_bytes}; "
            f"embeddings may be on GPU instead of UVM"
        )

    def test_gpu_memory_scales_with_cache_load_factor(self):
        """Doubling cache_load_factor should roughly double GPU memory delta."""
        _cleanup()
        num_embeddings, dim = 50_000, 64

        deltas = {}
        for factor in [0.1, 0.2, 0.4]:
            _cleanup()
            before = torch.cuda.memory_allocated()
            config = _make_config(
                num_embeddings=num_embeddings,
                embedding_dim=dim,
                cache_load_factor=factor,
                gather_cache_stats=False,
            )
            tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
            after = torch.cuda.memory_allocated()
            deltas[factor] = after - before
            del tbe

        # factor 0.4 should use ~4x the GPU memory of factor 0.1
        ratio = deltas[0.4] / deltas[0.1]
        assert ratio > 2.5, (
            f"GPU memory ratio (0.4 vs 0.1) = {ratio:.2f}; "
            f"expected >2.5 if GPU scales with cache"
        )
        assert ratio < 6.0, (
            f"GPU memory ratio (0.4 vs 0.1) = {ratio:.2f}; unexpectedly high"
        )

    def test_cache_tensor_rows_scale_with_load_factor(self):
        """lxu_cache_weights row count should grow with cache_load_factor."""
        num_embeddings = 50_000
        rows = {}
        for factor in [0.1, 0.2, 0.4]:
            config = _make_config(
                num_embeddings=num_embeddings, cache_load_factor=factor,
                gather_cache_stats=False,
            )
            tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
            rows[factor] = tbe.lxu_cache_weights.shape[0]
            del tbe

        # Cache rows for 0.4 should be at least 3x cache rows for 0.1
        ratio = rows[0.4] / rows[0.1]
        assert ratio > 2.5, (
            f"Cache row ratio (0.4/0.1) = {ratio:.2f}, expected >2.5"
        )


# ===================================================================
# 3. Table data is NOT on GPU device memory (it is in UVM / CPU side)
# ===================================================================

class TestTableNotOnGPU:
    """The full table should be in UVM (CPU-backed), not GPU device memory.

    UVM (Unified Virtual Memory) uses CUDA managed memory that is physically
    on the host (CPU RAM) but lazily paged by the GPU driver. Because the
    driver manages pages outside the normal process heap the RSS measurement
    is unreliable for UVM. Instead we confirm:
      1. weights_uvm has the expected element count (table data is allocated).
      2. GPU allocated memory is far below the table size (data is NOT in
         GPU device memory).
      3. weights_dev is empty (no HBM-resident copy).
    Together these prove data lives in CPU-backed UVM, not on the GPU.
    """

    def test_uvm_holds_full_table_data(self):
        """weights_uvm element count should equal full table."""
        num_embeddings, dim = 500_000, 128
        config = _make_config(num_embeddings=num_embeddings, embedding_dim=dim)
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)

        expected = num_embeddings * dim
        assert tbe.weights_uvm.numel() == expected, (
            f"weights_uvm numel {tbe.weights_uvm.numel()} != expected {expected}"
        )

    def test_gpu_allocated_far_below_table_size(self):
        """torch.cuda.memory_allocated delta should be <<  table size."""
        _cleanup()
        num_embeddings, dim = 500_000, 128
        table_bytes = num_embeddings * dim * 4  # FP32

        before = torch.cuda.memory_allocated()
        config = _make_config(
            num_embeddings=num_embeddings, embedding_dim=dim, cache_load_factor=0.2,
        )
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        after = torch.cuda.memory_allocated()
        delta = after - before

        # GPU should hold only the cache (~20%) plus overhead, far below 50%
        assert delta < table_bytes * 0.5, (
            f"GPU delta {delta/1e6:.1f} MB >= 50% of table {table_bytes/1e6:.1f} MB; "
            f"data may be on GPU"
        )

    def test_weights_dev_empty(self):
        """weights_dev should be empty for MANAGED_CACHING."""
        num_embeddings, dim = 500_000, 128
        config = _make_config(num_embeddings=num_embeddings, embedding_dim=dim)
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        assert tbe.weights_dev.numel() == 0


# ===================================================================
# 4. Cache hit / miss behaviour
# ===================================================================

class TestCacheBehavior:
    """Verify LRU cache hit rates behave correctly."""

    def _make_tbe(self, num_embeddings=10_000, cache_load_factor=0.5):
        config = _make_config(
            num_embeddings=num_embeddings,
            cache_load_factor=cache_load_factor,
            gather_cache_stats=True,
        )
        return create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)

    @staticmethod
    def _lookup(tbe, ids):
        """Single-table lookup for a 1-D tensor of IDs."""
        indices = ids.long().cuda()
        offsets = torch.tensor([0, len(ids)], dtype=torch.long, device="cuda")
        return tbe(indices, offsets)

    @staticmethod
    def _get_miss_count(tbe):
        stats = tbe.uvm_cache_stats.cpu()
        # stats layout: [reserved, num_requested, num_unique, num_misses, ...]
        return stats[3].item()

    def test_repeated_ids_increase_hit_rate(self):
        """Looking up the same IDs twice: first has misses, second should be
        a full cache hit."""
        tbe = self._make_tbe()
        ids = torch.arange(100, dtype=torch.long)

        # First lookup -- cold cache, expect misses
        tbe.reset_uvm_cache_stats()
        self._lookup(tbe, ids)
        torch.cuda.synchronize()
        misses_first = self._get_miss_count(tbe)

        # Second lookup -- same IDs, should all be cached
        tbe.reset_uvm_cache_stats()
        self._lookup(tbe, ids)
        torch.cuda.synchronize()
        misses_second = self._get_miss_count(tbe)

        assert misses_first > 0, "First lookup should have cache misses"
        assert misses_second == 0, (
            f"Second lookup should have 0 misses (got {misses_second})"
        )

    def test_fresh_random_ids_cause_misses(self):
        """Each batch of completely new random IDs should miss the cache."""
        tbe = self._make_tbe(num_embeddings=100_000, cache_load_factor=0.01)
        rng = torch.Generator().manual_seed(42)

        total_misses = 0
        total_requested = 0
        for _ in range(5):
            ids = torch.randint(0, 100_000, (500,), generator=rng)
            tbe.reset_uvm_cache_stats()
            self._lookup(tbe, ids)
            torch.cuda.synchronize()
            stats = tbe.uvm_cache_stats.cpu()
            total_misses += stats[3].item()
            total_requested += stats[2].item()

        # With a tiny cache (1%) and random IDs, most lookups should miss.
        miss_rate = total_misses / total_requested if total_requested > 0 else 0
        assert miss_rate > 0.3, (
            f"Miss rate {miss_rate:.2f} too low for random IDs with 1% cache"
        )

    def test_warmup_then_same_ids_high_hit_rate(self):
        """After warming up sequential IDs, those same IDs should be cached."""
        tbe = self._make_tbe(num_embeddings=10_000, cache_load_factor=0.5)
        warmup_ids = torch.arange(500, dtype=torch.long)

        # Warmup pass
        self._lookup(tbe, warmup_ids)
        torch.cuda.synchronize()

        # Now query the same IDs again
        tbe.reset_uvm_cache_stats()
        self._lookup(tbe, warmup_ids)
        torch.cuda.synchronize()
        misses = self._get_miss_count(tbe)
        assert misses == 0, f"Expected 0 misses after warmup, got {misses}"


# ===================================================================
# 5. INT8 with IntNBitTableBatchedEmbeddingBagsCodegen
# ===================================================================

class TestINT8InferenceTBE:
    """Validate INT8 quantised inference TBE memory placement."""

    @staticmethod
    def _make_int8_tbe(num_embeddings=10_000, embedding_dim=64, cache_load_factor=0.2):
        tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    "int8_table",
                    num_embeddings,
                    embedding_dim,
                    SparseType.INT8,
                    EmbeddingLocation.MANAGED_CACHING,
                ),
            ],
            device=torch.device("cuda:0"),
            cache_load_factor=cache_load_factor,
            cache_algorithm=CacheAlgorithm.LRU,
        )
        tbe.fill_random_weights()
        return tbe

    def test_fill_random_weights_data_in_uvm(self):
        """After fill_random_weights(), data should be in weights_uvm (UVM/CPU)."""
        tbe = self._make_int8_tbe()
        assert tbe.weights_uvm.numel() > 0, "weights_uvm should contain INT8 data"
        assert tbe.weights_dev.numel() == 0, "weights_dev should be empty for MANAGED_CACHING"

    def test_int8_gpu_cache_on_cuda(self):
        """The GPU cache for INT8 should be on CUDA."""
        tbe = self._make_int8_tbe()
        assert tbe.lxu_cache_weights.is_cuda

    def test_int8_gpu_memory_scales_with_cache_load_factor(self):
        """INT8 GPU memory should scale with cache_load_factor, not table size."""
        _cleanup()
        num_embeddings, dim = 50_000, 64

        deltas = {}
        for factor in [0.1, 0.2, 0.4]:
            _cleanup()
            before = torch.cuda.memory_allocated()
            tbe = self._make_int8_tbe(
                num_embeddings=num_embeddings,
                embedding_dim=dim,
                cache_load_factor=factor,
            )
            after = torch.cuda.memory_allocated()
            deltas[factor] = after - before
            del tbe

        ratio = deltas[0.4] / deltas[0.1]
        assert ratio > 2.0, (
            f"INT8 GPU memory ratio (0.4/0.1) = {ratio:.2f}; expected >2.0"
        )

    def test_int8_gpu_memory_well_below_table_size(self):
        """GPU memory for INT8 table should be much less than full table size."""
        _cleanup()
        num_embeddings, dim = 100_000, 64
        # INT8: 1 byte per element + 4 bytes scale/bias per row
        table_bytes = num_embeddings * (dim + 4)

        before = torch.cuda.memory_allocated()
        tbe = self._make_int8_tbe(
            num_embeddings=num_embeddings,
            embedding_dim=dim,
            cache_load_factor=0.2,
        )
        after = torch.cuda.memory_allocated()
        delta = after - before

        assert delta < table_bytes * 0.5, (
            f"INT8 GPU delta {delta} too close to table size {table_bytes}; "
            f"data may be on GPU"
        )


# ===================================================================
# 6. EmbeddingInferenceModel integration with cache stats
# ===================================================================

class TestModelCacheIntegration:
    """Verify that the EmbeddingInferenceModel correctly wraps TBE cache."""

    def test_model_uses_managed_caching(self):
        """Model's TBE should use MANAGED_CACHING placement."""
        config = _make_config(gather_cache_stats=True)
        model = EmbeddingInferenceModel(config, enable_dedup=False)
        placements = model.tbe.weights_physical_placements
        assert placements[0] == EmbeddingLocation.MANAGED_CACHING

    def test_model_get_cache_stats(self):
        """get_cache_stats() should return a dict after a forward pass."""
        config = _make_config(gather_cache_stats=True)
        model = EmbeddingInferenceModel(config, enable_dedup=False)
        ids = torch.arange(50, dtype=torch.long)
        with torch.no_grad():
            model(ids, table_index=0)
        stats = model.get_cache_stats()
        assert stats is not None
        assert "num_calls" in stats
        assert "num_unique_misses" in stats

    def test_model_warmup_populates_cache(self):
        """warmup_cache() should fill the cache so subsequent lookups hit."""
        config = _make_config(
            num_embeddings=10_000,
            cache_load_factor=0.5,
            gather_cache_stats=True,
        )
        model = EmbeddingInferenceModel(config, enable_dedup=False)
        warmup_ids = torch.arange(200, dtype=torch.long)
        model.warmup_cache(ids_per_table={0: warmup_ids})

        # Reset stats, then query the same IDs
        model.tbe.reset_uvm_cache_stats()
        with torch.no_grad():
            model(warmup_ids, table_index=0)
        torch.cuda.synchronize()

        stats = model.get_cache_stats()
        assert stats is not None
        assert stats["num_unique_misses"] == 0, (
            f"Expected 0 misses after warmup, got {stats['num_unique_misses']}"
        )


# ===================================================================
# 7. Multiple tables
# ===================================================================

class TestMultiTable:
    """Memory placement for configs with multiple embedding tables."""

    def test_multi_table_all_managed_caching(self):
        """All tables should use MANAGED_CACHING."""
        tables = [
            EmbeddingTableSpec(f"t{i}", num_embeddings=5000, embedding_dim=64)
            for i in range(3)
        ]
        config = EmbeddingSystemConfig(
            tables=tables,
            cache=CacheConfig(cache_load_factor=0.2),
        )
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        for p in tbe.weights_physical_placements:
            assert p == EmbeddingLocation.MANAGED_CACHING

    def test_multi_table_gpu_memory_bounded(self):
        """GPU memory should be bounded by cache, not total of all tables."""
        _cleanup()
        tables = [
            EmbeddingTableSpec(f"t{i}", num_embeddings=50_000, embedding_dim=64)
            for i in range(4)
        ]
        total_table_bytes = 4 * 50_000 * 64 * 4  # ~51.2 MB

        before = torch.cuda.memory_allocated()
        config = EmbeddingSystemConfig(
            tables=tables,
            cache=CacheConfig(cache_load_factor=0.1),
        )
        tbe = create_managed_caching_embeddings(config, pooling_mode=PoolingMode.NONE)
        after = torch.cuda.memory_allocated()
        delta = after - before

        # With 10% cache, GPU should use well under 30% of total table size
        assert delta < total_table_bytes * 0.3, (
            f"Multi-table GPU delta {delta} too large vs total {total_table_bytes}"
        )
