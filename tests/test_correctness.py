"""
Correctness tests for FBGEMM TBE embedding lookups.

Verifies that:
- Training TBE (FP32/FP16) returns exact expected values for known weights
- Inference TBE (INT8) returns values within quantization tolerance
- MANAGED_CACHING and DEVICE modes produce identical results
- Duplicate IDs, first/last row, and edge cases work correctly
"""

import struct
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, "/mnt/data2/embedding_cache_torchrec")

from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    CacheAlgorithm,
    ComputeDevice,
    EmbeddingLocation,
    PoolingMode,
    SplitTableBatchedEmbeddingBagsCodegen,
)

from embedding_config import (
    CacheConfig,
    EmbeddingPrecision,
    EmbeddingSystemConfig,
    EmbeddingTableSpec,
    create_managed_caching_embeddings,
)
from inference_model import EmbeddingInferenceModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_ROWS = 32
EMBEDDING_DIM = 16
DEVICE = torch.device("cuda:0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_training_tbe(
    num_rows: int,
    dim: int,
    location: EmbeddingLocation,
    precision: SparseType = SparseType.FP32,
) -> SplitTableBatchedEmbeddingBagsCodegen:
    """Create a single-table training TBE with PoolingMode.NONE."""
    kwargs = {}
    if location == EmbeddingLocation.MANAGED_CACHING:
        kwargs["cache_algorithm"] = CacheAlgorithm.LRU
        kwargs["cache_load_factor"] = 0.5
    tbe = SplitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            (num_rows, dim, location, ComputeDevice.CUDA),
        ],
        weights_precision=precision,
        pooling_mode=PoolingMode.NONE,
        device=DEVICE,
        **kwargs,
    )
    return tbe


def _set_training_weights_known(tbe, num_rows, dim):
    """Set weights so that row[i][j] = i + j * 0.01."""
    weights = tbe.split_embedding_weights()
    w = weights[0]
    with torch.no_grad():
        for i in range(num_rows):
            for j in range(dim):
                w[i, j] = float(i) + float(j) * 0.01


def _expected_row(row_idx: int, dim: int) -> torch.Tensor:
    """Return the expected embedding vector for row_idx."""
    return torch.tensor(
        [float(row_idx) + float(j) * 0.01 for j in range(dim)],
        dtype=torch.float32,
    )


def _lookup_training_tbe(tbe, ids):
    """Single-table lookup with PoolingMode.NONE."""
    indices = ids.long().to(DEVICE)
    offsets = torch.tensor([0, len(ids)], dtype=torch.long, device=DEVICE)
    return tbe(indices, offsets)


def _create_int8_tbe(
    num_rows: int,
    dim: int,
    location: EmbeddingLocation,
) -> IntNBitTableBatchedEmbeddingBagsCodegen:
    """Create a single-table INT8 inference TBE."""
    kwargs = {}
    if location == EmbeddingLocation.MANAGED_CACHING:
        kwargs["cache_algorithm"] = CacheAlgorithm.LRU
        kwargs["cache_load_factor"] = 0.5
    tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            ("table_0", num_rows, dim, SparseType.INT8, location),
        ],
        pooling_mode=PoolingMode.SUM,
        device=DEVICE,
        **kwargs,
    )
    tbe.fill_random_weights()
    return tbe


def _set_int8_weights_known(tbe, num_rows, dim, scale=1.0, bias=0.0):
    """Set INT8 weights with known scale, bias, and data.

    Each row i has all int8 elements equal to i.
    Dequantized output: scale * i + bias for every column.
    """
    weights = tbe.split_embedding_weights()
    w_data, w_scale_bias = weights[0]

    new_data = torch.zeros(num_rows, dim, dtype=torch.uint8)
    new_sb = torch.zeros(num_rows, 4, dtype=torch.uint8)

    for i in range(num_rows):
        val = min(i, 255)
        new_data[i, :] = val
        sb_bytes = struct.pack("<ee", np.float16(scale), np.float16(bias))
        for j, b in enumerate(sb_bytes):
            new_sb[i, j] = b

    w_data.copy_(new_data.to(w_data.device))
    w_scale_bias.copy_(new_sb.to(w_scale_bias.device))


def _lookup_int8_tbe(tbe, ids):
    """Single-table INT8 lookup (SUM pooling, one index per bag)."""
    indices = ids.long().to(DEVICE)
    # One index per bag -> offsets = [0, 1, 2, ..., N]
    offsets = torch.arange(len(ids) + 1, dtype=torch.long, device=DEVICE)
    return tbe(indices, offsets)


# ===================================================================
# FP32 Training TBE Tests
# ===================================================================


class TestFP32TrainingTBE:
    """Tests for SplitTableBatchedEmbeddingBagsCodegen with FP32 on DEVICE."""

    def setup_method(self):
        self.tbe = _create_training_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE, SparseType.FP32)
        _set_training_weights_known(self.tbe, NUM_ROWS, EMBEDDING_DIM)

    def test_single_row_lookup(self):
        """Look up a single known row and verify exact match."""
        ids = torch.tensor([5])
        result = _lookup_training_tbe(self.tbe, ids)
        expected = _expected_row(5, EMBEDDING_DIM).to(DEVICE)
        assert result.shape == (1, EMBEDDING_DIM)
        assert torch.allclose(result[0], expected, atol=1e-6)

    def test_multiple_rows(self):
        """Look up multiple rows and verify each."""
        ids = torch.tensor([0, 3, 7, 15, 31])
        result = _lookup_training_tbe(self.tbe, ids)
        assert result.shape == (5, EMBEDDING_DIM)
        for idx_pos, row_id in enumerate([0, 3, 7, 15, 31]):
            expected = _expected_row(row_id, EMBEDDING_DIM).to(DEVICE)
            assert torch.allclose(result[idx_pos], expected, atol=1e-6), (
                f"Mismatch at row {row_id}"
            )

    def test_first_row(self):
        """Edge case: first row (index 0)."""
        result = _lookup_training_tbe(self.tbe, torch.tensor([0]))
        expected = _expected_row(0, EMBEDDING_DIM).to(DEVICE)
        assert torch.allclose(result[0], expected, atol=1e-6)

    def test_last_row(self):
        """Edge case: last row (index NUM_ROWS - 1)."""
        result = _lookup_training_tbe(self.tbe, torch.tensor([NUM_ROWS - 1]))
        expected = _expected_row(NUM_ROWS - 1, EMBEDDING_DIM).to(DEVICE)
        assert torch.allclose(result[0], expected, atol=1e-6)

    def test_duplicate_ids(self):
        """Duplicate IDs should return identical embeddings."""
        ids = torch.tensor([4, 4, 4, 10, 10])
        result = _lookup_training_tbe(self.tbe, ids)
        assert result.shape == (5, EMBEDDING_DIM)
        # Rows 0, 1, 2 should be identical (all row 4)
        assert torch.allclose(result[0], result[1], atol=1e-7)
        assert torch.allclose(result[0], result[2], atol=1e-7)
        # Rows 3, 4 should be identical (all row 10)
        assert torch.allclose(result[3], result[4], atol=1e-7)
        # Row 4 and row 10 should differ
        assert not torch.allclose(result[0], result[3], atol=1e-7)

    def test_all_rows_sequential(self):
        """Look up every row sequentially and verify all values."""
        ids = torch.arange(NUM_ROWS)
        result = _lookup_training_tbe(self.tbe, ids)
        assert result.shape == (NUM_ROWS, EMBEDDING_DIM)
        for i in range(NUM_ROWS):
            expected = _expected_row(i, EMBEDDING_DIM).to(DEVICE)
            assert torch.allclose(result[i], expected, atol=1e-6), (
                f"Mismatch at row {i}"
            )


# ===================================================================
# FP16 Training TBE Tests
# ===================================================================


class TestFP16TrainingTBE:
    """Tests for SplitTableBatchedEmbeddingBagsCodegen with FP16 on DEVICE."""

    def setup_method(self):
        self.tbe = _create_training_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE, SparseType.FP16)
        _set_training_weights_known(self.tbe, NUM_ROWS, EMBEDDING_DIM)

    def test_single_row_lookup(self):
        """Look up a single known row. FP16 may have small rounding errors."""
        ids = torch.tensor([5])
        result = _lookup_training_tbe(self.tbe, ids)
        expected = _expected_row(5, EMBEDDING_DIM).to(DEVICE)
        assert result.shape == (1, EMBEDDING_DIM)
        # FP16 tolerance
        assert torch.allclose(result[0].float(), expected, atol=0.01)

    def test_multiple_rows(self):
        ids = torch.tensor([0, 8, 15, 31])
        result = _lookup_training_tbe(self.tbe, ids)
        for idx_pos, row_id in enumerate([0, 8, 15, 31]):
            expected = _expected_row(row_id, EMBEDDING_DIM).to(DEVICE)
            assert torch.allclose(result[idx_pos].float(), expected, atol=0.02), (
                f"Mismatch at row {row_id}"
            )

    def test_duplicate_ids(self):
        ids = torch.tensor([2, 2, 7, 7])
        result = _lookup_training_tbe(self.tbe, ids)
        assert torch.allclose(result[0], result[1], atol=1e-7)
        assert torch.allclose(result[2], result[3], atol=1e-7)
        assert not torch.allclose(result[0], result[2], atol=0.01)


# ===================================================================
# MANAGED_CACHING vs DEVICE Comparison (FP32)
# ===================================================================


class TestManagedCachingVsDevice:
    """Verify MANAGED_CACHING returns the same results as DEVICE for FP32."""

    def setup_method(self):
        self.tbe_device = _create_training_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE, SparseType.FP32
        )
        self.tbe_cached = _create_training_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.MANAGED_CACHING, SparseType.FP32
        )
        _set_training_weights_known(self.tbe_device, NUM_ROWS, EMBEDDING_DIM)
        _set_training_weights_known(self.tbe_cached, NUM_ROWS, EMBEDDING_DIM)

    def test_single_lookup_matches(self):
        ids = torch.tensor([10])
        r_device = _lookup_training_tbe(self.tbe_device, ids)
        r_cached = _lookup_training_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device, r_cached, atol=1e-6)

    def test_batch_lookup_matches(self):
        ids = torch.tensor([0, 5, 15, 25, 31])
        r_device = _lookup_training_tbe(self.tbe_device, ids)
        r_cached = _lookup_training_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device, r_cached, atol=1e-6)

    def test_all_rows_match(self):
        ids = torch.arange(NUM_ROWS)
        r_device = _lookup_training_tbe(self.tbe_device, ids)
        r_cached = _lookup_training_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device, r_cached, atol=1e-6)

    def test_duplicate_ids_match(self):
        ids = torch.tensor([7, 7, 7, 0, 0, 31, 31])
        r_device = _lookup_training_tbe(self.tbe_device, ids)
        r_cached = _lookup_training_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device, r_cached, atol=1e-6)

    def test_repeated_lookups_stable(self):
        """Multiple lookups should always return the same result (cache stability)."""
        ids = torch.tensor([3, 12, 20])
        results = []
        for _ in range(5):
            r = _lookup_training_tbe(self.tbe_cached, ids)
            results.append(r.clone())
        for r in results[1:]:
            assert torch.allclose(results[0], r, atol=1e-6)


# ===================================================================
# MANAGED_CACHING vs DEVICE Comparison (FP16)
# ===================================================================


class TestManagedCachingVsDeviceFP16:
    """Verify MANAGED_CACHING returns the same results as DEVICE for FP16."""

    def setup_method(self):
        self.tbe_device = _create_training_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE, SparseType.FP16
        )
        self.tbe_cached = _create_training_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.MANAGED_CACHING, SparseType.FP16
        )
        _set_training_weights_known(self.tbe_device, NUM_ROWS, EMBEDDING_DIM)
        _set_training_weights_known(self.tbe_cached, NUM_ROWS, EMBEDDING_DIM)

    def test_batch_lookup_matches(self):
        ids = torch.tensor([0, 5, 15, 25, 31])
        r_device = _lookup_training_tbe(self.tbe_device, ids)
        r_cached = _lookup_training_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device.float(), r_cached.float(), atol=0.01)

    def test_all_rows_match(self):
        ids = torch.arange(NUM_ROWS)
        r_device = _lookup_training_tbe(self.tbe_device, ids)
        r_cached = _lookup_training_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device.float(), r_cached.float(), atol=0.01)


# ===================================================================
# INT8 Inference TBE Tests
# ===================================================================


class TestINT8InferenceTBE:
    """Tests for IntNBitTableBatchedEmbeddingBagsCodegen (INT8) on DEVICE."""

    def setup_method(self):
        self.tbe = _create_int8_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE)
        _set_int8_weights_known(self.tbe, NUM_ROWS, EMBEDDING_DIM, scale=1.0, bias=0.0)

    def test_single_row_lookup(self):
        """INT8 lookup: row i should have all elements = scale*i + bias = i."""
        ids = torch.tensor([5])
        result = _lookup_int8_tbe(self.tbe, ids)
        assert result.shape == (1, EMBEDDING_DIM)
        expected_val = 5.0  # scale=1.0, bias=0.0, data=5
        assert torch.allclose(
            result[0].float(),
            torch.full((EMBEDDING_DIM,), expected_val, device=DEVICE),
            atol=0.1,
        )

    def test_multiple_rows(self):
        ids = torch.tensor([0, 3, 10, 20, 31])
        result = _lookup_int8_tbe(self.tbe, ids)
        assert result.shape == (5, EMBEDDING_DIM)
        for idx_pos, row_id in enumerate([0, 3, 10, 20, 31]):
            expected_val = float(row_id)
            assert torch.allclose(
                result[idx_pos].float(),
                torch.full((EMBEDDING_DIM,), expected_val, device=DEVICE),
                atol=0.1,
            ), f"Mismatch at row {row_id}"

    def test_first_row(self):
        result = _lookup_int8_tbe(self.tbe, torch.tensor([0]))
        assert torch.allclose(
            result[0].float(),
            torch.zeros(EMBEDDING_DIM, device=DEVICE),
            atol=0.1,
        )

    def test_last_row(self):
        result = _lookup_int8_tbe(self.tbe, torch.tensor([NUM_ROWS - 1]))
        expected_val = float(NUM_ROWS - 1)
        assert torch.allclose(
            result[0].float(),
            torch.full((EMBEDDING_DIM,), expected_val, device=DEVICE),
            atol=0.1,
        )

    def test_duplicate_ids(self):
        ids = torch.tensor([4, 4, 4, 15, 15])
        result = _lookup_int8_tbe(self.tbe, ids)
        assert torch.allclose(result[0], result[1], atol=1e-5)
        assert torch.allclose(result[0], result[2], atol=1e-5)
        assert torch.allclose(result[3], result[4], atol=1e-5)
        assert not torch.allclose(result[0], result[3], atol=0.1)

    def test_scale_and_bias(self):
        """Test INT8 with non-trivial scale and bias."""
        tbe = _create_int8_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE)
        _set_int8_weights_known(tbe, NUM_ROWS, EMBEDDING_DIM, scale=0.5, bias=10.0)

        ids = torch.tensor([6])
        result = _lookup_int8_tbe(tbe, ids)
        # Expected: 0.5 * 6 + 10.0 = 13.0
        expected_val = 13.0
        assert torch.allclose(
            result[0].float(),
            torch.full((EMBEDDING_DIM,), expected_val, device=DEVICE),
            atol=0.5,
        ), f"Expected ~{expected_val}, got {result[0]}"


# ===================================================================
# INT8 MANAGED_CACHING vs DEVICE
# ===================================================================


class TestINT8ManagedCachingVsDevice:
    """Compare INT8 results between MANAGED_CACHING and DEVICE modes."""

    def setup_method(self):
        self.tbe_device = _create_int8_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE
        )
        self.tbe_cached = _create_int8_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.MANAGED_CACHING
        )
        _set_int8_weights_known(
            self.tbe_device, NUM_ROWS, EMBEDDING_DIM, scale=1.0, bias=0.0
        )
        _set_int8_weights_known(
            self.tbe_cached, NUM_ROWS, EMBEDDING_DIM, scale=1.0, bias=0.0
        )

    def test_single_lookup_matches(self):
        ids = torch.tensor([8])
        r_device = _lookup_int8_tbe(self.tbe_device, ids)
        r_cached = _lookup_int8_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device.float(), r_cached.float(), atol=0.1)

    def test_batch_lookup_matches(self):
        ids = torch.tensor([0, 5, 15, 25, 31])
        r_device = _lookup_int8_tbe(self.tbe_device, ids)
        r_cached = _lookup_int8_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device.float(), r_cached.float(), atol=0.1)

    def test_all_rows_match(self):
        ids = torch.arange(NUM_ROWS)
        r_device = _lookup_int8_tbe(self.tbe_device, ids)
        r_cached = _lookup_int8_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device.float(), r_cached.float(), atol=0.1)

    def test_duplicate_ids_match(self):
        ids = torch.tensor([3, 3, 3, 20, 20])
        r_device = _lookup_int8_tbe(self.tbe_device, ids)
        r_cached = _lookup_int8_tbe(self.tbe_cached, ids)
        assert torch.allclose(r_device.float(), r_cached.float(), atol=0.1)


# ===================================================================
# INT8 Quantization Tolerance Tests
# ===================================================================


class TestINT8QuantizationTolerance:
    """Verify INT8 dequantized values are within quantization error bounds."""

    def test_dequantization_accuracy(self):
        """Set weights with various scale/bias and verify dequantized output is close."""
        tbe = _create_int8_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE)

        # scale=2.0, bias=-128.0 gives range [-128, 382] with step 2
        # Row i -> dequantized = 2.0 * i - 128.0
        _set_int8_weights_known(tbe, NUM_ROWS, EMBEDDING_DIM, scale=2.0, bias=-128.0)

        ids = torch.arange(NUM_ROWS)
        result = _lookup_int8_tbe(tbe, ids)

        for i in range(NUM_ROWS):
            expected_val = 2.0 * float(i) - 128.0
            actual = result[i].float().cpu()
            expected_tensor = torch.full((EMBEDDING_DIM,), expected_val)
            # INT8 quantization can introduce error up to scale/2 per element
            assert torch.allclose(actual, expected_tensor, atol=2.0), (
                f"Row {i}: expected ~{expected_val}, got {actual[0].item()}"
            )

    def test_small_scale_precision(self):
        """Small scale means fine-grained values; verify accuracy."""
        tbe = _create_int8_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE)
        _set_int8_weights_known(tbe, NUM_ROWS, EMBEDDING_DIM, scale=0.1, bias=0.0)

        ids = torch.tensor([10, 20])
        result = _lookup_int8_tbe(tbe, ids)
        # Row 10 -> 0.1 * 10 = 1.0, Row 20 -> 0.1 * 20 = 2.0
        assert torch.allclose(
            result[0].float(),
            torch.full((EMBEDDING_DIM,), 1.0, device=DEVICE),
            atol=0.2,
        )
        assert torch.allclose(
            result[1].float(),
            torch.full((EMBEDDING_DIM,), 2.0, device=DEVICE),
            atol=0.2,
        )


# ===================================================================
# Integration Tests with EmbeddingInferenceModel
# ===================================================================


class TestEmbeddingInferenceModelCorrectness:
    """Test correctness through the EmbeddingInferenceModel wrapper."""

    def setup_method(self):
        tables = [
            EmbeddingTableSpec("t0", NUM_ROWS, EMBEDDING_DIM, EmbeddingPrecision.FP32),
        ]
        config = EmbeddingSystemConfig(
            tables=tables,
            cache=CacheConfig(cache_load_factor=0.5, cache_algorithm=CacheAlgorithm.LRU),
            device=DEVICE,
        )
        self.model = EmbeddingInferenceModel(config, enable_dedup=True)
        # Set known weights on the underlying TBE
        _set_training_weights_known(self.model.tbe, NUM_ROWS, EMBEDDING_DIM)

    def test_forward_returns_correct_values(self):
        """Model.forward should return correct embeddings."""
        ids = torch.tensor([3, 10, 25])
        result = self.model(ids, table_index=0)
        assert result.shape == (3, EMBEDDING_DIM)
        for idx_pos, row_id in enumerate([3, 10, 25]):
            expected = _expected_row(row_id, EMBEDDING_DIM).to(DEVICE)
            assert torch.allclose(result[idx_pos], expected, atol=1e-5), (
                f"Mismatch at row {row_id}"
            )

    def test_forward_with_dedup(self):
        """Dedup should not change output values."""
        ids = torch.tensor([5, 5, 5, 12, 12])
        result = self.model(ids, table_index=0)
        assert result.shape == (5, EMBEDDING_DIM)
        # All three copies of row 5 should be identical
        for i in range(3):
            expected = _expected_row(5, EMBEDDING_DIM).to(DEVICE)
            assert torch.allclose(result[i], expected, atol=1e-5)
        # Both copies of row 12 should be identical
        for i in range(3, 5):
            expected = _expected_row(12, EMBEDDING_DIM).to(DEVICE)
            assert torch.allclose(result[i], expected, atol=1e-5)

    def test_forward_no_dedup(self):
        """Without dedup, same results should be returned."""
        tables = [
            EmbeddingTableSpec("t0", NUM_ROWS, EMBEDDING_DIM, EmbeddingPrecision.FP32),
        ]
        config = EmbeddingSystemConfig(
            tables=tables,
            cache=CacheConfig(cache_load_factor=0.5, cache_algorithm=CacheAlgorithm.LRU),
            device=DEVICE,
        )
        model_no_dedup = EmbeddingInferenceModel(config, enable_dedup=False)
        _set_training_weights_known(model_no_dedup.tbe, NUM_ROWS, EMBEDDING_DIM)

        ids = torch.tensor([5, 5, 12])
        result_dedup = self.model(ids, table_index=0)
        result_no_dedup = model_no_dedup(ids, table_index=0)
        assert torch.allclose(result_dedup, result_no_dedup, atol=1e-5)


# ===================================================================
# Multi-table Integration Tests
# ===================================================================


class TestMultiTableCorrectness:
    """Test correctness with multiple tables via EmbeddingInferenceModel."""

    def setup_method(self):
        self.num_tables = 3
        tables = [
            EmbeddingTableSpec(f"t{i}", NUM_ROWS, EMBEDDING_DIM, EmbeddingPrecision.FP32)
            for i in range(self.num_tables)
        ]
        config = EmbeddingSystemConfig(
            tables=tables,
            cache=CacheConfig(cache_load_factor=0.5, cache_algorithm=CacheAlgorithm.LRU),
            device=DEVICE,
        )
        self.model = EmbeddingInferenceModel(config, enable_dedup=True)

        # Set different known weights per table
        weights = self.model.tbe.split_embedding_weights()
        with torch.no_grad():
            for t_idx in range(self.num_tables):
                w = weights[t_idx]
                for i in range(NUM_ROWS):
                    for j in range(EMBEDDING_DIM):
                        # Include table index in the value to distinguish tables
                        w[i, j] = float(t_idx * 100 + i) + float(j) * 0.01

    def test_single_table_lookup(self):
        """Lookup from a specific table returns that table's values."""
        for t_idx in range(self.num_tables):
            ids = torch.tensor([5])
            result = self.model(ids, table_index=t_idx)
            expected_base = float(t_idx * 100 + 5)
            expected = torch.tensor(
                [expected_base + j * 0.01 for j in range(EMBEDDING_DIM)],
                dtype=torch.float32,
                device=DEVICE,
            )
            assert torch.allclose(result[0], expected, atol=1e-4), (
                f"Table {t_idx} mismatch"
            )

    def test_forward_multi(self):
        """forward_multi returns correct values for each table."""
        ids_per_table = {
            0: torch.tensor([2, 8]),
            1: torch.tensor([5]),
            2: torch.tensor([0, 15, 31]),
        }
        results = self.model.forward_multi(ids_per_table)
        assert set(results.keys()) == {0, 1, 2}

        # Verify table 0
        for idx_pos, row_id in enumerate([2, 8]):
            expected_base = float(0 * 100 + row_id)
            expected = torch.tensor(
                [expected_base + j * 0.01 for j in range(EMBEDDING_DIM)],
                dtype=torch.float32,
                device=DEVICE,
            )
            assert torch.allclose(results[0][idx_pos], expected, atol=1e-4)

        # Verify table 1
        expected_base = float(1 * 100 + 5)
        expected = torch.tensor(
            [expected_base + j * 0.01 for j in range(EMBEDDING_DIM)],
            dtype=torch.float32,
            device=DEVICE,
        )
        assert torch.allclose(results[1][0], expected, atol=1e-4)

        # Verify table 2
        for idx_pos, row_id in enumerate([0, 15, 31]):
            expected_base = float(2 * 100 + row_id)
            expected = torch.tensor(
                [expected_base + j * 0.01 for j in range(EMBEDDING_DIM)],
                dtype=torch.float32,
                device=DEVICE,
            )
            assert torch.allclose(results[2][idx_pos], expected, atol=1e-4)


# ===================================================================
# Edge Cases
# ===================================================================


class TestEdgeCases:
    """Edge cases for embedding lookups."""

    def test_single_element_table(self):
        """Table with only 1 row."""
        tbe = _create_training_tbe(1, EMBEDDING_DIM, EmbeddingLocation.DEVICE, SparseType.FP32)
        weights = tbe.split_embedding_weights()
        with torch.no_grad():
            weights[0][0, :] = 42.0

        result = _lookup_training_tbe(tbe, torch.tensor([0]))
        assert torch.allclose(
            result[0],
            torch.full((EMBEDDING_DIM,), 42.0, device=DEVICE),
            atol=1e-6,
        )

    def test_large_batch_duplicates(self):
        """Large batch with many duplicate IDs."""
        tbe = _create_training_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE, SparseType.FP32)
        _set_training_weights_known(tbe, NUM_ROWS, EMBEDDING_DIM)

        # 100 lookups of the same 5 IDs
        base_ids = torch.tensor([0, 5, 10, 20, 31])
        ids = base_ids.repeat(20)
        result = _lookup_training_tbe(tbe, ids)
        assert result.shape == (100, EMBEDDING_DIM)

        # Every 5th row should match the corresponding base ID
        for batch_idx in range(20):
            for pos, row_id in enumerate([0, 5, 10, 20, 31]):
                expected = _expected_row(row_id, EMBEDDING_DIM).to(DEVICE)
                actual = result[batch_idx * 5 + pos]
                assert torch.allclose(actual, expected, atol=1e-5), (
                    f"Batch {batch_idx}, row {row_id} mismatch"
                )

    def test_dimension_4(self):
        """Small embedding dimension (4)."""
        dim = 4
        tbe = _create_training_tbe(8, dim, EmbeddingLocation.DEVICE, SparseType.FP32)
        weights = tbe.split_embedding_weights()
        with torch.no_grad():
            for i in range(8):
                weights[0][i, :] = float(i)

        ids = torch.tensor([0, 4, 7])
        result = _lookup_training_tbe(tbe, ids)
        for idx_pos, row_id in enumerate([0, 4, 7]):
            assert torch.allclose(
                result[idx_pos],
                torch.full((dim,), float(row_id), device=DEVICE),
                atol=1e-6,
            )

    def test_int8_zero_scale(self):
        """INT8 with scale=0 should produce all-bias output."""
        tbe = _create_int8_tbe(NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.DEVICE)
        _set_int8_weights_known(tbe, NUM_ROWS, EMBEDDING_DIM, scale=0.0, bias=5.0)

        ids = torch.tensor([0, 10, 31])
        result = _lookup_int8_tbe(tbe, ids)
        # All rows should return bias value regardless of int8 data
        for i in range(3):
            assert torch.allclose(
                result[i].float(),
                torch.full((EMBEDDING_DIM,), 5.0, device=DEVICE),
                atol=0.1,
            )

    def test_consistency_across_lookups(self):
        """Multiple lookups of the same IDs should return identical results."""
        tbe = _create_training_tbe(
            NUM_ROWS, EMBEDDING_DIM, EmbeddingLocation.MANAGED_CACHING, SparseType.FP32
        )
        _set_training_weights_known(tbe, NUM_ROWS, EMBEDDING_DIM)

        ids = torch.tensor([1, 7, 20])
        results = []
        for _ in range(10):
            r = _lookup_training_tbe(tbe, ids)
            results.append(r.clone())

        for r in results[1:]:
            assert torch.allclose(results[0], r, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
