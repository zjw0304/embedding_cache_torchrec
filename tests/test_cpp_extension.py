"""Tests for the C++ embedding_ops_cpp extension module."""

import os
import struct
import tempfile

import numpy as np
import pytest

import embedding_ops_cpp


# ============================================================================
# deduplicate_ids tests
# ============================================================================

class TestDeduplicateIds:
    def test_empty_input(self):
        ids = np.array([], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        assert len(unique) == 0
        assert len(inverse) == 0

    def test_all_unique(self):
        ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        assert len(unique) == 5
        # Inverse map should reconstruct original via unique[inverse]
        reconstructed = unique[inverse]
        np.testing.assert_array_equal(reconstructed, ids)

    def test_all_duplicates(self):
        ids = np.array([7, 7, 7, 7, 7], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        assert len(unique) == 1
        assert unique[0] == 7
        # All inverse entries should point to index 0
        np.testing.assert_array_equal(inverse, np.zeros(5, dtype=np.int32))
        # Reconstruction
        reconstructed = unique[inverse]
        np.testing.assert_array_equal(reconstructed, ids)

    def test_mixed_duplicates(self):
        ids = np.array([5, 3, 5, 1, 3, 1, 5], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        # Should have 3 unique IDs
        assert len(unique) == 3
        # Verify reconstruction
        reconstructed = unique[inverse]
        np.testing.assert_array_equal(reconstructed, ids)

    def test_inverse_map_correctness(self):
        """Verify that unique[inverse] == original_ids for various patterns."""
        rng = np.random.default_rng(42)
        ids = rng.integers(0, 100, size=500, dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        reconstructed = unique[inverse]
        np.testing.assert_array_equal(reconstructed, ids)

    def test_large_batch(self):
        rng = np.random.default_rng(123)
        ids = rng.integers(0, 50000, size=200_000, dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        # Number of unique IDs should be <= min(50000, 200000)
        assert len(unique) <= 50000
        assert len(unique) == len(np.unique(ids))
        assert len(inverse) == 200_000
        # Reconstruction
        reconstructed = unique[inverse]
        np.testing.assert_array_equal(reconstructed, ids)

    def test_negative_ids(self):
        ids = np.array([-1, -2, -1, 0, -2, 0], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        assert len(unique) == 3
        reconstructed = unique[inverse]
        np.testing.assert_array_equal(reconstructed, ids)

    def test_single_element(self):
        ids = np.array([42], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        assert len(unique) == 1
        assert unique[0] == 42
        assert len(inverse) == 1
        assert inverse[0] == 0

    def test_preserves_first_occurrence_order(self):
        """Unique IDs should appear in first-occurrence order."""
        ids = np.array([30, 10, 20, 10, 30], dtype=np.int64)
        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        # First occurrence order: 30, 10, 20
        assert unique[0] == 30
        assert unique[1] == 10
        assert unique[2] == 20


# ============================================================================
# gather_fp32 tests
# ============================================================================

class TestGatherFp32:
    def test_basic_gather(self):
        table = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        indices = np.array([2, 0, 1], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp32(table, indices)
        expected = np.array([[5.0, 6.0], [1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_repeated_indices(self):
        table = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        indices = np.array([0, 0, 1, 1, 0], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp32(table, indices)
        assert result.shape == (5, 2)
        np.testing.assert_array_equal(result[0], table[0])
        np.testing.assert_array_equal(result[4], table[0])

    def test_empty_indices(self):
        table = np.array([[1.0, 2.0]], dtype=np.float32)
        indices = np.array([], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp32(table, indices)
        assert result.shape == (0, 2)

    def test_out_of_bounds_positive(self):
        table = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        indices = np.array([2], dtype=np.int64)  # out of range
        with pytest.raises(IndexError, match="out of range"):
            embedding_ops_cpp.gather_fp32(table, indices)

    def test_out_of_bounds_negative(self):
        table = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        indices = np.array([-1], dtype=np.int64)
        with pytest.raises(IndexError, match="out of range"):
            embedding_ops_cpp.gather_fp32(table, indices)

    def test_large_dimension(self):
        dim = 256
        table = np.arange(10 * dim, dtype=np.float32).reshape(10, dim)
        indices = np.array([3, 7, 0], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp32(table, indices)
        np.testing.assert_array_equal(result[0], table[3])
        np.testing.assert_array_equal(result[1], table[7])
        np.testing.assert_array_equal(result[2], table[0])

    def test_single_row_table(self):
        table = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)
        indices = np.array([0, 0, 0], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp32(table, indices)
        for i in range(3):
            np.testing.assert_array_equal(result[i], table[0])


# ============================================================================
# gather_fp16 tests
# ============================================================================

class TestGatherFp16:
    def test_basic_gather(self):
        # Use uint16 to represent fp16 bit patterns
        table = np.array([[100, 200], [300, 400], [500, 600]], dtype=np.uint16)
        indices = np.array([1, 2], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp16(table, indices)
        expected = np.array([[300, 400], [500, 600]], dtype=np.uint16)
        np.testing.assert_array_equal(result, expected)

    def test_empty_indices(self):
        table = np.array([[100, 200]], dtype=np.uint16)
        indices = np.array([], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp16(table, indices)
        assert result.shape == (0, 2)

    def test_out_of_bounds(self):
        table = np.array([[100, 200]], dtype=np.uint16)
        indices = np.array([1], dtype=np.int64)
        with pytest.raises(IndexError, match="out of range"):
            embedding_ops_cpp.gather_fp16(table, indices)

    def test_repeated_indices(self):
        table = np.array([[10, 20], [30, 40]], dtype=np.uint16)
        indices = np.array([1, 1, 0, 1], dtype=np.int64)
        result = embedding_ops_cpp.gather_fp16(table, indices)
        assert result.shape == (4, 2)
        np.testing.assert_array_equal(result[0], [30, 40])
        np.testing.assert_array_equal(result[2], [10, 20])


# ============================================================================
# scatter_add_fp32 tests
# ============================================================================

class TestScatterAddFp32:
    def test_basic_accumulation(self):
        table = np.zeros((3, 2), dtype=np.float32)
        indices = np.array([0, 2], dtype=np.int64)
        src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        embedding_ops_cpp.scatter_add_fp32(table, indices, src)
        expected = np.array([[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
        np.testing.assert_array_equal(table, expected)

    def test_multiple_updates_same_row(self):
        table = np.zeros((2, 3), dtype=np.float32)
        indices = np.array([0, 0, 0], dtype=np.int64)
        src = np.array([[1.0, 1.0, 1.0],
                        [2.0, 2.0, 2.0],
                        [3.0, 3.0, 3.0]], dtype=np.float32)
        embedding_ops_cpp.scatter_add_fp32(table, indices, src)
        # Row 0 should be 1+2+3 = 6
        np.testing.assert_array_almost_equal(table[0], [6.0, 6.0, 6.0])
        np.testing.assert_array_equal(table[1], [0.0, 0.0, 0.0])

    def test_empty_indices(self):
        table = np.ones((3, 2), dtype=np.float32)
        original = table.copy()
        indices = np.array([], dtype=np.int64)
        src = np.zeros((0, 2), dtype=np.float32)
        embedding_ops_cpp.scatter_add_fp32(table, indices, src)
        # Table should be unchanged
        np.testing.assert_array_equal(table, original)

    def test_accumulation_with_existing_values(self):
        table = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
        indices = np.array([1], dtype=np.int64)
        src = np.array([[5.0, 5.0]], dtype=np.float32)
        embedding_ops_cpp.scatter_add_fp32(table, indices, src)
        np.testing.assert_array_equal(table[0], [10.0, 20.0])
        np.testing.assert_array_equal(table[1], [35.0, 45.0])

    def test_modifies_table_in_place(self):
        table = np.zeros((2, 2), dtype=np.float32)
        indices = np.array([0], dtype=np.int64)
        src = np.array([[1.0, 1.0]], dtype=np.float32)
        table_ref = table  # should be the same object
        embedding_ops_cpp.scatter_add_fp32(table, indices, src)
        # Verify in-place modification
        np.testing.assert_array_equal(table_ref, table)
        assert table_ref is table


# ============================================================================
# MmapEmbeddingTable tests
# ============================================================================

class TestMmapEmbeddingTable:
    def test_fp32_mmap_gather(self):
        num_rows = 5
        dim = 4
        data = np.arange(num_rows * dim, dtype=np.float32).reshape(num_rows, dim)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, False)
            assert tbl.num_rows == num_rows
            assert tbl.dim == dim
            assert tbl.is_fp16 is False

            indices = np.array([0, 2, 4], dtype=np.int64)
            result = tbl.gather_fp32(indices)
            np.testing.assert_array_equal(result[0], data[0])
            np.testing.assert_array_equal(result[1], data[2])
            np.testing.assert_array_equal(result[2], data[4])
        finally:
            os.unlink(path)

    def test_fp16_mmap_gather(self):
        num_rows = 4
        dim = 3
        data = np.array(range(num_rows * dim), dtype=np.uint16).reshape(num_rows, dim)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, True)
            assert tbl.num_rows == num_rows
            assert tbl.dim == dim
            assert tbl.is_fp16 is True

            indices = np.array([1, 3], dtype=np.int64)
            result = tbl.gather_fp16(indices)
            np.testing.assert_array_equal(result[0], data[1])
            np.testing.assert_array_equal(result[1], data[3])
        finally:
            os.unlink(path)

    def test_fp32_gather_on_fp16_table_raises(self):
        num_rows = 2
        dim = 2
        data = np.zeros(num_rows * dim, dtype=np.uint16)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, True)
            indices = np.array([0], dtype=np.int64)
            with pytest.raises(RuntimeError, match="gather_fp32 called on FP16 table"):
                tbl.gather_fp32(indices)
        finally:
            os.unlink(path)

    def test_fp16_gather_on_fp32_table_raises(self):
        num_rows = 2
        dim = 2
        data = np.zeros(num_rows * dim, dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, False)
            indices = np.array([0], dtype=np.int64)
            with pytest.raises(RuntimeError, match="gather_fp16 called on FP32 table"):
                tbl.gather_fp16(indices)
        finally:
            os.unlink(path)

    def test_out_of_bounds_mmap(self):
        num_rows = 3
        dim = 2
        data = np.arange(num_rows * dim, dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, False)
            indices = np.array([3], dtype=np.int64)
            with pytest.raises(IndexError, match="out of range"):
                tbl.gather_fp32(indices)
        finally:
            os.unlink(path)

    def test_file_too_small_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            # Write only 4 bytes, but claim 10x2 float32 = 80 bytes
            f.write(b"\x00" * 4)
            path = f.name

        try:
            with pytest.raises(RuntimeError, match="file too small"):
                embedding_ops_cpp.MmapEmbeddingTable(path, 10, 2, False)
        finally:
            os.unlink(path)

    def test_nonexistent_file_raises(self):
        with pytest.raises(RuntimeError, match="cannot open"):
            embedding_ops_cpp.MmapEmbeddingTable("/nonexistent/path.bin", 1, 1, False)

    def test_all_rows_gathered(self):
        """Gather every row and verify full table reconstruction."""
        num_rows = 8
        dim = 16
        rng = np.random.default_rng(99)
        data = rng.standard_normal(num_rows * dim).astype(np.float32).reshape(num_rows, dim)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, False)
            indices = np.arange(num_rows, dtype=np.int64)
            result = tbl.gather_fp32(indices)
            np.testing.assert_array_almost_equal(result, data)
        finally:
            os.unlink(path)

    def test_reverse_order_gather(self):
        num_rows = 4
        dim = 2
        data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            data.tofile(f)
            path = f.name

        try:
            tbl = embedding_ops_cpp.MmapEmbeddingTable(path, num_rows, dim, False)
            indices = np.array([3, 2, 1, 0], dtype=np.int64)
            result = tbl.gather_fp32(indices)
            np.testing.assert_array_equal(result[0], [7, 8])
            np.testing.assert_array_equal(result[1], [5, 6])
            np.testing.assert_array_equal(result[2], [3, 4])
            np.testing.assert_array_equal(result[3], [1, 2])
        finally:
            os.unlink(path)


# ============================================================================
# Integration / round-trip tests
# ============================================================================

class TestIntegration:
    def test_dedup_then_gather(self):
        """Simulate a lookup: dedup IDs, gather unique rows, reconstruct."""
        table = np.arange(20, dtype=np.float32).reshape(5, 4)
        ids = np.array([3, 1, 3, 0, 1], dtype=np.int64)

        unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
        gathered = embedding_ops_cpp.gather_fp32(table, unique)

        # Reconstruct full output using inverse map
        full_output = gathered[inverse]
        assert full_output.shape == (5, 4)
        np.testing.assert_array_equal(full_output[0], table[3])
        np.testing.assert_array_equal(full_output[1], table[1])
        np.testing.assert_array_equal(full_output[2], table[3])
        np.testing.assert_array_equal(full_output[3], table[0])
        np.testing.assert_array_equal(full_output[4], table[1])

    def test_scatter_add_gradient_accumulation(self):
        """Verify scatter_add accumulates gradients correctly for duplicate indices."""
        dim = 4
        table = np.zeros((3, dim), dtype=np.float32)
        # Scatter to rows 0, 1, 0 (row 0 gets two updates)
        indices = np.array([0, 1, 0], dtype=np.int64)
        src = np.array([[1, 2, 3, 4],
                        [10, 20, 30, 40],
                        [5, 6, 7, 8]], dtype=np.float32)
        embedding_ops_cpp.scatter_add_fp32(table, indices, src)
        np.testing.assert_array_equal(table[0], [6, 8, 10, 12])
        np.testing.assert_array_equal(table[1], [10, 20, 30, 40])
        np.testing.assert_array_equal(table[2], [0, 0, 0, 0])
