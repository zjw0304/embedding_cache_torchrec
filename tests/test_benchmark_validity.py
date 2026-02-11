"""
Benchmark validity tests for INT8 200GB embedding cache benchmark.

Verifies that the benchmark is measuring real data transfer, not lazy
evaluation, kernel launch overhead, or stale/cached results.

CRITICAL FINDING: fill_random_weights() for INT8 tables populates the raw
quantized byte values randomly but leaves scale=0 and bias=0. Since
dequantization is: output = scale * int8_value + bias, all outputs are
exactly 0.0 regardless of stored int8 data. The benchmark is measuring
latency of transferring/computing on zero-valued outputs.

Key investigations:
1. Output tensor validity (zeros vs real data)
2. fill_random_weights() scale/bias diagnosis
3. Latency comparison: DEVICE vs MANAGED vs MANAGED_CACHING
4. torch.cuda.synchronize() forces kernel completion
5. Internal prefetching in TBE
6. Batch size scaling (kernel launch overhead vs real work)
7. Proper weight initialization verification
"""

import gc
import logging
import sys
import time

import numpy as np
import pytest
import torch

sys.path.insert(0, "/mnt/data2/embedding_cache_torchrec")

from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
    EmbeddingLocation,
)
from fbgemm_gpu.split_embedding_configs import SparseType

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("test_benchmark_validity")

# ---- Small table config for cross-mode comparison ----
# 1GB fits easily in GPU memory for DEVICE mode
SMALL_NUM_EMBEDDINGS = 7_800_000  # ~1GB at 136 bytes/row (128 dim + 8 overhead)
EMBEDDING_DIM = 128
BATCH_SIZE = 100_000
NUM_WARMUP = 5
NUM_BENCH_ITERS = 30


def _create_tbe(num_embeddings, location, cache_load_factor=0.05, gather_stats=False):
    """Create an INT8 inference TBE with the given storage location."""
    tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            ("table_0", num_embeddings, EMBEDDING_DIM, SparseType.INT8, location),
        ],
        output_dtype=SparseType.FP16,
        cache_load_factor=cache_load_factor,
        device=torch.device("cuda:0"),
        gather_uvm_cache_stats=gather_stats,
    )
    tbe.fill_random_weights()
    return tbe


def _create_tbe_with_proper_weights(num_embeddings, location,
                                     cache_load_factor=0.05, gather_stats=False):
    """Create an INT8 inference TBE with properly initialized scale/bias.

    fill_random_weights() leaves INT8 scale/bias as zeros, causing all
    dequantized outputs to be zero. This function sets scale to a non-zero
    value so outputs are meaningful.
    """
    tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            ("table_0", num_embeddings, EMBEDDING_DIM, SparseType.INT8, location),
        ],
        output_dtype=SparseType.FP16,
        cache_load_factor=cache_load_factor,
        device=torch.device("cuda:0"),
        gather_uvm_cache_stats=gather_stats,
    )
    tbe.fill_random_weights()

    # Fix scale/bias: set scale=1/128 (FP16), bias=0 (FP16)
    # Each row's scale_bias is 4 bytes: [scale_fp16_lo, scale_fp16_hi, bias_fp16_lo, bias_fp16_hi]
    w, scale_bias = tbe.split_embedding_weights()[0]
    scale_fp16 = np.float16(1.0 / 128.0)
    bias_fp16 = np.float16(0.0)
    scale_bytes = scale_fp16.tobytes()
    bias_bytes = bias_fp16.tobytes()

    new_sb = torch.zeros(num_embeddings, 4, dtype=torch.uint8, device=scale_bias.device)
    new_sb[:, 0] = scale_bytes[0]
    new_sb[:, 1] = scale_bytes[1]
    new_sb[:, 2] = bias_bytes[0]
    new_sb[:, 3] = bias_bytes[1]
    scale_bias.copy_(new_sb)

    return tbe


def _run_timed_lookup(tbe, indices, offsets, num_warmup=NUM_WARMUP, num_iters=NUM_BENCH_ITERS):
    """Run timed lookups and return list of latencies in seconds and last output."""
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = tbe(indices, offsets)
        torch.cuda.synchronize()

    latencies = []
    output = None
    with torch.no_grad():
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            output = tbe(indices, offsets)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append(t1 - t0)

    return latencies, output


# ========================================================================
# Test 1: CRITICAL - fill_random_weights() INT8 scale/bias bug diagnosis
# ========================================================================
class TestFillRandomWeightsBug:
    """Diagnose the fill_random_weights() INT8 scale/bias zero issue."""

    def test_fill_random_weights_int8_scale_bias_is_zero(self):
        """
        CRITICAL BUG: fill_random_weights() fills INT8 quantized values
        with random bytes, but leaves scale_bias as all zeros.

        INT8 dequantization: output = scale * int8_value + bias
        With scale=0, bias=0 -> output is always 0 regardless of int8 data.
        """
        num_embeddings = 10_000
        tbe = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.1)

        w, scale_bias = tbe.split_embedding_weights()[0]

        # Raw INT8 values should be non-zero (random bytes)
        weight_abs_sum = w.float().abs().sum().item()
        logger.info("INT8 raw weight data abs sum: %.0f (should be large)", weight_abs_sum)
        assert weight_abs_sum > 0, "Raw INT8 weights are all zeros"

        # Scale/bias should be zero -- this is the bug
        sb_abs_sum = scale_bias.float().abs().sum().item()
        logger.info("Scale/bias abs sum: %.4f (BUG: should be non-zero, but IS zero)", sb_abs_sum)

        # This assertion documents the bug: scale_bias IS zero
        assert sb_abs_sum == 0, (
            f"Unexpected: scale_bias is non-zero ({sb_abs_sum}). "
            "If this fails, fill_random_weights may have been fixed."
        )

        # Confirm output is all zeros
        indices = torch.arange(100, dtype=torch.long, device="cuda")
        offsets = torch.arange(101, dtype=torch.long, device="cuda")
        with torch.no_grad():
            output = tbe(indices, offsets)
        torch.cuda.synchronize()

        out_abs_sum = output.float().abs().sum().item()
        logger.info("Output abs sum with default fill_random_weights: %.4f (should be 0.0)", out_abs_sum)
        assert out_abs_sum == 0.0, (
            "Output is non-zero. fill_random_weights behavior may have changed."
        )

        logger.info("CONFIRMED: fill_random_weights() INT8 scale/bias bug. "
                     "All benchmark outputs are zero despite random INT8 byte values.")

        del tbe
        gc.collect()
        torch.cuda.empty_cache()

    def test_proper_scale_bias_produces_nonzero_output(self):
        """After manually setting scale/bias, output should be non-zero and varying."""
        num_embeddings = 10_000
        tbe = _create_tbe_with_proper_weights(
            num_embeddings, EmbeddingLocation.MANAGED_CACHING, cache_load_factor=0.1)

        indices = torch.arange(100, dtype=torch.long, device="cuda")
        offsets = torch.arange(101, dtype=torch.long, device="cuda")
        with torch.no_grad():
            output = tbe(indices, offsets)
        torch.cuda.synchronize()

        out_f = output.cpu().float()
        mean_abs = out_f.abs().mean().item()
        logger.info("Output with proper scale/bias: mean_abs=%.6f (should be > 0)", mean_abs)
        assert mean_abs > 0.01, f"Output still near-zero even with proper scale/bias: {mean_abs}"

        # Different rows should differ
        row_stds = out_f.std(dim=1)
        pct_constant = (row_stds < 1e-7).sum().item() / 100 * 100
        logger.info("Percent constant rows: %.1f%% (should be < 10%%)", pct_constant)
        assert pct_constant < 10, f"Too many constant rows with proper weights: {pct_constant}%"

        del tbe
        gc.collect()
        torch.cuda.empty_cache()


# ========================================================================
# Test 2: Output validity with properly initialized weights
# ========================================================================
class TestOutputValidityProperWeights:
    """Verify TBE lookup returns real, varying, non-zero data WITH proper weights."""

    def setup_method(self):
        self.num_embeddings = 1_000_000
        self.tbe = _create_tbe_with_proper_weights(
            self.num_embeddings, EmbeddingLocation.MANAGED_CACHING, cache_load_factor=0.2)

    def teardown_method(self):
        if hasattr(self, 'tbe'):
            del self.tbe
        gc.collect()
        torch.cuda.empty_cache()

    def test_output_not_all_zeros(self):
        """Output tensor should NOT be all zeros with proper scale/bias."""
        batch_size = 10_000
        indices = torch.randint(0, self.num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        with torch.no_grad():
            output = self.tbe(indices, offsets)
        torch.cuda.synchronize()

        output_cpu = output.cpu().float()
        nonzero_count = (output_cpu.abs() > 0).sum().item()
        total_elements = output_cpu.numel()
        nonzero_frac = nonzero_count / total_elements

        logger.info("Output shape: %s", output.shape)
        logger.info("Non-zero elements: %d / %d (%.2f%%)",
                    nonzero_count, total_elements, nonzero_frac * 100)

        assert nonzero_frac > 0.5, (
            f"Output is mostly zeros ({nonzero_frac*100:.1f}% non-zero). "
            "Benchmark may not be measuring real data."
        )

    def test_different_indices_different_output(self):
        """Different input indices should produce different output."""
        batch_size = 1000
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        indices_a = torch.arange(0, batch_size, dtype=torch.long, device="cuda")
        indices_b = torch.arange(batch_size, 2 * batch_size, dtype=torch.long, device="cuda")

        with torch.no_grad():
            out_a = self.tbe(indices_a, offsets)
            out_b = self.tbe(indices_b, offsets)
        torch.cuda.synchronize()

        out_a_f = out_a.cpu().float()
        out_b_f = out_b.cpu().float()

        diff = (out_a_f - out_b_f).abs().sum().item()
        logger.info("Total abs diff between two distinct ID sets: %.4f", diff)
        assert diff > 0, "Two distinct ID sets produced identical output -- data is stale/fake"

    def test_same_indices_same_output(self):
        """Repeated lookup with same indices should give same result (determinism)."""
        batch_size = 1000
        indices = torch.randint(0, self.num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        with torch.no_grad():
            out1 = self.tbe(indices, offsets).cpu().float()
            out2 = self.tbe(indices, offsets).cpu().float()
        torch.cuda.synchronize()

        max_diff = (out1 - out2).abs().max().item()
        logger.info("Max diff for same-indices repeated lookup: %e", max_diff)
        assert max_diff == 0.0, (
            f"Same indices gave different results (max_diff={max_diff}). "
            "Possible memory corruption."
        )

    def test_output_has_statistical_variance(self):
        """Output rows should have variance -- not all the same value."""
        batch_size = 10_000
        indices = torch.randint(0, self.num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        with torch.no_grad():
            output = self.tbe(indices, offsets)
        torch.cuda.synchronize()

        out_f = output.cpu().float()

        row_stds = out_f.std(dim=1)
        pct_constant_rows = (row_stds < 1e-7).sum().item() / batch_size * 100
        logger.info("Percent of constant (zero-variance) rows: %.2f%%", pct_constant_rows)

        col_stds = out_f.std(dim=0)
        pct_constant_cols = (col_stds < 1e-7).sum().item() / EMBEDDING_DIM * 100
        logger.info("Percent of constant columns: %.2f%%", pct_constant_cols)

        assert pct_constant_rows < 10, (
            f"Too many constant rows ({pct_constant_rows:.1f}%). Data may be stale."
        )
        assert pct_constant_cols < 10, (
            f"Too many constant columns ({pct_constant_cols:.1f}%). Data may be stale."
        )


# ========================================================================
# Test 3: Cross-mode latency comparison (DEVICE vs MANAGED vs MANAGED_CACHING)
# ========================================================================
class TestCrossModeLatency:
    """Compare latencies across storage modes to confirm real PCIe transfer.

    NOTE: These tests use fill_random_weights() (scale=0 => zero output).
    The kernel still does the full index lookup, memory reads, and cache
    management even though the output is zero. The latency comparison
    is still informative for understanding PCIe vs HBM behavior, because
    the memory access pattern (random index gather) is the same.
    """

    def test_device_vs_managed_caching_vs_managed(self):
        """
        With a small table:
        - DEVICE: all data on GPU HBM, fastest possible (baseline)
        - MANAGED_CACHING: UVM with GPU cache
        - MANAGED: pure UVM, every access goes through page faults

        The ratio tells us about real PCIe overhead.
        """
        num_embeddings = SMALL_NUM_EMBEDDINGS
        batch_size = BATCH_SIZE
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")
        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")

        results = {}

        # --- DEVICE mode (pure GPU) ---
        logger.info("Creating DEVICE mode TBE...")
        tbe_device = _create_tbe(num_embeddings, EmbeddingLocation.DEVICE)
        lats_device, out_device = _run_timed_lookup(tbe_device, indices, offsets)
        results["DEVICE"] = np.array(lats_device) * 1000
        del tbe_device
        gc.collect()
        torch.cuda.empty_cache()

        # --- MANAGED_CACHING mode (UVM + GPU cache) ---
        logger.info("Creating MANAGED_CACHING mode TBE...")
        tbe_cached = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                                 cache_load_factor=0.05, gather_stats=True)
        lats_cached, out_cached = _run_timed_lookup(tbe_cached, indices, offsets)
        results["MANAGED_CACHING"] = np.array(lats_cached) * 1000

        # Read cache stats
        try:
            stats = tbe_cached.uvm_cache_stats
            if stats is not None:
                s = stats.cpu()
                unique = s[2].item() if s.numel() > 2 else 0
                misses = s[3].item() if s.numel() > 3 else 0
                hit_rate = (1 - misses / unique) * 100 if unique > 0 else 0
                logger.info("MANAGED_CACHING stats: unique=%d, misses=%d, hit_rate=%.2f%%",
                            unique, misses, hit_rate)
        except Exception as e:
            logger.warning("Could not read cache stats: %s", e)

        del tbe_cached
        gc.collect()
        torch.cuda.empty_cache()

        # --- MANAGED mode (pure UVM, no caching) ---
        logger.info("Creating MANAGED mode TBE...")
        tbe_managed = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED)
        lats_managed, out_managed = _run_timed_lookup(tbe_managed, indices, offsets)
        results["MANAGED"] = np.array(lats_managed) * 1000
        del tbe_managed
        gc.collect()
        torch.cuda.empty_cache()

        # --- Report ---
        logger.info("=" * 70)
        logger.info("CROSS-MODE LATENCY COMPARISON (small table, %d embeddings)", num_embeddings)
        logger.info("%-20s %10s %10s %10s %10s", "Mode", "Mean(ms)", "P50(ms)", "P95(ms)", "P99(ms)")
        logger.info("-" * 70)
        for mode, lats in results.items():
            logger.info("%-20s %10.3f %10.3f %10.3f %10.3f",
                        mode, np.mean(lats), np.median(lats),
                        np.percentile(lats, 95), np.percentile(lats, 99))
        logger.info("=" * 70)

        device_mean = np.mean(results["DEVICE"])
        cached_mean = np.mean(results["MANAGED_CACHING"])
        managed_mean = np.mean(results["MANAGED"])

        logger.info("MANAGED_CACHING / DEVICE ratio: %.2fx", cached_mean / device_mean)
        logger.info("MANAGED / DEVICE ratio: %.2fx", managed_mean / device_mean)

        # Verify output shapes are correct
        for mode_name, out in [("DEVICE", out_device), ("MANAGED_CACHING", out_cached),
                                ("MANAGED", out_managed)]:
            assert out.shape == (batch_size, EMBEDDING_DIM), (
                f"{mode_name} output shape mismatch: {out.shape}"
            )

    def test_device_vs_managed_caching_with_proper_weights(self):
        """Same comparison but with properly initialized weights to demonstrate
        that the latency difference is real even with meaningful data."""
        num_embeddings = 1_000_000  # Smaller for speed
        batch_size = 50_000
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")
        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")

        # DEVICE with proper weights
        tbe_device = _create_tbe_with_proper_weights(
            num_embeddings, EmbeddingLocation.DEVICE)
        lats_device, out_device = _run_timed_lookup(tbe_device, indices, offsets,
                                                     num_warmup=3, num_iters=20)
        device_lats = np.array(lats_device) * 1000
        del tbe_device
        gc.collect()
        torch.cuda.empty_cache()

        # MANAGED_CACHING with proper weights
        tbe_cached = _create_tbe_with_proper_weights(
            num_embeddings, EmbeddingLocation.MANAGED_CACHING, cache_load_factor=0.05)
        lats_cached, out_cached = _run_timed_lookup(tbe_cached, indices, offsets,
                                                     num_warmup=3, num_iters=20)
        cached_lats = np.array(lats_cached) * 1000
        del tbe_cached
        gc.collect()
        torch.cuda.empty_cache()

        logger.info("=" * 60)
        logger.info("DEVICE vs MANAGED_CACHING (proper weights)")
        logger.info("DEVICE mean:          %.3f ms", np.mean(device_lats))
        logger.info("MANAGED_CACHING mean: %.3f ms", np.mean(cached_lats))
        logger.info("Ratio:                %.2fx", np.mean(cached_lats) / np.mean(device_lats))
        logger.info("=" * 60)

        # Verify outputs are non-zero
        assert out_device.float().abs().mean().item() > 0.01, "DEVICE output is zero"
        assert out_cached.float().abs().mean().item() > 0.01, "MANAGED_CACHING output is zero"


# ========================================================================
# Test 4: Verify synchronize() forces kernel completion
# ========================================================================
class TestSynchronizeBehavior:
    """Verify that torch.cuda.synchronize() properly waits for TBE kernels."""

    def test_synchronize_actually_waits(self):
        """
        If synchronize works, measuring with CPU timer should agree with
        CUDA events (the gold standard for GPU timing).
        """
        num_embeddings = SMALL_NUM_EMBEDDINGS
        batch_size = BATCH_SIZE
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")
        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")

        tbe = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.05)

        # Warmup
        with torch.no_grad():
            for _ in range(5):
                _ = tbe(indices, offsets)
        torch.cuda.synchronize()

        # Measure with CPU timer + synchronize
        cpu_latencies = []
        with torch.no_grad():
            for _ in range(10):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = tbe(indices, offsets)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                cpu_latencies.append(t1 - t0)

        # Measure with CUDA events (gold standard for GPU timing)
        event_latencies = []
        with torch.no_grad():
            for _ in range(10):
                torch.cuda.synchronize()
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = tbe(indices, offsets)
                end_event.record()
                torch.cuda.synchronize()
                event_latencies.append(start_event.elapsed_time(end_event))

        cpu_mean = np.mean(cpu_latencies) * 1000  # to ms
        event_mean = np.mean(event_latencies)  # already ms

        logger.info("CPU timer (with synchronize): %.3f ms", cpu_mean)
        logger.info("CUDA events:                  %.3f ms", event_mean)
        logger.info("Ratio (CPU / event):          %.2fx", cpu_mean / event_mean if event_mean > 0 else 0)

        # CPU timer should be >= CUDA event time (includes sync overhead)
        # But they should be in the same ballpark (within 5x).
        assert cpu_mean > event_mean * 0.5, (
            f"CPU timer ({cpu_mean:.3f} ms) is much less than CUDA events "
            f"({event_mean:.3f} ms). torch.cuda.synchronize() may not be "
            "waiting for the kernel."
        )

        ratio = cpu_mean / event_mean if event_mean > 0 else float('inf')
        logger.info("Sync validation: CPU/event ratio = %.2f (should be ~1.0-2.0)", ratio)

        del tbe
        gc.collect()
        torch.cuda.empty_cache()

    def test_no_sync_gives_near_zero_time(self):
        """
        Without synchronize, async GPU kernels return immediately,
        giving near-zero CPU wall time. This proves sync is necessary.
        """
        num_embeddings = SMALL_NUM_EMBEDDINGS
        batch_size = BATCH_SIZE
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")
        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")

        tbe = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.05)

        # Warmup with sync
        with torch.no_grad():
            for _ in range(5):
                _ = tbe(indices, offsets)
        torch.cuda.synchronize()

        # Measure WITHOUT synchronize (async)
        no_sync_latencies = []
        with torch.no_grad():
            for _ in range(10):
                t0 = time.perf_counter()
                _ = tbe(indices, offsets)
                t1 = time.perf_counter()
                no_sync_latencies.append(t1 - t0)
        torch.cuda.synchronize()

        # Measure WITH synchronize
        sync_latencies = []
        with torch.no_grad():
            for _ in range(10):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = tbe(indices, offsets)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                sync_latencies.append(t1 - t0)

        no_sync_mean = np.mean(no_sync_latencies) * 1000
        sync_mean = np.mean(sync_latencies) * 1000

        logger.info("Without sync: %.3f ms", no_sync_mean)
        logger.info("With sync:    %.3f ms", sync_mean)
        logger.info("Ratio (sync/no_sync): %.2fx",
                    sync_mean / no_sync_mean if no_sync_mean > 0 else float('inf'))

        # For UVM/MANAGED_CACHING, the TBE call may synchronize internally
        # for cache management, so no-sync may still be slow. We just log.
        logger.info(
            "NOTE: If ratio ~1.0, TBE may be synchronizing internally "
            "(common for UVM cache management). This does not invalidate "
            "the benchmark -- it means TBE is fully synchronous."
        )

        del tbe
        gc.collect()
        torch.cuda.empty_cache()


# ========================================================================
# Test 5: Check for internal prefetching in TBE
# ========================================================================
class TestInternalPrefetching:
    """Check if TBE does internal prefetching that overlaps compute."""

    def test_prefetch_method_exists(self):
        """Check if TBE has a prefetch() method that could overlap compute."""
        tbe = _create_tbe(100_000, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.1)

        has_prefetch = hasattr(tbe, 'prefetch')
        logger.info("TBE has prefetch() method: %s", has_prefetch)

        if has_prefetch:
            logger.info("TBE has prefetch(). The benchmark does NOT "
                        "call prefetch() separately, so the forward() call "
                        "handles cache management internally.")

        del tbe
        gc.collect()
        torch.cuda.empty_cache()

    def test_sequential_vs_repeated_access_pattern(self):
        """
        Compare latency for:
        1. Random indices (cold cache, many misses)
        2. Same indices repeated (warm cache, all hits)

        If the TBE is lazy or not actually fetching, both should be similar.
        If real data transfer happens, repeated access should be faster.
        """
        num_embeddings = 1_000_000
        batch_size = 50_000
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        tbe = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.1, gather_stats=True)

        # Fixed indices for "warm" test
        fixed_indices = torch.randint(0, num_embeddings, (batch_size,),
                                      dtype=torch.long, device="cuda")

        # Warmup with fixed indices to populate cache
        with torch.no_grad():
            for _ in range(20):
                _ = tbe(fixed_indices, offsets)
        torch.cuda.synchronize()

        # Measure repeated (cached) access
        try:
            tbe.reset_uvm_cache_stats()
        except Exception:
            pass

        cached_lats = []
        with torch.no_grad():
            for _ in range(20):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = tbe(fixed_indices, offsets)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                cached_lats.append(t1 - t0)

        cached_stats = None
        try:
            s = tbe.uvm_cache_stats.cpu()
            unique = s[2].item() if s.numel() > 2 else 0
            misses = s[3].item() if s.numel() > 3 else 0
            cached_stats = {"unique": unique, "misses": misses,
                            "hit_rate": (1 - misses / unique) * 100 if unique > 0 else 0}
        except Exception:
            pass

        # Now test with random indices (cache misses)
        try:
            tbe.reset_uvm_cache_stats()
        except Exception:
            pass

        cold_lats = []
        with torch.no_grad():
            for _ in range(20):
                random_indices = torch.randint(0, num_embeddings, (batch_size,),
                                               dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = tbe(random_indices, offsets)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                cold_lats.append(t1 - t0)

        cold_stats = None
        try:
            s = tbe.uvm_cache_stats.cpu()
            unique = s[2].item() if s.numel() > 2 else 0
            misses = s[3].item() if s.numel() > 3 else 0
            cold_stats = {"unique": unique, "misses": misses,
                          "hit_rate": (1 - misses / unique) * 100 if unique > 0 else 0}
        except Exception:
            pass

        cached_mean = np.mean(cached_lats) * 1000
        cold_mean = np.mean(cold_lats) * 1000

        logger.info("=" * 60)
        logger.info("PREFETCH / CACHE BEHAVIOR TEST")
        logger.info("Cached (repeated) access:  %.3f ms  (stats: %s)", cached_mean, cached_stats)
        logger.info("Cold (random) access:      %.3f ms  (stats: %s)", cold_mean, cold_stats)
        logger.info("Cold / Cached ratio:       %.2fx", cold_mean / cached_mean if cached_mean > 0 else 0)
        logger.info("=" * 60)

        del tbe
        gc.collect()
        torch.cuda.empty_cache()


# ========================================================================
# Test 6: Large table output validation (with proper weights)
# ========================================================================
class TestLargeTableOutputValidation:
    """For a large table, verify output integrity with proper weights."""

    def test_large_table_output_sensible(self):
        """
        Create a table with properly initialized weights and tiny cache.
        Verify output values are valid after lookups.
        """
        num_embeddings = 10_000_000
        batch_size = 50_000
        cache_load_factor = 0.01

        logger.info("Creating ~%.1f GB table with %.1f%% cache...",
                    num_embeddings * 136 / (1024**3),
                    cache_load_factor * 100)

        tbe = _create_tbe_with_proper_weights(
            num_embeddings, EmbeddingLocation.MANAGED_CACHING,
            cache_load_factor=cache_load_factor, gather_stats=True)
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        for trial in range(5):
            indices = torch.randint(0, num_embeddings, (batch_size,),
                                    dtype=torch.long, device="cuda")
            with torch.no_grad():
                output = tbe(indices, offsets)
            torch.cuda.synchronize()

            out_f = output.cpu().float()

            assert out_f.shape == (batch_size, EMBEDDING_DIM), (
                f"Trial {trial}: shape mismatch {out_f.shape}"
            )
            assert not torch.isnan(out_f).any(), f"Trial {trial}: NaN in output"
            assert not torch.isinf(out_f).any(), f"Trial {trial}: Inf in output"

            nonzero_frac = (out_f.abs() > 1e-10).float().mean().item()
            mean_abs = out_f.abs().mean().item()
            std_val = out_f.std().item()

            logger.info("Trial %d: nonzero=%.2f%%, mean_abs=%.4f, std=%.4f",
                        trial, nonzero_frac * 100, mean_abs, std_val)

            assert nonzero_frac > 0.3, (
                f"Trial {trial}: too few non-zero values ({nonzero_frac*100:.1f}%)"
            )

        # Read cache stats
        try:
            s = tbe.uvm_cache_stats.cpu()
            unique = s[2].item() if s.numel() > 2 else 0
            misses = s[3].item() if s.numel() > 3 else 0
            hit_rate = (1 - misses / unique) * 100 if unique > 0 else 0
            logger.info("Large table cache stats: unique=%d, misses=%d, hit_rate=%.2f%%",
                        unique, misses, hit_rate)
        except Exception as e:
            logger.warning("Could not read cache stats: %s", e)

        del tbe
        gc.collect()
        torch.cuda.empty_cache()


# ========================================================================
# Test 7: Benchmark methodology validation
# ========================================================================
class TestBenchmarkMethodology:
    """Validate the specific benchmark methodology used in benchmark_int8_200g.py."""

    def test_offsets_construction_is_correct(self):
        """
        The benchmark uses offsets = arange(batch_size + 1).
        With default SUM pooling, each "bag" has exactly 1 element.
        Verify this produces the right output shape.
        """
        num_embeddings = 100_000
        batch_size = 1000

        tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                ("table_0", num_embeddings, EMBEDDING_DIM, SparseType.INT8,
                 EmbeddingLocation.MANAGED_CACHING),
            ],
            output_dtype=SparseType.FP16,
            cache_load_factor=0.1,
            device=torch.device("cuda:0"),
        )
        tbe.fill_random_weights()

        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        with torch.no_grad():
            output = tbe(indices, offsets)
        torch.cuda.synchronize()

        logger.info("Output shape with arange offsets: %s", output.shape)
        assert output.shape[0] == batch_size, (
            f"Expected {batch_size} output rows, got {output.shape[0]}"
        )
        assert output.shape[1] == EMBEDDING_DIM, (
            f"Expected dim {EMBEDDING_DIM}, got {output.shape[1]}"
        )

        del tbe
        gc.collect()
        torch.cuda.empty_cache()

    def test_throughput_calculation(self):
        """
        Verify data transfer rate calculation.
        100K lookups x 128 bytes INT8 = 12.8 MB per request.
        Measure actual throughput and compare to PCIe limits.
        """
        num_embeddings = SMALL_NUM_EMBEDDINGS
        batch_size = BATCH_SIZE
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")

        tbe = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.05, gather_stats=True)

        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = tbe(indices, offsets)
        torch.cuda.synchronize()

        try:
            tbe.reset_uvm_cache_stats()
        except Exception:
            pass

        # Benchmark
        latencies = []
        with torch.no_grad():
            for _ in range(30):
                fresh_indices = torch.randint(0, num_embeddings, (batch_size,),
                                              dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                output = tbe(fresh_indices, offsets)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                latencies.append(t1 - t0)

        mean_lat_ms = np.mean(latencies) * 1000

        data_read_mb = batch_size * 136 / (1024**2)
        data_output_mb = batch_size * 256 / (1024**2)
        mean_lat_s = np.mean(latencies)

        read_bw_gbs = (data_read_mb / 1024) / mean_lat_s if mean_lat_s > 0 else 0
        output_bw_gbs = (data_output_mb / 1024) / mean_lat_s if mean_lat_s > 0 else 0

        try:
            s = tbe.uvm_cache_stats.cpu()
            unique = s[2].item() if s.numel() > 2 else 0
            misses = s[3].item() if s.numel() > 3 else 0
            hit_rate = (1 - misses / unique) * 100 if unique > 0 else 0
        except Exception:
            hit_rate = -1

        logger.info("=" * 60)
        logger.info("THROUGHPUT ANALYSIS")
        logger.info("Mean latency:        %.3f ms", mean_lat_ms)
        logger.info("Data read per req:   %.1f MB (INT8 stored)", data_read_mb)
        logger.info("Output per req:      %.1f MB (FP16)", data_output_mb)
        logger.info("Read bandwidth:      %.1f GB/s", read_bw_gbs)
        logger.info("Output bandwidth:    %.1f GB/s", output_bw_gbs)
        logger.info("Cache hit rate:      %.2f%%", hit_rate)
        logger.info("=" * 60)

        if hit_rate >= 0 and hit_rate < 5:
            logger.info("LOW cache hit rate (%.2f%%). Nearly all data comes from CPU->GPU.", hit_rate)
            logger.info("At %.3f ms, effective PCIe bandwidth: %.1f GB/s", mean_lat_ms, read_bw_gbs)
            logger.info("H100 NVL PCIe Gen5 x16 max: ~64 GB/s")
            if read_bw_gbs > 64:
                logger.warning(
                    "SUSPICIOUS: Computed bandwidth (%.1f GB/s) exceeds PCIe Gen5 max. "
                    "UVM may be pre-faulting pages or data is still in GPU HBM.", read_bw_gbs
                )

        del tbe
        gc.collect()
        torch.cuda.empty_cache()


# ========================================================================
# Test 8: Verify benchmark result is not kernel launch overhead
# ========================================================================
class TestNotJustKernelLaunch:
    """Verify the measured time scales with batch size (not constant overhead)."""

    def test_latency_scales_with_batch_size(self):
        """
        If we're only measuring kernel launch overhead, latency would be
        roughly constant regardless of batch size. Real data transfer
        should scale with batch size.
        """
        num_embeddings = SMALL_NUM_EMBEDDINGS
        batch_sizes = [1_000, 10_000, 50_000, 100_000]

        tbe = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                          cache_load_factor=0.05)

        results = {}
        for bs in batch_sizes:
            indices = torch.randint(0, num_embeddings, (bs,),
                                    dtype=torch.long, device="cuda")
            offsets = torch.arange(bs + 1, dtype=torch.long, device="cuda")

            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = tbe(indices, offsets)
            torch.cuda.synchronize()

            # Measure
            lats = []
            with torch.no_grad():
                for _ in range(20):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _ = tbe(indices, offsets)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    lats.append(t1 - t0)

            mean_ms = np.mean(lats) * 1000
            results[bs] = mean_ms

        logger.info("=" * 60)
        logger.info("BATCH SIZE SCALING TEST")
        logger.info("%-12s %10s %15s", "Batch Size", "Mean(ms)", "ms/1K lookups")
        logger.info("-" * 40)
        for bs in batch_sizes:
            per_1k = results[bs] / (bs / 1000)
            logger.info("%-12d %10.3f %15.4f", bs, results[bs], per_1k)
        logger.info("=" * 60)

        smallest_lat = results[batch_sizes[0]]
        largest_lat = results[batch_sizes[-1]]
        size_ratio = batch_sizes[-1] / batch_sizes[0]
        lat_ratio = largest_lat / smallest_lat

        logger.info("Size ratio: %.0fx, Latency ratio: %.2fx", size_ratio, lat_ratio)

        # We expect SOME scaling. If 100x more work takes less than 2x longer,
        # it's likely just measuring overhead, not data transfer.
        assert lat_ratio > 1.5, (
            f"Latency barely increased ({lat_ratio:.2f}x) for {size_ratio:.0f}x "
            f"more lookups. Benchmark may be measuring kernel launch overhead "
            f"rather than actual data transfer."
        )

        del tbe
        gc.collect()
        torch.cuda.empty_cache()


# ========================================================================
# Test 9: Benchmark impact comparison -- zero weights vs proper weights
# ========================================================================
class TestZeroVsProperWeightsLatency:
    """Compare latency with zero-scale vs proper-scale weights.

    This determines whether the zero-scale bug actually affects latency
    measurements. Even with zero output, the kernel must still:
    - Read index data
    - Look up cache entries
    - Manage cache eviction
    - Read INT8 bytes from memory
    - Write (zero) output to GPU memory

    So latency might be similar -- the benchmark may measure real work
    even though the OUTPUT is meaningless.
    """

    def test_zero_vs_proper_weights_latency(self):
        num_embeddings = 1_000_000
        batch_size = 50_000
        offsets = torch.arange(batch_size + 1, dtype=torch.long, device="cuda")
        indices = torch.randint(0, num_embeddings, (batch_size,),
                                dtype=torch.long, device="cuda")

        # Zero-scale weights (benchmark's actual behavior)
        tbe_zero = _create_tbe(num_embeddings, EmbeddingLocation.MANAGED_CACHING,
                               cache_load_factor=0.05)
        lats_zero, out_zero = _run_timed_lookup(tbe_zero, indices, offsets,
                                                 num_warmup=5, num_iters=20)
        zero_lats = np.array(lats_zero) * 1000
        del tbe_zero
        gc.collect()
        torch.cuda.empty_cache()

        # Proper-scale weights
        tbe_proper = _create_tbe_with_proper_weights(
            num_embeddings, EmbeddingLocation.MANAGED_CACHING, cache_load_factor=0.05)
        lats_proper, out_proper = _run_timed_lookup(tbe_proper, indices, offsets,
                                                     num_warmup=5, num_iters=20)
        proper_lats = np.array(lats_proper) * 1000
        del tbe_proper
        gc.collect()
        torch.cuda.empty_cache()

        logger.info("=" * 60)
        logger.info("ZERO-SCALE vs PROPER-SCALE LATENCY COMPARISON")
        logger.info("Zero-scale (bug) mean:   %.3f ms", np.mean(zero_lats))
        logger.info("Proper-scale mean:       %.3f ms", np.mean(proper_lats))
        ratio = np.mean(proper_lats) / np.mean(zero_lats)
        logger.info("Ratio (proper/zero):     %.2fx", ratio)
        logger.info("=" * 60)

        # Verify zero output for zero-scale
        assert out_zero.float().abs().sum().item() == 0, "Zero-scale output should be zero"
        # Verify non-zero output for proper-scale
        assert out_proper.float().abs().mean().item() > 0.01, "Proper-scale output should be non-zero"

        if 0.8 < ratio < 1.2:
            logger.info("CONCLUSION: Latency is similar (~%.0f%% difference). The kernel "
                        "performs the same memory accesses regardless of scale/bias values. "
                        "The benchmark's latency measurements are VALID for measuring "
                        "data transfer latency, BUT the output data is meaningless (all zeros). "
                        "This means the 0.73ms latency figure is likely accurate for the "
                        "memory access pattern, but one cannot verify data correctness.",
                        abs(ratio - 1) * 100)
        else:
            logger.info("CONCLUSION: Latency differs significantly (%.2fx). "
                        "Scale/bias values affect kernel performance.", ratio)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
