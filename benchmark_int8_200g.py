"""
Benchmark: 200GB INT8 embedding table, dim=128, 100K lookups per request.

Uses FBGEMM's IntNBitTableBatchedEmbeddingBagsCodegen (inference TBE)
with MANAGED_CACHING for CPU-resident INT8 embeddings with GPU cache.

Measures end-to-end latency (mean, P50, P90, P95, P99, P99.9),
throughput (QPS), and GPU cache hit rate.
"""

import gc
import logging
import time
from typing import List, Optional

import numpy as np
import torch

from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
    EmbeddingLocation,
)
from fbgemm_gpu.split_embedding_configs import SparseType

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("benchmark_int8_200g")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BATCH_SIZE = 100_000
NUM_WARMUP_ITERS = 20
NUM_BENCHMARK_ITERS = 100
EMBEDDING_DIM = 128
TARGET_TABLE_GB = 200.0
NUM_TABLES = 1
CACHE_LOAD_FACTOR = 0.05  # default, overridden in sweep

# Cache factors to benchmark (fraction of table cached on GPU)
# 200GB table: 1%=2GB, 5%=10GB, 10%=20GB, 20%=40GB, 30%=60GB
CACHE_FACTORS = [0.01, 0.05, 0.10, 0.20, 0.30]


def get_available_memory_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 ** 2)
    return 300.0


def generate_batches(
    num_batches: int,
    batch_size: int,
    num_embeddings: int,
) -> List[torch.Tensor]:
    """Generate uniformly random request batches on GPU.

    Each request gets a fresh set of 100K random IDs drawn uniformly
    from [0, num_embeddings). No two requests share the same ID set.
    """
    batches = []
    for _ in range(num_batches):
        ids = torch.randint(0, num_embeddings, (batch_size,), dtype=torch.long, device="cuda")
        batches.append(ids)
    return batches


def read_cache_stats(tbe) -> Optional[dict]:
    """Read UVM cache stats from the TBE."""
    try:
        stats = tbe.uvm_cache_stats
        if stats is None:
            return None
        s = stats.cpu()
        n = s.numel()
        requested = s[1].item() if n > 1 else 0
        unique = s[2].item() if n > 2 else 0
        misses = s[3].item() if n > 3 else 0
        conflict_unique = s[4].item() if n > 4 else 0
        conflict = s[5].item() if n > 5 else 0
        hit_rate = (1.0 - misses / unique) * 100.0 if unique > 0 else 0.0
        return {
            "num_calls": s[0].item() if n > 0 else 0,
            "num_requested_indices": int(requested),
            "num_unique_indices": int(unique),
            "num_unique_misses": int(misses),
            "num_conflict_unique_misses": int(conflict_unique),
            "num_conflict_misses": int(conflict),
            "cache_hit_rate": hit_rate,
        }
    except Exception as e:
        logger.warning("Failed to read cache stats: %s", e)
        return None


def run_single_benchmark(
    num_embeddings: int,
    cache_load_factor: float,
    batches: List[torch.Tensor],
    offsets: torch.Tensor,
) -> dict:
    """Run benchmark for a single cache size configuration."""
    actual_bytes_per_row = EMBEDDING_DIM + 8
    actual_mem_gb = (num_embeddings * actual_bytes_per_row) / (1024 ** 3)
    cache_gb = actual_mem_gb * cache_load_factor

    logger.info("-" * 60)
    logger.info("Cache factor: %.0f%% (%.1f GB GPU cache)", cache_load_factor * 100, cache_gb)
    logger.info("-" * 60)

    # Create TBE
    t_create_start = time.perf_counter()
    tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[
            ("table_0", num_embeddings, EMBEDDING_DIM, SparseType.INT8, EmbeddingLocation.MANAGED_CACHING),
        ],
        output_dtype=SparseType.FP16,
        cache_load_factor=cache_load_factor,
        device=torch.device("cuda:0"),
        gather_uvm_cache_stats=True,
    )
    logger.info("Filling random weights...")
    tbe.fill_random_weights()

    # Fix: fill_random_weights() sets INT8 scale=0, bias=0, producing all-zero
    # outputs. Manually set non-zero scale/bias so outputs are meaningful.
    for split in tbe.split_embedding_weights():
        weight_tensor = split[0]
        # INT8 row layout: [dim bytes of quantized data | 4 bytes scale | 4 bytes bias]
        # Set scale=1.0 and bias=0.0 so output = 1.0 * quantized_value + 0.0
        row_width = weight_tensor.shape[1]
        scale_bias_view = weight_tensor[:, row_width - 8:].view(torch.float32).reshape(-1, 2)
        scale_bias_view[:, 0] = 1.0  # scale
        scale_bias_view[:, 1] = 0.0  # bias

    t_create_end = time.perf_counter()

    gpu_mem_allocated_mb = torch.cuda.memory_allocated() / 1e6
    gpu_mem_reserved_mb = torch.cuda.memory_reserved() / 1e6
    logger.info("GPU mem: %.0f MB allocated, %.0f MB reserved", gpu_mem_allocated_mb, gpu_mem_reserved_mb)

    # Warmup
    logger.info("Warming up (%d iters)...", NUM_WARMUP_ITERS)
    with torch.no_grad():
        for i in range(NUM_WARMUP_ITERS):
            _ = tbe(batches[i], offsets)
    torch.cuda.synchronize()

    # Reset cache stats
    try:
        tbe.reset_uvm_cache_stats()
    except Exception:
        pass

    # Benchmark
    logger.info("Benchmarking (%d iters)...", NUM_BENCHMARK_ITERS)
    latencies = []
    with torch.no_grad():
        for i in range(NUM_BENCHMARK_ITERS):
            batch = batches[NUM_WARMUP_ITERS + i]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = tbe(batch, offsets)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append(t1 - t0)

    lat_ms = np.array(latencies) * 1000.0
    total_queries = NUM_BENCHMARK_ITERS * BATCH_SIZE
    total_time_s = sum(latencies)
    qps = total_queries / total_time_s if total_time_s > 0 else 0.0

    cache_stats = read_cache_stats(tbe)

    result = {
        "cache_factor": cache_load_factor,
        "cache_gb": cache_gb,
        "gpu_mem_mb": gpu_mem_allocated_mb,
        "create_time_s": t_create_end - t_create_start,
        "mean_ms": float(np.mean(lat_ms)),
        "std_ms": float(np.std(lat_ms)),
        "min_ms": float(np.min(lat_ms)),
        "max_ms": float(np.max(lat_ms)),
        "p50_ms": float(np.percentile(lat_ms, 50)),
        "p90_ms": float(np.percentile(lat_ms, 90)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "p999_ms": float(np.percentile(lat_ms, 99.9)),
        "qps": qps,
        "cache_hit_rate": cache_stats["cache_hit_rate"] if cache_stats else 0.0,
        "cache_stats": cache_stats,
    }

    logger.info("  Mean: %.3f ms, P99: %.3f ms, QPS: %,.0f, Hit rate: %.2f%%",
                result["mean_ms"], result["p99_ms"], result["qps"],
                result["cache_hit_rate"])

    # Cleanup
    del tbe
    gc.collect()
    torch.cuda.empty_cache()

    return result


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_mb = torch.cuda.get_device_properties(0).total_memory / 1e6
    avail_gb = get_available_memory_gb()

    logger.info("=" * 70)
    logger.info("200GB INT8 Embedding Benchmark - Cache Size Sweep")
    logger.info("=" * 70)
    logger.info("GPU: %s (%.0f MB)", gpu_name, gpu_mem_mb)
    logger.info("Available system RAM: %.1f GB", avail_gb)

    # Compute table size
    actual_bytes_per_row = EMBEDDING_DIM + 8
    overhead_gb = 25.0
    max_table_gb = avail_gb - overhead_gb
    effective_target = min(TARGET_TABLE_GB, max_table_gb)
    num_embeddings = int((effective_target * (1024 ** 3)) / actual_bytes_per_row)
    actual_mem_gb = (num_embeddings * actual_bytes_per_row) / (1024 ** 3)
    logical_mem_gb = (num_embeddings * EMBEDDING_DIM) / (1024 ** 3)

    logger.info("Table: %d rows (%.2f GB actual), dim=%d, INT8",
                num_embeddings, actual_mem_gb, EMBEDDING_DIM)

    # Generate all batches once (reused across cache configs)
    total_batches = NUM_WARMUP_ITERS + NUM_BENCHMARK_ITERS
    logger.info("Generating %d batches of %d uniform random IDs...", total_batches, BATCH_SIZE)
    batches = generate_batches(total_batches, BATCH_SIZE, num_embeddings)
    offsets = torch.arange(BATCH_SIZE + 1, dtype=torch.long, device="cuda")

    # Run benchmarks for each cache size
    all_results = []
    for cf in CACHE_FACTORS:
        cache_gb = actual_mem_gb * cf
        # Check if cache fits in GPU memory (leave 15GB headroom for other allocations)
        gpu_free_gb = (gpu_mem_mb - 15000) / 1024  # conservative free estimate
        if cache_gb > gpu_free_gb:
            logger.warning("Skipping cache_factor=%.2f (%.1f GB) - exceeds GPU memory", cf, cache_gb)
            continue
        result = run_single_benchmark(num_embeddings, cf, batches, offsets)
        all_results.append(result)

    # Format report
    lines = []
    lines.append("=" * 90)
    lines.append("200GB INT8 EMBEDDING BENCHMARK - GPU CACHE SIZE SWEEP")
    lines.append("=" * 90)
    lines.append(f"GPU              : {gpu_name}")
    lines.append(f"GPU memory       : {gpu_mem_mb:.0f} MB")
    lines.append(f"Embedding dtype  : INT8 (output: FP16)")
    lines.append(f"Embedding dim    : {EMBEDDING_DIM}")
    lines.append(f"Table size       : {actual_mem_gb:.2f} GB actual ({logical_mem_gb:.2f} GB logical)")
    lines.append(f"Rows             : {num_embeddings:,}")
    lines.append(f"Batch size       : {BATCH_SIZE:,} (lookups per request)")
    lines.append(f"Benchmark iters  : {NUM_BENCHMARK_ITERS}")
    lines.append(f"ID distribution  : Uniform random [0, {num_embeddings:,})")
    lines.append("")

    # Detailed results per cache size
    for r in all_results:
        lines.append("-" * 90)
        lines.append(f"Cache: {r['cache_factor']*100:.0f}% ({r['cache_gb']:.1f} GB)  |  GPU mem: {r['gpu_mem_mb']:.0f} MB")
        lines.append("-" * 90)
        lines.append(f"  Mean latency   : {r['mean_ms']:.3f} ms")
        lines.append(f"  Std            : {r['std_ms']:.3f} ms")
        lines.append(f"  P50            : {r['p50_ms']:.3f} ms")
        lines.append(f"  P90            : {r['p90_ms']:.3f} ms")
        lines.append(f"  P95            : {r['p95_ms']:.3f} ms")
        lines.append(f"  P99            : {r['p99_ms']:.3f} ms")
        lines.append(f"  P99.9          : {r['p999_ms']:.3f} ms")
        lines.append(f"  Min/Max        : {r['min_ms']:.3f} / {r['max_ms']:.3f} ms")
        lines.append(f"  Throughput     : {r['qps']:,.0f} lookups/sec ({1000.0/r['mean_ms']:.0f} req/s)")
        lines.append(f"  Cache hit rate : {r['cache_hit_rate']:.2f}%")
        lines.append("")

    # Summary comparison table
    lines.append("=" * 90)
    lines.append("SUMMARY COMPARISON")
    lines.append("=" * 90)
    hdr = f"{'Cache %':>8} {'Cache GB':>9} {'GPU MB':>8} {'Mean ms':>8} {'P50 ms':>8} {'P95 ms':>8} {'P99 ms':>8} {'P99.9 ms':>9} {'QPS':>14} {'Hit %':>7}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in all_results:
        lines.append(
            f"{r['cache_factor']*100:>7.0f}% "
            f"{r['cache_gb']:>9.1f} "
            f"{r['gpu_mem_mb']:>8.0f} "
            f"{r['mean_ms']:>8.3f} "
            f"{r['p50_ms']:>8.3f} "
            f"{r['p95_ms']:>8.3f} "
            f"{r['p99_ms']:>8.3f} "
            f"{r['p999_ms']:>9.3f} "
            f"{r['qps']:>14,.0f} "
            f"{r['cache_hit_rate']:>6.2f}%"
        )
    lines.append("")
    lines.append("=" * 90)

    report = "\n".join(lines)
    print("\n" + report)

    output_path = "/mnt/data2/embedding_cache_torchrec/benchmark_int8_200g_results.txt"
    with open(output_path, "w") as f:
        f.write(report + "\n")
    logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    main()
