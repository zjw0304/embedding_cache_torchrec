"""
Benchmark suite for embedding cache inference system.

Measures end-to-end latency, throughput (QPS), GPU cache hit rates,
and compares FP32 vs FP16 embedding storage performance.
"""

import gc
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, "/mnt/data2/embedding_cache_torchrec")

from embedding_config import (
    CacheConfig,
    EmbeddingPrecision,
    EmbeddingSystemConfig,
    EmbeddingTableSpec,
    estimate_memory_bytes,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import CacheAlgorithm
from inference_model import EmbeddingInferenceModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("benchmark")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BATCH_SIZE = 100_000
NUM_WARMUP_ITERS = 10
NUM_BENCHMARK_ITERS = 50
EMBEDDING_DIM = 128
NUM_TABLES = 4


def get_available_memory_gb() -> float:
    """Return available system memory in GB from /proc/meminfo."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024 ** 2)
    return 32.0  # fallback


def compute_table_config(
    target_gb: float,
    precision: EmbeddingPrecision,
    num_tables: int = NUM_TABLES,
    embedding_dim: int = EMBEDDING_DIM,
) -> List[EmbeddingTableSpec]:
    """Create table specs fitting within target_gb total."""
    bytes_per_element = 4 if precision == EmbeddingPrecision.FP32 else 2
    bytes_per_row = embedding_dim * bytes_per_element
    total_rows = int((target_gb * (1024 ** 3)) / bytes_per_row)
    rows_per_table = total_rows // num_tables

    return [
        EmbeddingTableSpec(
            name=f"table_{i}",
            num_embeddings=rows_per_table,
            embedding_dim=embedding_dim,
            precision=precision,
        )
        for i in range(num_tables)
    ]


# ---------------------------------------------------------------------------
# Latency statistics
# ---------------------------------------------------------------------------

@dataclass
class LatencyStats:
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    qps: float
    num_iters: int
    batch_size: int

    def __str__(self) -> str:
        return (
            f"  Iterations : {self.num_iters}\n"
            f"  Batch size : {self.batch_size}\n"
            f"  Mean       : {self.mean_ms:.3f} ms\n"
            f"  Std        : {self.std_ms:.3f} ms\n"
            f"  Min        : {self.min_ms:.3f} ms\n"
            f"  Max        : {self.max_ms:.3f} ms\n"
            f"  P50        : {self.p50_ms:.3f} ms\n"
            f"  P95        : {self.p95_ms:.3f} ms\n"
            f"  P99        : {self.p99_ms:.3f} ms\n"
            f"  Throughput : {self.qps:,.0f} QPS (queries/sec)"
        )


def compute_stats(latencies_s: List[float], batch_size: int) -> LatencyStats:
    arr = np.array(latencies_s) * 1000.0  # convert to ms
    total_queries = len(latencies_s) * batch_size
    total_time_s = sum(latencies_s)
    qps = total_queries / total_time_s if total_time_s > 0 else 0.0
    return LatencyStats(
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        qps=qps,
        num_iters=len(latencies_s),
        batch_size=batch_size,
    )


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def generate_batches(
    num_batches: int,
    batch_size: int,
    num_embeddings: int,
) -> List[torch.Tensor]:
    """Generate synthetic request batches with Zipf-distributed IDs."""
    batches = []
    for _ in range(num_batches):
        # Zipf distribution (skewed) to simulate realistic access patterns
        zipf_ids = np.random.zipf(a=1.5, size=batch_size)
        # Clip to valid range
        ids = np.clip(zipf_ids, 1, num_embeddings) - 1
        batches.append(torch.from_numpy(ids.astype(np.int64)))
    return batches


def _read_cache_stats(model: EmbeddingInferenceModel) -> Optional[dict]:
    """Read UVM cache stats directly from TBE, handling the 6-element tensor."""
    if not model.config.cache.gather_cache_stats:
        return None
    try:
        stats = model.tbe.uvm_cache_stats
        if stats is None:
            return None
        s = stats.cpu()
        n = s.numel()
        return {
            "num_calls": s[0].item() if n > 0 else 0,
            "num_requested_indices": s[1].item() if n > 1 else 0,
            "num_unique_indices": s[2].item() if n > 2 else 0,
            "num_unique_misses": s[3].item() if n > 3 else 0,
            "num_conflict_unique_misses": s[4].item() if n > 4 else 0,
            "num_conflict_misses": s[5].item() if n > 5 else 0,
        }
    except Exception:
        return None


def run_benchmark_single_config(
    precision: EmbeddingPrecision,
    table_size_gb: float,
    batch_size: int = BATCH_SIZE,
    num_warmup: int = NUM_WARMUP_ITERS,
    num_iters: int = NUM_BENCHMARK_ITERS,
) -> Dict:
    """Run benchmark for a single precision configuration."""
    label = precision.value.upper()
    logger.info("=" * 60)
    logger.info("Benchmark: %s (%.1f GB target)", label, table_size_gb)
    logger.info("=" * 60)

    # Build config
    tables = compute_table_config(table_size_gb, precision)
    num_embeddings = tables[0].num_embeddings
    config = EmbeddingSystemConfig(
        tables=tables,
        cache=CacheConfig(
            cache_load_factor=0.2,
            cache_algorithm=CacheAlgorithm.LRU,
            gather_cache_stats=True,
        ),
    )

    mem_est = estimate_memory_bytes(config)
    logger.info(
        "Embedding memory: %.2f GB, Cache estimate: %.2f GB",
        mem_est["total_embedding_gb"],
        mem_est["estimated_cache_gb"],
    )

    # Create model
    logger.info("Creating model...")
    model = EmbeddingInferenceModel(config, enable_dedup=True)

    # Generate batches
    total_batches = num_warmup + num_iters
    logger.info(
        "Generating %d batches of %d IDs (num_embeddings=%d)...",
        total_batches, batch_size, num_embeddings,
    )
    batches = generate_batches(total_batches, batch_size, num_embeddings)

    # Warmup
    logger.info("Warming up (%d iterations)...", num_warmup)
    model.warmup_cache(num_warmup_ids=min(10000, num_embeddings))
    with torch.no_grad():
        for i in range(num_warmup):
            _ = model(batches[i], table_index=0)
    torch.cuda.synchronize()

    # Reset cache stats after warmup
    try:
        if model.tbe.uvm_cache_stats is not None:
            model.tbe.reset_uvm_cache_stats()
    except Exception:
        pass

    # Benchmark
    logger.info("Running benchmark (%d iterations)...", num_iters)
    latencies = []
    with torch.no_grad():
        for i in range(num_iters):
            batch = batches[num_warmup + i]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(batch, table_index=0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append(t1 - t0)

    stats = compute_stats(latencies, batch_size)

    # Read cache stats directly from the TBE (the model's get_cache_stats
    # has an off-by-one indexing bug with 6-element tensors).
    cache_stats = _read_cache_stats(model)

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "precision": label,
        "table_size_gb": table_size_gb,
        "actual_embedding_gb": mem_est["total_embedding_gb"],
        "cache_gb": mem_est["estimated_cache_gb"],
        "num_embeddings_per_table": num_embeddings,
        "stats": stats,
        "cache_stats": cache_stats,
    }


# ---------------------------------------------------------------------------
# Multi-table benchmark
# ---------------------------------------------------------------------------

def run_multi_table_benchmark(
    precision: EmbeddingPrecision,
    table_size_gb: float,
    batch_size: int = BATCH_SIZE,
    num_warmup: int = NUM_WARMUP_ITERS,
    num_iters: int = NUM_BENCHMARK_ITERS,
) -> Dict:
    """Benchmark multi-table lookup via forward_multi."""
    label = precision.value.upper()
    logger.info("=" * 60)
    logger.info("Multi-table benchmark: %s (%.1f GB target)", label, table_size_gb)
    logger.info("=" * 60)

    tables = compute_table_config(table_size_gb, precision)
    num_embeddings = tables[0].num_embeddings
    config = EmbeddingSystemConfig(
        tables=tables,
        cache=CacheConfig(
            cache_load_factor=0.2,
            cache_algorithm=CacheAlgorithm.LRU,
            gather_cache_stats=True,
        ),
    )

    mem_est = estimate_memory_bytes(config)
    logger.info(
        "Embedding memory: %.2f GB, Cache: %.2f GB",
        mem_est["total_embedding_gb"],
        mem_est["estimated_cache_gb"],
    )

    model = EmbeddingInferenceModel(config, enable_dedup=True)

    # Per-table batch size (split evenly)
    per_table_batch = batch_size // NUM_TABLES
    total_batches = num_warmup + num_iters

    logger.info(
        "Generating %d multi-table batches (%d IDs/table)...",
        total_batches, per_table_batch,
    )
    multi_batches = []
    for _ in range(total_batches):
        batch_dict = {}
        for ti in range(NUM_TABLES):
            zipf_ids = np.random.zipf(a=1.5, size=per_table_batch)
            ids = np.clip(zipf_ids, 1, num_embeddings) - 1
            batch_dict[ti] = torch.from_numpy(ids.astype(np.int64))
        multi_batches.append(batch_dict)

    # Warmup
    logger.info("Warming up...")
    model.warmup_cache(num_warmup_ids=min(10000, num_embeddings))
    with torch.no_grad():
        for i in range(num_warmup):
            _ = model.forward_multi(multi_batches[i])
    torch.cuda.synchronize()

    # Benchmark
    logger.info("Running multi-table benchmark (%d iterations)...", num_iters)
    latencies = []
    with torch.no_grad():
        for i in range(num_iters):
            batch = multi_batches[num_warmup + i]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model.forward_multi(batch)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append(t1 - t0)

    stats = compute_stats(latencies, batch_size)
    cache_stats = _read_cache_stats(model)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "precision": label,
        "table_size_gb": table_size_gb,
        "actual_embedding_gb": mem_est["total_embedding_gb"],
        "stats": stats,
        "cache_stats": cache_stats,
    }


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def format_cache_stats(cache_stats: Optional[dict]) -> str:
    if cache_stats is None:
        return "  (cache stats not available)"
    lines = []
    requested = cache_stats.get("num_requested_indices", 0)
    unique = cache_stats.get("num_unique_indices", 0)
    misses = cache_stats.get("num_unique_misses", 0)
    conflict_unique = cache_stats.get("num_conflict_unique_misses", 0)
    conflict = cache_stats.get("num_conflict_misses", 0)
    calls = cache_stats.get("num_calls", 0)

    hit_rate = 0.0
    if unique > 0:
        hit_rate = (1.0 - misses / unique) * 100.0

    lines.append(f"  Calls              : {calls}")
    lines.append(f"  Requested indices  : {requested:,}")
    lines.append(f"  Unique indices     : {unique:,}")
    lines.append(f"  Unique misses      : {misses:,}")
    lines.append(f"  Conflict misses    : {conflict:,} (unique: {conflict_unique:,})")
    lines.append(f"  Cache hit rate     : {hit_rate:.2f}%")
    return "\n".join(lines)


def format_results(results: List[Dict]) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("EMBEDDING CACHE BENCHMARK RESULTS")
    lines.append("=" * 70)
    lines.append(f"GPU: {torch.cuda.get_device_name(0)}")
    lines.append(f"Batch size: {BATCH_SIZE:,}")
    lines.append(f"Benchmark iterations: {NUM_BENCHMARK_ITERS}")
    lines.append(f"Warmup iterations: {NUM_WARMUP_ITERS}")
    lines.append(f"Embedding dim: {EMBEDDING_DIM}")
    lines.append(f"Number of tables: {NUM_TABLES}")
    lines.append("")

    for r in results:
        label = r.get("label", r["precision"])
        lines.append("-" * 70)
        lines.append(f"{label}")
        lines.append("-" * 70)
        lines.append(f"  Embedding size : {r['actual_embedding_gb']:.2f} GB")
        lines.append(f"  Rows/table     : {r['num_embeddings_per_table']:,}")
        lines.append("")
        lines.append("Latency:")
        lines.append(str(r["stats"]))
        lines.append("")
        lines.append("GPU Cache Stats:")
        lines.append(format_cache_stats(r.get("cache_stats")))
        lines.append("")

    # Comparison table if we have FP32 and FP16
    fp32_results = [r for r in results if r["precision"] == "FP32" and "multi" not in r.get("label", "").lower()]
    fp16_results = [r for r in results if r["precision"] == "FP16" and "multi" not in r.get("label", "").lower()]
    if fp32_results and fp16_results:
        fp32 = fp32_results[0]
        fp16 = fp16_results[0]
        lines.append("=" * 70)
        lines.append("FP32 vs FP16 COMPARISON (single-table)")
        lines.append("=" * 70)
        lines.append(f"{'Metric':<25} {'FP32':>15} {'FP16':>15} {'Speedup':>10}")
        lines.append("-" * 65)

        fp32_s = fp32["stats"]
        fp16_s = fp16["stats"]
        speedup_mean = fp32_s.mean_ms / fp16_s.mean_ms if fp16_s.mean_ms > 0 else 0
        speedup_p50 = fp32_s.p50_ms / fp16_s.p50_ms if fp16_s.p50_ms > 0 else 0
        speedup_p99 = fp32_s.p99_ms / fp16_s.p99_ms if fp16_s.p99_ms > 0 else 0
        qps_ratio = fp16_s.qps / fp32_s.qps if fp32_s.qps > 0 else 0

        lines.append(f"{'Mean latency (ms)':<25} {fp32_s.mean_ms:>15.3f} {fp16_s.mean_ms:>15.3f} {speedup_mean:>9.2f}x")
        lines.append(f"{'P50 latency (ms)':<25} {fp32_s.p50_ms:>15.3f} {fp16_s.p50_ms:>15.3f} {speedup_p50:>9.2f}x")
        lines.append(f"{'P99 latency (ms)':<25} {fp32_s.p99_ms:>15.3f} {fp16_s.p99_ms:>15.3f} {speedup_p99:>9.2f}x")
        lines.append(f"{'Throughput (QPS)':<25} {fp32_s.qps:>15,.0f} {fp16_s.qps:>15,.0f} {qps_ratio:>9.2f}x")
        lines.append(f"{'Embedding size (GB)':<25} {fp32['actual_embedding_gb']:>15.2f} {fp16['actual_embedding_gb']:>15.2f}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(42)
    torch.manual_seed(42)

    # Determine table size based on available memory
    avail_gb = get_available_memory_gb()
    logger.info("Available memory: %.1f GB", avail_gb)

    # Use up to 60% of available memory for the embedding table,
    # leaving room for cache, model overhead, and OS.
    # We run FP32 and FP16 sequentially, so we only need to fit one at a time.
    max_table_gb = avail_gb * 0.60
    # Cap at 200GB (the original target), minimum 2GB for testing
    table_size_gb = max(2.0, min(200.0, max_table_gb))

    # For FP16, same GB target means 2x more rows
    fp32_table_gb = table_size_gb
    fp16_table_gb = table_size_gb

    logger.info("Target table size: %.1f GB per config", table_size_gb)
    logger.info("GPU: %s", torch.cuda.get_device_name(0))
    logger.info("GPU memory: %.0f MB", torch.cuda.get_device_properties(0).total_memory / 1e6)

    results = []

    # --- FP32 single-table benchmark ---
    r = run_benchmark_single_config(
        precision=EmbeddingPrecision.FP32,
        table_size_gb=fp32_table_gb,
    )
    r["label"] = "FP32 Single-Table Lookup"
    results.append(r)

    # --- FP16 single-table benchmark ---
    r = run_benchmark_single_config(
        precision=EmbeddingPrecision.FP16,
        table_size_gb=fp16_table_gb,
    )
    r["label"] = "FP16 Single-Table Lookup"
    results.append(r)

    # --- FP32 multi-table benchmark ---
    r = run_multi_table_benchmark(
        precision=EmbeddingPrecision.FP32,
        table_size_gb=fp32_table_gb,
    )
    r["label"] = "FP32 Multi-Table Lookup"
    r["num_embeddings_per_table"] = r["actual_embedding_gb"] * (1024 ** 3) / (EMBEDDING_DIM * 4 * NUM_TABLES)
    results.append(r)

    # Format and print results
    report = format_results(results)
    print("\n" + report)

    # Save to file
    output_path = "/mnt/data2/embedding_cache_torchrec/benchmark_results.txt"
    with open(output_path, "w") as f:
        f.write(report + "\n")
    logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    main()
