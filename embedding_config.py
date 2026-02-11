"""
TorchRec embedding table configuration with CPU storage and GPU caching.

Configures FBGEMM split table batched embeddings with MANAGED_CACHING mode
(UVM caching) for CPU-resident embedding tables with GPU-side cache.
Supports FP32 and FP16 precision, configurable table sizes, and LRU/LFU
cache eviction policies.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    CacheAlgorithm,
    ComputeDevice,
    EmbeddingLocation,
    PoolingMode,
    SplitTableBatchedEmbeddingBagsCodegen,
)


class EmbeddingPrecision(Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


@dataclass
class EmbeddingTableSpec:
    """Specification for a single embedding table."""

    name: str
    num_embeddings: int
    embedding_dim: int
    precision: EmbeddingPrecision = EmbeddingPrecision.FP32


@dataclass
class CacheConfig:
    """Configuration for GPU-side UVM cache."""

    cache_load_factor: float = 0.2
    cache_algorithm: CacheAlgorithm = CacheAlgorithm.LRU
    cache_precision: Optional[SparseType] = None
    gather_cache_stats: bool = False


@dataclass
class EmbeddingSystemConfig:
    """Top-level configuration for the embedding system."""

    tables: List[EmbeddingTableSpec] = field(default_factory=list)
    cache: CacheConfig = field(default_factory=CacheConfig)
    device: torch.device = field(default_factory=lambda: torch.device("cuda:0"))


def _sparse_type_from_precision(precision: EmbeddingPrecision) -> SparseType:
    if precision == EmbeddingPrecision.FP32:
        return SparseType.FP32
    elif precision == EmbeddingPrecision.FP16:
        return SparseType.FP16
    elif precision == EmbeddingPrecision.INT8:
        return SparseType.INT8
    raise ValueError(f"Unsupported precision: {precision}")


def _build_embedding_specs(
    tables: List[EmbeddingTableSpec],
) -> List[Tuple[int, int, EmbeddingLocation, ComputeDevice]]:
    """Convert table specs to FBGEMM embedding_specs format.

    Each entry is (num_embeddings, embedding_dim, location, compute_device).
    """
    specs = []
    for table in tables:
        specs.append((
            table.num_embeddings,
            table.embedding_dim,
            EmbeddingLocation.MANAGED_CACHING,
            ComputeDevice.CUDA,
        ))
    return specs


def create_managed_caching_embeddings(
    config: EmbeddingSystemConfig,
    pooling_mode: PoolingMode = PoolingMode.SUM,
) -> SplitTableBatchedEmbeddingBagsCodegen:
    """Create a SplitTableBatchedEmbeddingBagsCodegen with MANAGED_CACHING.

    This places embedding tables in CPU memory (host) with a GPU-side cache
    that is managed via the configured cache algorithm (LRU or LFU).

    Args:
        config: Full embedding system configuration.

    Returns:
        Configured SplitTableBatchedEmbeddingBagsCodegen instance.
    """
    if not config.tables:
        raise ValueError("At least one embedding table must be specified")

    embedding_specs = _build_embedding_specs(config.tables)

    # Use the precision of the first table as the weights_precision.
    # For mixed precision, cache_precision can differ from weights_precision.
    weights_precision = _sparse_type_from_precision(config.tables[0].precision)

    cache_precision = config.cache.cache_precision
    if cache_precision is None:
        # GPU cache doesn't support INT8; fall back to FP16 for sub-FP32 weights.
        if weights_precision in (SparseType.INT8, SparseType.INT4, SparseType.INT2):
            cache_precision = SparseType.FP16
        else:
            cache_precision = weights_precision

    table_names = [t.name for t in config.tables]

    tbe = SplitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=embedding_specs,
        weights_precision=weights_precision,
        cache_algorithm=config.cache.cache_algorithm,
        cache_load_factor=config.cache.cache_load_factor,
        cache_precision=cache_precision,
        gather_uvm_cache_stats=config.cache.gather_cache_stats,
        device=config.device,
        table_names=table_names,
        pooling_mode=pooling_mode,
    )
    return tbe


def create_default_config_200gb(
    precision: EmbeddingPrecision = EmbeddingPrecision.FP32,
    num_tables: int = 4,
) -> EmbeddingSystemConfig:
    """Create a default ~200GB total embedding configuration.

    Distributes ~200GB of embeddings evenly across the requested number of
    tables.  With FP32 each element is 4 bytes; with FP16 each element is
    2 bytes.

    Args:
        precision: Embedding precision (FP32 or FP16).
        num_tables: Number of embedding tables.

    Returns:
        EmbeddingSystemConfig targeting ~200GB total.
    """
    target_bytes = 200 * (1024 ** 3)  # 200 GiB
    embedding_dim = 128
    bytes_per_element = 4 if precision == EmbeddingPrecision.FP32 else 2
    bytes_per_row = embedding_dim * bytes_per_element
    total_rows = target_bytes // bytes_per_row
    rows_per_table = total_rows // num_tables

    tables = [
        EmbeddingTableSpec(
            name=f"table_{i}",
            num_embeddings=rows_per_table,
            embedding_dim=embedding_dim,
            precision=precision,
        )
        for i in range(num_tables)
    ]

    return EmbeddingSystemConfig(
        tables=tables,
        cache=CacheConfig(
            cache_load_factor=0.2,
            cache_algorithm=CacheAlgorithm.LRU,
        ),
    )


def estimate_memory_bytes(config: EmbeddingSystemConfig) -> dict:
    """Estimate memory usage for the given configuration.

    Returns:
        Dictionary with total_embedding_bytes, per_table_bytes, and
        estimated_cache_bytes.
    """
    per_table = []
    total = 0
    for table in config.tables:
        bpe = {EmbeddingPrecision.FP32: 4, EmbeddingPrecision.FP16: 2, EmbeddingPrecision.INT8: 1}.get(table.precision, 4)
        size = table.num_embeddings * table.embedding_dim * bpe
        per_table.append({"name": table.name, "bytes": size})
        total += size

    cache_bytes = int(total * config.cache.cache_load_factor)

    return {
        "total_embedding_bytes": total,
        "total_embedding_gb": total / (1024 ** 3),
        "per_table": per_table,
        "estimated_cache_bytes": cache_bytes,
        "estimated_cache_gb": cache_bytes / (1024 ** 3),
    }
