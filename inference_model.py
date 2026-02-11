"""
Inference model integrating TorchRec FBGEMM embeddings with C++ core operations.

Uses SplitTableBatchedEmbeddingBagsCodegen in MANAGED_CACHING mode for
CPU-resident embedding tables with a GPU-side UVM cache. Supports FP32 and
FP16 precision, batched lookup with ID deduplication, and GPU cache warm-up.
"""

import logging
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from embedding_config import (
    CacheConfig,
    EmbeddingPrecision,
    EmbeddingSystemConfig,
    EmbeddingTableSpec,
    create_managed_caching_embeddings,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import PoolingMode

logger = logging.getLogger(__name__)

# Try to import the C++ deduplication extension; fall back to pure Python.
try:
    sys.path.insert(0, "/mnt/data2/embedding_cache_torchrec")
    import embedding_ops_cpp

    _HAS_CPP_OPS = True
    logger.info("C++ embedding_ops_cpp loaded successfully")
except ImportError:
    _HAS_CPP_OPS = False
    logger.warning("C++ embedding_ops_cpp not available; using Python fallback")


# ---------------------------------------------------------------------------
# Deduplication helpers
# ---------------------------------------------------------------------------

def _deduplicate_ids_python(ids: torch.Tensor):
    """Pure-Python deduplication returning (unique_ids, inverse_map)."""
    unique, inverse = torch.unique(ids, return_inverse=True)
    return unique, inverse


def _deduplicate_ids_cpp(ids: torch.Tensor):
    """C++ deduplication via embedding_ops_cpp."""
    ids_np = ids.cpu().numpy().astype(np.int64)
    unique_np, inverse_np = embedding_ops_cpp.deduplicate_ids(ids_np)
    unique = torch.from_numpy(np.array(unique_np, dtype=np.int64))
    inverse = torch.from_numpy(np.array(inverse_np, dtype=np.int32)).long()
    return unique, inverse


def deduplicate_ids(ids: torch.Tensor):
    """Deduplicate IDs using the C++ backend when available."""
    if _HAS_CPP_OPS:
        return _deduplicate_ids_cpp(ids)
    return _deduplicate_ids_python(ids)


# ---------------------------------------------------------------------------
# EmbeddingInferenceModel
# ---------------------------------------------------------------------------

class EmbeddingInferenceModel(nn.Module):
    """Inference model with CPU-resident embeddings and GPU UVM cache.

    The model wraps a ``SplitTableBatchedEmbeddingBagsCodegen`` instance in
    MANAGED_CACHING mode with ``PoolingMode.NONE`` so that each index yields
    one output embedding row (no pooling/reduction). Each ``forward()`` call
    accepts a batch of integer IDs, deduplicates them, performs the FBGEMM
    lookup on GPU (with automatic UVM cache management), and returns the
    resulting embeddings.

    Parameters
    ----------
    config : EmbeddingSystemConfig
        Full embedding system configuration (tables + cache settings).
    enable_dedup : bool
        If True (default), deduplicate input IDs before lookup and expand
        the results back. This reduces the number of unique lookups.
    """

    def __init__(
        self,
        config: EmbeddingSystemConfig,
        enable_dedup: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.enable_dedup = enable_dedup
        self.device = config.device

        # Metadata per table.
        self.table_names: List[str] = [t.name for t in config.tables]
        self.num_tables: int = len(config.tables)
        self.embedding_dims: List[int] = [t.embedding_dim for t in config.tables]
        self.num_embeddings: List[int] = [t.num_embeddings for t in config.tables]
        self.precision = config.tables[0].precision if config.tables else EmbeddingPrecision.FP32

        # Build the FBGEMM TBE operator with PoolingMode.NONE for per-index output.
        self.tbe = create_managed_caching_embeddings(
            config, pooling_mode=PoolingMode.NONE
        )
        logger.info(
            "Created TBE with %d table(s), device=%s, pooling=NONE",
            self.num_tables, self.device,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        ids: torch.Tensor,
        table_index: int = 0,
    ) -> torch.Tensor:
        """Look up embeddings for a batch of IDs.

        Parameters
        ----------
        ids : torch.Tensor
            1-D tensor of int64 IDs to look up.
        table_index : int
            Which embedding table to query (default 0).

        Returns
        -------
        torch.Tensor
            Embeddings of shape ``(len(ids), embedding_dim)``.
        """
        if ids.ndim != 1:
            raise ValueError(f"ids must be 1-D, got {ids.ndim}-D")
        if table_index < 0 or table_index >= self.num_tables:
            raise ValueError(
                f"table_index {table_index} out of range [0, {self.num_tables})"
            )

        batch_size = ids.shape[0]

        if self.enable_dedup and batch_size > 0:
            unique_ids, inverse_map = deduplicate_ids(ids)
            embeddings = self._lookup(unique_ids, table_index)
            return embeddings[inverse_map]
        else:
            return self._lookup(ids, table_index)

    # ------------------------------------------------------------------
    # Multi-table forward
    # ------------------------------------------------------------------

    def forward_multi(
        self,
        ids_per_table: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """Look up embeddings from multiple tables in a single TBE call.

        Parameters
        ----------
        ids_per_table : dict[int, Tensor]
            Mapping from table index to a 1-D tensor of IDs.

        Returns
        -------
        dict[int, Tensor]
            Mapping from table index to the corresponding embeddings.
        """
        if not ids_per_table:
            return {}

        # Build the flat indices / offsets expected by the TBE operator.
        # With PoolingMode.NONE each table gets one "feature" in the offsets.
        all_indices: List[torch.Tensor] = []
        offsets: List[int] = [0]
        dedup_info: Dict[int, Optional[torch.Tensor]] = {}

        for ti in range(self.num_tables):
            if ti in ids_per_table:
                ids = ids_per_table[ti]
                if self.enable_dedup and ids.numel() > 0:
                    unique_ids, inverse_map = deduplicate_ids(ids)
                    all_indices.append(unique_ids)
                    offsets.append(offsets[-1] + unique_ids.numel())
                    dedup_info[ti] = inverse_map
                else:
                    all_indices.append(ids)
                    offsets.append(offsets[-1] + ids.numel())
                    dedup_info[ti] = None
            else:
                offsets.append(offsets[-1])

        if all_indices:
            flat_indices = torch.cat(all_indices).long().to(self.device)
        else:
            flat_indices = torch.empty(0, dtype=torch.long, device=self.device)
        offsets_t = torch.tensor(offsets, dtype=torch.long, device=self.device)

        output = self.tbe(flat_indices, offsets_t)

        # Split output back per table.
        results: Dict[int, torch.Tensor] = {}
        for ti in range(self.num_tables):
            start = offsets[ti]
            end = offsets[ti + 1]
            if ti in ids_per_table and end > start:
                emb = output[start:end]
                inv = dedup_info.get(ti)
                if inv is not None:
                    emb = emb[inv]
                results[ti] = emb

        return results

    # ------------------------------------------------------------------
    # Internal lookup
    # ------------------------------------------------------------------

    def _lookup(self, ids: torch.Tensor, table_index: int) -> torch.Tensor:
        """Perform a single-table TBE lookup.

        Constructs the (indices, offsets) pair the TBE operator expects.
        With PoolingMode.NONE, each index produces one output row.
        Only the target table receives IDs; all others get empty features.
        """
        n = ids.numel()

        # Build offsets: one entry per table plus a final sentinel.
        offsets = []
        offset = 0
        for ti in range(self.num_tables):
            offsets.append(offset)
            if ti == table_index:
                offset += n
        offsets.append(offset)

        indices = ids.long().to(self.device)
        offsets_t = torch.tensor(offsets, dtype=torch.long, device=self.device)

        output = self.tbe(indices, offsets_t)
        # Output has shape (total_indices, dim). All n rows belong to
        # our table since other tables contributed 0 indices.
        return output[:n]

    # ------------------------------------------------------------------
    # GPU cache warm-up
    # ------------------------------------------------------------------

    def warmup_cache(
        self,
        ids_per_table: Optional[Dict[int, torch.Tensor]] = None,
        num_warmup_ids: int = 1000,
    ) -> None:
        """Warm up the GPU UVM cache with representative IDs.

        Parameters
        ----------
        ids_per_table : dict[int, Tensor], optional
            Specific IDs to prefetch per table. If None, warms up with
            the first ``num_warmup_ids`` sequential IDs for each table.
        num_warmup_ids : int
            Number of sequential IDs to use when ``ids_per_table`` is None.
        """
        if ids_per_table is None:
            ids_per_table = {}
            for ti, spec in enumerate(self.config.tables):
                n = min(num_warmup_ids, spec.num_embeddings)
                ids_per_table[ti] = torch.arange(n, dtype=torch.long)

        with torch.no_grad():
            for ti, ids in ids_per_table.items():
                self._lookup(ids, ti)

        logger.info("Cache warm-up complete for %d table(s)", len(ids_per_table))

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_table_specs(
        cls,
        tables: List[EmbeddingTableSpec],
        cache_config: Optional[CacheConfig] = None,
        device: Optional[torch.device] = None,
        enable_dedup: bool = True,
    ) -> "EmbeddingInferenceModel":
        """Build a model directly from a list of table specifications."""
        config = EmbeddingSystemConfig(
            tables=tables,
            cache=cache_config or CacheConfig(),
            device=device or torch.device("cuda:0"),
        )
        return cls(config, enable_dedup=enable_dedup)

    @property
    def is_fp16(self) -> bool:
        return self.precision == EmbeddingPrecision.FP16

    def get_cache_stats(self) -> Optional[dict]:
        """Return UVM cache statistics if gathering is enabled."""
        if not self.config.cache.gather_cache_stats:
            return None
        try:
            stats = self.tbe.uvm_cache_stats
            if stats is not None:
                stats_cpu = stats.cpu()
                return {
                    "num_calls": stats_cpu[0].item(),
                    "num_requested_indices": stats_cpu[1].item(),
                    "num_unique_indices": stats_cpu[2].item(),
                    "num_unique_misses": stats_cpu[3].item(),
                    "num_conflict_unique_misses": stats_cpu[4].item(),
                    "num_conflict_misses": stats_cpu[5].item(),
                }
        except Exception:
            pass
        return None
