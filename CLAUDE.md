# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

High-performance inference embedding lookup system using FBGEMM-GPU with CPU-resident embeddings and GPU UVM caching. Supports FP32, FP16, and INT8 precision. Includes a C++ core library for fast ID deduplication and gather operations.

## Build Commands

### C++ Extension
```bash
cd cpp_core/build && cmake .. && make
```
Produces `embedding_ops_cpp.cpython-310-x86_64-linux-gnu.so` in `cpp_core/build/`. Copy to project root for import:
```bash
cp cpp_core/build/embedding_ops_cpp*.so .
```

### Run Benchmarks
```bash
# FP32/FP16 benchmark (auto-sizes to available RAM)
python3 benchmark.py

# INT8 200GB benchmark with cache size sweep
python3 benchmark_int8_200g.py
```

### Quick Smoke Test
```bash
python3 -c "
from embedding_config import *
from inference_model import EmbeddingInferenceModel
import torch
tables = [EmbeddingTableSpec('t', 1000, 128, EmbeddingPrecision.FP32)]
config = EmbeddingSystemConfig(tables=tables)
model = EmbeddingInferenceModel(config)
out = model(torch.randint(0, 1000, (10,)), table_index=0)
print(out.shape)  # torch.Size([10, 128])
"
```

## Architecture

### Dependency Chain
```
EmbeddingInferenceModel (inference_model.py)
    ├── embedding_config.py    → EmbeddingSystemConfig, create_managed_caching_embeddings()
    ├── FBGEMM-GPU             → SplitTableBatchedEmbeddingBagsCodegen (FP32/FP16)
    │                          → IntNBitTableBatchedEmbeddingBagsCodegen (INT8)
    └── embedding_ops_cpp      → C++ deduplication (optional, Python fallback exists)
```

### Two TBE Variants

**Training TBE** (`SplitTableBatchedEmbeddingBagsCodegen`): Used for FP32/FP16. Supports `MANAGED_CACHING` with LRU/LFU eviction and `PoolingMode.NONE` for per-ID output.

**Inference TBE** (`IntNBitTableBatchedEmbeddingBagsCodegen`): Required for INT8/INT4. The training TBE does not implement INT8 kernels. Uses `SUM` pooling with one-index-per-bag offsets to simulate per-ID lookup. Cache precision must be FP16 or FP32 (not INT8).

### Key Design Decisions

- `embedding_config.py` auto-maps INT8 weights to FP16 cache precision (GPU cache doesn't support INT8)
- `inference_model.py` uses `PoolingMode.NONE` so each index produces one output row (no reduction)
- C++ `deduplicate_ids()` uses `unordered_map`; falls back to `torch.unique()` if extension not available
- `MmapEmbeddingTable` in C++ supports memory-mapped binary files with `MADV_SEQUENTIAL` for large on-disk tables

### FBGEMM Embedding Locations

| Location | Behavior |
|----------|----------|
| `MANAGED_CACHING` | CPU-resident table + GPU LRU/LFU cache (primary use case) |
| `MANAGED` | UVM — GPU accesses CPU memory directly via page faults |
| `DEVICE` | Fully GPU-resident (must fit in VRAM) |

## Environment Requirements

- PyTorch with CUDA
- fbgemm-gpu (provides `split_table_batched_embeddings_ops_training` and `_inference`)
- pybind11 (for building C++ extension)
- numpy

## Known Constraints

- `get_cache_stats()` in `inference_model.py:319` indexes `uvm_cache_stats` tensor with off-by-one — the benchmarks read stats directly from `tbe.uvm_cache_stats` to avoid this
- FBGEMM `lru_cache_insert_kernel` is not implemented for `emb_t='Byte'` (INT8) in the training TBE — must use `IntNBitTableBatchedEmbeddingBagsCodegen` for INT8
- 200GB tables require ~200GB+ free RAM; `fill_random_weights()` allocation can take >100 seconds
- Uniform random lookups over large tables yield near-zero cache hit rates; Zipf-distributed access shows realistic ~80%+ hit rates
