# Embedding Cache TorchRec -- Library Documentation

## Table of Contents

1. [Overview and Architecture](#1-overview-and-architecture)
2. [Installation and Build Instructions](#2-installation-and-build-instructions)
3. [C++ Core Library API](#3-c-core-library-api)
4. [TorchRec Embedding Configuration](#4-torchrec-embedding-configuration)
5. [Inference Model API](#5-inference-model-api)
6. [Benchmark Guide](#6-benchmark-guide)
7. [Configuration Reference](#7-configuration-reference)
8. [Quick Start / Code Examples](#8-quick-start--code-examples)
9. [Performance Results](#9-performance-results)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Overview and Architecture

### Purpose

This library provides a high-performance embedding lookup system for large-scale inference workloads. It combines a C++ core for low-level embedding operations with Facebook's TorchRec/FBGEMM infrastructure for GPU-accelerated, UVM-cached embedding table access.

The system is designed for scenarios where embedding tables are too large to fit entirely in GPU memory. Tables reside in CPU (host) memory while a GPU-side cache (UVM caching) transparently accelerates repeated lookups.

### Component Diagram

```
                    +-----------------------------+
                    |     User Application        |
                    +-----------------------------+
                                |
                    +-----------v-----------+
                    | EmbeddingInferenceModel|   (inference_model.py)
                    |  - forward()          |
                    |  - forward_multi()    |
                    |  - warmup_cache()     |
                    +-----------+-----------+
                           /          \
                          /            \
          +--------------v--+    +------v------------------+
          | C++ Core Ops    |    | FBGEMM TBE              |
          | (embedding_ops) |    | (SplitTableBatched-     |
          |                 |    |  EmbeddingBagsCodegen)  |
          | - deduplicate   |    |                         |
          | - gather fp32   |    | - MANAGED_CACHING mode  |
          | - gather fp16   |    | - UVM GPU cache         |
          | - scatter_add   |    | - LRU / LFU eviction    |
          | - MmapTable     |    |                         |
          +-----------------+    +-------------------------+
                                          |
                              +-----------v-----------+
                              | EmbeddingSystemConfig  |   (embedding_config.py)
                              | - EmbeddingTableSpec   |
                              | - CacheConfig          |
                              +------------------------+
```

### Data Flow

1. **Input**: A batch of integer IDs (1-D tensor) is submitted to `EmbeddingInferenceModel.forward()`.
2. **Deduplication**: IDs are deduplicated (via C++ or Python fallback) to reduce redundant lookups.
3. **TBE Lookup**: Unique IDs are sent to the FBGEMM `SplitTableBatchedEmbeddingBagsCodegen` operator, which:
   - Checks the GPU-side UVM cache for cached rows.
   - Fetches cache misses from CPU-resident embedding tables via UVM page faults.
   - Returns embedding vectors for all requested IDs.
4. **Expansion**: If deduplication was used, results are expanded back to the original batch ordering via the inverse map.
5. **Output**: A tensor of shape `(batch_size, embedding_dim)` is returned.

---

## 2. Installation and Build Instructions

### Prerequisites

| Dependency | Version | Purpose |
|---|---|---|
| Python | >= 3.8 | Runtime |
| PyTorch | >= 2.0 | Tensor operations, CUDA support |
| FBGEMM-GPU | Compatible with PyTorch | TBE embedding operators |
| pybind11 | >= 2.10 | C++ Python bindings |
| CMake | >= 3.14 | C++ build system |
| C++ compiler | C++17 support (GCC >= 7, Clang >= 5) | C++ core library |
| NVIDIA GPU + CUDA toolkit | Matching PyTorch CUDA version | GPU execution |

### Installing Python Dependencies

```bash
pip install torch fbgemm-gpu pybind11 numpy
```

### Building the C++ Core Library

The C++ extension module `embedding_ops_cpp` is built with CMake and pybind11:

```bash
cd /mnt/data2/embedding_cache_torchrec/cpp_core

# Create a build directory
mkdir -p build && cd build

# Configure -- pybind11 is auto-discovered via `python3 -m pybind11 --cmakedir`
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build
make -j$(nproc)
```

This produces a shared library named `embedding_ops_cpp.<platform>.so`. Copy or symlink it into the project root so Python can import it:

```bash
cp build/embedding_ops_cpp*.so /mnt/data2/embedding_cache_torchrec/
```

#### Build Options

The CMakeLists.txt enables these compiler optimizations for Release builds:

- `-O3` -- Full optimization
- `-march=native` -- Tune for the host CPU (enables AVX2/AVX-512 if available)
- `-DNDEBUG` -- Disable assertions

For debug builds:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
```

### Verifying the Installation

```python
# Verify C++ extension
import embedding_ops_cpp
print("C++ ops loaded:", dir(embedding_ops_cpp))

# Verify FBGEMM
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
print("FBGEMM available")

# Verify full stack
from inference_model import EmbeddingInferenceModel
print("Inference model importable")
```

---

## 3. C++ Core Library API

Source files: `cpp_core/embedding_ops.h`, `cpp_core/embedding_ops.cpp`, `cpp_core/bindings.cpp`

All C++ symbols reside in the `embedding_cache` namespace.

### 3.1 `deduplicate_ids`

```cpp
DeduplicateResult deduplicate_ids(const int64_t* ids, size_t n);
```

Deduplicates an array of integer IDs, returning the unique set and an inverse mapping.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `ids` | `const int64_t*` | Pointer to the input ID array |
| `n` | `size_t` | Number of elements in `ids` |

**Returns:** `DeduplicateResult` struct containing:

| Field | Type | Description |
|---|---|---|
| `unique_ids` | `std::vector<int64_t>` | Unique IDs in order of first appearance |
| `inverse_map` | `std::vector<int32_t>` | For each original position, the index into `unique_ids` |

**Implementation notes:** Uses `std::unordered_map` with reserved capacity for O(n) expected-time deduplication. The `inverse_map` allows reconstructing the original ordering after performing lookups on only the unique IDs.

**Python binding:**

```python
import numpy as np
import embedding_ops_cpp

ids = np.array([10, 20, 10, 30, 20], dtype=np.int64)
unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
# unique  = array([10, 20, 30])
# inverse = array([0, 1, 0, 2, 1])
```

### 3.2 `gather_embeddings_fp32`

```cpp
void gather_embeddings_fp32(const float* table, int64_t num_rows, int64_t dim,
                            const int64_t* indices, int64_t num_indices,
                            float* out);
```

Gathers rows from a contiguous FP32 embedding table into an output buffer.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `table` | `const float*` | Row-major embedding table, `num_rows * dim` elements |
| `num_rows` | `int64_t` | Total rows in the table (for bounds checking) |
| `dim` | `int64_t` | Embedding dimension (elements per row) |
| `indices` | `const int64_t*` | Row indices to gather |
| `num_indices` | `int64_t` | Number of indices |
| `out` | `float*` | Output buffer, must hold `num_indices * dim` floats |

**Throws:** `std::out_of_range` if any index is outside `[0, num_rows)`.

**Python binding:**

```python
import numpy as np
import embedding_ops_cpp

table = np.random.randn(1000, 128).astype(np.float32)
indices = np.array([0, 5, 999], dtype=np.int64)
result = embedding_ops_cpp.gather_fp32(table, indices)
# result.shape == (3, 128)
```

### 3.3 `gather_embeddings_fp16`

```cpp
void gather_embeddings_fp16(const uint16_t* table, int64_t num_rows, int64_t dim,
                            const int64_t* indices, int64_t num_indices,
                            uint16_t* out);
```

Identical to `gather_embeddings_fp32` but operates on FP16 data stored as `uint16_t`. The function copies raw 16-bit values without conversion.

**Python binding:**

```python
result = embedding_ops_cpp.gather_fp16(table_uint16, indices)
```

### 3.4 `scatter_add_fp32`

```cpp
void scatter_add_fp32(float* table, int64_t dim,
                      const int64_t* indices, int64_t num_indices,
                      const float* src);
```

Accumulates (scatter-adds) source rows into an FP32 embedding table. For each index `i`, adds `src[i * dim .. (i+1) * dim)` element-wise into `table[indices[i] * dim ..]`.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `table` | `float*` | Mutable embedding table |
| `dim` | `int64_t` | Embedding dimension |
| `indices` | `const int64_t*` | Target row indices |
| `num_indices` | `int64_t` | Number of indices |
| `src` | `const float*` | Source buffer, `num_indices * dim` elements |

**Python binding:**

```python
embedding_ops_cpp.scatter_add_fp32(table, indices, gradients)
# table is modified in-place
```

### 3.5 `MmapEmbeddingTable`

```cpp
class MmapEmbeddingTable {
public:
    MmapEmbeddingTable(const std::string& path, int64_t num_rows, int64_t dim,
                       bool fp16 = false);

    void gather_fp32(const int64_t* indices, int64_t n, float* out) const;
    void gather_fp16(const int64_t* indices, int64_t n, uint16_t* out) const;

    int64_t num_rows() const;
    int64_t dim() const;
    bool is_fp16() const;
    const void* data() const;
};
```

A read-only, memory-mapped embedding table. The table file is a flat binary containing `num_rows * dim` elements in row-major order. The class uses `mmap()` with `MAP_PRIVATE` and `PROT_READ`, and advises `MADV_SEQUENTIAL` for prefetching.

**Constructor parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `string` | -- | Path to the flat binary file |
| `num_rows` | `int64_t` | -- | Number of rows in the table |
| `dim` | `int64_t` | -- | Elements per row |
| `fp16` | `bool` | `false` | If true, elements are 2-byte FP16; otherwise 4-byte FP32 |

**Throws:** `std::runtime_error` if the file cannot be opened, statted, is too small, or `mmap` fails.

**Key properties:**
- Non-copyable, move-only (RAII resource management for the mmap'd region).
- Destructor calls `munmap`.

**Python binding:**

```python
import embedding_ops_cpp

table = embedding_ops_cpp.MmapEmbeddingTable(
    "/path/to/embeddings.bin",
    num_rows=1000000,
    dim=128,
    fp16=False,
)
print(table.num_rows, table.dim, table.is_fp16)

result = table.gather_fp32(indices)  # returns numpy array (n, dim)
```

---

## 4. TorchRec Embedding Configuration

Source file: `embedding_config.py`

This module defines the configuration layer for FBGEMM's `SplitTableBatchedEmbeddingBagsCodegen` with `MANAGED_CACHING` (UVM caching).

### 4.1 `EmbeddingPrecision` Enum

```python
class EmbeddingPrecision(Enum):
    FP32 = "fp32"
    FP16 = "fp16"
```

Controls whether embedding weights are stored as 32-bit or 16-bit floats. FP16 halves memory usage and can improve memory bandwidth utilization.

### 4.2 `EmbeddingTableSpec` Dataclass

```python
@dataclass
class EmbeddingTableSpec:
    name: str                                          # Human-readable table name
    num_embeddings: int                                # Number of rows (vocabulary size)
    embedding_dim: int                                 # Elements per row
    precision: EmbeddingPrecision = EmbeddingPrecision.FP32
```

Defines a single embedding table. Memory usage per table is:

$$\text{bytes} = \texttt{num\_embeddings} \times \texttt{embedding\_dim} \times \begin{cases} 4 & \text{if FP32} \\ 2 & \text{if FP16} \end{cases}$$

### 4.3 `CacheConfig` Dataclass

```python
@dataclass
class CacheConfig:
    cache_load_factor: float = 0.2
    cache_algorithm: CacheAlgorithm = CacheAlgorithm.LRU
    cache_precision: Optional[SparseType] = None
    gather_cache_stats: bool = False
```

| Field | Default | Description |
|---|---|---|
| `cache_load_factor` | `0.2` | Fraction of the total embedding table size to allocate for the GPU cache. A value of 0.2 means the cache holds ~20% of the table. |
| `cache_algorithm` | `CacheAlgorithm.LRU` | Eviction policy: `LRU` (Least Recently Used) or `LFU` (Least Frequently Used). |
| `cache_precision` | `None` (inherit from weights) | The data type for cached embeddings. When `None`, matches `weights_precision`. Can be set independently (e.g., cache in FP16 while weights are FP32). |
| `gather_cache_stats` | `False` | When `True`, the TBE operator collects cache hit/miss statistics accessible via `uvm_cache_stats`. |

### 4.4 `EmbeddingSystemConfig` Dataclass

```python
@dataclass
class EmbeddingSystemConfig:
    tables: List[EmbeddingTableSpec]
    cache: CacheConfig = CacheConfig()
    device: torch.device = torch.device("cuda:0")
```

Top-level configuration grouping table definitions, cache settings, and the target CUDA device.

### 4.5 `create_managed_caching_embeddings()`

```python
def create_managed_caching_embeddings(
    config: EmbeddingSystemConfig,
    pooling_mode: PoolingMode = PoolingMode.SUM,
) -> SplitTableBatchedEmbeddingBagsCodegen:
```

Factory function that constructs a fully configured TBE operator. All tables are placed in `EmbeddingLocation.MANAGED_CACHING` mode with `ComputeDevice.CUDA`.

**Key behavior:**
- Uses the first table's precision as `weights_precision` for all tables.
- If `cache_precision` is `None` in `CacheConfig`, it inherits from `weights_precision`.
- Raises `ValueError` if no tables are provided.

### 4.6 `create_default_config_200gb()`

```python
def create_default_config_200gb(
    precision: EmbeddingPrecision = EmbeddingPrecision.FP32,
    num_tables: int = 4,
) -> EmbeddingSystemConfig:
```

Convenience function that creates an `EmbeddingSystemConfig` targeting approximately 200 GiB of total embedding data, evenly distributed across `num_tables` tables with `embedding_dim=128`. Uses LRU caching with a 0.2 load factor.

### 4.7 `estimate_memory_bytes()`

```python
def estimate_memory_bytes(config: EmbeddingSystemConfig) -> dict
```

Returns a dictionary with:

| Key | Type | Description |
|---|---|---|
| `total_embedding_bytes` | `int` | Total embedding storage in bytes |
| `total_embedding_gb` | `float` | Total in GiB |
| `per_table` | `list[dict]` | Per-table breakdown (`name`, `bytes`) |
| `estimated_cache_bytes` | `int` | Estimated GPU cache size in bytes |
| `estimated_cache_gb` | `float` | Estimated GPU cache size in GiB |

---

## 5. Inference Model API

Source file: `inference_model.py`

### 5.1 `EmbeddingInferenceModel`

```python
class EmbeddingInferenceModel(nn.Module):
    def __init__(self, config: EmbeddingSystemConfig, enable_dedup: bool = True)
```

A PyTorch `nn.Module` wrapping FBGEMM TBE with `PoolingMode.NONE` (no reduction/pooling -- each index yields one output row).

**Constructor parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `config` | `EmbeddingSystemConfig` | -- | Full system configuration |
| `enable_dedup` | `bool` | `True` | Deduplicate input IDs before lookup to reduce redundant cache accesses |

**Instance attributes:**

| Attribute | Type | Description |
|---|---|---|
| `table_names` | `List[str]` | Names of all configured tables |
| `num_tables` | `int` | Number of tables |
| `embedding_dims` | `List[int]` | Embedding dimension per table |
| `num_embeddings` | `List[int]` | Vocabulary size per table |
| `precision` | `EmbeddingPrecision` | Precision of the first table |
| `tbe` | `SplitTableBatchedEmbeddingBagsCodegen` | The underlying TBE operator |

### 5.2 `forward()`

```python
def forward(self, ids: torch.Tensor, table_index: int = 0) -> torch.Tensor
```

Looks up embeddings for a batch of IDs from a single table.

**Parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ids` | `torch.Tensor` | -- | 1-D int64 tensor of IDs |
| `table_index` | `int` | `0` | Which embedding table to query |

**Returns:** Tensor of shape `(len(ids), embedding_dim)`.

**Raises:** `ValueError` if `ids` is not 1-D or `table_index` is out of range.

**Internal flow:**
1. If `enable_dedup` is True and the batch is non-empty, calls `deduplicate_ids()`.
2. Calls `_lookup()` with the (possibly deduplicated) IDs.
3. If deduplication was used, indexes the result with the inverse map to restore original ordering.

### 5.3 `forward_multi()`

```python
def forward_multi(self, ids_per_table: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]
```

Looks up embeddings from multiple tables in a single TBE call, which can be more efficient than multiple `forward()` calls.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `ids_per_table` | `dict[int, Tensor]` | Mapping from table index to 1-D tensor of IDs |

**Returns:** `dict[int, Tensor]` -- Mapping from table index to the resulting embeddings.

**Internal flow:**
1. Builds a flat indices tensor and offsets array across all tables.
2. Deduplicates per-table if `enable_dedup` is True.
3. Issues one TBE call with the combined (indices, offsets).
4. Splits and expands results back per table.

### 5.4 `warmup_cache()`

```python
def warmup_cache(
    self,
    ids_per_table: Optional[Dict[int, torch.Tensor]] = None,
    num_warmup_ids: int = 1000,
) -> None
```

Warms up the GPU UVM cache by performing lookups on representative IDs. If `ids_per_table` is `None`, uses the first `num_warmup_ids` sequential IDs for each table.

### 5.5 `from_table_specs()` (Class Method)

```python
@classmethod
def from_table_specs(
    cls,
    tables: List[EmbeddingTableSpec],
    cache_config: Optional[CacheConfig] = None,
    device: Optional[torch.device] = None,
    enable_dedup: bool = True,
) -> "EmbeddingInferenceModel"
```

Convenience constructor that builds a model directly from a list of `EmbeddingTableSpec` without manually constructing an `EmbeddingSystemConfig`.

### 5.6 `get_cache_stats()`

```python
def get_cache_stats(self) -> Optional[dict]
```

Returns UVM cache statistics when `gather_cache_stats=True` in `CacheConfig`. Returns `None` if stats gathering is disabled or unavailable.

**Returned dict keys:**

| Key | Description |
|---|---|
| `num_calls` | Number of TBE forward calls |
| `num_requested_indices` | Total indices requested |
| `num_unique_indices` | Unique indices across all calls |
| `num_unique_misses` | Unique indices that missed the cache |
| `num_conflict_unique_misses` | Misses due to cache set conflicts |
| `num_conflict_misses` | Total conflict misses |

### 5.7 `is_fp16` Property

```python
@property
def is_fp16(self) -> bool
```

Returns `True` if the model uses FP16 precision.

### 5.8 Deduplication Helpers

The module provides a `deduplicate_ids()` function that automatically selects the C++ backend (`embedding_ops_cpp.deduplicate_ids`) if the extension is available, otherwise falls back to `torch.unique()`. The C++ path avoids GPU round-trips for deduplication by operating on CPU numpy arrays.

---

## 6. Benchmark Guide

Source file: `benchmark.py`

### Running the Benchmark

```bash
cd /mnt/data2/embedding_cache_torchrec
python benchmark.py
```

Results are printed to stdout and saved to `benchmark_results.txt`.

### What the Benchmark Measures

The benchmark suite runs three scenarios:

1. **FP32 Single-Table Lookup** -- Single-table `forward()` calls with FP32 precision.
2. **FP16 Single-Table Lookup** -- Single-table `forward()` calls with FP16 precision.
3. **FP32 Multi-Table Lookup** -- Multi-table `forward_multi()` calls across 4 tables.

### Benchmark Parameters

| Constant | Value | Description |
|---|---|---|
| `BATCH_SIZE` | 100,000 | IDs per batch |
| `NUM_WARMUP_ITERS` | 10 | Warmup iterations (not measured) |
| `NUM_BENCHMARK_ITERS` | 50 | Measured iterations |
| `EMBEDDING_DIM` | 128 | Elements per embedding row |
| `NUM_TABLES` | 4 | Number of embedding tables |

### How Table Size is Determined

The benchmark dynamically sizes tables based on available system memory:

1. Reads available memory from `/proc/meminfo`.
2. Uses up to 60% of available memory for embedding tables.
3. Caps the size at 200 GB, with a minimum of 2 GB.

### Workload Distribution

Batches use **Zipf-distributed IDs** (`a=1.5`) to simulate realistic access patterns where a small number of IDs are accessed much more frequently than others. This is representative of production recommendation systems where popular items dominate lookup traffic.

### Reported Metrics

**Latency statistics** (in milliseconds):
- Mean, standard deviation, min, max
- P50, P95, P99 percentiles
- Throughput in QPS (queries per second)

**GPU cache statistics:**
- Number of TBE calls
- Requested / unique / missed indices
- Conflict misses
- Cache hit rate percentage

### Interpreting Results

- **Cache hit rate** directly impacts latency. Higher hit rates mean fewer expensive CPU-to-GPU transfers.
- **Multi-table lookup** can show higher throughput than single-table because the TBE operator batches all tables in a single kernel launch.
- **FP16 vs FP32**: FP16 halves memory per element, allowing 2x more rows in the same memory footprint. However, FP16 lookups may not always be faster because the cache size (in rows) depends on the load factor applied to the byte budget, and the UVM transfer overhead can dominate.

### Tuning for Performance

- **Increase `cache_load_factor`** to cache more of the table in GPU memory (at the cost of GPU memory).
- **Use FP16** to double the effective number of cached rows.
- **Zipf parameter `a`**: Higher values increase skew (more cache-friendly). Production access patterns vary.
- **Batch size**: Larger batches amortize kernel launch overhead, improving throughput.

---

## 7. Configuration Reference

### `EmbeddingTableSpec`

| Parameter | Type | Default | Range | Description |
|---|---|---|---|---|
| `name` | `str` | (required) | -- | Identifier for the table |
| `num_embeddings` | `int` | (required) | > 0 | Vocabulary size / number of rows |
| `embedding_dim` | `int` | (required) | > 0, typically power of 2 | Elements per embedding vector |
| `precision` | `EmbeddingPrecision` | `FP32` | `FP32`, `FP16` | Weight storage precision |

### `CacheConfig`

| Parameter | Type | Default | Range | Description |
|---|---|---|---|---|
| `cache_load_factor` | `float` | `0.2` | (0.0, 1.0] | Fraction of table size allocated for GPU cache |
| `cache_algorithm` | `CacheAlgorithm` | `LRU` | `LRU`, `LFU` | Cache eviction policy |
| `cache_precision` | `SparseType` or `None` | `None` | `SparseType.FP32`, `SparseType.FP16`, `None` | Precision of cached values. `None` inherits from `weights_precision` |
| `gather_cache_stats` | `bool` | `False` | -- | Enable UVM cache hit/miss counters |

### `EmbeddingSystemConfig`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `tables` | `List[EmbeddingTableSpec]` | `[]` | List of table specifications |
| `cache` | `CacheConfig` | `CacheConfig()` | GPU cache configuration |
| `device` | `torch.device` | `cuda:0` | Target CUDA device |

### `EmbeddingInferenceModel`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `config` | `EmbeddingSystemConfig` | (required) | Full system configuration |
| `enable_dedup` | `bool` | `True` | Deduplicate IDs before lookup |

### `MmapEmbeddingTable` (C++)

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | (required) | Path to flat binary embedding file |
| `num_rows` | `int64_t` | (required) | Number of rows in file |
| `dim` | `int64_t` | (required) | Elements per row |
| `fp16` | `bool` | `false` | Whether elements are 2-byte FP16 |

---

## 8. Quick Start / Code Examples

### Example 1: Basic Single-Table Inference

```python
import torch
from embedding_config import (
    CacheConfig,
    EmbeddingPrecision,
    EmbeddingSystemConfig,
    EmbeddingTableSpec,
)
from inference_model import EmbeddingInferenceModel

# Define a table with 1M rows, dimension 128, FP32
table = EmbeddingTableSpec(
    name="user_embeddings",
    num_embeddings=1_000_000,
    embedding_dim=128,
    precision=EmbeddingPrecision.FP32,
)

# Configure the system with LRU caching at 20% load factor
config = EmbeddingSystemConfig(
    tables=[table],
    cache=CacheConfig(cache_load_factor=0.2),
    device=torch.device("cuda:0"),
)

# Create the model
model = EmbeddingInferenceModel(config, enable_dedup=True)

# Warm up the GPU cache
model.warmup_cache(num_warmup_ids=10000)

# Run inference
ids = torch.randint(0, 1_000_000, (512,), dtype=torch.long)
with torch.no_grad():
    embeddings = model(ids, table_index=0)
print(embeddings.shape)  # torch.Size([512, 128])
```

### Example 2: Multi-Table Lookup

```python
import torch
from embedding_config import *
from inference_model import EmbeddingInferenceModel

tables = [
    EmbeddingTableSpec("users", 1_000_000, 64, EmbeddingPrecision.FP32),
    EmbeddingTableSpec("items", 5_000_000, 64, EmbeddingPrecision.FP32),
    EmbeddingTableSpec("categories", 10_000, 32, EmbeddingPrecision.FP32),
]

config = EmbeddingSystemConfig(tables=tables, cache=CacheConfig())
model = EmbeddingInferenceModel(config)
model.warmup_cache()

# Look up from multiple tables in one call
ids_per_table = {
    0: torch.randint(0, 1_000_000, (256,), dtype=torch.long),
    1: torch.randint(0, 5_000_000, (1024,), dtype=torch.long),
    2: torch.randint(0, 10_000, (128,), dtype=torch.long),
}

with torch.no_grad():
    results = model.forward_multi(ids_per_table)

for ti, emb in results.items():
    print(f"Table {ti}: {emb.shape}")
# Table 0: torch.Size([256, 64])
# Table 1: torch.Size([1024, 64])
# Table 2: torch.Size([128, 32])
```

### Example 3: FP16 with Cache Stats

```python
import torch
from embedding_config import *
from inference_model import EmbeddingInferenceModel

table = EmbeddingTableSpec("products", 2_000_000, 128, EmbeddingPrecision.FP16)
config = EmbeddingSystemConfig(
    tables=[table],
    cache=CacheConfig(
        cache_load_factor=0.3,
        cache_algorithm=CacheAlgorithm.LFU,
        gather_cache_stats=True,
    ),
)

model = EmbeddingInferenceModel(config)
model.warmup_cache(num_warmup_ids=5000)

ids = torch.randint(0, 2_000_000, (10000,), dtype=torch.long)
with torch.no_grad():
    emb = model(ids)

stats = model.get_cache_stats()
if stats:
    print(f"Cache hit rate: {(1 - stats['num_unique_misses'] / stats['num_unique_indices']) * 100:.1f}%")
```

### Example 4: Using the C++ Extension Directly

```python
import numpy as np
import embedding_ops_cpp

# Deduplicate IDs
ids = np.array([42, 7, 42, 100, 7, 7, 42], dtype=np.int64)
unique, inverse = embedding_ops_cpp.deduplicate_ids(ids)
print(f"Unique: {unique}")    # [42, 7, 100]
print(f"Inverse: {inverse}")  # [0, 1, 0, 2, 1, 1, 0]

# Gather from a numpy table
table = np.random.randn(1000, 128).astype(np.float32)
indices = np.array([0, 500, 999], dtype=np.int64)
gathered = embedding_ops_cpp.gather_fp32(table, indices)
print(f"Gathered shape: {gathered.shape}")  # (3, 128)

# Scatter-add gradients
grads = np.ones((3, 128), dtype=np.float32)
embedding_ops_cpp.scatter_add_fp32(table, indices, grads)
```

### Example 5: Using the Convenience Constructor

```python
from embedding_config import EmbeddingTableSpec, CacheConfig, EmbeddingPrecision
from inference_model import EmbeddingInferenceModel

model = EmbeddingInferenceModel.from_table_specs(
    tables=[
        EmbeddingTableSpec("t0", 500_000, 128, EmbeddingPrecision.FP32),
    ],
    cache_config=CacheConfig(cache_load_factor=0.25),
    enable_dedup=True,
)
```

### Example 6: Memory-Mapped Embedding Table (C++)

```python
import numpy as np
import embedding_ops_cpp

# First, create a binary embedding file
num_rows = 100_000
dim = 128
data = np.random.randn(num_rows, dim).astype(np.float32)
data.tofile("/tmp/embeddings.bin")

# Open via mmap
table = embedding_ops_cpp.MmapEmbeddingTable(
    "/tmp/embeddings.bin",
    num_rows=num_rows,
    dim=dim,
    fp16=False,
)

indices = np.array([0, 1, 99999], dtype=np.int64)
result = table.gather_fp32(indices)
print(result.shape)  # (3, 128)
```

---

## 9. Performance Results

The following results were obtained on an **NVIDIA H100 NVL GPU** with the benchmark configuration:

| Parameter | Value |
|---|---|
| Batch size | 100,000 |
| Benchmark iterations | 50 |
| Warm-up iterations | 10 |
| Embedding dimension | 128 |
| Number of tables | 4 |
| Total embedding size | 2.80 GB |

### FP32 Single-Table Lookup

| Metric | Value |
|---|---|
| Rows per table | 1,465,544 |
| Mean latency | 7.894 ms |
| P50 latency | 7.825 ms |
| P95 latency | 10.652 ms |
| P99 latency | 12.514 ms |
| Min / Max latency | 5.138 / 12.751 ms |
| Throughput | 12,668,061 QPS |
| Cache hit rate | 82.26% |

### FP16 Single-Table Lookup

| Metric | Value |
|---|---|
| Rows per table | 2,931,088 |
| Mean latency | 8.450 ms |
| P50 latency | 7.843 ms |
| P95 latency | 13.922 ms |
| P99 latency | 14.092 ms |
| Min / Max latency | 5.098 / 14.139 ms |
| Throughput | 11,834,106 QPS |
| Cache hit rate | 81.90% |

### FP32 Multi-Table Lookup

| Metric | Value |
|---|---|
| Rows per table | 1,465,544 |
| Mean latency | 1.757 ms |
| P50 latency | 1.745 ms |
| P95 latency | 1.869 ms |
| P99 latency | 1.967 ms |
| Min / Max latency | 1.707 / 2.004 ms |
| Throughput | 56,923,369 QPS |
| Cache hit rate | 75.71% |

### FP32 vs FP16 Comparison (Single-Table)

| Metric | FP32 | FP16 | Ratio |
|---|---|---|---|
| Mean latency (ms) | 7.894 | 8.450 | 0.93x |
| P50 latency (ms) | 7.825 | 7.843 | 1.00x |
| P99 latency (ms) | 12.514 | 14.092 | 0.89x |
| Throughput (QPS) | 12,668,061 | 11,834,106 | 0.93x |
| Embedding size (GB) | 2.80 | 2.80 | -- |

### Analysis

- **Multi-table lookup is significantly faster** (1.757 ms mean vs 7.894 ms) because the TBE operator batches all tables in a single GPU kernel, amortizing kernel launch and synchronization overhead. With 25,000 IDs per table (100K / 4 tables), the per-table workload is also smaller.
- **FP16 does not show a latency advantage** at this table size. With 2.80 GB of embeddings and a 20% cache load factor (~0.56 GB cache), both precisions fit similarly in the GPU cache. FP16's benefit is primarily in doubling the effective row count within the same memory budget. At larger table sizes (tens or hundreds of GB), FP16 would show a clearer advantage via reduced memory bandwidth pressure.
- **Cache hit rates** of ~82% for single-table and ~76% for multi-table reflect the Zipf-distributed workload, where popular IDs are frequently re-requested and cached.

---

## 10. Troubleshooting

### C++ Extension Fails to Import

**Symptom:** `ImportError: No module named 'embedding_ops_cpp'`

**Solutions:**
1. Verify the shared library was built and is on the Python path:
   ```bash
   ls /mnt/data2/embedding_cache_torchrec/embedding_ops_cpp*.so
   ```
2. Ensure `sys.path` includes the directory containing the `.so` file. The inference model adds this automatically.
3. Rebuild with the correct Python version:
   ```bash
   cd /mnt/data2/embedding_cache_torchrec/cpp_core/build
   cmake .. && make -j$(nproc)
   ```
4. The system will fall back to pure Python deduplication (`torch.unique`) if C++ is unavailable. This is functional but slower.

### CUDA Out of Memory

**Symptom:** `RuntimeError: CUDA out of memory`

**Solutions:**
- Reduce `cache_load_factor` in `CacheConfig` (e.g., from 0.2 to 0.1).
- Use FP16 precision to halve per-row memory.
- Reduce the number of tables or `num_embeddings`.
- Check with `torch.cuda.memory_summary()` to identify memory consumers.

### MmapEmbeddingTable File Errors

**Symptom:** `std::runtime_error: MmapEmbeddingTable: file too small`

**Cause:** The binary file has fewer bytes than `num_rows * dim * element_size`.

**Solution:** Verify the file size matches expectations:
```python
import os
expected = num_rows * dim * (2 if fp16 else 4)
actual = os.path.getsize(path)
assert actual >= expected, f"File is {actual} bytes, expected at least {expected}"
```

### FBGEMM Not Found

**Symptom:** `ModuleNotFoundError: No module named 'fbgemm_gpu'`

**Solution:**
```bash
pip install fbgemm-gpu
```
Ensure the installed version is compatible with your PyTorch and CUDA versions. FBGEMM-GPU wheels are CUDA-version-specific.

### Low Cache Hit Rate

**Symptom:** Cache hit rate below 50%, high latency.

**Solutions:**
- Increase `cache_load_factor` (e.g., 0.3 or 0.5) to cache more of the table.
- Switch from `LRU` to `LFU` eviction if the access pattern has stable frequency distribution.
- Call `warmup_cache()` with representative IDs before serving production traffic.
- Analyze the access pattern: uniform-random workloads will always have low hit rates; Zipf-like (skewed) workloads benefit most from caching.

### gather_fp32 / gather_fp16 Type Mismatch

**Symptom:** `std::runtime_error: gather_fp32 called on FP16 table` (or vice versa)

**Cause:** The `MmapEmbeddingTable` was constructed with `fp16=True` but `gather_fp32()` was called (or the reverse).

**Solution:** Use the matching gather function:
```python
if table.is_fp16:
    result = table.gather_fp16(indices)
else:
    result = table.gather_fp32(indices)
```

### Index Out of Range

**Symptom:** `std::out_of_range: gather_embeddings_fp32: index N out of range [0, M)`

**Cause:** One or more indices exceed `num_rows - 1` or are negative.

**Solution:** Clip or validate indices before lookup:
```python
ids = ids.clamp(0, num_embeddings - 1)
```

### Benchmark OOM During Table Creation

**Symptom:** System runs out of memory while the benchmark is creating embedding tables.

**Cause:** The benchmark sizes tables to 60% of available system memory. If other processes consume memory concurrently, this can cause OOM.

**Solution:** Reduce the table size manually:
```python
# In benchmark.py, override table_size_gb
table_size_gb = 4.0  # Fixed 4 GB instead of auto-scaling
```

### Performance Regression After System Changes

If benchmark numbers degrade unexpectedly:
1. Check that no other GPU workloads are running (`nvidia-smi`).
2. Verify CPU governor is set to `performance` (not `powersave`):
   ```bash
   cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
   ```
3. Ensure CUDA compute mode is `Default` (allows multiple processes):
   ```bash
   nvidia-smi -q | grep "Compute Mode"
   ```
4. Verify sufficient free system memory for the UVM-backed embedding tables.
