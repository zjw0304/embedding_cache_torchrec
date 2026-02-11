#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace embedding_cache {

// --------------------------------------------------------------------------
// DeduplicateResult: holds the mapping from original indices to unique IDs.
// --------------------------------------------------------------------------
struct DeduplicateResult {
    std::vector<int64_t> unique_ids;     // sorted unique IDs
    std::vector<int32_t> inverse_map;    // maps original position -> index in unique_ids
};

// Deduplicate a list of int64 IDs.  Returns the unique set and inverse mapping.
DeduplicateResult deduplicate_ids(const int64_t* ids, size_t n);

// --------------------------------------------------------------------------
// Batched gather: copy rows from an embedding table into an output buffer.
//   table       – pointer to the embedding table (row-major, contiguous)
//   num_rows    – total rows in the table (for bounds checking)
//   dim         – embedding dimension (number of elements per row)
//   indices     – row indices to gather
//   num_indices – length of indices array
//   out         – output buffer, must hold num_indices * dim elements
// --------------------------------------------------------------------------
void gather_embeddings_fp32(const float* table, int64_t num_rows, int64_t dim,
                            const int64_t* indices, int64_t num_indices,
                            float* out);

void gather_embeddings_fp16(const uint16_t* table, int64_t num_rows, int64_t dim,
                            const int64_t* indices, int64_t num_indices,
                            uint16_t* out);

// --------------------------------------------------------------------------
// Scatter-add: accumulate gathered gradients back into a weight table.
//   table       – pointer to the embedding table (row-major, contiguous)
//   dim         – embedding dimension
//   indices     – row indices to scatter into
//   num_indices – number of indices
//   src         – source buffer (num_indices * dim elements)
// --------------------------------------------------------------------------
void scatter_add_fp32(float* table, int64_t dim,
                      const int64_t* indices, int64_t num_indices,
                      const float* src);

// --------------------------------------------------------------------------
// MmapEmbeddingTable: read-only memory-mapped embedding table.
// --------------------------------------------------------------------------
class MmapEmbeddingTable {
public:
    // Open an embedding table stored as a flat binary file.
    // file contains num_rows * dim elements of the chosen type, row-major.
    MmapEmbeddingTable(const std::string& path, int64_t num_rows, int64_t dim,
                       bool fp16 = false);
    ~MmapEmbeddingTable();

    MmapEmbeddingTable(const MmapEmbeddingTable&) = delete;
    MmapEmbeddingTable& operator=(const MmapEmbeddingTable&) = delete;
    MmapEmbeddingTable(MmapEmbeddingTable&&) noexcept;
    MmapEmbeddingTable& operator=(MmapEmbeddingTable&&) noexcept;

    // Gather rows into a caller-supplied output buffer.
    void gather_fp32(const int64_t* indices, int64_t n, float* out) const;
    void gather_fp16(const int64_t* indices, int64_t n, uint16_t* out) const;

    int64_t num_rows() const { return num_rows_; }
    int64_t dim() const { return dim_; }
    bool is_fp16() const { return fp16_; }
    const void* data() const { return data_; }

private:
    void* data_ = nullptr;
    size_t file_size_ = 0;
    int64_t num_rows_ = 0;
    int64_t dim_ = 0;
    bool fp16_ = false;
};

} // namespace embedding_cache
