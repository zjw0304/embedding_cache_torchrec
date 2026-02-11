#include "embedding_ops.h"

#include <algorithm>
#include <stdexcept>
#include <cstring>

namespace embedding_cache {

// --------------------------------------------------------------------------
// deduplicate_ids
// --------------------------------------------------------------------------
DeduplicateResult deduplicate_ids(const int64_t* ids, size_t n) {
    DeduplicateResult result;
    if (n == 0) return result;

    // Map from id -> position in unique_ids vector.
    std::unordered_map<int64_t, int32_t> seen;
    seen.reserve(n);

    result.inverse_map.resize(n);
    result.unique_ids.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        auto it = seen.find(ids[i]);
        if (it == seen.end()) {
            int32_t idx = static_cast<int32_t>(result.unique_ids.size());
            seen[ids[i]] = idx;
            result.unique_ids.push_back(ids[i]);
            result.inverse_map[i] = idx;
        } else {
            result.inverse_map[i] = it->second;
        }
    }
    return result;
}

// --------------------------------------------------------------------------
// gather_embeddings_fp32
// --------------------------------------------------------------------------
void gather_embeddings_fp32(const float* table, int64_t num_rows, int64_t dim,
                            const int64_t* indices, int64_t num_indices,
                            float* out) {
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
    for (int64_t i = 0; i < num_indices; ++i) {
        int64_t idx = indices[i];
        if (idx < 0 || idx >= num_rows) {
            throw std::out_of_range("gather_embeddings_fp32: index " +
                                    std::to_string(idx) + " out of range [0, " +
                                    std::to_string(num_rows) + ")");
        }
        std::memcpy(out + i * dim, table + idx * dim, row_bytes);
    }
}

// --------------------------------------------------------------------------
// gather_embeddings_fp16
// --------------------------------------------------------------------------
void gather_embeddings_fp16(const uint16_t* table, int64_t num_rows, int64_t dim,
                            const int64_t* indices, int64_t num_indices,
                            uint16_t* out) {
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(uint16_t);
    for (int64_t i = 0; i < num_indices; ++i) {
        int64_t idx = indices[i];
        if (idx < 0 || idx >= num_rows) {
            throw std::out_of_range("gather_embeddings_fp16: index " +
                                    std::to_string(idx) + " out of range [0, " +
                                    std::to_string(num_rows) + ")");
        }
        std::memcpy(out + i * dim, table + idx * dim, row_bytes);
    }
}

// --------------------------------------------------------------------------
// scatter_add_fp32
// --------------------------------------------------------------------------
void scatter_add_fp32(float* table, int64_t dim,
                      const int64_t* indices, int64_t num_indices,
                      const float* src) {
    for (int64_t i = 0; i < num_indices; ++i) {
        int64_t idx = indices[i];
        float* row = table + idx * dim;
        const float* src_row = src + i * dim;
        for (int64_t d = 0; d < dim; ++d) {
            row[d] += src_row[d];
        }
    }
}

// --------------------------------------------------------------------------
// MmapEmbeddingTable
// --------------------------------------------------------------------------
MmapEmbeddingTable::MmapEmbeddingTable(const std::string& path,
                                       int64_t num_rows, int64_t dim,
                                       bool fp16)
    : num_rows_(num_rows), dim_(dim), fp16_(fp16) {
    size_t elem_size = fp16 ? sizeof(uint16_t) : sizeof(float);
    file_size_ = static_cast<size_t>(num_rows) * dim * elem_size;

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("MmapEmbeddingTable: cannot open " + path);
    }

    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("MmapEmbeddingTable: cannot stat " + path);
    }

    if (static_cast<size_t>(st.st_size) < file_size_) {
        ::close(fd);
        throw std::runtime_error(
            "MmapEmbeddingTable: file too small, expected at least " +
            std::to_string(file_size_) + " bytes, got " +
            std::to_string(st.st_size));
    }

    data_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (data_ == MAP_FAILED) {
        data_ = nullptr;
        throw std::runtime_error("MmapEmbeddingTable: mmap failed for " + path);
    }

    // Advise sequential access for prefetching.
    ::madvise(data_, file_size_, MADV_SEQUENTIAL);
}

MmapEmbeddingTable::~MmapEmbeddingTable() {
    if (data_) {
        ::munmap(data_, file_size_);
    }
}

MmapEmbeddingTable::MmapEmbeddingTable(MmapEmbeddingTable&& other) noexcept
    : data_(other.data_),
      file_size_(other.file_size_),
      num_rows_(other.num_rows_),
      dim_(other.dim_),
      fp16_(other.fp16_) {
    other.data_ = nullptr;
    other.file_size_ = 0;
}

MmapEmbeddingTable& MmapEmbeddingTable::operator=(MmapEmbeddingTable&& other) noexcept {
    if (this != &other) {
        if (data_) ::munmap(data_, file_size_);
        data_ = other.data_;
        file_size_ = other.file_size_;
        num_rows_ = other.num_rows_;
        dim_ = other.dim_;
        fp16_ = other.fp16_;
        other.data_ = nullptr;
        other.file_size_ = 0;
    }
    return *this;
}

void MmapEmbeddingTable::gather_fp32(const int64_t* indices, int64_t n,
                                     float* out) const {
    if (fp16_) {
        throw std::runtime_error("gather_fp32 called on FP16 table");
    }
    gather_embeddings_fp32(static_cast<const float*>(data_), num_rows_, dim_,
                           indices, n, out);
}

void MmapEmbeddingTable::gather_fp16(const int64_t* indices, int64_t n,
                                     uint16_t* out) const {
    if (!fp16_) {
        throw std::runtime_error("gather_fp16 called on FP32 table");
    }
    gather_embeddings_fp16(static_cast<const uint16_t*>(data_), num_rows_, dim_,
                           indices, n, out);
}

} // namespace embedding_cache
