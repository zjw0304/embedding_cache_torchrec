#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "embedding_ops.h"

namespace py = pybind11;
using namespace embedding_cache;

// Wrap deduplicate_ids to accept/return numpy arrays.
static py::tuple py_deduplicate_ids(py::array_t<int64_t> ids) {
    auto buf = ids.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("deduplicate_ids: expected 1-D array");
    }
    auto result = deduplicate_ids(static_cast<const int64_t*>(buf.ptr),
                                  static_cast<size_t>(buf.shape[0]));

    // Build numpy arrays for the outputs.
    py::array_t<int64_t> unique(static_cast<py::ssize_t>(result.unique_ids.size()));
    std::memcpy(unique.mutable_data(), result.unique_ids.data(),
                result.unique_ids.size() * sizeof(int64_t));

    py::array_t<int32_t> inverse(static_cast<py::ssize_t>(result.inverse_map.size()));
    std::memcpy(inverse.mutable_data(), result.inverse_map.data(),
                result.inverse_map.size() * sizeof(int32_t));

    return py::make_tuple(unique, inverse);
}

// Gather FP32 embeddings from a table (numpy array).
static py::array_t<float> py_gather_fp32(py::array_t<float, py::array::c_style> table,
                                          py::array_t<int64_t> indices) {
    auto t = table.request();
    auto idx = indices.request();
    if (t.ndim != 2) throw std::runtime_error("table must be 2-D");
    if (idx.ndim != 1) throw std::runtime_error("indices must be 1-D");

    int64_t num_rows = t.shape[0];
    int64_t dim = t.shape[1];
    int64_t n = idx.shape[0];

    py::array_t<float> out({n, dim});
    gather_embeddings_fp32(static_cast<const float*>(t.ptr), num_rows, dim,
                           static_cast<const int64_t*>(idx.ptr), n,
                           static_cast<float*>(out.mutable_data()));
    return out;
}

// Gather FP16 embeddings (stored as uint16 numpy array).
static py::array_t<uint16_t> py_gather_fp16(
        py::array_t<uint16_t, py::array::c_style> table,
        py::array_t<int64_t> indices) {
    auto t = table.request();
    auto idx = indices.request();
    if (t.ndim != 2) throw std::runtime_error("table must be 2-D");
    if (idx.ndim != 1) throw std::runtime_error("indices must be 1-D");

    int64_t num_rows = t.shape[0];
    int64_t dim = t.shape[1];
    int64_t n = idx.shape[0];

    py::array_t<uint16_t> out({n, dim});
    gather_embeddings_fp16(static_cast<const uint16_t*>(t.ptr), num_rows, dim,
                           static_cast<const int64_t*>(idx.ptr), n,
                           static_cast<uint16_t*>(out.mutable_data()));
    return out;
}

// Scatter-add FP32.
static void py_scatter_add_fp32(py::array_t<float, py::array::c_style> table,
                                py::array_t<int64_t> indices,
                                py::array_t<float, py::array::c_style> src) {
    auto t = table.request();
    auto idx = indices.request();
    auto s = src.request();
    if (t.ndim != 2) throw std::runtime_error("table must be 2-D");
    if (idx.ndim != 1) throw std::runtime_error("indices must be 1-D");
    if (s.ndim != 2) throw std::runtime_error("src must be 2-D");

    int64_t dim = t.shape[1];
    int64_t n = idx.shape[0];

    scatter_add_fp32(table.mutable_data(), dim,
                     static_cast<const int64_t*>(idx.ptr), n,
                     static_cast<const float*>(s.ptr));
}

PYBIND11_MODULE(embedding_ops_cpp, m) {
    m.doc() = "C++ embedding lookup operations";

    m.def("deduplicate_ids", &py_deduplicate_ids,
          py::arg("ids"),
          "Deduplicate int64 IDs. Returns (unique_ids, inverse_map).");

    m.def("gather_fp32", &py_gather_fp32,
          py::arg("table"), py::arg("indices"),
          "Gather FP32 embedding rows by index.");

    m.def("gather_fp16", &py_gather_fp16,
          py::arg("table"), py::arg("indices"),
          "Gather FP16 (uint16) embedding rows by index.");

    m.def("scatter_add_fp32", &py_scatter_add_fp32,
          py::arg("table"), py::arg("indices"), py::arg("src"),
          "Scatter-add FP32 gradients into table rows.");

    py::class_<MmapEmbeddingTable>(m, "MmapEmbeddingTable")
        .def(py::init<const std::string&, int64_t, int64_t, bool>(),
             py::arg("path"), py::arg("num_rows"), py::arg("dim"),
             py::arg("fp16") = false)
        .def("gather_fp32",
             [](const MmapEmbeddingTable& self,
                py::array_t<int64_t> indices) -> py::array_t<float> {
                 auto idx = indices.request();
                 if (idx.ndim != 1)
                     throw std::runtime_error("indices must be 1-D");
                 int64_t n = idx.shape[0];
                 py::array_t<float> out({n, self.dim()});
                 self.gather_fp32(static_cast<const int64_t*>(idx.ptr), n,
                                  static_cast<float*>(out.mutable_data()));
                 return out;
             },
             py::arg("indices"))
        .def("gather_fp16",
             [](const MmapEmbeddingTable& self,
                py::array_t<int64_t> indices) -> py::array_t<uint16_t> {
                 auto idx = indices.request();
                 if (idx.ndim != 1)
                     throw std::runtime_error("indices must be 1-D");
                 int64_t n = idx.shape[0];
                 py::array_t<uint16_t> out({n, self.dim()});
                 self.gather_fp16(static_cast<const int64_t*>(idx.ptr), n,
                                  static_cast<uint16_t*>(out.mutable_data()));
                 return out;
             },
             py::arg("indices"))
        .def_property_readonly("num_rows", &MmapEmbeddingTable::num_rows)
        .def_property_readonly("dim", &MmapEmbeddingTable::dim)
        .def_property_readonly("is_fp16", &MmapEmbeddingTable::is_fp16);
}
