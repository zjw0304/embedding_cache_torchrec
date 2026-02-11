cmake_minimum_required(VERSION 3.14)
project(embedding_ops_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find pybind11 via the pip-installed package.
execute_process(
    COMMAND python3 -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 REQUIRED)

pybind11_add_module(embedding_ops_cpp
    embedding_ops.cpp
    bindings.cpp
)

target_include_directories(embedding_ops_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Optimisation flags for release builds.
target_compile_options(embedding_ops_cpp PRIVATE
    $<$<CONFIG:Release>:-O3 -march=native -DNDEBUG>
    $<$<CONFIG:>:-O2 -march=native>
)
