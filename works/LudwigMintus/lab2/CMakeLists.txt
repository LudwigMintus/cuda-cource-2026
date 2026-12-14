cmake_minimum_required(VERSION 3.20)
project(lab2 LANGUAGES CXX CUDA)

set(LAB2_TILE
    16
    CACHE STRING "Tile width (8, 16 or 32)")
add_compile_definitions(LAB2_TILE=${LAB2_TILE})

add_executable(submission src/main.cpp src/gpu.cu)
target_include_directories(submission PRIVATE include)
target_compile_features(submission PRIVATE cxx_std_17 cuda_std_17)

find_package(CUDAToolkit QUIET)
if(TARGET CUDA::cublas)
  add_executable(bench EXCLUDE_FROM_ALL tests/bench.cu src/gpu.cu)
  target_include_directories(bench PRIVATE include)
  target_compile_features(bench PRIVATE cuda_std_17)
  target_link_libraries(bench PRIVATE CUDA::cublas)
endif()
