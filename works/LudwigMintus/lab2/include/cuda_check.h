#ifndef CUDA_LAB2_CUDA_CHECK_H_
#define CUDA_LAB2_CUDA_CHECK_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

inline void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

inline auto AllocateDevice(std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::runtime_error("Matrices are too large");
  }
  float* pointer = nullptr;
  CheckCuda(cudaMalloc(&pointer, count * sizeof(float)), "cudaMalloc");
  return std::unique_ptr<float, decltype(&cudaFree)>(pointer, cudaFree);
}

#endif  // CUDA_LAB2_CUDA_CHECK_H_
