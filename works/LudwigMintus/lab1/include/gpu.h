#ifndef CUDA_LAB1_GPU_H_
#define CUDA_LAB1_GPU_H_

#include <cstddef>
#include <vector>

struct Input {
  std::size_t size = 0;
  float alpha = 0.0f;
  std::vector<float> values;  // Сначала весь x, затем весь y.
};

struct GpuResult {
  std::vector<float> values;  // Сумма, SAXPY и ReLU по size чисел.
  double allocation_ms = 0.0;
  double h2d_ms = 0.0;
  double kernels_ms = 0.0;
  double d2h_ms = 0.0;
  double total_ms = 0.0;
};

GpuResult RunOnGpu(const Input& input, bool noncoalesced);

#endif  // CUDA_LAB1_GPU_H_
