#ifndef CUDA_LAB2_GPU_H_
#define CUDA_LAB2_GPU_H_

#include <cstddef>
#include <vector>

struct Shape {
  std::size_t m = 0;
  std::size_t k = 0;
  std::size_t n = 0;
};

struct Input {
  Shape shape;
  std::vector<float> a;
  std::vector<float> b;
};

struct DeviceMatrices {
  float* a;
  float* b;
  float* c;
};

void LaunchMatmul(Shape shape, DeviceMatrices device, bool tiled);
std::vector<float> MultiplyOnGpu(const Input& input, bool tiled);

#endif  // CUDA_LAB2_GPU_H_
