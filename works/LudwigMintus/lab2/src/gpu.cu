#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cuda_check.h"
#include "gpu.h"

#ifndef LAB2_TILE
#define LAB2_TILE 16
#endif

namespace {

constexpr unsigned tile_size = LAB2_TILE;
static_assert(tile_size == 8 || tile_size == 16 || tile_size == 32);

__global__ void __launch_bounds__(tile_size* tile_size)
    Naive(Shape shape, unsigned tiles_x, const float* a, const float* b,
          float* c) {
  // Деление даёт строку блока в C, остаток — столбец.
  const std::size_t row = (blockIdx.x / tiles_x) * tile_size + threadIdx.y;
  const std::size_t col = (blockIdx.x % tiles_x) * tile_size + threadIdx.x;
  if (row >= shape.m || col >= shape.n) {
    return;
  }

  float sum = 0.0f;
  for (std::size_t p = 0; p < shape.k; ++p) {
    sum += a[row * shape.k + p] * b[p * shape.n + col];
  }
  c[row * shape.n + col] = sum;
}

__global__ void __launch_bounds__(tile_size* tile_size)
    Tiled(Shape shape, unsigned tiles_x, const float* a, const float* b,
          float* c) {
  __shared__ float tile_a[tile_size][tile_size];
  __shared__ float tile_b[tile_size][tile_size];

  const unsigned x = threadIdx.x;
  const unsigned y = threadIdx.y;
  const std::size_t row = (blockIdx.x / tiles_x) * tile_size + y;
  const std::size_t col = (blockIdx.x % tiles_x) * tile_size + x;
  float sum = 0.0f;
  for (std::size_t start = 0; start < shape.k; start += tile_size) {
    const std::size_t a_col = start + x;
    const std::size_t b_row = start + y;
    tile_a[y][x] =
        row < shape.m && a_col < shape.k ? a[row * shape.k + a_col] : 0.0f;
    tile_b[y][x] =
        b_row < shape.k && col < shape.n ? b[b_row * shape.n + col] : 0.0f;
    __syncthreads();  // Оба тайла загружены.

    for (unsigned p = 0; p < tile_size; ++p) {
      sum += tile_a[y][p] * tile_b[p][x];
    }
    __syncthreads();  // Теперь можно перезаписать тайлы.
  }

  if (row < shape.m && col < shape.n) {
    c[row * shape.n + col] = sum;
  }
}

}  // namespace

void LaunchMatmul(Shape shape, DeviceMatrices device, bool tiled) {
  const auto tiles_x = static_cast<unsigned>((shape.n - 1) / tile_size + 1);
  const std::size_t tiles_y = (shape.m - 1) / tile_size + 1;
  const std::size_t tile_count = tiles_x * tiles_y;
  if (tile_count > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Too many CUDA blocks");
  }
  const auto blocks = static_cast<unsigned>(tile_count);
  const dim3 threads(tile_size, tile_size);
  if (tiled) {
    Tiled<<<blocks, threads>>>(shape, tiles_x, device.a, device.b, device.c);
  } else {
    Naive<<<blocks, threads>>>(shape, tiles_x, device.a, device.b, device.c);
  }
  CheckCuda(cudaGetLastError(), "launch matmul");
}

std::vector<float> MultiplyOnGpu(const Input& input, bool tiled) {
  std::vector<float> c(input.shape.m * input.shape.n);
  auto buffer = AllocateDevice(input.a.size() + input.b.size() + c.size());
  const DeviceMatrices device{buffer.get(), buffer.get() + input.a.size(),
                              buffer.get() + input.a.size() + input.b.size()};
  CheckCuda(cudaMemcpy(device.a, input.a.data(), input.a.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            "copy A to GPU");
  CheckCuda(cudaMemcpy(device.b, input.b.data(), input.b.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            "copy B to GPU");
  LaunchMatmul(input.shape, device, tiled);
  CheckCuda(cudaMemcpy(c.data(), device.c, c.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "copy C to CPU");
  CheckCuda(cudaFree(buffer.release()), "cudaFree");

  for (float value : c) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Matrix product contains a non-finite value");
    }
  }
  return c;
}
