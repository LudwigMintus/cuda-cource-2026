#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "gpu.h"

#ifndef LAB1_BLOCK_SIZE
#define LAB1_BLOCK_SIZE 256
#endif

namespace {

constexpr unsigned block_size = LAB1_BLOCK_SIZE;
constexpr std::size_t repeat_count = 10;
static_assert(block_size >= 1 && block_size <= 1024);

__device__ std::size_t ElementIndex(bool noncoalesced) {
  const std::size_t block = blockIdx.x;
  const std::size_t thread = threadIdx.x;
  if (noncoalesced) {
    return thread * gridDim.x + block;
  }
  return block * blockDim.x + thread;
}

__global__ void Add(const float* x, const float* y, float* sum,
                    std::size_t size, bool noncoalesced) {
  const std::size_t i = ElementIndex(noncoalesced);
  if (i < size) {
    sum[i] = x[i] + y[i];
  }
}

__global__ void Saxpy(const float* x, const float* y, float alpha,
                      float* result, std::size_t size, bool noncoalesced) {
  const std::size_t i = ElementIndex(noncoalesced);
  if (i < size) {
    result[i] = alpha * x[i] + y[i];
  }
}

__global__ void Relu(const float* x, float* result, std::size_t size,
                     bool noncoalesced) {
  const std::size_t i = ElementIndex(noncoalesced);
  if (i < size) {
    result[i] = fmaxf(0.0f, x[i]);
  }
}

using Clock = std::chrono::steady_clock;

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

class KernelTimer {
 public:
  template <class Launch>
  float Measure(const Launch& launch) const {
    CheckCuda(cudaEventRecord(start_.get()), "record start event");
    launch();
    CheckCuda(cudaEventRecord(stop_.get()), "record stop event");
    CheckCuda(cudaEventSynchronize(stop_.get()), "wait for kernels");
    float ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&ms, start_.get(), stop_.get()),
              "get kernel time");
    return ms;
  }

 private:
  using Event = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                                decltype(&cudaEventDestroy)>;

  static Event MakeEvent() {
    cudaEvent_t event = nullptr;
    CheckCuda(cudaEventCreate(&event), "cudaEventCreate");
    return Event(event, cudaEventDestroy);
  }

  Event start_ = MakeEvent();
  Event stop_ = MakeEvent();
};

double ElapsedMs(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

// Время H2D, работы ядер на GPU, D2H и полного цикла на CPU.
std::array<double, 4> RunPass(const Input& input, bool noncoalesced,
                              float* device, std::vector<float>& output,
                              const KernelTimer& timer) {
  const std::size_t size = input.size;
  const auto blocks =
      static_cast<unsigned>((size + block_size - 1) / block_size);

  // В одном буфере пять участков по size элементов.
  float* x = device;
  float* y = x + size;
  float* sum = y + size;
  float* saxpy = sum + size;
  float* relu = saxpy + size;

  const auto start = Clock::now();
  CheckCuda(
      cudaMemcpy(x, input.values.data(), input.values.size() * sizeof(float),
                 cudaMemcpyHostToDevice),
      "copy x and y to GPU");
  CheckCuda(cudaStreamSynchronize(nullptr), "wait for copy to GPU");
  const auto copied = Clock::now();

  const float kernel_ms = timer.Measure([&] {
    Add<<<blocks, block_size>>>(x, y, sum, size, noncoalesced);
    CheckCuda(cudaGetLastError(), "launch Add");
    Saxpy<<<blocks, block_size>>>(x, y, input.alpha, saxpy, size, noncoalesced);
    CheckCuda(cudaGetLastError(), "launch Saxpy");
    Relu<<<blocks, block_size>>>(x, relu, size, noncoalesced);
    CheckCuda(cudaGetLastError(), "launch Relu");
  });
  const auto calculated = Clock::now();

  CheckCuda(cudaMemcpy(output.data(), sum, output.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "copy results to CPU");
  const auto finish = Clock::now();
  return {ElapsedMs(start, copied), kernel_ms, ElapsedMs(calculated, finish),
          ElapsedMs(start, finish)};
}

double Median(std::array<double, repeat_count>& values) {
  std::sort(values.begin(), values.end());
  return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2.0;
}

}  // namespace

GpuResult RunOnGpu(const Input& input, bool noncoalesced) {
  GpuResult result;
  result.values.resize(3 * input.size);
  std::array<std::array<double, repeat_count>, 4> times;
  const KernelTimer timer;

  float* pointer = nullptr;
  const auto start = Clock::now();
  CheckCuda(cudaMalloc(&pointer, 5 * input.size * sizeof(float)), "cudaMalloc");
  result.allocation_ms = ElapsedMs(start, Clock::now());
  std::unique_ptr<float, decltype(&cudaFree)> device(pointer, cudaFree);

  RunPass(input, noncoalesced, device.get(), result.values, timer);  // Прогрев.
  for (std::size_t repeat = 0; repeat < repeat_count; ++repeat) {
    const auto pass =
        RunPass(input, noncoalesced, device.get(), result.values, timer);
    for (std::size_t stage = 0; stage < pass.size(); ++stage) {
      times[stage][repeat] = pass[stage];
    }
  }
  CheckCuda(cudaFree(device.release()), "cudaFree");

  result.h2d_ms = Median(times[0]);
  result.kernels_ms = Median(times[1]);
  result.d2h_ms = Median(times[2]);
  result.total_ms = Median(times[3]);
  return result;
}
