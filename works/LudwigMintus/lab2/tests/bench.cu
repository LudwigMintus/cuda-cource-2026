#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda_check.h"
#include "gpu.h"

namespace {

using Clock = std::chrono::steady_clock;
constexpr Shape bench_shape{768, 1024, 896};
constexpr std::size_t repeat_count = 10;
constexpr unsigned warp_size = 32;
constexpr unsigned bank_blocks = 1024;
constexpr int bank_reads = 2048;
static_assert(bench_shape.m * bench_shape.n >= bank_blocks * warp_size);

template <unsigned stride>
__global__ void ReadColumn(float* output) {
  __shared__ volatile float tile[warp_size * (warp_size + 1)];
  const unsigned lane = threadIdx.x;
  const unsigned offset = lane * stride;
  tile[offset] = static_cast<float>(lane);
  __syncthreads();

  float sum = 0.0f;
  for (int i = 0; i < bank_reads; ++i) {
    sum += tile[offset];
  }
  output[blockIdx.x * warp_size + lane] = sum;
}

class KernelTimer {
 public:
  template <class Launch>
  float Measure(const Launch& launch) const {
    CheckCuda(cudaEventRecord(start_.get()), "record start event");
    launch();
    CheckCuda(cudaEventRecord(stop_.get()), "record stop event");
    CheckCuda(cudaEventSynchronize(stop_.get()), "wait for kernel");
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

double Median(std::array<double, repeat_count>& samples) {
  std::sort(samples.begin(), samples.end());
  return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) /
         2.0;
}

void CheckBlas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed, status " +
                             std::to_string(status));
  }
}

Input MakeInput() {
  Input input;
  input.shape = bench_shape;
  input.a.resize(bench_shape.m * bench_shape.k);
  input.b.resize(bench_shape.k * bench_shape.n);
  for (std::size_t i = 0; i < input.a.size(); ++i) {
    input.a[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 16.0f;
  }
  for (std::size_t i = 0; i < input.b.size(); ++i) {
    input.b[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 16.0f;
  }
  return input;
}

void LaunchBlas(cublasHandle_t handle, Shape shape, DeviceMatrices device) {
  const auto m = static_cast<int>(shape.m);
  const auto k = static_cast<int>(shape.k);
  const auto n = static_cast<int>(shape.n);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // cuBLAS читает массивы по столбцам, поэтому вычисляем C^T = B^T * A^T.
  CheckBlas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                         device.b, CUDA_R_32F, n, device.a, CUDA_R_32F, k,
                         &beta, device.c, CUDA_R_32F, n,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx");
}

template <class Launch>
std::array<double, 4> MeasurePass(const Input& input, DeviceMatrices device,
                                  std::vector<float>& c,
                                  const KernelTimer& timer,
                                  const Launch& launch) {
  const auto start = Clock::now();
  CheckCuda(cudaMemcpy(device.a, input.a.data(), input.a.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            "copy A to GPU");
  CheckCuda(cudaMemcpy(device.b, input.b.data(), input.b.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            "copy B to GPU");
  CheckCuda(cudaStreamSynchronize(nullptr), "wait for H2D");
  const auto copied = Clock::now();

  const float kernel_ms = timer.Measure(launch);
  const auto calculated = Clock::now();

  CheckCuda(cudaMemcpy(c.data(), device.c, c.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "copy C to CPU");
  const auto finish = Clock::now();
  return {ElapsedMs(start, copied), kernel_ms, ElapsedMs(calculated, finish),
          ElapsedMs(start, finish)};
}

template <class Launch>
void BenchmarkMatmul(const char* label, const Input& input,
                     DeviceMatrices device, std::vector<float>& c,
                     const KernelTimer& timer, const Launch& launch) {
  MeasurePass(input, device, c, timer, launch);  // Прогрев.
  std::array<std::array<double, repeat_count>, 4> times;
  for (std::size_t i = 0; i < repeat_count; ++i) {
    const auto pass = MeasurePass(input, device, c, timer, launch);
    for (std::size_t stage = 0; stage < pass.size(); ++stage) {
      times[stage][i] = pass[stage];
    }
  }

  const Shape shape = input.shape;
  const double operations =
      2.0 * static_cast<double>(shape.m * shape.k * shape.n);
  const double kernel_ms = Median(times[1]);
  std::cout << label << " h2d_ms=" << Median(times[0])
            << " kernel_ms=" << kernel_ms << " d2h_ms=" << Median(times[2])
            << " total_ms=" << Median(times[3])
            << " gflops=" << operations / (kernel_ms * 1.0e6) << '\n';
}

template <unsigned stride>
void BenchmarkBanks(float* output, const KernelTimer& timer) {
  const auto launch = [&] {
    ReadColumn<stride><<<bank_blocks, warp_size>>>(output);
    CheckCuda(cudaGetLastError(), "launch bank experiment");
  };
  timer.Measure(launch);  // Прогрев.
  std::array<double, repeat_count> times;
  for (double& ms : times) {
    ms = timer.Measure(launch);
  }
  std::cout << "bank stride=" << stride << " kernel_ms=" << Median(times)
            << '\n';
}

void RunBenchmarks() {
  const Input input = MakeInput();
  const Shape shape = input.shape;
  std::vector<float> c(shape.m * shape.n);
  auto buffer = AllocateDevice(input.a.size() + input.b.size() + c.size());
  const DeviceMatrices device{buffer.get(), buffer.get() + input.a.size(),
                              buffer.get() + input.a.size() + input.b.size()};
  cublasHandle_t handle = nullptr;
  CheckBlas(cublasCreate(&handle), "cublasCreate");
  std::unique_ptr<std::remove_pointer_t<cublasHandle_t>,
                  decltype(&cublasDestroy)>
      blas(handle, cublasDestroy);
  const KernelTimer timer;

  std::cout << "M=" << shape.m << " K=" << shape.k << " N=" << shape.n << '\n';
  BenchmarkMatmul("cuBLAS", input, device, c, timer,
                  [&] { LaunchBlas(blas.get(), shape, device); });
  const auto reference = c;
  for (bool tiled : {false, true}) {
    BenchmarkMatmul(tiled ? "tiled" : "naive", input, device, c, timer,
                    [&] { LaunchMatmul(shape, device, tiled); });
    if (c != reference) {
      throw std::runtime_error("Matmul result differs from cuBLAS");
    }
  }
  BenchmarkBanks<32>(device.c, timer);
  BenchmarkBanks<33>(device.c, timer);
  CheckBlas(cublasDestroy(blas.release()), "cublasDestroy");
  CheckCuda(cudaFree(buffer.release()), "cudaFree");
}

}  // namespace

int main() {
  try {
    RunBenchmarks();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
