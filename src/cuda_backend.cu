#include "backend.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace tiny {
namespace {

__global__ void matrix_multiply(const float* a, const float* b, float* out,
                                int rows, int inner, int columns) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= rows || column >= columns) return;
  float sum = 0.0f;
  for (int k = 0; k < inner; ++k)
    sum += a[static_cast<std::size_t>(row) * inner + k] *
           b[static_cast<std::size_t>(k) * columns + column];
  out[static_cast<std::size_t>(row) * columns + column] = sum;
}

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

}  // namespace

void initialize_cuda() {
  int count = 0;
  check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (count < 1) throw std::runtime_error("no CUDA-capable GPU was found");
  check(cudaSetDevice(0), "cudaSetDevice");
}

void cuda_matmul(const float* a, const float* b, float* out, int rows,
                 int inner, int columns) {
  float* device_a = nullptr;
  float* device_b = nullptr;
  float* device_out = nullptr;
  const std::size_t a_bytes =
      static_cast<std::size_t>(rows) * inner * sizeof(float);
  const std::size_t b_bytes =
      static_cast<std::size_t>(inner) * columns * sizeof(float);
  const std::size_t out_bytes =
      static_cast<std::size_t>(rows) * columns * sizeof(float);
  try {
    check(cudaMalloc(&device_a, a_bytes), "cudaMalloc(a)");
    check(cudaMalloc(&device_b, b_bytes), "cudaMalloc(b)");
    check(cudaMalloc(&device_out, out_bytes), "cudaMalloc(out)");
    check(cudaMemcpy(device_a, a, a_bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy(a)");
    check(cudaMemcpy(device_b, b, b_bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy(b)");
    const dim3 threads(16, 16);
    const dim3 blocks((columns + threads.x - 1) / threads.x,
                      (rows + threads.y - 1) / threads.y);
    matrix_multiply<<<blocks, threads>>>(device_a, device_b, device_out, rows,
                                         inner, columns);
    check(cudaGetLastError(), "matrix_multiply launch");
    check(cudaDeviceSynchronize(), "matrix_multiply execution");
    check(cudaMemcpy(out, device_out, out_bytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy(out)");
  } catch (...) {
    if (device_a) cudaFree(device_a);
    if (device_b) cudaFree(device_b);
    if (device_out) cudaFree(device_out);
    throw;
  }
  cudaFree(device_a);
  cudaFree(device_b);
  cudaFree(device_out);
}

}  // namespace tiny
