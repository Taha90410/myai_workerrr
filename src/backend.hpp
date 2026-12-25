#pragma once

#include <cstddef>
#include <string>

namespace tiny {

enum class Device { CPU, CUDA };

bool cuda_compiled();
void initialize_device(Device device);
void matmul(const float* a, const float* b, float* out, int rows, int inner,
            int columns, Device device);

}  // namespace tiny
