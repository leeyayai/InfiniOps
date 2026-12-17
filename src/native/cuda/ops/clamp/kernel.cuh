#ifndef INFINI_OPS_CUDA_CLAMP_KERNEL_CUH_
#define INFINI_OPS_CUDA_CLAMP_KERNEL_CUH_

#include <cstddef>
#include <type_traits>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

template <Device::Type kDev, typename T>
__device__ __forceinline__ T ClampValue(T value, bool has_min, float min_val,
                                        bool has_max, float max_val) {
  float f = (IsFP16<kDev, T> || IsBFloat16<kDev, T>)
                ? Caster<kDev>::template Cast<float>(value)
                : static_cast<float>(value);
  if (has_min && f < min_val) {
    if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
      return Caster<kDev>::template Cast<T>(min_val);
    } else {
      return static_cast<T>(min_val);
    }
  }
  if (has_max && f > max_val) {
    if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
      return Caster<kDev>::template Cast<T>(max_val);
    } else {
      return static_cast<T>(max_val);
    }
  }
  return value;
}

}  // namespace

template <Device::Type kDev, typename T, unsigned int kBlockSize>
__global__ void ClampScalarKernel(T* out, const T* input,
                                  const size_t* __restrict__ out_shape,
                                  const size_t* __restrict__ input_shape,
                                  const ptrdiff_t* __restrict__ out_strides,
                                  const ptrdiff_t* __restrict__ input_strides,
                                  size_t output_size, size_t ndim,
                                  bool out_contiguous, bool input_contiguous,
                                  bool has_min, float min_val,
                                  bool has_max, float max_val) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    out[out_idx] =
        ClampValue<kDev>(input[input_idx], has_min, min_val, has_max, max_val);
  }
}

template <Device::Type kDev, typename T, unsigned int kBlockSize>
__global__ void ClampScalarTensorKernel(
    T* out, const T* input, const T* min_ptr, const T* max_ptr,
    const size_t* __restrict__ out_shape,
    const size_t* __restrict__ input_shape,
    const ptrdiff_t* __restrict__ out_strides,
    const ptrdiff_t* __restrict__ input_strides, size_t output_size,
    size_t ndim, bool out_contiguous, bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    bool has_min = (min_ptr != nullptr);
    bool has_max = (max_ptr != nullptr);
    float min_val = 0.0f;
    float max_val = 0.0f;
    if (has_min) {
      min_val = (IsFP16<kDev, T> || IsBFloat16<kDev, T>)
                    ? Caster<kDev>::template Cast<float>(*min_ptr)
                    : static_cast<float>(*min_ptr);
    }
    if (has_max) {
      max_val = (IsFP16<kDev, T> || IsBFloat16<kDev, T>)
                    ? Caster<kDev>::template Cast<float>(*max_ptr)
                    : static_cast<float>(*max_ptr);
    }
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    out[out_idx] =
        ClampValue<kDev>(input[input_idx], has_min, min_val, has_max, max_val);
  }
}

}  // namespace infini::ops

#endif
