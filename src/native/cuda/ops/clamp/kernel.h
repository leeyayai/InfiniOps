#ifndef INFINI_OPS_CUDA_CLAMP_KERNEL_H_
#define INFINI_OPS_CUDA_CLAMP_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/clamp.h"
#include "common/generic_utils.h"
#include "host_range_profiler.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/clamp/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

using ClampFloatDataTypes =
    List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;

template <typename Backend>
class CudaClamp : public Clamp {
 public:
  CudaClamp(const Tensor input, const std::optional<double> min,
            const std::optional<double> max, Tensor out)
      : Clamp{input, min, max, out} {
    InitMetadata(input, out);
  }

  CudaClamp(const Tensor input, const std::optional<Tensor> min,
            const std::optional<Tensor> max, Tensor out)
      : Clamp{input, min, max, out} {
    InitMetadata(input, out);
  }

  ~CudaClamp() {
    if (d_metadata_ != nullptr) {
      Backend::Free(d_metadata_);
    }
  }

  void operator()(const Tensor input, const std::optional<double> min,
                  const std::optional<double> max, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }
    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    int block_size = std::min(
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
    dim3 block(std::min(static_cast<Tensor::Size>(block_size), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));

    const bool has_min = min.has_value();
    const bool has_max = max.has_value();
    const float min_val = has_min ? static_cast<float>(*min) : 0.0f;
    const float max_val = has_max ? static_cast<float>(*max) : 0.0f;

    DispatchFunc<ClampFloatDataTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          auto* out_ptr = reinterpret_cast<T*>(out.data());
          const auto* input_ptr = reinterpret_cast<const T*>(input.data());
          ClampScalarKernel<Backend::kDeviceType, T, kBlockSize>
              <<<grid, block, 0, cuda_stream>>>(
                  out_ptr, input_ptr, d_out_shape_, d_input_shape_,
                  d_out_strides_, d_input_strides_, output_size_, ndim_,
                  is_out_contiguous_, is_input_contiguous_, has_min, min_val,
                  has_max, max_val);
        },
        "CudaClamp::operator()(scalar)");
  }

  void operator()(const Tensor input, const std::optional<Tensor> min,
                  const std::optional<Tensor> max, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }
    if ((min && min->numel() != 1) || (max && max->numel() != 1)) {
      throw std::invalid_argument(
          "CudaClamp tensor-bound overload currently supports 1-element scalar "
          "bound tensors");
    }
    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    int block_size = std::min(
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
    dim3 block(std::min(static_cast<Tensor::Size>(block_size), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));

    DispatchFunc<ClampFloatDataTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          auto* out_ptr = reinterpret_cast<T*>(out.data());
          const auto* input_ptr = reinterpret_cast<const T*>(input.data());
          const T* min_ptr =
              min ? reinterpret_cast<const T*>(min->data()) : nullptr;
          const T* max_ptr =
              max ? reinterpret_cast<const T*>(max->data()) : nullptr;
          ClampScalarTensorKernel<Backend::kDeviceType, T, kBlockSize>
              <<<grid, block, 0, cuda_stream>>>(
                  out_ptr, input_ptr, min_ptr, max_ptr, d_out_shape_,
                  d_input_shape_, d_out_strides_, d_input_strides_,
                  output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_);
        },
        "CudaClamp::operator()(tensor)");
  }

 private:
  void InitMetadata(const Tensor& input, const Tensor& out) {
    ndim_ = out.ndim();
    output_size_ = out.numel();
    is_input_contiguous_ = input.IsContiguous();
    is_out_contiguous_ = out.IsContiguous();

    size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 2 * (shape_size + strides_size);
    if (metadata_size == 0) {
      return;
    }

    std::vector<std::byte> metadata(metadata_size);
    Backend::Malloc((void**)&d_metadata_, metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                    Backend::kMemcpyHostToDevice);
  }

  size_t ndim_{0};
  Tensor::Size output_size_{0};
  bool is_input_contiguous_{true};
  bool is_out_contiguous_{true};
  std::byte* d_metadata_{nullptr};
  Tensor::Size* d_input_shape_{nullptr};
  Tensor::Size* d_out_shape_{nullptr};
  Tensor::Stride* d_input_strides_{nullptr};
  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
