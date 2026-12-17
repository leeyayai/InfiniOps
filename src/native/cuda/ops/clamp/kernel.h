#ifndef INFINI_OPS_CUDA_CLAMP_KERNEL_H_
#define INFINI_OPS_CUDA_CLAMP_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/clamp.h"  // 引入Clamp，CudaClamp继承于此
#include "common/generic_utils.h"
#include "host_range_profiler.h"  //Host 侧性能范围标记
#include "native/cuda/kernel_commons.cuh"  // CUDA Kernel 相关通用定义
#include "native/cuda/ops/clamp/kernel.cuh" // Clamp 具体 GPU Kernel 定义
#include "native/cuda/runtime_utils.h"  // 设备运行时工具

namespace infini::ops {

using ClampFloatDataTypes =
    List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;
// ClampFloatDataTypes包含三种数据类型,后面 DispatchFunc 会使用这个列表，根据输入的数据类型选择对应的 Kernel 实例。

// ---------------------------------定义 CudaClamp 类-----------------------
// template <typename Backend>：Backend 是模板参数，表示具体使用的后端类型。
// public Clamp：继承 Clamp 基类。CudaClamp 是 Clamp 算子的具体后端实现。

// CudaClamp：负责组织算子执行
// -- Backend负责设备内存分配、释放、Host/Device 数据传输。
// -- ClampScalarKernel负责真正执行 Clamp 数值计算。
template <typename Backend>  // Backend是一个模板参数，不需要include
class CudaClamp : public Clamp {
 public:
  CudaClamp(const Tensor input, const std::optional<double> min,
            const std::optional<double> max, Tensor out)
      : Clamp{input, min, max, out} { // C++ 专门提供的初始化列表，用来初始化父类，把输入、min、max、输出交给父类 Clamp 初始化。
    InitMetadata(input, out); // 调用子类自己的成员函数，初始化 CUDA 后端需要的元数据
  }

//   CudaClamp(...) : Clamp{...} {
//     InitMetadata(...);
// }先调用父类 Clamp 构造函数。再初始化子类自己的成员变量（如果有成员初始化器）。最后执行构造函数花括号中的代码，即 InitMetadata()。

  CudaClamp(const Tensor input, const std::optional<Tensor> min,
            const std::optional<Tensor> max, Tensor out)
      : Clamp{input, min, max, out} {
    InitMetadata(input, out);
  }

  ~CudaClamp() {
    if (d_metadata_ != nullptr) {
      Backend::Free(d_metadata_);  // 释放 CUDA 后端需要的元数据
    }
  }
  // InfiniCore 的 Backend，提供底层设备操作能力，内存分配、释放、复制等

  void operator()(const Tensor input, const std::optional<double> min,
                  const std::optional<double> max, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }
    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};
    // 性能分析用的范围标记，表示接下来这段 Host 端代码属于 Backend Submit 阶段，方便性能分析工具统计这一阶段的耗时。
    // [[maybe_unused]] 是 C++ 属性，表示即使变量没有被显式使用，也不要因此产生未使用变量警告。

    auto cuda_stream =   
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    // 获取 CUDA Stream，确定这个 Kernel 要在哪条 GPU 执行流上提交。
    int block_size = std::min(
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
    // 计算 Block Size，RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize() 会根据设备类型返回一个最优的 Block Size，最大不超过 1024。
    dim3 block(std::min(static_cast<Tensor::Size>(block_size), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));
    // 计算 Grid 和 Block 的维度，Grid 的数量是 output_size_ / block.x 向上取整。
    // CUDA Kernel 的执行配置，block：一个线程块包含多少线程，grid：总共启动多少个线程块。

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
