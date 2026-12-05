
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>
#include "csrc/utils/math.hpp"
#include "csrc/apis/runtime.hpp"
#include "csrc/apis/mega_moe.hpp"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#pragma GCC diagnostic pop
aclrtStream deep_gemm::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    deep_gemm::config::register_apis(m);
    deep_gemm::mega_moe::register_apis(m);
    m.def("_clock_benchmark_device_cxx17", [] {
        deep_gemm::jit->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++17");
    });
}
