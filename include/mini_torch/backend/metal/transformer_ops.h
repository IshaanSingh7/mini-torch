#pragma once
#include "mini_torch/core/tensor.h"
#include <cstdint>
#include <initializer_list>
#include <string>

namespace metal_ops {
// All tensors bound here are contiguous; offsets are in elements on tensor,
// bytes on Metal. One fixed-size group per row for cooperative reductions.
struct transformer_params {
    std::uint32_t rows = 0, cols = 0, aux = 0, flags = 0;
    float a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
};
static_assert(sizeof(transformer_params) == 40, "Metal parameter layout mismatch");
void transformer_dispatch(const std::string& kernel,
    std::initializer_list<const tensor*> buffers,
    const transformer_params& params, std::size_t work, bool row_groups = false);
}
