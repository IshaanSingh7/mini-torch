#pragma once
#include <cstddef>
#include "mini_torch/backend/metal/metal_context.h"


namespace metal_ops{
    void add(
        metal_context& context,
        MTL::Buffer * a,
        MTL::Buffer * b,
        MTL::Buffer* result,
        std::size_t n
    );

    void binary_op(
        metal_context& context,
        const std::string& kernel_name,
        MTL::Buffer* a,
        MTL::Buffer* b,
        MTL::Buffer* result,
        std::size_t n
    );
}