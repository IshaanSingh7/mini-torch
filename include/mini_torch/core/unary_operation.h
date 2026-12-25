#pragma once

#include <cstdint>

enum class unary_operation : std::uint32_t
{
    relu = 0,
    relu_mask = 1,
    copy = 2
};


