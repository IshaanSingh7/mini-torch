#pragma once
#include <cstddef>
#include <cstdint>
#include "mini_torch/backend/metal/metal_context.h"
#include "mini_torch/core/broadcasting.h"
#include "mini_torch/core/binary_operation.h"
#include "mini_torch/core/matmul.h"
#include "mini_torch/core/unary_operation.h"

namespace metal_ops
{
    struct binary_params
    {
        std::uint32_t rank;
        std::uint32_t size;
        std::uint32_t a_offset;
        std::uint32_t b_offset;
        std::uint32_t operation;
    };

    struct reduction_params
    {
        std::uint32_t rank;
        std::uint32_t output_size;
        std::uint32_t reduction_size;
        std::uint32_t input_offset;
    };

    struct matmul_params
    {
        std::uint32_t m;
        std::uint32_t n;
        std::uint32_t k;

        std::uint32_t batch_rank;
        std::uint32_t batch_size;

        std::uint32_t a_row_stride;
        std::uint32_t a_col_stride;
        std::uint32_t b_row_stride;
        std::uint32_t b_col_stride;

        std::uint32_t a_offset;
        std::uint32_t b_offset;
    };

    struct unary_params
    {
        std::uint32_t rank;
        std::uint32_t size;
        std::uint32_t input_offset;
        std::uint32_t operation;
        std::uint32_t is_contiguous;
    };

    struct axpy_params
    {
        std::uint32_t size;
        std::uint32_t destination_offset;
        std::uint32_t source_offset;
        float alpha;
    };

    struct fill_params
    {
        std::uint32_t size;
        std::uint32_t offset;
        float value;
    };

    struct gather_params
    {
        std::uint32_t size;
        std::uint32_t row_size;
        std::uint32_t input_offset;
    };

    void binary_op(
        metal_context &context,
        MTL::Buffer *a,
        MTL::Buffer *b,
        MTL::Buffer *result,
        const broadcast_metadata &metadata,
        binary_operation operation,
        std::size_t a_offset = 0,
        std::size_t b_offset = 0);

    void reduce_sum(
        metal_context &context,
        MTL::Buffer *input,
        MTL::Buffer *output,
        const reduction_metadata &metadata,
        std::size_t input_offset = 0);

    void matmul(
        metal_context &context,
        MTL::Buffer *a,
        MTL::Buffer *b,
        MTL::Buffer *result,
        const matmul_metadata &metadata,
        std::size_t a_offset = 0,
        std::size_t b_offset = 0);

    void unary_op(
        metal_context &context,
        MTL::Buffer *input,
        MTL::Buffer *result,
        const std::vector<int> &shape,
        const std::vector<std::size_t> &strides,
        std::size_t size,
        std::size_t input_offset,
        unary_operation operation,
        bool is_contiguous);

    void axpy(
        metal_context &context,
        MTL::Buffer *destination,
        MTL::Buffer *source,
        std::size_t size,
        float alpha,
        std::size_t destination_offset = 0,
        std::size_t source_offset = 0);

    void copy(
        metal_context &context,
        MTL::Buffer *destination,
        MTL::Buffer *source,
        std::size_t size,
        std::size_t destination_offset = 0,
        std::size_t source_offset = 0);

    void fill(
        metal_context &context,
        MTL::Buffer *destination,
        std::size_t size,
        float value,
        std::size_t offset = 0);

    void gather_rows(
        metal_context &context,
        MTL::Buffer *input,
        MTL::Buffer *result,
        const std::vector<std::size_t> &indices,
        std::size_t row_size,
        std::size_t input_offset = 0);
}
