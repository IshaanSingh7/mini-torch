#include "mini_torch/backend/metal/metal_ops.h"
#include <algorithm>
#include <Metal/Metal.hpp>
#include <limits>
#include <stdexcept>
#include <iostream>

namespace
{
    std::uint32_t checked_uint32(std::size_t value)
    {
        if (value > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::overflow_error("Metal indexing exceeding uint32 range");
        }

        return static_cast<std::uint32_t>(value);
    }
}

void metal_ops::binary_op(
    metal_context &context,
    MTL::Buffer *a,
    MTL::Buffer *b,
    MTL::Buffer *result,
    const broadcast_metadata &metadata,
    binary_operation operation,
    std::size_t a_offset,
    std::size_t b_offset)
{

    std::size_t n = metadata.size;
    if (n == 0)
        return;

    std::size_t rank = metadata.shape.size();

    if (metadata.x_strides.size() != rank || metadata.y_strides.size() != rank)
    {
        throw std::invalid_argument("Broadcast metadata is invalid!");
    }

    // now I have to convert the c++ metadata into metal-compatible data
    std::vector<std::uint32_t> shape;
    std::vector<std::uint32_t> a_strides;
    std::vector<std::uint32_t> b_strides;

    for (std::size_t d = 0; d < rank; ++d)
    {
        if (metadata.shape[d] <= 0)
        {
            throw std::invalid_argument("Invalid Dimension!");
        }
        shape.push_back(checked_uint32(metadata.shape[d]));
        a_strides.push_back(checked_uint32(metadata.x_strides[d]));
        b_strides.push_back(checked_uint32(metadata.y_strides[d]));
    }

    if (rank == 0)
    {
        shape.push_back(1);
        a_strides.push_back(0);
        b_strides.push_back(0);
    }

    if (shape.size() * sizeof(std::uint32_t) > 4096)
    {
        throw std::runtime_error("Tensor rank is too large, metadata limit exceeded");
    }

    binary_params params{
        checked_uint32(rank),
        checked_uint32(n),
        checked_uint32(a_offset),
        checked_uint32(b_offset),
        static_cast<std::uint32_t>(operation)};

    // std::cout << "Operation: " << params.operation << '\n';
    // std::cout << "Rank: " << params.rank << '\n';
    // std::cout << "Size: " << params.size << '\n';

    // now we have to load the general kernel
    context.load_kernel("src/backend/metal/kernels/elementwise.metal", "binary_elementwise");

    auto *pipeline = context.get_pipeline("binary_elementwise");
    // auto *command_buffer = context.queue()->commandBuffer(); synchronous submission
    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline);

    encoder->setBuffer(a, 0, 0);
    encoder->setBuffer(b, 0, 1);
    encoder->setBuffer(result, 0, 2);

    encoder->setBytes(shape.data(), shape.size() * sizeof(std::uint32_t), 3);
    encoder->setBytes(a_strides.data(), a_strides.size() * sizeof(std::uint32_t), 4);
    encoder->setBytes(b_strides.data(), b_strides.size() * sizeof(std::uint32_t), 5);
    encoder->setBytes(&params, sizeof(params), 6);
    std::size_t group_size = std::min(n, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));
    encoder->dispatchThreads(
        MTL::Size::Make(n, 1, 1),
        MTL::Size::Make(group_size, 1, 1));
    encoder->endEncoding();
    context.finish_operation();
}

void metal_ops::reduce_sum(
    metal_context &context,
    MTL::Buffer *input,
    MTL::Buffer *output,
    const reduction_metadata &metadata,
    std::size_t input_offset)
{
    std::size_t rank = metadata.output_shape.size();
    std::size_t n = metadata.output_size;
    if (n == 0)
        return;

    std::size_t metadata_length = std::max(rank, std::size_t{1});

    if (metadata_length > 4096 / sizeof(std::uint32_t))
    {
        throw std::runtime_error("Reduction metadata too large!");
    }

    std::vector<std::uint32_t> output_shape(metadata_length, 1);
    std::vector<std::uint32_t> output_strides(metadata_length, 0);
    std::vector<std::uint32_t> reduction_shape(metadata_length, 1);
    std::vector<std::uint32_t> reduction_strides(metadata_length, 0);

    for (std::size_t d = 0; d < rank; ++d)
    {
        output_shape[d] = checked_uint32(metadata.output_shape[d]);
        output_strides[d] = checked_uint32(metadata.output_strides[d]);
        reduction_shape[d] = checked_uint32(metadata.reduction_shape[d]);
        reduction_strides[d] = checked_uint32(metadata.reduction_strides[d]);
    }

    reduction_params params{
        checked_uint32(rank),
        checked_uint32(n),
        checked_uint32(metadata.reduction_size),
        checked_uint32(input_offset)};

    context.load_kernel("src/backend/metal/kernels/reduction.metal", "reduce_sum_parallel");

    auto *pipeline = context.get_pipeline("reduce_sum_parallel");
    // auto *command_buffer = context.queue()->commandBuffer();
    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(input, 0, 0);
    encoder->setBuffer(output, 0, 1);

    std::size_t bytes = metadata_length * sizeof(std::uint32_t);
    encoder->setBytes(output_shape.data(), bytes, 2);
    encoder->setBytes(output_strides.data(), bytes, 3);
    encoder->setBytes(reduction_shape.data(), bytes, 4);
    encoder->setBytes(reduction_strides.data(), bytes, 5);
    encoder->setBytes(&params, sizeof(params), 6);

    // group_size for non-parallel sum reduction
    // std::size_t group_size = std::min(n, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));

    encoder->dispatchThreadgroups(
        MTL::Size::Make(metadata.output_size, 1, 1),
        MTL::Size::Make(256, 1, 1));

    encoder->endEncoding();
    context.finish_operation();
}

void metal_ops::matmul(
    metal_context &context,
    MTL::Buffer *a,
    MTL::Buffer *b,
    MTL::Buffer *result,
    const matmul_metadata &metadata,
    std::size_t a_offset,
    std::size_t b_offset)
{
    // std::cout << "Metal matmul called\n";
    // std::cout << "M: " << metadata.m << '\n';
    // std::cout << "N: " << metadata.n << '\n';
    // std::cout << "K: " << metadata.k << '\n';
    // std::cout << "Batch size: " << metadata.batch_size << '\n';
    if (metadata.m == 0 || metadata.n == 0 || metadata.batch_size == 0)
        return;
    std::size_t rank = metadata.batch_shape.size();

    matmul_params params{
        checked_uint32(metadata.m),
        checked_uint32(metadata.n),
        checked_uint32(metadata.k),
        checked_uint32(rank),
        checked_uint32(metadata.batch_size),

        checked_uint32(metadata.a_row_stride),
        checked_uint32(metadata.a_col_stride),
        checked_uint32(metadata.b_row_stride),
        checked_uint32(metadata.b_col_stride),

        checked_uint32(a_offset),
        checked_uint32(b_offset)};

    std::size_t array_size = std::max(rank, std::size_t{1});

    std::vector<uint32_t> batch_shape(array_size, 1);
    std::vector<uint32_t> a_batch_strides(array_size, 0);
    std::vector<uint32_t> b_batch_strides(array_size, 0);

    for (std::size_t i = 0; i < rank; ++i)
    {
        batch_shape[i] = checked_uint32(metadata.batch_shape[i]);
        a_batch_strides[i] = checked_uint32(metadata.a_batch_strides[i]);
        b_batch_strides[i] = checked_uint32(metadata.b_batch_strides[i]);
    }

    std::size_t bytes = array_size * sizeof(uint32_t);

    if (bytes > 4096)
    {
        throw std::invalid_argument("Batch metadata is too large!");
    }

    context.load_kernel("src/backend/metal/kernels/matmul.metal", "matmul_tiled");
    auto *pipeline = context.get_pipeline("matmul_tiled");
    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(a, 0, 0);
    encoder->setBuffer(b, 0, 1);
    encoder->setBuffer(result, 0, 2);

    encoder->setBytes(batch_shape.data(), bytes, 3);
    encoder->setBytes(a_batch_strides.data(), bytes, 4);
    encoder->setBytes(b_batch_strides.data(), bytes, 5);

    encoder->setBytes(&params, sizeof(params), 6);

    // regular matrix multiplication (not tiled) implementation commented
    // MTL::Size grid_size = MTL::Size::Make(
    //     metadata.n, metadata.m, metadata.batch_size);

    // std::size_t group_x = std::min(
    //     std::size_t{16}, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));

    // std::size_t group_y = std::min(
    //     std::size_t{16},
    //     static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup() / group_x));

    // MTL::Size group_size = MTL::Size::Make(
    //     group_x, group_y, 1);

    // encoder->dispatchThreads(grid_size, group_size);

    constexpr std::size_t tile_size = 16;
    MTL::Size group_size = MTL::Size::Make(tile_size, tile_size, 1);
    MTL::Size num_groups = MTL::Size::Make(
        (metadata.n + tile_size - 1) / tile_size,
        (metadata.m + tile_size - 1) / tile_size,
        metadata.batch_size);

    encoder->dispatchThreadgroups(num_groups, group_size);

    encoder->endEncoding();
    context.finish_operation();
}

void metal_ops::unary_op(
    metal_context &context,
    MTL::Buffer *input,
    MTL::Buffer *result,
    const std::vector<int> &shape,
    const std::vector<std::size_t> &strides,
    std::size_t size,
    std::size_t input_offset,
    unary_operation operation,
    bool is_contiguous)
{
    if (size == 0)
        return;

    std::size_t rank = shape.size();

    unary_params params{
        checked_uint32(rank),
        checked_uint32(size),
        checked_uint32(input_offset),
        static_cast<std::uint32_t>(operation),
        static_cast<std::uint32_t>(is_contiguous)

    };

    std::size_t array_size = std::max(rank, std::size_t{1});
    std::vector<std::uint32_t> gpu_shape(array_size, 1);
    std::vector<std::uint32_t> gpu_strides(array_size, 0);

    for (std::size_t i = 0; i < rank; ++i)
    {
        gpu_shape[i] = checked_uint32(shape[i]);
        gpu_strides[i] = checked_uint32(strides[i]);
    }
    // for (std::size_t i = 0; i < rank; ++i)
    // {
    //     std::cerr << "Stride: " << gpu_strides[i] << '\n';
    // }

    std::uint32_t bytes;
    bytes = array_size * sizeof(std::uint32_t);

    if (bytes > 4096)
        throw std::invalid_argument("Unary operation metadata is too large!");

    context.load_kernel("src/backend/metal/kernels/elementwise.metal", "unary_elementwise");
    auto *pipeline = context.get_pipeline("unary_elementwise");

    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline);

    encoder->setBuffer(input, 0, 0);
    encoder->setBuffer(result, 0, 1);

    encoder->setBytes(gpu_shape.data(), bytes, 2);
    encoder->setBytes(gpu_strides.data(), bytes, 3);
    encoder->setBytes(&params, sizeof(params), 4);

    std::size_t group_size = std::min(size, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));
    encoder->dispatchThreads(
        MTL::Size::Make(size, 1, 1),
        MTL::Size::Make(group_size, 1, 1));

    encoder->endEncoding();
    context.finish_operation();
}

void metal_ops::axpy(
    metal_context &context,
    MTL::Buffer *destination,
    MTL::Buffer *source,
    std::size_t size,
    float alpha,
    std::size_t destination_offset,
    std::size_t source_offset)
{
    if (size == 0)
        return;

    axpy_params params{
        checked_uint32(size),
        checked_uint32(destination_offset),
        checked_uint32(source_offset),
        alpha};

    context.load_kernel("src/backend/metal/kernels/inplace.metal", "axpy");

    auto *pipeline = context.get_pipeline("axpy");
    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(destination, 0, 0);
    encoder->setBuffer(source, 0, 1);
    encoder->setBytes(&params, sizeof(params), 2);

    std::size_t group_size = std::min(size, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));

    encoder->dispatchThreads(
        MTL::Size::Make(size, 1, 1),
        MTL::Size::Make(group_size, 1, 1));

    encoder->endEncoding();
    context.finish_operation();
}

void metal_ops::copy(
    metal_context &context,
    MTL::Buffer *destination,
    MTL::Buffer *source,
    std::size_t size,
    std::size_t destination_offset,
    std::size_t source_offset)
{
    if (size == 0)
        return;

    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->blitCommandEncoder();

    encoder->copyFromBuffer(
        source,
        source_offset * sizeof(float),
        destination,
        destination_offset * sizeof(float),
        size * sizeof(float));

    encoder->endEncoding();
    context.finish_operation();
}

void metal_ops::fill(
    metal_context &context,
    MTL::Buffer *destination,
    std::size_t size,
    float value,
    std::size_t offset)
{
    if (size == 0)
        return;

    fill_params params{
        checked_uint32(size),
        checked_uint32(offset),
        value};

    context.load_kernel("src/backend/metal/kernels/inplace.metal", "fill");

    auto *pipeline = context.get_pipeline("fill");

    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(destination, 0, 0);
    encoder->setBytes(&params, sizeof(params), 1);

    std::size_t group_size = std::min(size, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));

    encoder->dispatchThreads(
        MTL::Size::Make(size, 1, 1),
        MTL::Size::Make(group_size, 1, 1));

    encoder->endEncoding();

    context.finish_operation();
}

// indices.size() = batch size
// row size is number of features
// simply copying each element from one batch of the training set into the new batch tensor during the training loop
void metal_ops::gather_rows(
    metal_context &context,
    MTL::Buffer *input,
    MTL::Buffer *result,
    const std::vector<std::size_t> &indices,
    std::size_t row_size,
    std::size_t input_offset)
{
    std::size_t size = indices.size() * row_size;

    if (size == 0)
        return;

    if (indices.size() > 4096 / sizeof(std::uint32_t))
        throw std::invalid_argument("Gather indices metadata too large!");

    std::vector<std::uint32_t> gpu_indices(indices.size());

    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        gpu_indices[i] = checked_uint32(indices[i]);
    }

    gather_params params{
        checked_uint32(size),
        checked_uint32(row_size),
        checked_uint32(input_offset)};

    context.load_kernel("src/backend/metal/kernels/gather.metal", "gather_rows");

    auto *pipeline = context.get_pipeline("gather_rows");
    auto *command_buffer = context.get_command_buffer();

    auto *encoder = command_buffer->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline);

    encoder->setBuffer(input, 0, 0);
    encoder->setBuffer(result, 0, 1);

    encoder->setBytes(
        gpu_indices.data(),
        gpu_indices.size() * sizeof(std::uint32_t),
        2);

    encoder->setBytes(&params, sizeof(params), 3);

    std::size_t group_size = std::min(size, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));

    encoder->dispatchThreads(
        MTL::Size::Make(size, 1, 1),
        MTL::Size::Make(group_size, 1, 1));

    encoder->endEncoding();
    context.finish_operation();
}