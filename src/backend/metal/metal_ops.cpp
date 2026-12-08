#include "mini_torch/backend/metal/metal_ops.h"
#include <algorithm>
#include <Metal/Metal.hpp>

void metal_ops::add(metal_context &context, MTL::Buffer *a, MTL::Buffer *b, MTL::Buffer *result, std::size_t n)
{
    binary_op(context, "vector_add", a, b, result, n);
}

void metal_ops::binary_op(
    metal_context &context,
    const std::string &kernel_name,
    MTL::Buffer *a,
    MTL::Buffer *b,
    MTL::Buffer *result,
    std::size_t n)
{

    if (n == 0)
        return;

    auto *pipeline = context.get_pipeline(kernel_name);
    auto *command_buffer = context.queue()->commandBuffer();
    auto *encoder = command_buffer->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(a, 0, 0);
    encoder->setBuffer(b, 0, 1);
    encoder->setBuffer(result, 0, 2);

    std::size_t group_size = std::min(n, static_cast<std::size_t>(pipeline->maxTotalThreadsPerThreadgroup()));

    encoder->dispatchThreads(
        MTL::Size::Make(n, 1, 1),
        MTL::Size::Make(group_size, 1, 1));
    encoder->endEncoding();

    command_buffer->commit();
    command_buffer->waitUntilCompleted();
}