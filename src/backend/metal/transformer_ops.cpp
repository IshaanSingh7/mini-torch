#include "mini_torch/backend/metal/transformer_ops.h"
#include "mini_torch/backend/metal/metal_context.h"
#include <algorithm>
#include <stdexcept>

void metal_ops::transformer_dispatch(const std::string& kernel,
    std::initializer_list<const tensor*> buffers,
    const transformer_params& params, std::size_t work, bool row_groups)
{
    if (!work) return;
    auto& context = metal_context::instance();
    context.load_kernel("src/backend/metal/kernels/transformer.metal", kernel);
    auto* pipeline = context.get_pipeline(kernel);
    constexpr std::size_t threads = 128;
    if (row_groups && pipeline->maxTotalThreadsPerThreadgroup() < threads)
        throw std::runtime_error("Transformer row kernel requires 128 threads");
    auto* encoder = context.get_command_buffer()->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline);
    std::size_t slot = 0;
    for (const tensor* t : buffers) {
        encoder->setBuffer(t->metal_buffer(), t->storage_offset() * sizeof(float), slot++);
    }
    encoder->setBytes(&params, sizeof(params), slot);
    if (row_groups)
        encoder->dispatchThreadgroups(MTL::Size::Make(work, 1, 1), MTL::Size::Make(threads, 1, 1));
    else
        encoder->dispatchThreads(MTL::Size::Make(work, 1, 1),
            MTL::Size::Make(std::min<std::size_t>(threads, pipeline->maxTotalThreadsPerThreadgroup()), 1, 1));
    encoder->endEncoding();
    context.finish_operation();
}
