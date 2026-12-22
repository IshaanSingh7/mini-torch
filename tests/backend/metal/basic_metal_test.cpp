#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include "mini_torch/backend/metal/metal_context.h"
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include "mini_torch/backend/metal/metal_ops.h"

int main()
{
    // NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    // // initializing GPU
    // metal_context context;
    // MTL::Device *device = context.device();
    // MTL::CommandQueue *queue = context.queue();

    // context.load_kernel(
    //     "src/backend/metal/kernels/vector_add.metal",
    //     "vector_add");

    // auto *first = context.get_pipeline("vector_add");

    // context.load_kernel(
    //     "src/backend/metal/kernels/vector_add.metal",
    //     "vector_add");

    // auto *second = context.get_pipeline("vector_add");

    // std::cout << std::boolalpha
    //           << (first == second) << "\n";

    // // preparing input data
    // std::vector<float> a{1.0, 2.0, 3.0};
    // std::vector<float> b{7.0, 8.0, 9.0};

    // std::size_t N = a.size();
    // std::size_t bytes = N * sizeof(float);

    // // creating buffers
    // MTL::Buffer *bufferA = device->newBuffer(a.data(), bytes, MTL::ResourceStorageModeShared);
    // MTL::Buffer *bufferB = device->newBuffer(b.data(), bytes, MTL::ResourceStorageModeShared);
    // MTL::Buffer *bufferResult = device->newBuffer(bytes, MTL::ResourceStorageModeShared);

    // context.load_kernel("src/backend/metal/kernels/vector_add.metal", "vector_add");
    // MTL::ComputePipelineState *pipeline = context.get_pipeline("vector_add");
    // metal_ops::add(context, bufferA, bufferB, bufferResult, a.size());

    // // read GPU results
    // float *result = static_cast<float *>(bufferResult->contents());
    // for (std::size_t i = 0; i < N; ++i)
    // {
    //     std::cout << result[i] << " ";
    // }
    // std::cout << "\n";
    // pool->release();

    return 0;
}