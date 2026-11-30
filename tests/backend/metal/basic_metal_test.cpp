#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include "mini_torch/backend/metal/metal_context.h"
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>

int main()
{
    // MTL::Device *device = MTL::CreateSystemDefaultDevice();
    // if (!device)
    // {
    //     std::cerr << "No device found!";
    //     return 1;
    // }

    // std::cout << device->name()->utf8String() << "\n";

    // device->release();
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    // initializing GPU
    metal_context context;
    MTL::Device* device = context.device();
    MTL::CommandQueue* queue = context.queue();

    // preparing input data
    std::vector<float> a{1.0, 2.0, 3.0};
    std::vector<float> b{7.0, 8.0, 9.0};

    std::size_t N = a.size();
    std::size_t bytes = N * sizeof(float);

    // creating buffers
    MTL::Buffer *bufferA = device->newBuffer(a.data(), bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *bufferB = device->newBuffer(b.data(), bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *bufferResult = device->newBuffer(bytes, MTL::ResourceStorageModeShared);

    // read the kernel source file
    std::ifstream file("src/backend/metal/kernels/vector_add.metal");
    if (!file.is_open())
    {
        std::cerr << "Could not open the kernel file\n";
        return 1;
    }

    std::stringstream stream;
    stream << file.rdbuf();
    std::string source = stream.str();

    // now compile the kernel;
    NS::Error *error = nullptr;
    MTL::Library *library = device->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding), nullptr, &error);
    if (!library)
    {
        std::cerr << error->localizedDescription()
                         ->utf8String()
                  << "\n";
        return 1;
    }
    MTL::Function *function = library->newFunction(NS::String::string("vector_add", NS::UTF8StringEncoding));

    // creating compute pipeline
    MTL::ComputePipelineState *pipeline = device->newComputePipelineState(function, &error);
    if (!pipeline)
    {
        std::cerr << "Pipeline creation failed\n";
        return 1;
    }

    // create new command queue
    MTL::CommandBuffer *commandBuffer = queue->commandBuffer();
    MTL::ComputeCommandEncoder *encoder = commandBuffer->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline);

    // binding buffers to kernel arguments
    encoder->setBuffer(bufferA, 0, 0);
    encoder->setBuffer(bufferB, 0, 1);
    encoder->setBuffer(bufferResult, 0, 2);

    // dispatch GPU threads
    encoder->dispatchThreads(
        MTL::Size(N, 1, 1),
        MTL::Size(N, 1, 1)); // lead technical side of compute infrastructure, silicone to lower stack to models
    encoder->endEncoding();

    // submit commands and wait
    commandBuffer->commit();
    commandBuffer->waitUntilCompleted();

    // read GPU results
    float *result = static_cast<float *>(bufferResult->contents());
    for (std::size_t i = 0; i < N; ++i)
    {
        std::cout << result[i] << " ";
    }
    std::cout << "\n";

    // release resources
    bufferA->release();
    bufferB->release();
    bufferResult->release();

    pipeline->release();
    function->release();
    library->release();
    pool->release();

    return 0;
}