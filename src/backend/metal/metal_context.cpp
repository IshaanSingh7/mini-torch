#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include "mini_torch/backend/metal/metal_context.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <string>

metal_context::metal_context()
    : buffer_pool_(*this)
{
    device_ = MTL::CreateSystemDefaultDevice();
    std::cout << "[METAL] Device: "
              << device_->name()->utf8String()
              << '\n';
    if (!device_)
    {
        throw std::runtime_error("No Metal device found!");
    }

    queue_ = device_->newCommandQueue();
    if (!queue_)
    {
        throw std::runtime_error("Command queue creation failed!");
    }
}

metal_context::~metal_context()
{
    if (pending_buffer_)
        pending_buffer_->commit();

    for (auto *buffer : in_flight_)
    {
        buffer->waitUntilCompleted();
        buffer->release();
    }

    in_flight_.clear();

    if (pending_buffer_)
    {
        pending_buffer_->waitUntilCompleted();
        pending_buffer_->release();
        pending_buffer_ = nullptr;
    }

    buffer_pool_.clear();

    for (auto &entry : pipelines_)
    {
        entry.second->release();
    }

    queue_->release();
    device_->release();
}

MTL::Device *metal_context::device() const
{
    return device_;
}

MTL::CommandQueue *metal_context::queue() const
{
    return queue_;
}

void metal_context::load_kernel(const std::string &path, const std::string &name)
{
    // is kernel already cached?
    if (pipelines_.find(name) != pipelines_.end())
    {
        return;
    }

    // reading metal file
    std::ifstream file(path);
    if (!file.is_open())
    {
        throw std::runtime_error("Cannot open kernel: " + path);
    }

    std::stringstream stream;
    stream << file.rdbuf();
    std::string source = stream.str();

    // compile metal code
    NS::Error *error = nullptr;
    MTL::Library *library = device_->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding), nullptr, &error);

    if (!library)
    {
        throw std::runtime_error(
            error ? error->localizedDescription()->utf8String()
                  : "Kernel compilation failed");
    }

    MTL::Function *function = library->newFunction(NS::String::string(name.c_str(), NS::UTF8StringEncoding));

    if (!function)
    {
        library->release();
        throw std::runtime_error(
            "Kernel not found: " + name);
    }

    // now that function written in metal code is compiled, create the compute pipeline

    error = nullptr;
    MTL::ComputePipelineState *pipeline = device_->newComputePipelineState(function, &error);
    function->release();
    library->release();
    if (!pipeline)
    {
        throw std::runtime_error(
            error ? error->localizedDescription()->utf8String()
                  : "Pipeline creation failed");
    }

    pipelines_[name] = pipeline;
}

MTL::ComputePipelineState *metal_context::get_pipeline(const std::string &name) const
{
    return pipelines_.at(name);
}

metal_context &metal_context::instance()
{
    static metal_context context;
    return context;
}

MTL::CommandBuffer *metal_context::get_command_buffer()
{
    if (!pending_buffer_)
    {
        pending_buffer_ = queue_->commandBuffer();
        if (!pending_buffer_)
            throw std::runtime_error("Command buffer creation failed");

        pending_buffer_->retain();
        pending_operations_ = 0;
    }

    return pending_buffer_;
}

void metal_context::finish_operation()
{
    ++pending_operations_;

    if (pending_operations_ >= max_pending_operations_)
    {
        submit();
    }
}

void metal_context::submit()
{
    if (!pending_buffer_)
        return;

    reap_completed();

    while (in_flight_.size() >= max_in_flight_)
    {
        wait_for_oldest();
    }

    auto *buffer = pending_buffer_;

    in_flight_.push_back(buffer);

    pending_buffer_ = nullptr;
    pending_operations_ = 0;

    buffer->commit();
    ++submitted_serial_;
}

void metal_context::wait_for_oldest()
{
    if (in_flight_.empty())
        return;

    auto *buffer = in_flight_.front();
    buffer->waitUntilCompleted();

    bool failed = buffer->status() == MTL::CommandBufferStatusError;

    in_flight_.pop_front();
    ++completed_serial_;
    buffer->release();

    if (failed)
    {
        throw std::runtime_error("Metal command buffer execution failed");
    }
}

void metal_context::reap_completed()
{
    while (!in_flight_.empty())
    {
        auto *buffer = in_flight_.front();
        auto status = buffer->status();

        if (status != MTL::CommandBufferStatusCompleted && status != MTL::CommandBufferStatusError)
            break;

        bool failed = status == MTL::CommandBufferStatusError;

        in_flight_.pop_front();
        ++completed_serial_;
        buffer->release();

        if (failed)
            throw std::runtime_error("Metal Command Buffer Execution Failed");
    }
}

void metal_context::synchronize()
{
    submit();

    while (!in_flight_.empty())
    {
        wait_for_oldest();
    }
}

std::uint64_t metal_context::retirement_serial() const
{
    return submitted_serial_ + (pending_buffer_ ? 1 : 0);
}

std::uint64_t metal_context::completed_serial()
{
    reap_completed();
    return completed_serial_;
}

metal_buffer_pool &metal_context::buffer_pool()
{
    return buffer_pool_;
}