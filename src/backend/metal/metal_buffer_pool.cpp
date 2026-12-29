#include "mini_torch/backend/metal/metal_buffer_pool.h"
#include "mini_torch/backend/metal/metal_context.h"

#include <stdexcept>

metal_buffer_pool::metal_buffer_pool(metal_context &context)
    : context_(context)
{
}

void metal_buffer_pool::reclaim_completed()
{
    std::uint64_t completed = context_.completed_serial();

    while (!retired_buffers_.empty())
    {
        auto entry = retired_buffers_.front();
        if (entry.serial > completed)
            break;

        std::size_t bytes = entry.buffer->length();

        available_buffers_[bytes].push_back(entry.buffer);
        retired_buffers_.pop_front();
    }
}

MTL::Buffer *metal_buffer_pool::acquire(std::size_t bytes)
{
    if (bytes == 0)
        return nullptr;

    if (enabled_)
    {
        reclaim_completed();

        auto it = available_buffers_.find(bytes);

        if (it != available_buffers_.end() && !it->second.empty())
        {
            auto *buffer = it->second.back();

            it->second.pop_back();
            cached_bytes_ -= bytes;
            ++reuse_count_;

            return buffer;
        }
    }

    auto *buffer = context_.device()->newBuffer(
        bytes,
        MTL::ResourceStorageModeShared);

    if (!buffer)
        throw std::runtime_error("Metal buffer allocation failed");

    ++allocation_count_;

    return buffer;
}

void metal_buffer_pool::retire(MTL::Buffer *buffer) noexcept
{
    if (!buffer)
        return;
    if (!enabled_)
    {
        buffer->release();
        return;
    }

    std::size_t bytes = buffer->length();

    if (bytes > max_cached_bytes_ - cached_bytes_)
    {
        buffer->release();
        return;
    }

    try
    {
        retired_buffers_.push_back({buffer, context_.retirement_serial()});
        cached_bytes_ += bytes;
    }
    catch (...)
    {
        buffer->release();
    }
}

void metal_buffer_pool::clear() noexcept
{
    for (auto &entry : available_buffers_)
    {
        for (auto *buffer : entry.second)
        {
            buffer->release();
        }
    }

    for (auto &entry : retired_buffers_)
    {
        entry.buffer->release();
    }

    available_buffers_.clear();
    retired_buffers_.clear();
    cached_bytes_ = 0;
}

metal_buffer_pool::~metal_buffer_pool()
{
    clear();
}

void metal_buffer_pool::set_enabled(bool enabled)
{
    enabled_ = enabled;
}

std::size_t metal_buffer_pool::allocation_count() const
{
    return allocation_count_;
}

std::size_t metal_buffer_pool::reuse_count() const
{
    return reuse_count_;
}