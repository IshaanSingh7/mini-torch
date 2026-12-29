#pragma once

#include <Metal/Metal.hpp>
#include <unordered_map>
#include <deque>
#include <vector>
#include <cstddef>
#include <cstdint>

class metal_context;

class metal_buffer_pool
{
private:
    struct retired_buffer
    {
        MTL::Buffer *buffer;
        std::uint64_t serial;
    };

    metal_context &context_;

    std::unordered_map<std::size_t, std::vector<MTL::Buffer *>> available_buffers_;
    std::deque<retired_buffer> retired_buffers_;

    std::size_t cached_bytes_ = 0;
    static constexpr std::size_t max_cached_bytes_ = 64 * 1024 * 1024;

    void reclaim_completed();

    bool enabled_ = true;
    std::size_t allocation_count_ = 0;
    std::size_t reuse_count_ = 0;

public:
    explicit metal_buffer_pool(metal_context &context);
    ~metal_buffer_pool();

    MTL::Buffer *acquire(std::size_t bytes);

    void retire(MTL::Buffer *buffer) noexcept;

    metal_buffer_pool(const metal_buffer_pool &) = delete;
    metal_buffer_pool &operator=(const metal_buffer_pool &) = delete;

    void clear() noexcept;

    void set_enabled(bool enabled);
    std::size_t allocation_count() const;
    std::size_t reuse_count() const;
};