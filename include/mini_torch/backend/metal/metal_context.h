
#pragma once
#include <Metal/Metal.hpp>
#include <unordered_map>
#include <string>
#include <deque>
#include <cstddef>
#include <cstdint>
#include "mini_torch/backend/metal/metal_buffer_pool.h"

class metal_context
{
private:
    MTL::Device *device_ = nullptr;
    MTL::CommandQueue *queue_ = nullptr;
    std::unordered_map<std::string, MTL::ComputePipelineState *> pipelines_;
    MTL::CommandBuffer *pending_buffer_ = nullptr;
    std::deque<MTL::CommandBuffer *> in_flight_;

    std::size_t pending_operations_ = 0;
    static constexpr std::size_t max_pending_operations_ = 32;
    static constexpr std::size_t max_in_flight_ = 4;
    void wait_for_oldest();
    void reap_completed();

    std::uint64_t submitted_serial_ = 0;
    std::uint64_t completed_serial_ = 0;
    metal_buffer_pool buffer_pool_;

public:
    metal_context();
    ~metal_context();

    MTL::Device *device() const;
    MTL::CommandQueue *queue() const;

    metal_context(const metal_context &) = delete;
    metal_context &operator=(const metal_context &) = delete;

    void load_kernel(const std::string &path, const std::string &name);
    MTL::ComputePipelineState *get_pipeline(const std::string &name) const;

    static metal_context &instance();


    MTL::CommandBuffer* get_command_buffer();
    void finish_operation();
    void submit();
    void synchronize();

    std::uint64_t retirement_serial() const;
    std::uint64_t completed_serial();
    metal_buffer_pool &buffer_pool();
};