
#pragma once
#include <Metal/Metal.hpp>
#include <unordered_map>
#include <string>
#include <deque>
#include <cstddef>

class metal_context
{
private:
    MTL::Device *device_ = nullptr;
    MTL::CommandQueue *queue_ = nullptr;
    std::unordered_map<std::string, MTL::ComputePipelineState *> pipelines_;
    MTL::CommandBuffer *pending_buffer_ = nullptr;
    std::deque<MTL::CommandBuffer *> in_flight_;

    std::size_t pending_operations_ = 0;
    static constexpr std::size_t max_pending_operations_ = 0;
    static constexpr std::size_t max_in_flight_ = 4;
    void wait_for_oldest();
    void reap_completed();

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
};