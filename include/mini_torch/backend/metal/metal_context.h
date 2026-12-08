
#pragma once
#include <Metal/Metal.hpp>
#include <unordered_map>
#include <string>

class metal_context
{
private:
    MTL::Device *device_ = nullptr;
    MTL::CommandQueue *queue_ = nullptr;
    std::unordered_map<std::string, MTL::ComputePipelineState *> pipelines_;

public:
    metal_context();
    ~metal_context();

    MTL::Device *device() const;
    MTL::CommandQueue *queue() const;

    metal_context(const metal_context &) = delete;
    metal_context &operator=(const metal_context &) = delete;

    void load_kernel(const std::string &path, const std::string &name);
    MTL::ComputePipelineState* get_pipeline( const std::string &name) const;

    static metal_context& instance();
    
};