
#pragma once
#include <Metal/Metal.hpp>

class metal_context
{
private:
    MTL::Device* device_ = nullptr;
    MTL::CommandQueue* queue_ = nullptr;

public:
    metal_context();
    ~metal_context();

    MTL::Device* device() const;
    MTL::CommandQueue* queue() const;

    metal_context(const metal_context&) = delete;
    metal_context& operator=(const metal_context&) = delete;
};