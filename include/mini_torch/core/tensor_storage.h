#pragma once

#include <vector>
#include <cstddef>
#include <Metal/Metal.hpp>
#include "mini_torch/core/device.h"
#include "mini_torch/core/init_mode.h"

class tensor_storage
{
private:
    device device_;
    std::size_t size_;

    std::vector<float> cpu_data_;
    MTL::Buffer* metal_buffer_ = nullptr;

public:
    explicit tensor_storage(std::size_t size, device dev = device::cpu, init_mode initialization = init_mode::zeros);
    ~tensor_storage();

    float *data();
    const float *data() const;
    std::size_t size() const;
    device get_device() const;

    MTL::Buffer* metal_buffer() const;

    tensor_storage(const tensor_storage&) = delete;
    tensor_storage& operator=(const tensor_storage&) = delete;
};