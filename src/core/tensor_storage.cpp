#include "mini_torch/core/tensor_storage.h"
#include "mini_torch/backend/metal/metal_context.h"
#include <algorithm>
#include <stdexcept>

tensor_storage::tensor_storage(std::size_t size, device dev, init_mode initialization)
    : device_(dev), size_(size)
{
    if (size_ == 0)
        return;

    if (device_ == device::metal)
    {
        // create buffers on shared context instance
        auto &context = metal_context::instance();
        metal_buffer_ = context.buffer_pool().acquire(size_ * sizeof(float));

        if (!metal_buffer_)
        {
            throw std::runtime_error("Metal buffer allocation failed");
        }

        if (initialization == init_mode::zeros)
        {
            float *ptr = static_cast<float *>(metal_buffer_->contents());
            std::fill_n(ptr, size_, 0.0f);
        }
    }
    else if (device_ == device::cpu)
    {
        cpu_data_.resize(size_, 0.0f);
    }
}

const float *tensor_storage::data() const
{
    if (device_ == device::metal)
    {
        metal_context::instance().synchronize();
        return metal_buffer_ ? static_cast<float *>(metal_buffer_->contents()) : nullptr;
    }
    return cpu_data_.data();
}

float *tensor_storage::data()
{
    if (device_ == device::metal)
    {
        metal_context::instance().synchronize();
        return metal_buffer_ ? static_cast<float *>(metal_buffer_->contents()) : nullptr;
    }

    return static_cast<float *>(cpu_data_.data());
}

std::size_t tensor_storage::size() const
{
    return size_;
}

MTL::Buffer *tensor_storage::metal_buffer() const
{
    return metal_buffer_;
}

device tensor_storage::get_device() const
{
    return device_;
}

tensor_storage::~tensor_storage()
{
    if (metal_buffer_)
    {
        metal_context::instance().buffer_pool().retire(metal_buffer_);
    }
}