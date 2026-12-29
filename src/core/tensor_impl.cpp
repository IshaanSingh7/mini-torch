#include <numeric>
#include <functional>
#include <utility>
#include <stdexcept>
#include <cstring>
#include "mini_torch/core/tensor_impl.h"
#include <iostream>
#include <algorithm>
#include "mini_torch/backend/metal/metal_ops.h"
#include "mini_torch/backend/metal/metal_context.h"
#include "mini_torch/core/unary_operation.h"

tensor_impl::tensor_impl(
    std::vector<int> dims,
    bool requires_grad,
    device dev,
    init_mode initialization)
    : shape_(std::move(dims)),
      requires_grad_(requires_grad)
{
    strides_.resize(shape_.size());

    std::size_t stride = 1;

    for (std::size_t i = shape_.size(); i-- > 0;)
    {
        if (shape_[i] < 0)
            throw std::invalid_argument("Invalid dimension");

        strides_[i] = stride;
        stride *= shape_[i];
    }

    compute_metadata();

    storage_ = std::make_shared<tensor_storage>(
        size_, dev, initialization);

    ++live_count;
}

tensor_impl::tensor_impl(
    std::shared_ptr<tensor_storage> storage,
    std::vector<int> dims,
    std::vector<std::size_t> strides,
    std::size_t storage_offset,
    bool requires_grad)
    : storage_(std::move(storage)),
      shape_(std::move(dims)),
      strides_(std::move(strides)),
      storage_offset_(storage_offset),
      requires_grad_(requires_grad)
{
    if (!storage_)
        throw std::invalid_argument("Invalid storage!");

    if (shape_.size() != strides_.size())
        throw std::invalid_argument("Shape and stride rank mismatch!");

    compute_metadata();

    ++live_count;
}

tensor_impl::~tensor_impl()
{
    --live_count;
}

const std::vector<int> &tensor_impl::shape() const
{
    return this->shape_;
}

const std::vector<std::size_t> &tensor_impl::strides() const
{
    return this->strides_;
}

float *tensor_impl::data()
{
    return storage_->data();
}

const float *tensor_impl::data() const
{
    return std::as_const(*storage_).data();
}

std::size_t tensor_impl::total_elements() const
{
    return size_;
}

std::size_t tensor_impl::size() const
{
    return size_;
}

bool tensor_impl::requires_grad() const
{
    return this->requires_grad_;
}

void tensor_impl::set_requires_grad(const bool condition)
{
    requires_grad_ = condition;
}

bool tensor_impl::has_grad() const
{
    return grad_ != nullptr;
}

std::shared_ptr<tensor_impl> tensor_impl::grad() const
{
    return grad_;
}

void tensor_impl::add_grad()
{
    if (!requires_grad_)
    {
        throw std::runtime_error(
            "Cannot create gradient for tensor with requires_grad=false");
    }
    if (grad_ == nullptr)
    {
        grad_ = std::make_shared<tensor_impl>(shape_, false);
    }
}

std::shared_ptr<node> tensor_impl::grad_fn() const
{
    return grad_fn_;
}

void tensor_impl::set_grad_fn(std::shared_ptr<node> node)
{
    grad_fn_ = std::move(node);
}

void tensor_impl::set_grad(std::shared_ptr<tensor_impl> grad)
{
    grad_ = std::move(grad);
}

void tensor_impl::zero_grad()
{
    if (!has_grad() || grad_->size() == 0)
        return;

    if (get_device() == device::metal && grad_->is_contiguous())
    {
        metal_ops::fill(
            metal_context::instance(),
            grad_->storage_->metal_buffer(),
            grad_->size(),
            0.0f,
            grad_->storage_offset_);

        return;
    }

    if (grad_->is_contiguous())
    {
        std::fill_n(
            grad_->data() + grad_->storage_offset_,
            grad_->size(),
            0.0f);

        return;
    }

    auto *destination = grad_->data();

    for (std::size_t i = 0; i < grad_->size(); ++i)
    {
        destination[grad_->offset_from_flat(i)] = 0.0f;
    }
}

std::vector<int> tensor_impl::index_from_flat(
    std::size_t flat_index) const
{
    std::vector<int> index(shape_.size());

    for (std::size_t i = shape_.size(); i-- > 0;)
    {
        index[i] = static_cast<int>(
            flat_index % shape_[i]);

        flat_index /= shape_[i];
    }

    return index;
}

void tensor_impl::accumulate_grad(const std::shared_ptr<tensor_impl> &grad)
{

    if (!grad)
        throw std::invalid_argument("Invalid Gradient!");
    if (grad->get_device() != get_device())
        throw std::runtime_error("Tensor and gradient tensor device mismatch!");
    if (grad->shape() != shape())
        throw std::invalid_argument("Tensor and gradient tensor shape mismatch!");

    if (grad_ == nullptr)
    {
        grad_ = std::make_shared<tensor_impl>(shape(), false, get_device(), init_mode::uninitialized);

        if (size() == 0)
            return;
        if (get_device() == device::metal && grad->is_contiguous())
        {
            metal_ops::copy(
                metal_context::instance(),
                grad_->storage_->metal_buffer(),
                grad->storage_->metal_buffer(),
                size(),
                grad_->storage_offset_,
                grad->storage_offset_);
            return;
        }

        if (get_device() == device::metal)
        {
            metal_ops::unary_op(
                metal_context::instance(),
                grad->storage_->metal_buffer(),
                grad_->storage_->metal_buffer(),
                grad->shape(),
                grad->strides(),
                grad->size(),
                grad->storage_offset_,
                unary_operation::copy,
                false);

            return;
        }

        float *destination = grad_->data();
        const float *source = grad->data();

        if (grad->is_contiguous())
        {
            std::memcpy(
                destination,
                source + grad->storage_offset_,
                size() * sizeof(float));
        }
        else
        {
            for (std::size_t i = 0; i < size(); ++i)
            {
                destination[i] = source[grad->offset_from_flat(i)];
            }
        }
        return;
    }

    if (get_device() == device::metal &&
        grad_->is_contiguous() &&
        grad->is_contiguous() &&
        grad_->storage_ != grad->storage_)
    {
        metal_ops::axpy(metal_context::instance(),
                        grad_->storage_->metal_buffer(),
                        grad->storage_->metal_buffer(),
                        size(),
                        1.0f,
                        grad_->storage_offset_,
                        grad->storage_offset_);
        return;
    }

    if (get_device() == device::metal && grad_->is_contiguous() && !grad->is_contiguous())
    {
        // Materialize the incoming view on the GPU before accumulation.
        auto copy = std::make_shared<tensor_impl>(shape(), false, get_device(), init_mode::uninitialized);
        metal_ops::unary_op(metal_context::instance(), grad->storage_->metal_buffer(),
            copy->storage_->metal_buffer(), grad->shape(), grad->strides(), grad->size(),
            grad->storage_offset_, unary_operation::copy, false);
        metal_ops::axpy(metal_context::instance(), grad_->storage_->metal_buffer(),
            copy->storage_->metal_buffer(), size(), 1.0f, grad_->storage_offset_, 0);
        return;
    }

    auto *destination = grad_->data();
    const auto *source = grad->data();

    for (std::size_t i = 0; i < size(); ++i)
    {
        destination[grad_->offset_from_flat(i)] += source[grad->offset_from_flat(i)];
    }
}

bool tensor_impl::has_grad_fn() const
{
    return grad_fn_ != nullptr;
}

std::size_t tensor_impl::compute_offset(const std::vector<int> &index) const
{
    if (index.size() > shape_.size())
    {
        throw std::out_of_range("tensor index out of bounds");
    }

    std::size_t offset = storage_offset_;

    for (std::size_t i = 0; i < index.size(); ++i)
    {
        if (index[i] < 0 || index[i] >= shape_[i])
        {
            throw std::out_of_range("tensor index out of bounds");
        }

        offset += index[i] * strides_[i];
    }

    return offset;
}

std::vector<float> tensor_impl::get(
    const std::vector<int> &index)
{
    // validate the given coordinates.
    compute_offset(index);

    std::size_t flat_index = 0;
    std::size_t slice_size = 1;

    for (std::size_t i = 0; i < index.size(); ++i)
    {
        flat_index *= shape_[i];
        flat_index += index[i];
    }

    for (std::size_t i = index.size(); i < shape_.size(); ++i)
    {
        slice_size *= shape_[i];
    }

    flat_index *= slice_size;

    std::vector<float> result(slice_size);
    const float *source = data();

    if (is_contiguous())
    {
        std::size_t start = storage_offset_ + flat_index;

        return std::vector<float>(
            source + start,
            source + start + slice_size);
    }

    for (std::size_t i = 0; i < slice_size; ++i)
    {
        result[i] = source[offset_from_flat(flat_index + i)];
    }

    return result;
}

void tensor_impl::set(const std::vector<int> &index, float value)
{
    if (index.size() != shape_.size())
    {
        throw std::out_of_range("at() requires a full index");
    }

    data()[compute_offset(index)] = value;
}

float &tensor_impl::at(const std::vector<int> &index)
{
    if (index.size() != shape_.size())
    {
        throw std::out_of_range("at() requires a full index");
    }

    return data()[compute_offset(index)];
}

const float &tensor_impl::at(const std::vector<int> &index) const
{
    if (index.size() != shape_.size())
    {
        throw std::out_of_range("at() requires a full index");
    }

    return data()[compute_offset(index)];
}

std::atomic<std::size_t> tensor_impl::live_count{0};

device tensor_impl::get_device() const
{
    return storage_->get_device();
}

std::size_t tensor_impl::offset_from_flat(std::size_t index) const
{
    if (index >= size_)
        throw std::out_of_range("Flat index is out of bounds");

    if (is_contiguous_)
        return storage_offset_ + index;

    std::size_t offset = storage_offset_;

    for (std::size_t i = shape_.size(); i-- > 0;)
    {
        std::size_t coordinate = index % shape_[i];
        index /= shape_[i];

        offset += coordinate * strides_[i];
    }

    return offset;
}

bool tensor_impl::is_contiguous() const
{
    return is_contiguous_;
}

void tensor_impl::compute_metadata()
{
    size_ = shape_.empty() ? 0 : 1;

    for (int dim : shape_)
    {
        if (dim < 0)
            throw std::invalid_argument("Invalid dimension");

        size_ *= static_cast<std::size_t>(dim);
    }

    is_contiguous_ = true;

    if (size_ == 0)
        return;

    std::size_t expected_stride = 1;

    for (std::size_t i = shape_.size(); i-- > 0;)
    {
        if (shape_[i] == 1)
            continue;

        if (strides_[i] != expected_stride)
        {
            is_contiguous_ = false;
            return;
        }

        expected_stride *= shape_[i];
    }
}