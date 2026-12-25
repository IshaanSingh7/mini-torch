#include <utility>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include "mini_torch/core/tensor.h"
#include "mini_torch/core/tensor_impl.h"
#include "mini_torch/backend/metal/metal_context.h"
#include "mini_torch/backend/metal/metal_ops.h"
#include "mini_torch/core/broadcasting.h"
#include "mini_torch/autograd/grad_mode.h"
#include "mini_torch/autograd/nodes/add_node.h"
#include "mini_torch/autograd/nodes/mul_node.h"
#include "mini_torch/autograd/nodes/div_node.h"
#include "mini_torch/autograd/nodes/sub_node.h"
#include "mini_torch/autograd/nodes/relu_node.h"
#include "mini_torch/autograd/nodes/matmul_node.h"
#include "mini_torch/autograd/nodes/sum_node.h"
#include "mini_torch/autograd/nodes/mean_node.h"
#include "mini_torch/autograd/nodes/scalar_mul_node.h"
#include "mini_torch/autograd/nodes/scalar_div_node.h"

tensor::tensor()
    : impl(nullptr)
{
}

tensor::tensor(
    std::vector<int> dims,
    bool requires_grad,
    device dev, init_mode initialization)
    : impl(std::make_shared<tensor_impl>(
          std::move(dims),
          requires_grad, dev, initialization))
{
}

// for grad
tensor::tensor(std::shared_ptr<tensor_impl> impl)
    : impl(std::move(impl))
{
}

template <typename BinaryOp>
tensor broadcast_binary_op(
    const tensor &x,
    const tensor &y,
    BinaryOp op)
{
    const std::vector<int> &x_shape = x.shape();
    const std::vector<int> &y_shape = y.shape();

    std::vector<int> result_shape =
        broadcast_shape(x_shape, y_shape);

    tensor result(result_shape, false, x.get_device(), init_mode::uninitialized);

    if (x_shape == y_shape)
    {
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            result.data_at(i) =
                op(x.data_at(i), y.data_at(i));
        }

        return result;
    }

    std::size_t rank = result_shape.size();

    auto metadata = make_broadcast_metadata(x, y);

    std::vector<std::size_t> x_strides = metadata.x_strides;

    std::vector<std::size_t> y_strides = metadata.y_strides;

    std::vector<std::size_t> result_strides(metadata.shape.size());

    std::size_t stride = 1;

    for (std::size_t d = rank; d-- > 0;)
    {
        result_strides[d] = stride;
        stride *= static_cast<std::size_t>(result_shape[d]);
    }

    for (std::size_t i = 0; i < result.size(); ++i)
    {
        std::size_t remaining = i;
        std::size_t x_offset = 0;
        std::size_t y_offset = 0;

        for (std::size_t d = 0; d < rank; ++d)
        {
            std::size_t coordinate =
                remaining / result_strides[d];

            remaining %= result_strides[d];

            x_offset += coordinate * x_strides[d];
            y_offset += coordinate * y_strides[d];
        }

        result.data_at(i) =
            op(x.data_at(x_offset), y.data_at(y_offset));
    }

    return result;
}

template <typename CPUOp>
tensor tensor::unary_op(CPUOp cpu_op, unary_operation operation) const
{
    tensor result(shape(), false, get_device(), init_mode::uninitialized);

    if (get_device() == device::metal)
    {
        metal_ops::unary_op(
            metal_context::instance(),
            metal_buffer(),
            result.metal_buffer(),
            shape(),
            strides(),
            size(),
            storage_offset(),
            operation,
            is_contiguous());
    }
    else
    {
        for (std::size_t i = 0; i < size(); ++i)
        {
            result.data_at(i) = cpu_op(data_at(i));
        }
    }

    return result;
}

tensor tensor::grad() const
{
    return tensor(impl->grad_);
}

bool tensor::has_grad() const
{
    return impl->has_grad();
}

size_t tensor::total_elements() const
{
    return impl->total_elements();
}

size_t tensor::size() const
{
    return impl->size();
}

bool tensor::requires_grad() const
{
    return impl->requires_grad();
}

bool tensor::has_grad_fn() const
{
    return impl->has_grad_fn();
}

std::shared_ptr<node> tensor::grad_fn() const
{
    return impl->grad_fn();
}

float &tensor::data_at(std::size_t index)
{
    return impl->data()[impl->offset_from_flat(index)];
}

const float &tensor::data_at(std::size_t index) const
{
    return impl->data()[impl->offset_from_flat(index)];
}

const std::vector<int> &tensor::shape() const
{
    return impl->shape();
}

const std::vector<std::size_t> &tensor::strides() const
{
    return impl->strides();
}

void tensor::backward()
{
    no_grad_guard guard;
    std::unordered_set<tensor_impl *> visited;
    std::vector<tensor> order;

    build_topological_order(visited, order);

    for (auto &t : order)
    {
        if (t.impl->has_grad_fn())
        {
            t.zero_grad();
        }
    }

    tensor initial_grad(shape(), false, get_device(), init_mode::uninitialized);

    if (size() > 0)
    {
        if (get_device() == device::metal)
        {
            metal_ops::fill(
                metal_context::instance(),
                initial_grad.metal_buffer(),
                size(),
                1.0f);
        }
        else
        {
            std::fill_n(initial_grad.data(), size(), 1.0f);
        }
    }

    accumulate_grad(initial_grad);

    for (auto it = order.rbegin(); it != order.rend(); ++it)
    {
        if (it->impl->has_grad_fn())
        {
            it->impl->grad_fn()->backward(it->grad());
        }
    }
}

void tensor::set_grad(const tensor &grad)
{
    impl->set_grad(grad.impl);
}

std::vector<float> tensor::get(const std::vector<int> &index)
{
    return impl->get(index);
}

void tensor::set(const std::vector<int> &index, float value)
{
    impl->set(index, value);
}

float &tensor::at(const std::vector<int> &index)
{
    return impl->at(index);
}

const float &tensor::at(const std::vector<int> &index) const
{
    return impl->at(index);
}

tensor tensor::operator+(const tensor &other) const
{
    return binary_op<add_node>(other, [](float a, float b)
                               { return a + b; }, binary_operation::add);
}

tensor tensor::operator-(const tensor &other) const
{
    return binary_op<sub_node>(
        other,
        [](float a, float b)
        { return a - b; },
        binary_operation::sub);
}

tensor tensor::operator*(const tensor &other) const
{
    return binary_op<mul_node>(
        other,
        [](float a, float b)
        { return a * b; },
        binary_operation::mul);
}

tensor tensor::operator/(const tensor &other) const
{
    return binary_op<div_node>(
        other,
        [](float a, float b)
        { return a / b; },
        binary_operation::div);
}

tensor tensor::operator*(float scalar) const
{
    return (*this) * make_scalar(scalar, get_device());
}

tensor tensor::operator/(float scalar) const
{
    return (*this) / make_scalar(scalar, get_device());
}

std::vector<int> tensor::index_from_flat(
    std::size_t index) const
{
    return impl->index_from_flat(index);
}

tensor tensor::sum() const
{
    if (size() == 0)
        throw std::runtime_error("Cannot calculate mean of empty tensor");
    tensor result = sum_to_shape(*this, {1});

    if (grad_enabled && requires_grad())
    {
        result.impl->set_requires_grad(true);
        result.impl->set_grad_fn(
            std::make_shared<sum_node>(*this));
    }
    return result;
}

tensor tensor::mean() const
{
    if (size() == 0)
    {
        throw std::invalid_argument("Size is 0!");
    }

    return sum() / static_cast<float>(size());
}

tensor tensor::matmul(const tensor &other) const
{
    if (get_device() != other.get_device())
        throw std::invalid_argument("Tensors have mismatching devices!");

    matmul_metadata metadata = make_matmul_metadata(*this, other);

    tensor result(metadata.output_shape, false, get_device(), init_mode::uninitialized);

    if (get_device() == device::metal)
    {
        metal_ops::matmul(
            metal_context::instance(),
            metal_buffer(),
            other.metal_buffer(),
            result.metal_buffer(),
            metadata,
            storage_offset(),
            other.storage_offset());
    }
    else
    {
        cpu_matmul(*this, other, result, metadata);
    }

    bool track_grad = grad_enabled && (requires_grad() || other.requires_grad());

    if (track_grad)
    {
        result.impl->set_requires_grad(true);

        result.impl->set_grad_fn(std::make_shared<matmul_node>(*this, other));
    }

    return result;
}

tensor tensor::relu() const
{
    tensor result = unary_op(
        [](float x)
        { return std::max(0.0f, x); }, unary_operation::relu);

    if (grad_enabled && requires_grad())
    {
        result.impl->set_requires_grad(true);
        result.impl->set_grad_fn(std::make_shared<relu_node>(*this));
    }

    return result;
}

tensor tensor::relu_mask() const
{
    return unary_op(
        [](float x)
        { return x > 0.0f ? 1.0f : 0.0f; },
        unary_operation::relu_mask);
}

void tensor::accumulate_grad(const tensor &grad)
{
    impl->accumulate_grad(grad.impl);
}

void tensor::zero_grad()
{
    impl->zero_grad();
}

tensor tensor::transpose() const
{

    if (shape().size() < 2)
    {
        throw std::invalid_argument(
            "Tensor must have at least 2 dimensions!");
    }

    auto result_shape = shape();
    auto result_strides = strides();

    std::size_t rank = result_shape.size();

    std::swap(result_shape[rank - 1], result_shape[rank - 2]);
    std::swap(result_strides[rank - 1], result_strides[rank - 2]);

    tensor result;

    result.impl = std::make_shared<tensor_impl>(
        impl->storage_,
        result_shape,
        result_strides,
        impl->storage_offset_,
        false);

    return result;
}

tensor one_hot(const tensor &labels, int num_classes)
{
    tensor encoded({static_cast<int>(labels.size()), num_classes}, false, labels.get_device());

    for (std::size_t row = 0; row < labels.size(); ++row)
    {
        int label = static_cast<int>(labels.data_at(row));
        if (label < 0 || label > num_classes)
        {
            throw std::range_error("Label is <0 or >num_classes");
        }
        encoded.data_at(row * num_classes + label) = 1.0f;
    }

    return encoded;
}

tensor tensor::select_rows(
    const std::vector<std::size_t> &indices)
{
    if (shape().empty())
        throw std::invalid_argument("Cannot select rows from a scalar");

    std::size_t row_size = 1;

    for (std::size_t i = 1; i < shape().size(); ++i)
    {
        row_size *= shape()[i];
    }

    std::vector<int> output_shape = shape();
    output_shape[0] = static_cast<int>(indices.size());

    tensor result(output_shape, false, get_device(), init_mode::uninitialized);

    for (std::size_t index : indices)
    {
        if (index >= static_cast<std::size_t>(shape()[0]))
            throw std::out_of_range("Invalid row index");
    }

    if (result.size() == 0)
        return result;

    if (get_device() == device::metal && is_contiguous() && indices.size() <= 1024)
    {
        metal_ops::gather_rows(
            metal_context::instance(),
            impl->storage_->metal_buffer(),
            result.impl->storage_->metal_buffer(),
            indices,
            row_size,
            storage_offset());

        return result;
    }

    if (is_contiguous())
    {
        const float *source = data() + storage_offset();
        float *destination = result.data();

        for (std::size_t i = 0; i < indices.size(); ++i)
        {
            std::memcpy(
                destination + i * row_size,
                source + indices[i] * row_size,
                row_size * sizeof(float));
        }

        return result;
    }

    // Noncontiguous fallback
    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        for (std::size_t j = 0; j < row_size; ++j)
        {
            result.data_at(i * row_size + j) =
                data_at(indices[i] * row_size + j);
        }
    }

    return result;
}

bool tensor::is_same(const tensor &other) const
{
    return impl == other.impl;
}

device tensor::get_device() const
{
    return impl->get_device();
}

void tensor::build_topological_order(std::unordered_set<tensor_impl *> &visited, std::vector<tensor> &order) const
{
    if (visited.count(impl.get()))
    {
        return;
    }
    visited.insert(impl.get());
    if (impl->has_grad_fn())
    {

        for (auto &input : (impl->grad_fn())->inputs())
        {
            input.build_topological_order(visited, order);
        }
    }
    order.push_back(*this); // adding tensor to visited AFTER if statement allows leafs to be added as well
}

tensor tensor::metal_binary_op(const tensor &other, binary_operation operation) const
{
    auto metadata = make_broadcast_metadata(*this, other);
    tensor result(metadata.shape, false, device::metal, init_mode::uninitialized);
    auto &context = metal_context::instance();
    metal_ops::binary_op(
        context,
        impl->storage_->metal_buffer(),
        other.impl->storage_->metal_buffer(),
        result.impl->storage_->metal_buffer(),
        metadata,
        operation,
        storage_offset(),
        other.storage_offset());
    return result;
}

template <typename NodeType, typename CPUOp>
tensor tensor::binary_op(const tensor &other, CPUOp cpu_op, binary_operation operation) const
{
    if (get_device() != other.get_device())
    {
        throw std::runtime_error("Device Mismatch!");
    }

    bool track_grad = grad_enabled && (requires_grad() || other.requires_grad());

    tensor result = get_device() == device::metal
                        ? metal_binary_op(other, operation)
                        : broadcast_binary_op(*this, other, cpu_op);

    if (track_grad)
    {
        result.impl->set_requires_grad(true);
        result.impl->set_grad_fn(std::make_shared<NodeType>(*this, other));
    }

    return result;
}

MTL::Buffer *tensor::metal_buffer() const
{
    if (get_device() != device::metal)
    {
        throw std::runtime_error("Tensor is not Metal-backed!");
    }

    return impl->storage_->metal_buffer();
}

float *tensor::data()
{
    return impl->data();
}

const float *tensor::data() const
{
    return impl->data();
}

std::size_t tensor::storage_offset() const
{
    return impl->storage_offset_;
}

bool tensor::is_contiguous() const
{
    return impl->is_contiguous();
}

void tensor::axpy_(const tensor &other, float alpha)
{
    if (shape() != other.shape())
        throw std::invalid_argument("Tensor shape mismatch!");
    if (get_device() != other.get_device())
        throw std::invalid_argument("Device mismatch!");

    if (impl->storage_ == other.impl->storage_)
        throw std::invalid_argument("Overlapping storage!");

    if (get_device() == device::metal &&
        is_contiguous() &&
        other.is_contiguous())
    {
        metal_ops::axpy(
            metal_context::instance(),
            metal_buffer(),
            other.metal_buffer(),
            size(),
            alpha,
            storage_offset(),
            other.storage_offset());
        return;
    }
    for (std::size_t i = 0; i < size(); ++i)
    {
        data_at(i) += alpha * other.data_at(i);
    }
}

tensor tensor::make_scalar(float value, device dev)
{
    tensor result({1}, false, dev, init_mode::uninitialized);

    if (dev == device::metal)
    {
        auto *ptr = static_cast<float *>(result.metal_buffer()->contents());
        ptr[0] = value;
    }

    else
    {
        result.data_at(0) = value;
    }

    return result;
}