#include "mini_torch/core/broadcasting.h"
#include "mini_torch/core/tensor.h"
#include "mini_torch/backend/metal/metal_ops.h"
#include <stdexcept>
#include <chrono>
#include <iostream>

broadcast_metadata make_broadcast_metadata(const tensor &x, const tensor &y)
{
    broadcast_metadata metadata;
    metadata.shape = broadcast_shape(x.shape(), y.shape());
    metadata.x_strides = broadcast_strides(x.shape(), x.strides(), metadata.shape);
    metadata.y_strides = broadcast_strides(y.shape(), y.strides(), metadata.shape);
    std::size_t size = 1;

    for (std::size_t i = 0; i < metadata.shape.size(); ++i)
    {
        size *= metadata.shape[i];
    }
    metadata.size = size;
    return metadata;
}

reduction_metadata make_reduction_metadata(const tensor &input, const std::vector<int> &target_shape)
{
    const auto &shape = input.shape();
    const auto &strides = input.strides();
    std::size_t rank = shape.size();

    if (target_shape.size() > rank)
    {
        throw std::invalid_argument("Invalid reduction rank!");
    }

    std::size_t rank_difference = rank - target_shape.size();

    reduction_metadata metadata;

    metadata.output_shape.resize(rank, 1);
    metadata.output_strides.resize(rank, 0);

    metadata.reduction_shape.resize(rank, 1);
    metadata.reduction_strides.resize(rank, 0);

    for (std::size_t d = 0; d < rank; ++d)
    {
        int target_dim = d < rank_difference ? 1 : target_shape[d - rank_difference];
        if (target_dim != 1 && target_dim != shape[d])
        {
            throw std::invalid_argument("Incompatible target dimensions!");
        }

        if (target_dim == shape[d])
        {
            // preserve this dimension
            metadata.output_shape[d] = shape[d];
            metadata.output_strides[d] = strides[d];
        }
        else
        {
            // reduce the dimension
            metadata.reduction_shape[d] = shape[d];
            metadata.reduction_strides[d] = strides[d];
        }

        metadata.output_size *= metadata.output_shape[d];
        metadata.reduction_size *= metadata.reduction_shape[d];
    }

    return metadata;
}

std::vector<int> broadcast_shape(
    const std::vector<int> &x_shape,
    const std::vector<int> &y_shape)
{
    std::size_t rank =
        std::max(x_shape.size(), y_shape.size());

    std::vector<int> result_shape(rank);

    for (std::size_t i = 0; i < rank; ++i)
    {
        int x_dim = 1;
        int y_dim = 1;

        if (i >= rank - x_shape.size())
        {
            x_dim = x_shape[i - (rank - x_shape.size())];
        }

        if (i >= rank - y_shape.size())
        {
            y_dim = y_shape[i - (rank - y_shape.size())];
        }

        if (x_dim != y_dim && x_dim != 1 && y_dim != 1)
        {
            throw std::invalid_argument(
                "Tensor shapes are not broadcastable");
        }

        result_shape[i] =
            x_dim == 1 ? y_dim : x_dim;
    }

    return result_shape;
}

std::vector<std::size_t> broadcast_strides(const std::vector<int> &input_shape,
                                           const std::vector<std::size_t> &input_strides,
                                           const std::vector<int> &output_shape)
{
    std::size_t rank = output_shape.size();
    if (input_shape.size() > rank)
    {
        throw std::runtime_error("Invalid input rank!");
    }

    if (input_shape.size() != input_strides.size())
    {
        throw std::runtime_error("Invalid input strides!");
    }

    std::vector<std::size_t> strides(rank, 0);

    std::size_t rank_difference = rank - input_shape.size();

    for (std::size_t i = 0; i < input_shape.size(); ++i)
    {
        std::size_t d = rank_difference + i;

        if (input_shape[i] != output_shape[d] && input_shape[i] != 1)
        {
            throw std::invalid_argument(
                "Incompatible broadcast dimensions");
        }

        if (input_shape[i] != 1)
        {
            strides[d] = input_strides[i];
        }
    }
    return strides;
}

tensor sum_to_shape(
    const tensor &input,
    const std::vector<int> &target_shape)
{
    if (input.shape() == target_shape)
    {
        return input;
    }

    auto metadata = make_reduction_metadata(input, target_shape);
    tensor result(target_shape, false, input.get_device(), init_mode::uninitialized);

    if (input.get_device() == device::metal)
    {
        metal_ops::reduce_sum(
            metal_context::instance(),
            input.metal_buffer(),
            result.metal_buffer(),
            metadata,
            input.storage_offset());
        return result;
    }

    std::size_t rank = metadata.output_shape.size();

    for (std::size_t i = 0; i < metadata.output_size; ++i)
    {
        std::size_t remaining = i;
        std::size_t base_offset = input.storage_offset();

        // find the starting input position.
        for (std::size_t d = rank; d-- > 0;)
        {
            std::size_t coordinate =
                remaining % metadata.output_shape[d];

            remaining /= metadata.output_shape[d];

            base_offset +=
                coordinate * metadata.output_strides[d];
        }

        float sum = 0.0f;

        // iterate through the reduced dimensions
        for (std::size_t j = 0; j < metadata.reduction_size; ++j)
        {
            std::size_t remaining = j;
            std::size_t offset = base_offset;

            for (std::size_t d = rank; d-- > 0;)
            {
                std::size_t coordinate =
                    remaining % metadata.reduction_shape[d];

                remaining /= metadata.reduction_shape[d];

                offset +=
                    coordinate * metadata.reduction_strides[d];
            }

            sum += input.data()[offset];
        }

        result.data_at(i) = sum;
    }

    return result;
}