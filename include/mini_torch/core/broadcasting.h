#pragma once

#include <vector>
#include "mini_torch/core/tensor.h"

std::vector<int> broadcast_shape(
    const std::vector<int> &x_shape,
    const std::vector<int> &y_shape);

std::vector<std::size_t> broadcast_strides(const std::vector<int> &input_shape,
                                           const std::vector<std::size_t> &input_strides,
                                           const std::vector<int> &output_shape);

tensor sum_to_shape(
    const tensor &input,
    const std::vector<int> &target_shape);


struct broadcast_metadata{
    std::vector<int> shape;
    std::vector<std::size_t> x_strides;
    std::vector<std::size_t> y_strides;
    std::size_t size;
};

struct reduction_metadata{
    std::vector<int> output_shape;
    std::vector<std::size_t> output_strides;

    std::vector<int> reduction_shape;
    std::vector<int> reduction_strides;

    std::size_t output_size = 1;
    std::size_t reduction_size = 1;

};

broadcast_metadata make_broadcast_metadata(const tensor& x, const tensor& y);

reduction_metadata make_reduction_metadata(const tensor& input, const std::vector<int>& target_shape);

