#include "mini_torch/autograd/nodes/matmul_node.h"
#include <chrono>
#include <iostream>

matmul_node::matmul_node(const tensor &x_input, const tensor &y_input)
    : x(x_input), y(y_input)
{
}

void matmul_node::backward(const tensor &upstream_gradient)
{

    if (x.requires_grad())
    {

        tensor x_gradient = sum_to_shape(upstream_gradient.matmul(y.transpose()), x.shape());
        x.accumulate_grad(x_gradient);
    }

    if (y.requires_grad())
    {
        tensor y_gradient = sum_to_shape(x.transpose().matmul(upstream_gradient), y.shape());

        y.accumulate_grad(y_gradient);
    }
}

std::vector<tensor> matmul_node::inputs() const{
    return {x,y};
};