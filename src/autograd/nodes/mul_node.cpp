#include "mini_torch/autograd/nodes/mul_node.h"
#include "mini_torch/core/broadcasting.h"

mul_node::mul_node(const tensor &x_input, const tensor &y_input)
    : x(x_input), y(y_input)
{
}

void mul_node::backward(const tensor &upstream_gradient)
{

    if (x.is_same(y) && x.requires_grad())
    {
        tensor gradient =
            sum_to_shape((upstream_gradient * x) * 2.0f, x.shape());

        x.accumulate_grad(gradient);

        return;
    }

    if (x.requires_grad())
    {
        tensor x_gradient = sum_to_shape(upstream_gradient * y, x.shape());
        x.accumulate_grad(x_gradient);
    }
    if (y.requires_grad())
    {
        tensor y_gradient = sum_to_shape(upstream_gradient * x, y.shape());

        y.accumulate_grad(y_gradient);
    }
}

std::vector<tensor> mul_node::inputs() const{
    return {x,y};
};