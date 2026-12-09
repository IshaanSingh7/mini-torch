#include "mini_torch/autograd/nodes/div_node.h"
#include "mini_torch/core/broadcasting.h"
div_node::div_node(const tensor &x_input, const tensor &y_input)
    : x(x_input), y(y_input)

{
}

void div_node::backward(const tensor &upstream_gradient)
{
    if (x.requires_grad())
    {
        tensor x_gradient = sum_to_shape(upstream_gradient / y, x.shape());

        x.accumulate_grad(x_gradient);
    }

    if (y.requires_grad())
    {
        tensor y_gradient =
            sum_to_shape(upstream_gradient * ((x * -1.0f) / (y * y)), y.shape());

        y.accumulate_grad(y_gradient);
    }
}

std::vector<tensor> div_node::inputs() const{
    return {x,y};
};