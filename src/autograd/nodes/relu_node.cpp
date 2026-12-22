#include "mini_torch/autograd/nodes/relu_node.h"

relu_node::relu_node(const tensor &x_input)
    : x(x_input)

{
}

void relu_node::backward(const tensor &upstream_gradient)
{
    if (x.requires_grad())
    {
        tensor gradient = upstream_gradient * x.relu_mask();

        x.accumulate_grad(gradient);
    }
}
std::vector<tensor> relu_node::inputs() const
{
    return {x};
};