#include "mini_torch/autograd/nodes/sum_node.h"

sum_node::sum_node(const tensor &x_input)
    : x(x_input)

{
}

void sum_node::backward(const tensor &upstream_gradient)
{
    if(!x.requires_grad()){
        return;
    }

    tensor zeros(x.shape(), false, x.get_device());

    tensor gradient = zeros + upstream_gradient;

    x.accumulate_grad(gradient);
}

std::vector<tensor> sum_node::inputs() const{
    return {x};
};