
#include "mini_torch/autograd/nodes/mean_node.h"

mean_node::mean_node(const tensor &x_input)
    : x(x_input)

{
}

void mean_node::backward(const tensor &upstream_gradient)
{
    if(!x.requires_grad())
        return;
    
    tensor zeros(x.shape(), false, x.get_device());

    tensor gradient = zeros + (upstream_gradient / static_cast<float>(x.size()));

    x.accumulate_grad(gradient);
}

std::vector<tensor> mean_node::inputs() const{
    return {x};
};