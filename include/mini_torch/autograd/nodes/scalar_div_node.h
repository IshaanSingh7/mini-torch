#pragma once
#include "mini_torch/autograd/node.h"

class scalar_div_node : public node
{
public:
    scalar_div_node(const tensor &x_input, float scalar);

    void backward(const tensor &upstream_gradient) override;
    std::vector<tensor> inputs() const override;
private:
    tensor x;
    float scalar_;
};