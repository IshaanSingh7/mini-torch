
#pragma once

#include "mini_torch/core/tensor.h"

class node
{
public:
    virtual ~node() = default;
    virtual std::vector<tensor> inputs() const = 0;
    virtual void backward(const tensor &upstream_gradient) = 0;
};
