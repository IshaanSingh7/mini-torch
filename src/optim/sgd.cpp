#include "mini_torch/optim/sgd.h"

sgd::sgd(const std::vector<tensor *> &parameters, float lr)
    : optimizer(parameters), learning_rate(lr)
{
}

void sgd::step()
{
    for (tensor *parameter : parameters)
    {
        if (!parameter->requires_grad() || !parameter->has_grad())
        {
            continue;
        }

        parameter->axpy_(parameter->grad(), -learning_rate);
    }
}
