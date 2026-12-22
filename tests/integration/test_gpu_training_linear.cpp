#include "mini_torch/core/tensor.h"
#include "mini_torch/nn/linear.h"
#include "mini_torch/optim/sgd.h"
#include "mini_torch/nn/loss.h"
#include <cassert>
#include <cmath>
#include <iostream>


int main()
{
    tensor x({5, 1}, false, device::metal);
    tensor y({5, 1}, false, device::metal);

    for (std::size_t i = 0; i < x.size(); ++i)
    {
        x.data_at(i) = static_cast<float>(i);
        y.data_at(i) = 3.0f * x.data_at(i) + 2.0f;
    }

    linear model(1, 1, device::metal);

    model.get_weights().data_at(0) = 0.0f;
    model.get_bias().data_at(0) = 0.0f;

    sgd optimizer(model.parameters(), 0.05f);

    for (std::size_t epoch = 0; epoch < 200; ++epoch)
    {
        optimizer.zero_grad();

        tensor predictions = model.forward(x);
        tensor loss = mse_loss(predictions, y);

        assert(loss.get_device() == device::metal);

        loss.backward();
        optimizer.step();

        if (epoch % 20 == 0)
        {
            std::cout << "Epoch " << epoch
                      << " | Loss: " << loss.data_at(0)
                      << '\n';
        }
    }

    float weight = model.get_weights().data_at(0);
    float bias = model.get_bias().data_at(0);

    std::cout << "Weight: " << weight << '\n';
    std::cout << "Bias: " << bias << '\n';

    assert(std::abs(weight - 3.0f) < 0.01f);
    assert(std::abs(bias - 2.0f) < 0.01f);

    std::cout << "GPU linear training: PASSED\n";
}