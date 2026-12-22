#include "mini_torch/core/tensor.h"
#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    tensor x({2, 3}, true, device::metal);
    tensor y({3}, true, device::metal);

    for (std::size_t i = 0; i < x.size(); ++i)
        x.data_at(i) = i + 1;

    y.data_at(0) = 10;
    y.data_at(1) = 20;
    y.data_at(2) = 30;

    tensor a = x * y;
    tensor b = a + x;
    tensor loss = b.sum();

    loss.backward();

    assert(x.grad().get_device() == device::metal);
    assert(y.grad().get_device() == device::metal);

    float expected_x[] = {11, 21, 31, 11, 21, 31};
    float expected_y[] = {5, 7, 9};

    for (std::size_t i = 0; i < x.size(); ++i)
    {
        std::cout << "x_grad[" << i << "]: "
                  << x.grad().data_at(i) << '\n';

        assert(std::abs(x.grad().data_at(i) - expected_x[i]) < 1e-5f);
    }

    for (std::size_t i = 0; i < y.size(); ++i)
    {
        std::cout << "y_grad[" << i << "]: "
                  << y.grad().data_at(i) << '\n';

        assert(std::abs(y.grad().data_at(i) - expected_y[i]) < 1e-5f);
    }

    std::cout << "Loss: " << loss.data_at(0) << '\n';

    assert(std::abs(loss.data_at(0) - 481.0f) < 1e-5f);

    std::cout << "GPU autograd: PASSED\n";
}