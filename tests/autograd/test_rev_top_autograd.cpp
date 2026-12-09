#include "mini_torch/core/tensor.h"


int main()
{
    tensor x({1}, true);
    tensor y({1}, true);

    x.data_at(0) = 2.0f;
    y.data_at(0) = 3.0f;

    tensor a = x * y;
    tensor b = a * a;
    tensor c = a + b;
    tensor loss = c.sum();

    loss.backward();
}