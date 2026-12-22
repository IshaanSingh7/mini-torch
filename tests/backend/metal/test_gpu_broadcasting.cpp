#include <iostream>
#include "mini_torch/core/tensor.h"
#include <cassert>

int main()
{
    tensor a({2, 3}, false, device::metal);
    tensor b({3}, false, device::metal);

    for (std::size_t i = 0; i < 6; ++i)
    {
        a.data_at(i) = i + 1;
    }

    b.data_at(0) = 10;
    b.data_at(1) = 20;
    b.data_at(2) = 30;

    tensor add = a + b;
    tensor sub = a - b;
    tensor mul = a * b;
    tensor div = a / b;

    assert(add.get_device() == device::metal);
    assert((add.shape() == std::vector<int>{2, 3}));

    float add_expected[] = {11, 22, 33, 14, 25, 36};
    float sub_expected[] = {-9, -18, -27, -6, -15, -24};
    float mul_expected[] = {10, 40, 90, 40, 100, 180};
    float div_expected[] = {0.1, 0.1, 0.1, 0.4, 0.25, 0.2};

    for (std::size_t i = 0; i < 6; ++i)
    {
        std::cout << add.data_at(i) << " ";
        assert(std::abs(add.data_at(i) - add_expected[i]) < 1e-5f);
    }
    std::cout << "\n";
    for (std::size_t i = 0; i < 6; ++i)
    {
        std::cout << sub.data_at(i) << " ";
        assert(std::abs(sub.data_at(i) - sub_expected[i]) < 1e-5f);
    }
    std::cout << "\n";
    for (std::size_t i = 0; i < 6; ++i)
    {
        std::cout << mul.data_at(i) << " ";
        assert(std::abs(mul.data_at(i) - mul_expected[i]) < 1e-5f);
    }
    std::cout << "\n";
    for (std::size_t i = 0; i < 6; ++i)
    {
        std::cout << div.data_at(i) << " ";
        assert(std::abs(div.data_at(i) - div_expected[i]) < 1e-5f);
    }
    std::cout << "\n";
    return 0;
};