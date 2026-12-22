#include "mini_torch/core/tensor.h"
#include <cassert>
#include <iostream>

void test_relu(device dev)
{
    tensor x({2, 3}, true, dev);

    float values[] = {-3, 2, 0, 5, -1, 4};

    for (std::size_t i = 0; i < x.size(); ++i)
        x.data_at(i) = values[i];

    tensor result = x.relu();
    tensor mask = x.relu_mask();

    float expected[] = {0, 2, 0, 5, 0, 4};
    float expected_mask[] = {0, 1, 0, 1, 0, 1};

    assert(result.get_device() == dev);
    assert(mask.get_device() == dev);
    assert(result.requires_grad());

    for (std::size_t i = 0; i < x.size(); ++i)
    {
        assert(result.data_at(i) == expected[i]);
        assert(mask.data_at(i) == expected_mask[i]);
    }

    // Nonuniform upstream gradient.
    tensor loss = (result * result).sum();
    loss.backward();

    float expected_grad[] = {0, 4, 0, 10, 0, 8};

    assert(x.grad().get_device() == dev);

    for (std::size_t i = 0; i < x.size(); ++i)
        assert(x.grad().data_at(i) == expected_grad[i]);

    std::cout << "ReLU forward and backward: PASSED\n";
}

void test_noncontiguous_relu(device dev)
{
    tensor x({2, 3}, false, dev);

    float values[] = {-3, 2, 0, 5, -1, 4};

    for (std::size_t i = 0; i < x.size(); ++i)
        x.data_at(i) = values[i];

    tensor view = x.transpose();

    assert(!view.is_contiguous());

    tensor result = view.relu();
    tensor mask = view.relu_mask();

    float expected[] = {0, 5, 2, 0, 0, 4};
    float expected_mask[] = {0, 1, 1, 0, 0, 1};

    assert(result.shape() == view.shape());
    assert(result.get_device() == dev);
    assert(result.is_contiguous());

    for (std::size_t i = 0; i < result.size(); ++i)
    {
        std::cerr << "Index: " << i
                  << " Expected: " << expected[i]
                  << " Actual: " << result.data_at(i)
                  << '\n';
    }
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        assert(result.data_at(i) == expected[i]);
        assert(mask.data_at(i) == expected_mask[i]);
    }

    std::cout << "Noncontiguous ReLU: PASSED\n";
}

int main()
{
    // test_relu(device::cpu);
    // test_relu(device::metal);

    test_noncontiguous_relu(device::cpu);
    test_noncontiguous_relu(device::metal);

    std::cout << "All ReLU tests PASSED!\n";
}