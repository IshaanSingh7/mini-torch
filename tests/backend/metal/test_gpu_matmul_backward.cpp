#include "mini_torch/core/tensor.h"
#include <cassert>
#include <cmath>
#include <iostream>

void test_matmul_backward(
    const std::vector<int>& x_shape,
    const std::vector<int>& y_shape)
{
    tensor x_cpu(x_shape, true, device::cpu);
    tensor y_cpu(y_shape, true, device::cpu);

    tensor x_gpu(x_shape, true, device::metal);
    tensor y_gpu(y_shape, true, device::metal);

    // Initialize identical inputs.
    for (std::size_t i = 0; i < x_cpu.size(); ++i)
    {
        float value = static_cast<float>(i + 1) * 0.1f;
        x_cpu.data_at(i) = value;
        x_gpu.data_at(i) = value;
    }

    for (std::size_t i = 0; i < y_cpu.size(); ++i)
    {
        float value = static_cast<float>(i + 1) * 0.2f;
        y_cpu.data_at(i) = value;
        y_gpu.data_at(i) = value;
    }

    tensor cpu_loss = x_cpu.matmul(y_cpu).sum();
    tensor gpu_loss = x_gpu.matmul(y_gpu).sum();

    cpu_loss.backward();
    gpu_loss.backward();

    assert(x_gpu.grad().get_device() == device::metal);
    assert(y_gpu.grad().get_device() == device::metal);

    assert(x_gpu.grad().shape() == x_shape);
    assert(y_gpu.grad().shape() == y_shape);

    for (std::size_t i = 0; i < x_cpu.size(); ++i)
    {
        assert(std::abs(
            x_cpu.grad().data_at(i) -
            x_gpu.grad().data_at(i)) < 1e-4f);
    }

    for (std::size_t i = 0; i < y_cpu.size(); ++i)
    {
        assert(std::abs(
            y_cpu.grad().data_at(i) -
            y_gpu.grad().data_at(i)) < 1e-4f);
    }

    std::cout << "Matmul backward: PASSED\n";
}

int main()
{
    test_matmul_backward({2, 3}, {3, 4});

    test_matmul_backward({2, 3, 4}, {2, 4, 5});

    test_matmul_backward({2, 1, 3, 4}, {1, 5, 4, 6});

    test_matmul_backward({3, 4}, {5, 4, 6});

    test_matmul_backward({5, 3, 4}, {4, 6});

    std::cout << "All GPU matmul backward tests PASSED!\n";
}