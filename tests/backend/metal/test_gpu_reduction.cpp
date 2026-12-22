#include "mini_torch/core/tensor.h"
#include "mini_torch/core/broadcasting.h"
#include <cassert>
#include <cmath>
#include <iostream>

void assert_tensor_values(
    const tensor& t,
    const std::vector<float>& expected)
{
    assert(t.size() == expected.size());

    for (std::size_t i = 0; i < t.size(); ++i)
    {
        if (std::abs(t.data_at(i) - expected[i]) >= 1e-5f)
        {
            std::cerr << "Index: " << i
                      << ", Expected: " << expected[i]
                      << ", Actual: " << t.data_at(i)
                      << '\n';
        }

        assert(std::abs(t.data_at(i) - expected[i]) < 1e-5f);
    }
}

void test_gpu_reduction()
{
    tensor a({2, 3}, false, device::metal);

    for (std::size_t i = 0; i < a.size(); ++i)
    {
        a.data_at(i) = i + 1;
    }

    // Reduce across rows.
    tensor r1 = sum_to_shape(a, {3});
    assert(r1.get_device() == device::metal);
    assert((r1.shape() == std::vector<int>{3}));
    assert_tensor_values(r1, {5, 7, 9});

    // Reduce across columns.
    tensor r2 = sum_to_shape(a, {2, 1});
    assert(r2.get_device() == device::metal);
    assert((r2.shape() == std::vector<int>{2, 1}));
    assert_tensor_values(r2, {6, 15});

    // Reduce while preserving rank.
    tensor r3 = sum_to_shape(a, {1, 3});
    assert((r3.shape() == std::vector<int>{1, 3}));
    assert_tensor_values(r3, {5, 7, 9});

    // Reduce all dimensions.
    tensor r4 = sum_to_shape(a, {1});
    assert_tensor_values(r4, {21});

    // No reduction necessary.
    tensor r5 = sum_to_shape(a, {2, 3});
    assert_tensor_values(r5, {1, 2, 3, 4, 5, 6});

    std::cout << "GPU 2D reductions: PASSED\n";
}

void test_gpu_multidimensional_reduction()
{
    tensor a({2, 3, 4}, false, device::metal);

    for (std::size_t i = 0; i < a.size(); ++i)
    {
        a.data_at(i) = i + 1;
    }

    // Reduce the first and last dimensions.
    tensor result = sum_to_shape(a, {3, 1});

    assert(result.get_device() == device::metal);
    assert((result.shape() == std::vector<int>{3, 1}));
    assert_tensor_values(result, {68, 100, 132});

    std::cout << "GPU multidimensional reduction: PASSED\n";
}

void test_gpu_sum()
{
    tensor a({2, 3, 4}, false, device::metal);

    for (std::size_t i = 0; i < a.size(); ++i)
    {
        a.data_at(i) = i + 1;
    }

    tensor result = a.sum();

    assert(result.get_device() == device::metal);
    assert(result.size() == 1);
    assert_tensor_values(result, {300});

    std::cout << "GPU tensor::sum(): PASSED\n";
}

void test_gpu_sum_autograd_tracking()
{
    tensor a({2, 3}, true, device::metal);

    for (std::size_t i = 0; i < a.size(); ++i)
    {
        a.data_at(i) = i + 1;
    }

    tensor result = a.sum();

    assert(result.get_device() == device::metal);
    assert(result.requires_grad());
    assert(result.has_grad_fn());
    assert_tensor_values(result, {21});

    std::cout << "GPU sum autograd tracking: PASSED\n";
}

int main()
{
    test_gpu_reduction();
    test_gpu_multidimensional_reduction();
    test_gpu_sum();
    test_gpu_sum_autograd_tracking();

    std::cout << "\nAll GPU reduction tests passed!\n";

    return 0;
}