#include "mini_torch/core/tensor.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include <string>

void assert_close(float actual, float expected)
{
    const float tolerance = 1e-4f + 1e-5f * std::abs(expected);
    if (!(std::abs(actual - expected) <= tolerance))
    {
        std::cerr << "Expected " << expected
                  << ", got " << actual << '\n';
        assert(false);
    }
}

void test_matmul(
    const std::string& name,
    const std::vector<int>& a_shape,
    const std::vector<int>& b_shape,
    const std::vector<int>& expected_shape)
{
    tensor a_cpu(a_shape, false, device::cpu);
    tensor b_cpu(b_shape, false, device::cpu);
    tensor a_gpu(a_shape, false, device::metal);
    tensor b_gpu(b_shape, false, device::metal);

    for (std::size_t i = 0; i < a_cpu.size(); ++i)
    {
        float value = static_cast<float>(static_cast<int>(i % 17) - 8) / 4.0f;
        a_cpu.data_at(i) = value;
        a_gpu.data_at(i) = value;
    }

    for (std::size_t i = 0; i < b_cpu.size(); ++i)
    {
        float value = static_cast<float>(static_cast<int>(i % 13) - 6) / 3.0f;
        b_cpu.data_at(i) = value;
        b_gpu.data_at(i) = value;
    }

    tensor cpu_result = a_cpu.matmul(b_cpu);
    tensor gpu_result = a_gpu.matmul(b_gpu);

    assert(cpu_result.shape() == expected_shape);
    assert(gpu_result.shape() == expected_shape);
    assert(gpu_result.get_device() == device::metal);
    assert(cpu_result.size() == gpu_result.size());

    for (std::size_t i = 0; i < cpu_result.size(); ++i)
    {
        assert_close(gpu_result.data_at(i), cpu_result.data_at(i));
    }

    std::cout << name << ": PASSED\n";
}

void test_known_result()
{
    tensor a({2, 3}, false, device::metal);
    tensor b({3, 2}, false, device::metal);

    for (std::size_t i = 0; i < 6; ++i)
    {
        a.data_at(i) = static_cast<float>(i + 1);
        b.data_at(i) = static_cast<float>(i + 7);
    }

    tensor result = a.matmul(b);
    const std::vector<int> expected_shape{2, 2};
    const float expected[] = {58, 64, 139, 154};

    assert(result.shape() == expected_shape);
    assert(result.get_device() == device::metal);
    for (std::size_t i = 0; i < 4; ++i)
        assert_close(result.data_at(i), expected[i]);

    std::cout << "Known numerical result: PASSED\n";
}

int main()
{
    test_known_result();
    test_matmul("Standard 2D", {2, 3}, {3, 4}, {2, 4});
    test_matmul("Batched", {2, 3, 4}, {2, 4, 5}, {2, 3, 5});
    test_matmul("Broadcasted batches", {2, 1, 3, 4}, {1, 5, 4, 6}, {2, 5, 3, 6});
    test_matmul("Different ranks (A lower)", {3, 4}, {5, 4, 6}, {5, 3, 6});
    test_matmul("Different ranks (B lower)", {5, 3, 4}, {4, 6}, {5, 3, 6});
    test_matmul("Multiple threadgroups", {33, 19}, {19, 35}, {33, 35});

    std::cout << "\nAll GPU matmul tests PASSED!\n";
    return 0;
}
