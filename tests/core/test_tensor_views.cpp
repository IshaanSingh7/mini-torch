#include "mini_torch/core/tensor.h"
#include <cassert>
#include <iostream>

void test_transpose(device dev)
{
    tensor x({2, 3}, false, dev);

    for (std::size_t i = 0; i < x.size(); ++i)
        x.data_at(i) = static_cast<float>(i + 1);

    tensor y = x.transpose();

    assert(y.shape() == std::vector<int>({3, 2}));
    assert(y.strides() == std::vector<std::size_t>({1, 3}));
    assert(y.get_device() == dev);

    // Verify shared physical storage.
    assert(x.data() == y.data());

    // Verify logical indexing.
    float expected[] = {1, 4, 2, 5, 3, 6};

    for (std::size_t i = 0; i < y.size(); ++i)
        assert(y.data_at(i) == expected[i]);

    // Verify that modifying the view modifies the original.
    y.data_at(1) = 100.0f;
    assert(x.data_at(3) == 100.0f);

    // Verify double transpose.
    tensor z = y.transpose();

    assert(z.shape() == x.shape());
    assert(z.strides() == x.strides());
    assert(z.data() == x.data());

    std::cout << "Transpose view: PASSED\n";
}

void test_transposed_matmul(device dev)
{
    tensor x({2, 3}, false, dev);

    for (std::size_t i = 0; i < x.size(); ++i)
        x.data_at(i) = static_cast<float>(i + 1);

    tensor result = x.matmul(x.transpose());

    assert(result.shape() == std::vector<int>({2, 2}));
    assert(result.get_device() == dev);

    float expected[] = {14, 32, 32, 77};

    for (std::size_t i = 0; i < result.size(); ++i)
        assert(result.data_at(i) == expected[i]);

    std::cout << "Noncontiguous matmul: PASSED\n";
}

int main()
{
    test_transpose(device::cpu);
    test_transpose(device::metal);

    test_transposed_matmul(device::cpu);
    test_transposed_matmul(device::metal);

    std::cout << "All tensor view tests PASSED!\n";
}