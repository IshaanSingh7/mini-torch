#include "mini_torch/core/tensor.h"
#include <Foundation/Foundation.hpp>
#include <cassert>
#include <iostream>

int main()
{
    auto* pool = NS::AutoreleasePool::alloc()->init();

    {
        tensor a({3}, false, device::metal);
        tensor b({3}, false, device::metal);

        for (std::size_t i = 0; i < a.size(); ++i)
        {
            a.data_at(i) = i + 1;
            b.data_at(i) = i + 7;
        }

        tensor c = a + b;

        assert(c.get_device() == device::metal);
        assert(c.size() == 3);
        assert(c.data_at(0) == 8.0f);
        assert(c.data_at(1) == 10.0f);
        assert(c.data_at(2) == 12.0f);

        std::cout << "GPU tensor addition passed!\n";
    }

    pool->release();
    return 0;
}