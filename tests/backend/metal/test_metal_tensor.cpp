#include "mini_torch/core/tensor.h"
#include <Foundation/Foundation.hpp>
#include <cassert>
#include <iostream>

int main()
{
    auto* pool = NS::AutoreleasePool::alloc()->init();

    {
        tensor a({2, 3}, false, device::metal);

        assert(a.get_device() == device::metal);
        assert(a.size() == 6);

        for (std::size_t i = 0; i < a.size(); ++i)
        {
            assert(a.data_at(i) == 0.0f);
            a.data_at(i) = static_cast<float>(i);
        }

        assert(a.data_at(5) == 5.0f);

        tensor b({2, 3});

        assert(b.get_device() == device::cpu);

        std::cout << "Metal tensor test passed!\n";
    }

    pool->release();
}