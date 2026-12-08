#include "mini_torch/core/tensor_storage.h"
#include <Foundation/Foundation.hpp>
#include <cassert>
#include <iostream>

int main()
{
    auto* pool = NS::AutoreleasePool::alloc()->init();

    {
        tensor_storage storage(3, device::metal);

        assert(storage.size() == 3);
        assert(storage.get_device() == device::metal);
        assert(storage.metal_buffer() != nullptr);

        // Verify zero initialization
        for (std::size_t i = 0; i < storage.size(); ++i)
        {
            assert(storage.data()[i] == 0.0f);
        }

        // Verify read/write access
        storage.data()[0] = 10.0f;
        storage.data()[1] = 20.0f;
        storage.data()[2] = 30.0f;

        assert(storage.data()[1] == 20.0f);

        std::cout << "Metal storage test passed!\n";
    }

    pool->release();
    return 0;
}