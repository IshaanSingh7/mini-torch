#include <Foundation/Foundation.hpp>
#include <iostream>
#include <stdexcept>
#include <algorithm>

#include "mini_torch/backend/metal/metal_context.h"
#include "mini_torch/backend/metal/metal_buffer_pool.h"
#include "mini_torch/core/tensor_storage.h"

void check(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void test_buffer_reuse()
{
    auto &context = metal_context::instance();
    context.synchronize();

    metal_buffer_pool pool(context);

    auto *first = pool.acquire(1024);

    pool.retire(first);

    auto *second = pool.acquire(1024);

    check(first == second,
          "Completed buffer was not reused");

    pool.retire(second);

    std::cout << "Buffer reuse: PASSED\n";
}

void test_different_sizes()
{
    auto &context = metal_context::instance();
    context.synchronize();

    metal_buffer_pool pool(context);

    auto *small = pool.acquire(1024);

    pool.retire(small);

    auto *large = pool.acquire(2048);

    check(small != large,
          "Buffer of incorrect size was reused");

    check(large->length() >= 2048,
          "Allocated buffer is too small");

    auto *reused = pool.acquire(1024);

    check(reused == small,
          "Correct size buffer was not reused");

    pool.retire(large);
    pool.retire(reused);

    std::cout << "Different buffer sizes: PASSED\n";
}

void test_zero_size()
{
    auto &context = metal_context::instance();

    metal_buffer_pool pool(context);

    auto *buffer = pool.acquire(0);

    check(buffer == nullptr,
          "Zero-sized allocation should return nullptr");

    pool.retire(nullptr);

    std::cout << "Zero-sized allocation: PASSED\n";
}

void test_asynchronous_reuse()
{
    auto &context = metal_context::instance();
    context.synchronize();

    metal_buffer_pool pool(context);

    constexpr std::size_t count = 256;
    constexpr std::size_t bytes = count * sizeof(float);

    auto *source = pool.acquire(bytes);
    auto *destination = pool.acquire(bytes);

    auto *source_data =
        static_cast<float *>(source->contents());

    for (std::size_t i = 0; i < count; ++i)
    {
        source_data[i] = static_cast<float>(i + 1);
    }

    // Record a GPU copy without submitting it yet.
    auto *command_buffer = context.get_command_buffer();
    auto *encoder = command_buffer->blitCommandEncoder();

    encoder->copyFromBuffer(
        source,
        0,
        destination,
        0,
        bytes);

    encoder->endEncoding();

    // The CPU no longer needs source, but the GPU still does.
    pool.retire(source);

    auto *replacement = pool.acquire(bytes);

    check(replacement != source,
          "Buffer recycled before GPU completion!");

    auto *replacement_data =
        static_cast<float *>(replacement->contents());

    std::fill_n(replacement_data, count, -999.0f);

    // Submit and finish the previously recorded copy.
    context.finish_operation();
    context.synchronize();

    // Verify the GPU received the original data.
    const auto *destination_data =
        static_cast<const float *>(destination->contents());

    for (std::size_t i = 0; i < count; ++i)
    {
        check(
            destination_data[i] == static_cast<float>(i + 1),
            "GPU data corrupted during asynchronous reuse");
    }

    // The original source is now safe to recycle.
    auto *reused = pool.acquire(bytes);

    check(reused == source,
          "Buffer was not reclaimed after GPU completion");

    pool.retire(destination);
    pool.retire(replacement);
    pool.retire(reused);

    std::cout << "Asynchronous buffer reuse: PASSED\n";
}

void test_storage_zero_initialization()
{
    auto &context = metal_context::instance();
    context.synchronize();

    constexpr std::size_t count = 128;

    MTL::Buffer *original_buffer = nullptr;

    {
        tensor_storage storage(
            count,
            device::metal,
            init_mode::uninitialized);

        original_buffer = storage.metal_buffer();

        std::fill_n(storage.data(), count, 42.0f);
    }

    // The previous storage has returned its buffer to the pool.

    {
        tensor_storage storage(
            count,
            device::metal,
            init_mode::zeros);

        check(
            storage.metal_buffer() == original_buffer,
            "Tensor storage did not reuse its buffer");

        const float *data = storage.data();

        for (std::size_t i = 0; i < count; ++i)
        {
            check(data[i] == 0.0f,
                  "Recycled storage was not zero-initialized");
        }
    }

    std::cout << "Storage zero initialization: PASSED\n";
}

int main()
{
    auto *autorelease_pool =
        NS::AutoreleasePool::alloc()->init();

    try
    {
        test_buffer_reuse();
        test_different_sizes();
        test_zero_size();
        test_asynchronous_reuse();
        test_storage_zero_initialization();

        metal_context::instance().synchronize();

        std::cout
            << "\nAll Metal buffer pool tests PASSED!\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << "TEST FAILED: "
                  << error.what() << '\n';

        autorelease_pool->release();
        return 1;
    }

    autorelease_pool->release();

    return 0;
}