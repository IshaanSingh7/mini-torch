#include "mini_torch/core/matmul.h"
#include "mini_torch/core/tensor.h"
#include "mini_torch/core/broadcasting.h"
#include <stdexcept>
#include <algorithm>

matmul_metadata make_matmul_metadata(
    const tensor &a,
    const tensor &b)
{
    const auto &a_shape = a.shape();
    const auto &b_shape = b.shape();

    const auto &a_strides = a.strides();
    const auto &b_strides = b.strides();

    std::size_t a_rank = a_shape.size();
    std::size_t b_rank = b_shape.size();

    if (a_rank < 2 || b_rank < 2)
    {
        throw std::invalid_argument("Matrix multiplication requires");
    }

    if (a_shape[a_rank - 1] != b_shape[b_rank - 2])
    {
        throw std::invalid_argument("Incompatible tensor dimensions!");
    }

    matmul_metadata metadata;
    metadata.m = a_shape[a_rank - 2];
    metadata.k = a_shape[a_rank - 1];
    metadata.n = b_shape[b_rank - 1];

    metadata.a_row_stride = a_strides[a_rank - 2];
    metadata.a_col_stride = a_strides[a_rank - 1];

    metadata.b_row_stride = b_strides[b_rank - 2];
    metadata.b_col_stride = b_strides[b_rank - 1];

    std::vector<int> a_batch_shape(a_shape.begin(), a_shape.end() - 2);
    std::vector<int> b_batch_shape(b_shape.begin(), b_shape.end() - 2);

    std::vector<std::size_t> a_batch_strides(a_strides.begin(), a_strides.end() - 2);
    std::vector<std::size_t> b_batch_strides(b_strides.begin(), b_strides.end() - 2);

    metadata.batch_shape = broadcast_shape(a_batch_shape, b_batch_shape);
    metadata.a_batch_strides = broadcast_strides(a_batch_shape, a_batch_strides, metadata.batch_shape);
    metadata.b_batch_strides = broadcast_strides(b_batch_shape, b_batch_strides, metadata.batch_shape);

    metadata.batch_size = 1;

    for (int dim : metadata.batch_shape)
    {
        metadata.batch_size *= dim;
    }

    metadata.output_shape = metadata.batch_shape;
    metadata.output_shape.push_back(metadata.m);
    metadata.output_shape.push_back(metadata.n);

    return metadata;
}

void cpu_matmul(const tensor &a, const tensor &b, tensor &result, const matmul_metadata &metadata)
{
    const float *a_source = a.data();
    const float *b_source = b.data();
    float *destination = result.data();
    if (result.size()) std::fill_n(destination, result.size(), 0.0f);

    const std::size_t m = metadata.m;
    const std::size_t n = metadata.n;
    const std::size_t k = metadata.k;

    const std::size_t rank = metadata.batch_shape.size();

    for (std::size_t batch = 0; batch < metadata.batch_size; ++batch)
    {
        std::size_t a_offset = a.storage_offset();
        std::size_t b_offset = b.storage_offset();
        std::size_t remaining = batch;

        for (std::size_t d = rank; d > 0; --d)
        {
            std::size_t axis = d - 1;
            std::size_t coordinate = remaining % metadata.batch_shape[axis];
            remaining /= metadata.batch_shape[axis];

            a_offset += coordinate * metadata.a_batch_strides[axis];
            b_offset += coordinate * metadata.b_batch_strides[axis];
        }

        std::size_t result_offset = m * n * batch;
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t p = 0; p < k; ++p)
            {
                std::size_t a_index = a_offset + metadata.a_row_stride * i + metadata.a_col_stride * p;
                float a_value = a_source[a_index];

                for (std::size_t j = 0; j < n; ++j)
                {
                    std::size_t b_index = b_offset + metadata.b_row_stride * p + metadata.b_col_stride * j;

                    std::size_t result_index = result_offset + i * n + j;
                    destination[result_index] += a_value * b_source[b_index];
                }
            }
        }
    }
}