#pragma once

#include <vector>
#include <cstddef>

class tensor;

struct matmul_metadata
{
    std::size_t m;
    std::size_t n;
    std::size_t k;

    std::vector<int> output_shape;
    std::vector<int> batch_shape;

    std::vector<std::size_t> a_batch_strides;
    std::vector<std::size_t> b_batch_strides;

    std::size_t a_row_stride;
    std::size_t b_row_stride;

    std::size_t a_col_stride;
    std::size_t b_col_stride;

    std::size_t batch_size = 1;
};

matmul_metadata make_matmul_metadata(const tensor& a, const tensor& b);

void cpu_matmul(const tensor& a, const tensor& b, tensor& result, const matmul_metadata& metadata);