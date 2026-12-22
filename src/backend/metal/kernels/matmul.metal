#include <metal_stdlib>

using namespace metal;

struct matmul_params
{
    uint m;
    uint n;
    uint k;

    uint batch_rank;
    uint batch_size;

    uint a_row_stride;
    uint a_col_stride;

    uint b_row_stride;
    uint b_col_stride;

    uint a_offset;
    uint b_offset;
};

kernel void matmul(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *result [[buffer(2)]],
    constant uint *batch_shape [[buffer(3)]],
    constant uint *a_batch_strides [[buffer(4)]],
    constant uint *b_batch_strides [[buffer(5)]],
    constant matmul_params &params [[buffer(6)]],
    uint3 position [[thread_position_in_grid]])
{
    uint col = position.x;
    uint row = position.y;
    uint batch = position.z;

    if (row >= params.m || col >= params.n || batch >= params.batch_size)
    {
        return;
    }

    uint a_base = params.a_offset;
    uint b_base = params.b_offset;
    uint remaining = batch;

    // calculate the starting offset of each batch
    for (uint d = params.batch_rank; d > 0; --d)
    {

        uint axis = d - 1;
        uint coordinate = remaining % batch_shape[axis];

        remaining /= batch_shape[axis];
        a_base += coordinate * a_batch_strides[axis];
        b_base += coordinate * b_batch_strides[axis];
    }

    float sum = 0.0f;

    for (uint p = 0; p < params.k; ++p)
    {
        uint a_index = a_base + row * params.a_row_stride + p * params.a_col_stride;
        uint b_index = b_base + p * params.b_row_stride + col * params.b_col_stride;
        sum += a[a_index] * b[b_index];
    }
    uint result_index = batch * params.m * params.n + row * params.n + col;

    result[result_index] = sum;

}