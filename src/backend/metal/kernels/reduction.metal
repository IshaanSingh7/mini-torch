#include <metal_stdlib>

using namespace metal;

struct reduction_params
{
    uint rank;
    uint output_size;
    uint reduction_size;
    uint input_offset;
};

kernel void reduce_sum(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant uint *output_shape [[buffer(2)]],
    constant uint *output_strides [[buffer(3)]],
    constant uint *reduction_shape [[buffer(4)]],
    constant uint *reduction_strides [[buffer(5)]],
    constant reduction_params &params [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= params.output_size)
    {
        return;
    }

    uint remaining = index;
    uint base_offset = params.input_offset;
    for (uint d = params.rank; d > 0; --d)
    {
        uint axis = d - 1;
        uint coordinate = remaining % output_shape[axis];
        remaining /= output_shape[axis];
        base_offset += coordinate * output_strides[axis];
    }

    float sum = 0.0f;
    for (uint i = 0; i < params.reduction_size; ++i)
    {
        uint remaining = i;
        uint offset = base_offset;

        for (uint d = params.rank; d > 0; --d)
        {
            uint axis = d - 1;
            uint coordinate = remaining % reduction_shape[axis];
            remaining /= reduction_shape[axis];
            offset += coordinate * reduction_strides[axis];
        }
        sum += input[offset];
    }
    output[index] = sum;
}