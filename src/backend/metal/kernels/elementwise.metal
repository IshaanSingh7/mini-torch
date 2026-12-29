#include <metal_stdlib>
using namespace metal;

struct binary_params
{
    uint rank;
    uint size;
    uint a_offset;
    uint b_offset;
    uint operation;
};

struct unary_params
{
    uint rank;
    uint size;
    uint offset;
    uint operation;
    uint is_contiguous;
};

kernel void unary_elementwise(
    device const float *input [[buffer(0)]],
    device float *result [[buffer(1)]],
    constant uint *shape [[buffer(2)]],
    constant uint *strides [[buffer(3)]],
    constant unary_params &params [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= params.size)
        return;

    uint offset = params.offset;

    if (params.is_contiguous)
    {
        offset += index;
    }
    else
    {
        uint remaining = index;
        for (uint d = params.rank; d > 0; --d)
        {
            uint axis = d - 1;

            offset += (remaining % shape[axis]) * strides[axis];

            remaining /= shape[axis];
        }
    }

    float value = input[offset];

    switch (params.operation)
    {
    case 0:
        result[index] = max(0.0f, value);
        break;
    case 1:
        result[index] = value > 0.0f ? 1.0f : 0.0f;
        break;
    case 2:
        result[index] = value;
        break;
    case 3: result[index] = exp(value); break;
    case 4: result[index] = log(value); break;
    case 5:
    case 6: {
        float u = 0.7978845608f * (value + 0.044715f * value * value * value);
        float t = tanh(u);
        result[index] = params.operation == 5
            ? 0.5f * value * (1.0f + t)
            : 0.5f * (1.0f + t) + 0.5f * value * (1.0f - t*t)
                * 0.7978845608f * (1.0f + 0.134145f * value*value);
        break;
    }
    }

    // result[index] = static_cast<float>(offset);
}

kernel void binary_elementwise(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *result [[buffer(2)]],

    constant uint *shape [[buffer(3)]],
    constant uint *a_strides [[buffer(4)]],
    constant uint *b_strides [[buffer(5)]],
    constant binary_params &params [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{

    if (index >= params.size)
        return;

    uint remaining = index;
    uint a_index = params.a_offset;
    uint b_index = params.b_offset;

    for (uint d = params.rank; d > 0; --d)
    {
        uint axis = d - 1;
        uint coordinate = remaining % shape[axis];
        remaining /= shape[axis];

        a_index += coordinate * a_strides[axis];
        b_index += coordinate * b_strides[axis];
    }

    float x = a[a_index];
    float y = b[b_index];

    switch (params.operation)
    {
    case 0:
        result[index] = x + y;
        break;
    case 1:
        result[index] = x - y;
        break;
    case 2:
        result[index] = x * y;
        break;
    case 3:
        result[index] = x / y;
        break;
    }
}