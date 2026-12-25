#include <metal_stdlib>
using namespace metal;

struct axpy_params
{
    uint size;
    uint destination_offset;
    uint source_offset;
    float alpha;
};

struct fill_params
{
    uint size;
    uint offset;
    float value;
};

kernel void axpy(
    device float *destination [[buffer(0)]],
    device const float *source [[buffer(1)]],
    constant axpy_params &params [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= params.size)
        return;

    destination[params.destination_offset + index] += params.alpha * source[params.source_offset + index];
}

kernel void fill(
    device float *destination [[buffer(0)]],
    constant fill_params &params [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= params.size)
        return;

    destination[params.offset + index] = params.value;
}