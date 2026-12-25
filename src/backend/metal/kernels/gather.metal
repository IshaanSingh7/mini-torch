#include <metal_stdlib>

using namespace metal;

    struct gather_params
{
    uint size;
    uint row_size;
    uint input_offset;
};

kernel void gather_rows(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant uint *indices [[buffer(2)]],
    constant gather_params &params [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= params.size)
        return;

    uint row = index / params.row_size;
    uint col = index % params.row_size;

    uint source_row = indices[row];

    output[index] = input[params.input_offset + source_row * params.row_size + col];
}