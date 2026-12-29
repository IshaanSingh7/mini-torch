#include <metal_stdlib>
using namespace metal;

struct transformer_params {
    uint rows, cols, aux, flags;
    float a, b, c, d, e, f;
};

inline float group_sum(float v, threadgroup float* scratch, uint tid) {
    scratch[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid+s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float out = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
inline float group_max(float v, threadgroup float* scratch, uint tid) {
    scratch[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s; s >>= 1) {
        if (tid < s) scratch[tid] = max(scratch[tid], scratch[tid+s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float out = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
inline bool is_visible(uint row, uint col, constant transformer_params& p) {
    if (!(p.flags & 2u)) return true;
    uint query = row % p.cols;
    return col <= query && (p.aux == 0 || query-col < p.aux);
}

kernel void row_softmax(device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]], constant transformer_params& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[128];
    uint base = row*p.cols;
    float m = -INFINITY;
    for (uint j=tid; j<p.cols; j+=128)
        if (is_visible(row,j,p)) m=max(m,x[base+j]);
    m=group_max(m,scratch,tid);
    float s=0;
    for (uint j=tid; j<p.cols; j+=128)
        if (is_visible(row,j,p)) s+=exp(x[base+j]-m);
    s=group_sum(s,scratch,tid);
    for (uint j=tid; j<p.cols; j+=128)
        y[base+j]=is_visible(row,j,p) ?
            ((p.flags&1u) ? x[base+j]-m-log(s) : exp(x[base+j]-m)/s) : 0;
}
kernel void row_softmax_backward(device const float* y [[buffer(0)]],
    device const float* g [[buffer(1)]], device float* dx [[buffer(2)]],
    constant transformer_params& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[128];
    uint base=row*p.cols;
    float s=0;
    for(uint j=tid;j<p.cols;j+=128)
        if(is_visible(row,j,p)) s+=(p.flags&1u)?g[base+j]:g[base+j]*y[base+j];
    s=group_sum(s,scratch,tid);
    for(uint j=tid;j<p.cols;j+=128)
        dx[base+j]=is_visible(row,j,p)?
            ((p.flags&1u)?g[base+j]-exp(y[base+j])*s:y[base+j]*(g[base+j]-s)):0;
}
kernel void row_norm(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
    constant transformer_params& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[128];
    uint base=row*p.cols;
    float s=0;
    for(uint j=tid;j<p.cols;j+=128) s+=x[base+j];
    float mean=group_sum(s,scratch,tid)/float(p.cols);
    s=0;
    for(uint j=tid;j<p.cols;j+=128) { float v=x[base+j]-mean; s+=v*v; }
    float inv=rsqrt(group_sum(s,scratch,tid)/float(p.cols)+p.a);
    for(uint j=tid;j<p.cols;j+=128) y[base+j]=(x[base+j]-mean)*inv;
}
kernel void row_norm_backward(device const float* x [[buffer(0)]], device const float* g [[buffer(1)]],
    device float* dx [[buffer(2)]], constant transformer_params& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[128];
    uint base=row*p.cols;
    float s=0;
    for(uint j=tid;j<p.cols;j+=128) s+=x[base+j];
    float mean=group_sum(s,scratch,tid)/float(p.cols);
    s=0;
    for(uint j=tid;j<p.cols;j+=128) { float v=x[base+j]-mean; s+=v*v; }
    float inv=rsqrt(group_sum(s,scratch,tid)/float(p.cols)+p.a);
    float a=0,b=0;
    for(uint j=tid;j<p.cols;j+=128) { a+=g[base+j]; b+=g[base+j]*(x[base+j]-mean)*inv; }
    a=group_sum(a,scratch,tid)/float(p.cols);
    b=group_sum(b,scratch,tid)/float(p.cols);
    for(uint j=tid;j<p.cols;j+=128) dx[base+j]=inv*(g[base+j]-a-(x[base+j]-mean)*inv*b);
}

inline bool valid_id(float v, uint vocab) { return isfinite(v) && v>=0 && v<float(vocab) && floor(v)==v; }
kernel void token_embedding(device const float* w [[buffer(0)]],device const float* ids [[buffer(1)]],
    device float* out [[buffer(2)]],constant transformer_params& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.rows*p.cols) return;
    float v=ids[i/p.cols];
    out[i]=valid_id(v,p.aux)?w[uint(v)*p.cols+i%p.cols]:as_type<float>(0x7fc00000u);
}
// Atomic CAS on the float's bit representation, so repeated IDs add rather than race.
kernel void token_embedding_backward(device const float* ids [[buffer(0)]],device const float* g [[buffer(1)]],
    device atomic_uint* dx [[buffer(2)]],constant transformer_params& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.rows*p.cols) return;
    float v=ids[i/p.cols];
    if(!valid_id(v,p.aux)) return;
    device atomic_uint* dest=dx+uint(v)*p.cols+i%p.cols;
    uint old=atomic_load_explicit(dest,memory_order_relaxed);
    while(!atomic_compare_exchange_weak_explicit(dest,&old,as_type<uint>(as_type<float>(old)+g[i]),
        memory_order_relaxed,memory_order_relaxed)) {}
}

kernel void token_loss(device const float* logits [[buffer(0)]],device const float* ids [[buffer(1)]],
    device float* out [[buffer(2)]],constant transformer_params& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[128];
    uint base=row*p.cols;
    float m=-INFINITY;
    for(uint j=tid;j<p.cols;j+=128) m=max(m,logits[base+j]);
    m=group_max(m,scratch,tid);
    float s=0;
    for(uint j=tid;j<p.cols;j+=128) s+=exp(logits[base+j]-m);
    s=group_sum(s,scratch,tid);
    if(tid==0) { float id=ids[row]; out[row]=valid_id(id,p.cols)?(m-logits[base+uint(id)])+log(s):as_type<float>(0x7fc00000u); }
}
kernel void token_loss_backward(device const float* logits [[buffer(0)]],device const float* ids [[buffer(1)]],
    device const float* g [[buffer(2)]],device float* dx [[buffer(3)]],constant transformer_params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[128];
    uint base=row*p.cols;
    float m=-INFINITY;
    for(uint j=tid;j<p.cols;j+=128) m=max(m,logits[base+j]);
    m=group_max(m,scratch,tid);
    float s=0;
    for(uint j=tid;j<p.cols;j+=128) s+=exp(logits[base+j]-m);
    s=group_sum(s,scratch,tid);
    float id=ids[row];
    for(uint j=tid;j<p.cols;j+=128)
        dx[base+j]=valid_id(id,p.cols)?(exp(logits[base+j]-m)/s-float(j==uint(id)))*g[0]/float(p.rows):as_type<float>(0x7fc00000u);
}
kernel void adamw_update(device float* w [[buffer(0)]],device const float* g [[buffer(1)]],
    device float* m [[buffer(2)]],device float* v [[buffer(3)]],
    constant transformer_params& p [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.rows) return;
    float grad=g[i];
    m[i]=p.b*m[i]+(1-p.b)*grad;
    v[i]=p.c*v[i]+(1-p.c)*grad*grad;
    w[i]=w[i]*(1-p.a*p.d)-p.a*(m[i]/p.e)/(sqrt(v[i]/p.f)+1e-8f);
}
