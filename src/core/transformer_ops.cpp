#include "mini_torch/core/tensor.h"
#include "mini_torch/core/tensor_impl.h"
#include "mini_torch/core/broadcasting.h"
#include "mini_torch/autograd/node.h"
#include "mini_torch/autograd/grad_mode.h"
#include "mini_torch/backend/metal/metal_ops.h"
#include "mini_torch/backend/metal/transformer_ops.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <numeric>

namespace {
// A small reusable node; the captures hold inputs or detached saved tensors,
// never the output's own grad_fn (which would create a shared_ptr cycle).
class operation_node : public node {
    std::vector<tensor> operands;
    std::function<void(const tensor&)> fn;
public:
    operation_node(std::vector<tensor> inputs, std::function<void(const tensor&)> backward)
        : operands(std::move(inputs)), fn(std::move(backward)) {}
    std::vector<tensor> inputs() const override { return operands; }
    void backward(const tensor& gradient) override { fn(gradient); }
};
using metal_ops::transformer_params;
std::uint32_t u32(std::size_t n) {
    if(n > std::numeric_limits<std::uint32_t>::max()) throw std::overflow_error("Transformer index overflow");
    return static_cast<std::uint32_t>(n);
}
tensor output(const std::vector<int>& shape, device dev) {
    return tensor(shape, false, dev, init_mode::uninitialized);
}
transformer_params rows_of(const tensor& x) {
    if(x.shape().empty() || x.shape().back() <= 0 || !x.size())
        throw std::invalid_argument("Expected nonempty last axis");
    u32(x.size());
    return {u32(x.size()/x.shape().back()), u32(x.shape().back())};
}
const float* ptr(const tensor& x) { return x.data()+x.storage_offset(); }
float* ptr(tensor& x) { return x.data()+x.storage_offset(); }
float gelu_value(float x, bool derivative) {
    float t=std::tanh(0.7978845608f*(x+0.044715f*x*x*x));
    return derivative ? 0.5f*(1+t)+0.5f*x*(1-t*t)*0.7978845608f*(1+0.134145f*x*x)
                      : 0.5f*x*(1+t);
}
tensor map(const tensor& x, unary_operation op) {
    tensor y=output(x.shape(),x.get_device());
    if(!x.size()) return y;
    if(x.get_device()==device::metal) {
        metal_ops::unary_op(metal_context::instance(),x.metal_buffer(),y.metal_buffer(),
            x.shape(),x.strides(),x.size(),x.storage_offset(),op,x.is_contiguous());
    } else {
        float* dest=ptr(y);
        for(std::size_t i=0;i<x.size();++i) {
            float v=x.data_at(i);
            switch(op) {
                case unary_operation::copy: dest[i]=v; break;
                case unary_operation::exp: dest[i]=std::exp(v); break;
                case unary_operation::log: dest[i]=std::log(v); break;
                case unary_operation::gelu: dest[i]=gelu_value(v,false); break;
                case unary_operation::gelu_grad: dest[i]=gelu_value(v,true); break;
                default: throw std::logic_error("Unsupported map operation");
            }
        }
    }
    return y;
}
bool visible(std::size_t row,std::size_t col,const transformer_params& p) {
    if(!(p.flags&2)) return true;
    auto query=row%p.cols;
    return col<=query && (!p.aux || query-col<p.aux);
}
tensor softmax_raw(const tensor& x, transformer_params p) {
    tensor a=x.contiguous(), y=output(x.shape(),x.get_device());
    if(x.get_device()==device::metal) {
        metal_ops::transformer_dispatch("row_softmax",{&a,&y},p,p.rows,true);
    } else {
        const float* src=ptr(a); float* dst=ptr(y);
        for(std::size_t r=0;r<p.rows;++r) {
            std::size_t base=r*p.cols;
            float m=-std::numeric_limits<float>::infinity();
            for(std::size_t j=0;j<p.cols;++j) if(visible(r,j,p)) m=std::max(m,src[base+j]);
            float s=0;
            for(std::size_t j=0;j<p.cols;++j) if(visible(r,j,p)) s+=std::exp(src[base+j]-m);
            for(std::size_t j=0;j<p.cols;++j) dst[base+j]=visible(r,j,p)
                ? ((p.flags&1)?src[base+j]-m-std::log(s):std::exp(src[base+j]-m)/s) : 0;
        }
    }
    return y;
}
tensor softmax_backward(const tensor& y,const tensor& gradient,transformer_params p) {
    tensor g=gradient.contiguous(), dx=output(y.shape(),y.get_device());
    if(y.get_device()==device::metal) {
        metal_ops::transformer_dispatch("row_softmax_backward",{&y,&g,&dx},p,p.rows,true);
    } else {
        const float* prob=ptr(y), *up=ptr(g); float* dest=ptr(dx);
        for(std::size_t r=0;r<p.rows;++r) {
            std::size_t base=r*p.cols; float s=0;
            for(std::size_t j=0;j<p.cols;++j) if(visible(r,j,p))
                s+=up[base+j]*((p.flags&1)?1:prob[base+j]);
            for(std::size_t j=0;j<p.cols;++j) dest[base+j]=visible(r,j,p)
                ? ((p.flags&1)?up[base+j]-std::exp(prob[base+j])*s:prob[base+j]*(up[base+j]-s)) : 0;
        }
    }
    return dx;
}
tensor norm_raw(const tensor& x,const tensor* gradient,transformer_params p) {
    tensor a=x.contiguous(), y=output(x.shape(),x.get_device());
    tensor g;
    if(gradient) g=gradient->contiguous();
    if(x.get_device()==device::metal) {
        if(gradient) metal_ops::transformer_dispatch("row_norm_backward",{&a,&g,&y},p,p.rows,true);
        else metal_ops::transformer_dispatch("row_norm",{&a,&y},p,p.rows,true);
    } else {
        const float* src=ptr(a), *up=gradient?ptr(g):nullptr; float* dst=ptr(y);
        for(std::size_t r=0;r<p.rows;++r) {
            auto base=r*p.cols;
            float mean=0,var=0;
            for(std::size_t j=0;j<p.cols;++j) mean+=src[base+j];
            mean/=p.cols;
            for(std::size_t j=0;j<p.cols;++j) {float z=src[base+j]-mean;var+=z*z;}
            float inv=1/std::sqrt(var/p.cols+p.a);
            float ag=0,bg=0;
            if(up) {
                for(std::size_t j=0;j<p.cols;++j) {ag+=up[base+j];bg+=up[base+j]*(src[base+j]-mean)*inv;}
                ag/=p.cols; bg/=p.cols;
            }
            for(std::size_t j=0;j<p.cols;++j) {
                float z=(src[base+j]-mean)*inv;
                dst[base+j]=up?inv*(up[base+j]-ag-z*bg):z;
            }
        }
    }
    return y;
}
int checked_id(float v,std::size_t vocab) {
    if(!std::isfinite(v)||v<0||v>=vocab||std::floor(v)!=v)
        throw std::out_of_range("Invalid token ID");
    return static_cast<int>(v);
}
}

void tensor::attach_gradient(std::vector<tensor> inputs,std::function<void(const tensor&)> backward) {
    if(grad_enabled && std::any_of(inputs.begin(),inputs.end(),[](const tensor& t){return t.requires_grad();})) {
        impl->set_requires_grad(true);
        impl->set_grad_fn(std::make_shared<operation_node>(std::move(inputs),std::move(backward)));
    }
}
tensor tensor::detach() const {
    return tensor(std::make_shared<tensor_impl>(impl->storage_,shape(),strides(),storage_offset(),false));
}
tensor tensor::contiguous() const {
    if(is_contiguous()) return *this;
    tensor y=map(*this,unary_operation::copy);
    y.attach_gradient({*this},[x=*this](const tensor& g) mutable {x.accumulate_grad(g);});
    return y;
}
tensor tensor::reshape(const std::vector<int>& requested) const {
    if(requested.empty()) throw std::invalid_argument("Use {1} for scalar shape");
    auto dims=requested;
    std::size_t product=1; int inferred=-1;
    for(std::size_t i=0;i<dims.size();++i) {
        if(dims[i]==-1) {if(inferred!=-1) throw std::invalid_argument("Multiple inferred dims");inferred=static_cast<int>(i);}
        else {
            if(dims[i]<0) throw std::invalid_argument("Negative reshape dimension");
            if(dims[i] && product>std::numeric_limits<std::size_t>::max()/dims[i]) throw std::overflow_error("reshape");
            product*=dims[i];
        }
    }
    if(inferred>=0) {
        if(!product||size()%product||size()/product>static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Invalid inferred shape");
        dims[inferred]=static_cast<int>(size()/product); product=size();
    }
    if(product!=size()) throw std::invalid_argument("Reshape changes element count");
    auto base=contiguous();
    std::vector<std::size_t> strides(dims.size()); std::size_t stride=1;
    for(std::size_t i=dims.size();i-->0;) {strides[i]=stride;stride*=dims[i];}
    tensor y(std::make_shared<tensor_impl>(base.impl->storage_,dims,strides,base.storage_offset(),false));
    y.attach_gradient({base},[base](const tensor& g) mutable {base.accumulate_grad(g.reshape(base.shape()));});
    return y;
}
tensor tensor::permute(const std::vector<int>& axes) const {
    if(axes.size()!=shape().size()) throw std::invalid_argument("Wrong permutation rank");
    std::vector<int> dims(axes.size()),inverse(axes.size(),-1);
    std::vector<std::size_t> st(axes.size());
    for(std::size_t i=0;i<axes.size();++i) {
        int a=axes[i];
        if(a<0||a>=static_cast<int>(axes.size())||inverse[a]!=-1) throw std::invalid_argument("Invalid permutation");
        dims[i]=shape()[a];st[i]=strides()[a];inverse[a]=static_cast<int>(i);
    }
    tensor y(std::make_shared<tensor_impl>(impl->storage_,dims,st,storage_offset(),false));
    y.attach_gradient({*this},[x=*this,inverse](const tensor& g) mutable {x.accumulate_grad(g.permute(inverse).contiguous());});
    return y;
}
tensor tensor::exp() const {
    auto y=map(*this,unary_operation::exp); auto saved=y.detach();
    y.attach_gradient({*this},[x=*this,saved](const tensor& g) mutable {x.accumulate_grad(g*saved);});
    return y;
}
tensor tensor::log() const {
    auto y=map(*this,unary_operation::log);
    y.attach_gradient({*this},[x=*this](const tensor& g) mutable {x.accumulate_grad(g/x);});
    return y;
}
tensor tensor::gelu() const {
    auto y=map(*this,unary_operation::gelu);
    y.attach_gradient({*this},[x=*this](const tensor& g) mutable {x.accumulate_grad(g*map(x,unary_operation::gelu_grad));});
    return y;
}
tensor tensor::softmax() const {
    auto p=rows_of(*this); auto y=softmax_raw(detach(),p);auto saved=y.detach();
    y.attach_gradient({*this},[x=*this,saved,p](const tensor& g) mutable {x.accumulate_grad(softmax_backward(saved,g,p));});
    return y;
}
tensor tensor::log_softmax() const {
    auto p=rows_of(*this);p.flags=1;auto y=softmax_raw(detach(),p);auto saved=y.detach();
    y.attach_gradient({*this},[x=*this,saved,p](const tensor& g) mutable {x.accumulate_grad(softmax_backward(saved,g,p));});
    return y;
}
tensor tensor::causal_softmax(int window) const {
    auto p=rows_of(*this);
    if(shape().size()<2||shape()[shape().size()-2]!=shape().back()||window<0)
        throw std::invalid_argument("Causal softmax requires [..., T, T] and nonnegative window");
    p.flags=2;p.aux=static_cast<std::uint32_t>(window);
    auto y=softmax_raw(detach(),p);auto saved=y.detach();
    y.attach_gradient({*this},[x=*this,saved,p](const tensor& g) mutable {x.accumulate_grad(softmax_backward(saved,g,p));});
    return y;
}
tensor tensor::normalized(float epsilon) const {
    if(!std::isfinite(epsilon)||epsilon<=0) throw std::invalid_argument("Invalid normalization epsilon");
    auto p=rows_of(*this);p.a=epsilon;auto y=norm_raw(detach(),nullptr,p);
    y.attach_gradient({*this},[x=*this,p](const tensor& g) mutable {x.accumulate_grad(norm_raw(x,&g,p));});
    return y;
}
tensor tensor::embedding(const tensor& ids) const {
    if(shape().size()!=2||shape()[0]<=0||shape()[1]<=0||ids.get_device()!=get_device()||ids.requires_grad()||!ids.size())
        throw std::invalid_argument("Expected weight [V,D] and nonempty constant token IDs on same device");
    auto w=detach().contiguous(), tokens=ids.detach().contiguous();
    auto dims=ids.shape();dims.push_back(shape()[1]);auto y=output(dims,get_device());
    transformer_params p{u32(ids.size()),u32(shape()[1]),u32(shape()[0])};
    u32(y.size());u32(size());
    if(get_device()==device::metal)
        metal_ops::transformer_dispatch("token_embedding",{&w,&tokens,&y},p,y.size());
    else {
        const float* src=ptr(w); const float* in=ptr(tokens);auto dst=ptr(y);
        for(std::size_t i=0;i<p.rows;++i) std::copy_n(src+checked_id(in[i],p.aux)*std::size_t(p.cols),p.cols,dst+i*p.cols);
    }
    y.attach_gradient({*this},[x=*this,tokens,p](const tensor& gradient) mutable {
        tensor g=gradient.contiguous();tensor dx(x.shape(),false,x.get_device(),
            x.get_device()==device::metal ? init_mode::uninitialized : init_mode::zeros);
        if(x.get_device()==device::metal) {
            metal_ops::fill(metal_context::instance(),dx.metal_buffer(),dx.size(),0.0f);
            metal_ops::transformer_dispatch("token_embedding_backward",{&tokens,&g,&dx},p,g.size());
        } else {
            const auto* in=ptr(tokens);const auto* up=ptr(g);auto* dst=ptr(dx);
            for(std::size_t i=0;i<p.rows;++i) {
                auto base=checked_id(in[i],p.aux)*std::size_t(p.cols);
                for(std::size_t j=0;j<p.cols;++j) dst[base+j]+=up[i*p.cols+j];
            }
        }
        x.accumulate_grad(dx);
    });
    return y;
}
tensor tensor::cross_entropy(const tensor& targets) const {
    auto p=rows_of(*this);
    auto expected=shape();expected.pop_back();if(expected.empty()) expected={1};
    if(targets.shape()!=expected||targets.get_device()!=get_device()||targets.requires_grad())
        throw std::invalid_argument("Cross-entropy expects class IDs matching logits' leading dimensions");
    auto logits=detach().contiguous(), ids=targets.detach().contiguous();
    tensor losses=output({static_cast<int>(p.rows)},get_device());
    if(get_device()==device::metal)
        metal_ops::transformer_dispatch("token_loss",{&logits,&ids,&losses},p,p.rows,true);
    else {
        const auto* l=ptr(logits); const auto* t=ptr(ids); auto* out=ptr(losses);
        for(std::size_t r=0;r<p.rows;++r) {
            auto base=r*p.cols;auto id=checked_id(t[r],p.cols);
            float m=*std::max_element(l+base,l+base+p.cols),s=0;
            for(std::size_t j=0;j<p.cols;++j) s+=std::exp(l[base+j]-m);
            out[r]=(m-l[base+id])+std::log(s);
        }
    }
    auto y=losses.mean();
    y.attach_gradient({*this},[x=*this,logits,ids,p](const tensor& gradient) mutable {
        auto g=gradient.contiguous();auto dx=output(x.shape(),x.get_device());
        if(x.get_device()==device::metal)
            metal_ops::transformer_dispatch("token_loss_backward",{&logits,&ids,&g,&dx},p,p.rows,true);
        else {
            const auto* l=ptr(logits);const auto* t=ptr(ids);auto* out=ptr(dx);
            float scale=g.data_at(0)/p.rows;
            for(std::size_t r=0;r<p.rows;++r) {
                auto base=r*p.cols;auto id=checked_id(t[r],p.cols);
                float m=*std::max_element(l+base,l+base+p.cols),s=0;
                for(std::size_t j=0;j<p.cols;++j) s+=std::exp(l[base+j]-m);
                for(std::size_t j=0;j<p.cols;++j) out[base+j]=scale*(std::exp(l[base+j]-m)/s-(j==static_cast<std::size_t>(id)?1:0));
            }
        }
        x.accumulate_grad(dx);
    });
    return y;
}
tensor tensor::sum(int axis,bool keepdim) const {
    int rank=static_cast<int>(shape().size());
    if(axis<0) axis+=rank;
    if(axis<0||axis>=rank||!size()) throw std::invalid_argument("Invalid sum axis or empty input");
    auto dims=shape();dims[axis]=1;
    auto y=sum_to_shape(detach(),dims);
    if(!keepdim) {auto reduced=dims;reduced.erase(reduced.begin()+axis);if(reduced.empty()) reduced={1};y=y.reshape(reduced);}
    y.attach_gradient({*this},[x=*this,dims](const tensor& g) mutable {
        tensor zeros(x.shape(),false,x.get_device());
        x.accumulate_grad(zeros+g.reshape(dims));
    });
    return y;
}
tensor tensor::mean(int axis,bool keepdim) const {
    int rank=static_cast<int>(shape().size());
    if(axis<0) axis+=rank;
    if(axis<0||axis>=rank||shape()[axis]==0) throw std::invalid_argument("Invalid mean axis");
    return sum(axis,keepdim)/static_cast<float>(shape()[axis]);
}
