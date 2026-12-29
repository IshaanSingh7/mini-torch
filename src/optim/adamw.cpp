#include "mini_torch/optim/adamw.h"
#include "mini_torch/backend/metal/transformer_ops.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
adamw::adamw(const std::vector<tensor*>& params,float learning_rate,float b1,float b2,float decay)
    :optimizer(params),lr(learning_rate),beta1(b1),beta2(b2),weight_decay(decay) {
    set_learning_rate(lr);
    if(!(b1>=0&&b1<1&&b2>=0&&b2<1&&decay>=0&&std::isfinite(decay)))
        throw std::invalid_argument("Invalid AdamW coefficients");
    std::unordered_set<tensor*> seen;
    for(auto* p:params) {
        if(!p||!p->is_contiguous()||!seen.insert(p).second)
            throw std::invalid_argument("AdamW needs distinct contiguous parameters");
        first.emplace_back(p->shape(),false,p->get_device());
        second.emplace_back(p->shape(),false,p->get_device());
        steps.push_back(0);
    }
}
void adamw::set_learning_rate(float value) {
    if(!std::isfinite(value)||value<0) throw std::invalid_argument("Invalid learning rate");
    lr=value;
}
void adamw::step() {
    for(std::size_t i=0;i<parameters.size();++i) {
        auto& w=*parameters[i];
        if(!w.requires_grad()||!w.has_grad()||!w.size()) continue;
        auto g=w.grad().contiguous();auto& m=first[i];auto& v=second[i];
        ++steps[i];
        float bc1=1-std::pow(double(beta1),double(steps[i])),bc2=1-std::pow(double(beta2),double(steps[i]));
        if(w.get_device()==device::metal) {
            if(w.size()>std::numeric_limits<std::uint32_t>::max()) throw std::overflow_error("AdamW size");
            metal_ops::transformer_params p{static_cast<std::uint32_t>(w.size()),0,0,0,lr,beta1,beta2,weight_decay,bc1,bc2};
            metal_ops::transformer_dispatch("adamw_update",{&w,&g,&m,&v},p,w.size());
        } else {
            auto* wp=w.data()+w.storage_offset();const auto* gp=g.data()+g.storage_offset();
            auto* mp=m.data();auto* vp=v.data();
            for(std::size_t j=0;j<w.size();++j) {
                mp[j]=beta1*mp[j]+(1-beta1)*gp[j];vp[j]=beta2*vp[j]+(1-beta2)*gp[j]*gp[j];
                wp[j]=wp[j]*(1-lr*weight_decay)-lr*(mp[j]/bc1)/(std::sqrt(vp[j]/bc2)+1e-8f);
            }
        }
    }
}
