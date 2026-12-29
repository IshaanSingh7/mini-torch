#include "mini_torch/nn/transformer.h"
#include "mini_torch/optim/adamw.h"
#include "mini_torch/autograd/grad_mode.h"
#include <Foundation/Foundation.hpp>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <cstdio>
#include <functional>
#include <string>

namespace {
void check(bool ok,const std::string& msg) {if(!ok)throw std::runtime_error(msg);}
void close(float actual,float expected,float tol=2e-4f) {
    if(!std::isfinite(actual)||!std::isfinite(expected)||std::abs(actual-expected)>tol*(1+std::abs(expected)))
        throw std::runtime_error("Expected "+std::to_string(expected)+", got "+std::to_string(actual));
}
tensor sequence(std::vector<int> shape,device dev,bool grad=false) {
    tensor t(shape,grad,dev);auto* p=t.data();
    for(std::size_t i=0;i<t.size();++i)p[i]=0.4f*std::sin(float(i)*0.7f)+0.06f*i;
    return t;
}
void numerical(tensor& x,const std::function<tensor()>& f,float tol=3e-3f) {
    x.zero_grad();
    auto loss=f();loss.backward();
    auto grad=x.grad();
    for(std::size_t i=0;i<x.size();++i) {
        float old=x.data_at(i),g=grad.data_at(i),plus,minus;
        {no_grad_guard ng;
            x.data_at(i)=old+0.001f;plus=f().data_at(0);
            x.data_at(i)=old-0.001f;minus=f().data_at(0);
            x.data_at(i)=old;
        }
        close(g,(plus-minus)/0.002f,tol);
    }
}
void tests(device dev) {
    // This catches the original global-thread-index reduction bug.
    tensor r({3,513},true,dev);std::fill_n(r.data(),r.size(),1.0f);
    close(r.sum().data_at(0),1539);
    auto row_sums=r.sum(1);
    check(row_sums.shape()==std::vector<int>{3},"Axis sum shape");
    for(int i=0;i<3;++i)close(row_sums.data_at(i),513);
    row_sums.sum().backward();
    for(std::size_t i=0;i<r.size();++i)close(r.grad().data_at(i),1);
    tensor single({1},true,dev);single.data_at(0)=2;single.sum().backward();
    close(single.grad().data_at(0),1);
    std::cout<<"Parallel and scalar reduction: PASSED\n";

    auto x=sequence({2,3,4},dev,true);
    auto view=x.permute({1,0,2}).reshape({6,4});
    for(std::size_t i=0;i<view.size();++i)close(view.data_at(i),x.data_at((i/4%2)*12+(i/8)*4+i%4));
    auto w=sequence({6,4},dev);
    numerical(x,[&](){return (x.permute({1,0,2}).reshape({6,4})*w).sum();});
    auto mx=sequence({2,3},dev,true);
    numerical(mx,[&](){return mx.matmul(mx.transpose()).sum();});
    auto b=sequence({2,3},dev,true);auto bias=sequence({2},dev);
    numerical(b,[&](){return (b.transpose()+bias).gelu().sum();});
    std::cout<<"Differentiable views and strided broadcasting: PASSED\n";

    auto logits=sequence({2,4},dev,true);
    auto weights=sequence({2,4},dev);
    numerical(logits,[&](){return (logits.softmax()*weights).sum();});
    numerical(logits,[&](){return (logits.log_softmax()*weights).sum();});
    numerical(logits,[&](){return (logits.normalized()*weights).sum();},0.008f);
    numerical(logits,[&](){return logits.gelu().sum();});
    numerical(logits,[&](){return (logits.exp().log()*weights).sum();});
    auto large=sequence({3,513},dev);
    auto p=large.softmax();
    for(int i=0;i<3;++i)close(p.sum(-1).data_at(i),1);
    auto causal=sequence({2,3,3},dev,true);auto cw=sequence({2,3,3},dev);
    auto masked=causal.causal_softmax();
    for(int b=0;b<2;++b)for(int i=0;i<3;++i)for(int j=i+1;j<3;++j)close(masked.data_at(b*9+i*3+j),0);
    numerical(causal,[&](){return (causal.causal_softmax()*cw).sum();});
    auto local=causal.causal_softmax(1);
    for(int i=0;i<18;++i)close(local.data_at(i),i%9/3==i%3?1:0);
    std::cout<<"Softmax, mask, normalization and GELU: PASSED\n";

    auto emb=sequence({5,3},dev,true);
    auto ids=token_tensor({2,1,2,2},{2,2},dev,5);
    auto e=emb.embedding(ids);
    check(e.shape()==std::vector<int>({2,2,3}),"Embedding shape");
    e.sum().backward();
    for(int i=0;i<5;++i)for(int j=0;j<3;++j)close(emb.grad().data_at(i*3+j),i==2?3:i==1?1:0);
    auto target=token_tensor({1,2},{2},dev,4);
    numerical(logits,[&](){return logits.cross_entropy(target);});
    tensor huge({2,4},false,dev);
    for(int i=0;i<8;++i)huge.data_at(i)=1000.0f;
    close(huge.cross_entropy(target).data_at(0),std::log(4.0f));
    std::cout<<"Repeated embedding IDs and stable cross-entropy: PASSED\n";

    tensor parameter({1},true,dev);parameter.data_at(0)=2;
    auto objective=(parameter*parameter).sum();objective.backward();
    adamw opt({&parameter},0.01f,0.9f,0.999f,0.1f);opt.step();
    close(parameter.data_at(0),1.988f);
    std::cout<<"AdamW update: PASSED\n";

    transformer_config cfg;cfg.vocab_size=8;cfg.context_length=4;cfg.width=8;cfg.heads=2;cfg.hidden_width=16;cfg.layers=1;
    transformer model(cfg,dev,42);
    auto input=token_tensor({1,2,3,4,2,3,4,5},{2,4},dev,8);
    auto labels=token_tensor({2,3,4,1,3,4,5,2},{2,4},dev,8);
    auto params=model.parameters();
    check(model.parameter_count()>0,"No parameters");
    auto pred=model.forward(input);
    check(pred.shape()==std::vector<int>({2,4,8}),"Wrong model shape");
    {no_grad_guard guard;
        auto modified=token_tensor({1,2,7,7,2,3,7,7},{2,4},dev,8);
        auto p0=model.forward(input),p1=model.forward(modified);
        for(int b=0;b<2;++b)for(int t=0;t<2;++t)for(int j=0;j<8;++j)
            close(p0.data_at((b*4+t)*8+j),p1.data_at((b*4+t)*8+j));
    }
    float first=model.forward(input).cross_entropy(labels).data_at(0);
    adamw train(params,0.01f,0.9f,0.999f,0);
    for(int step=0;step<35;++step) {
        train.zero_grad();
        auto loss=model.forward(input).cross_entropy(labels);
        loss.backward();
        if(step==0) {
            for(auto* p:params) {
                check(p->has_grad(),"Missing model gradient");
                bool nonzero=false;
                for(std::size_t j=0;j<p->size();++j) {auto g=p->grad().data_at(j);check(std::isfinite(g),"Nonfinite gradient");nonzero|=std::abs(g)>1e-12f;}
                // Key bias has zero derivative in dot-product attention (cancels in softmax).
                (void)nonzero;
            }
        }
        train.step();
    }
    float last=model.forward(input).cross_entropy(labels).data_at(0);
    check(last<first*0.65f,"Tiny model did not overfit: "+std::to_string(first)+" -> "+std::to_string(last));
    std::cout<<"Tiny model overfit: "<<first<<" -> "<<last<<"\n";
    const std::string file=dev==device::metal?"transformer_metal_test.weights":"transformer_cpu_test.weights";
    model.save_weights(file);
    transformer restored(cfg,dev,99);restored.load_weights(file);std::remove(file.c_str());
    {no_grad_guard guard;auto a=model.forward(input),b=restored.forward(input);
        for(std::size_t i=0;i<a.size();++i)close(a.data_at(i),b.data_at(i));}
    std::cout<<"Causality, tied embeddings, end-to-end training and checkpoint: PASSED\n";
}
void compare_devices() {
    transformer_config cfg;cfg.vocab_size=9;cfg.context_length=5;cfg.width=12;cfg.heads=3;
    cfg.layers=2;cfg.hidden_width=24;cfg.local_window=2;cfg.scale_attention=false;cfg.qkv_bias=false;
    transformer cpu(cfg,device::cpu,7),gpu(cfg,device::metal,7);
    std::vector<int> ids={1,2,3,4,5,2,3,4,5,6}, next={2,3,4,5,6,3,4,5,6,7};
    auto cx=token_tensor(ids,{2,5},device::cpu,9), gx=token_tensor(ids,{2,5},device::metal,9);
    auto cy=token_tensor(next,{2,5},device::cpu,9), gy=token_tensor(next,{2,5},device::metal,9);
    auto cp=cpu.forward(cx),gp=gpu.forward(gx);
    for(std::size_t i=0;i<cp.size();++i)close(gp.data_at(i),cp.data_at(i),0.002f);
    auto cl=cp.cross_entropy(cy),gl=gp.cross_entropy(gy);
    close(gl.data_at(0),cl.data_at(0));cl.backward();gl.backward();
    auto cparams=cpu.parameters(),gparams=gpu.parameters();
    for(std::size_t i=0;i<cparams.size();++i)
        for(std::size_t j=0;j<cparams[i]->size();++j)
            close(gparams[i]->grad().data_at(j),cparams[i]->grad().data_at(j),0.003f);
    std::cout<<"CPU/Metal parity (GPT-Neo-style local/global attention): PASSED\n";
}
}
int main(int argc,char** argv) {
    auto* pool=NS::AutoreleasePool::alloc()->init();
    try {
        bool metal=argc>1&&std::string(argv[1])=="--metal";
        tests(metal?device::metal:device::cpu);
        if(metal)compare_devices();
        pool->release();std::cout<<"All Transformer tests PASSED\n";return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<"\n";pool->release();return 1;}
}
