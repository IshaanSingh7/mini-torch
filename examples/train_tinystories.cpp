#include "mini_torch/nn/transformer.h"
#include "mini_torch/optim/adamw.h"
#include "mini_torch/autograd/grad_mode.h"
#include "mini_torch/backend/metal/metal_context.h"
#include <Foundation/Foundation.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
struct autorelease_scope {
    NS::AutoreleasePool* pool=NS::AutoreleasePool::alloc()->init();
    ~autorelease_scope(){pool->release();}
};
struct dataset {
    int vocab,eos;
    std::vector<int> ids;
};
std::uint32_t read_u32(std::istream& in) {
    std::uint32_t v=0;
    for(int b=0;b<4;++b){int c=in.get();if(c<0)throw std::runtime_error("Truncated token file");v|=std::uint32_t(c)<<(8*b);}
    return v;
}
dataset load_tokens(const std::string& path) {
    std::ifstream in(path,std::ios::binary);char magic[4];
    if(!in.read(magic,4)||std::string(magic,4)!="MTT1")throw std::runtime_error("Invalid token file: "+path);
    auto vocab=read_u32(in),eos=read_u32(in),lo=read_u32(in),hi=read_u32(in);
    std::uint64_t count=(std::uint64_t(hi)<<32)|lo;
    if(vocab<2||vocab>16777216||eos>=vocab||count>std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Invalid token header");
    dataset d{static_cast<int>(vocab),static_cast<int>(eos),{}};
    d.ids.reserve(static_cast<std::size_t>(count));
    for(std::uint64_t i=0;i<count;++i){auto id=read_u32(in);if(id>=vocab)throw std::runtime_error("Token ID out of range");d.ids.push_back(static_cast<int>(id));}
    return d;
}
struct options {
    transformer_config cfg;
    device dev=device::metal;
    std::string train="data/tinystories/train.bin",val="data/tinystories/val.bin";
    std::string save="tinystories.weights",load,prompt;
    int steps=1000,batch=8,eval_interval=100,eval_batches=8,log_interval=25,generate=80,warmup=100;
    unsigned seed=42;
    float lr=3e-4f,temperature=0.8f;
};
options parse(int argc,char** argv) {
    options o;
    for(int i=1;i<argc;++i) {
        std::string key=argv[i];
        auto val=[&](){if(++i>=argc)throw std::invalid_argument("Missing value for "+key);return std::string(argv[i]);};
        if(key=="--cpu")o.dev=device::cpu;
        else if(key=="--metal")o.dev=device::metal;
        else if(key=="--train")o.train=val();
        else if(key=="--val")o.val=val();
        else if(key=="--steps")o.steps=std::stoi(val());
        else if(key=="--batch")o.batch=std::stoi(val());
        else if(key=="--context")o.cfg.context_length=std::stoi(val());
        else if(key=="--width")o.cfg.width=std::stoi(val());
        else if(key=="--heads")o.cfg.heads=std::stoi(val());
        else if(key=="--layers")o.cfg.layers=std::stoi(val());
        else if(key=="--hidden")o.cfg.hidden_width=std::stoi(val());
        else if(key=="--local-window")o.cfg.local_window=std::stoi(val());
        else if(key=="--unscaled-attention")o.cfg.scale_attention=false;
        else if(key=="--gpt-neo") {o.cfg.scale_attention=false;o.cfg.qkv_bias=false;o.cfg.local_window=256;}
        else if(key=="--lr")o.lr=std::stof(val());
        else if(key=="--warmup")o.warmup=std::stoi(val());
        else if(key=="--eval-interval")o.eval_interval=std::stoi(val());
        else if(key=="--eval-batches")o.eval_batches=std::stoi(val());
        else if(key=="--log-interval")o.log_interval=std::stoi(val());
        else if(key=="--seed")o.seed=static_cast<unsigned>(std::stoul(val()));
        else if(key=="--save")o.save=val();
        else if(key=="--load")o.load=val();
        else if(key=="--prompt-ids")o.prompt=val();
        else if(key=="--generate")o.generate=std::stoi(val());
        else if(key=="--temperature")o.temperature=std::stof(val());
        else throw std::invalid_argument("Unknown option: "+key);
    }
    o.cfg.validate();
    if(o.steps<0||o.batch<1||o.warmup<0||o.eval_interval<1||o.eval_batches<1||o.log_interval<1||
       o.generate<0||!std::isfinite(o.lr)||o.lr<=0||!std::isfinite(o.temperature)||o.temperature<=0)
        throw std::invalid_argument("Invalid training options");
    return o;
}
void sync(device dev){if(dev==device::metal)metal_context::instance().synchronize();}
using batch=std::pair<tensor,tensor>;
batch make_batch(const dataset& ds,int b,int t,device dev,std::mt19937* rng,std::size_t batch_number=0) {
    if(ds.ids.size()<=static_cast<std::size_t>(t))throw std::runtime_error("Dataset shorter than one sequence");
    std::vector<int> x,y;x.reserve(std::size_t(b)*t);y.reserve(std::size_t(b)*t);
    auto max_start=ds.ids.size()-t-1;
    std::uniform_int_distribution<std::size_t> dist(0,max_start);
    for(int i=0;i<b;++i) {
        auto start=rng?dist(*rng):((batch_number*std::size_t(b)+i)*t)%(max_start+1);
        x.insert(x.end(),ds.ids.begin()+start,ds.ids.begin()+start+t);
        y.insert(y.end(),ds.ids.begin()+start+1,ds.ids.begin()+start+t+1);
    }
    return {token_tensor(x,{b,t},dev,ds.vocab),token_tensor(y,{b,t},dev,ds.vocab)};
}
void evaluate(transformer& model,const dataset& ds,const options& o) {
    no_grad_guard guard;
    double loss=0;std::size_t correct=0,total=0;
    auto t=o.cfg.context_length;
    // Fixed, non-overlapping windows, capped by available validation data.
    auto sequences=(ds.ids.size()-1)/t;
    auto batches=std::min<std::size_t>(o.eval_batches,sequences/o.batch);
    if(!batches)throw std::runtime_error("Validation split needs at least one full batch");
    for(std::size_t i=0;i<batches;++i) {
        autorelease_scope pool;
        auto [x,y]=make_batch(ds,o.batch,t,o.dev,nullptr,i);
        auto logits=model.forward(x);
        auto l=logits.cross_entropy(y);loss+=l.data_at(0);
        const float* p=logits.data()+logits.storage_offset();
        const float* target=y.data()+y.storage_offset();
        for(std::size_t r=0;r<y.size();++r) {
            auto row=p+r*ds.vocab;
            correct+=std::max_element(row,row+ds.vocab)-row==static_cast<int>(target[r]);
        }
        total+=y.size();
    }
    loss/=batches;
    if(!std::isfinite(loss))throw std::runtime_error("Nonfinite validation loss");
    std::cout<<"Validation loss "<<loss<<" | perplexity "<<std::exp(loss)
        <<" | top-1 "<<100.0*correct/total<<"% ("<<total<<" tokens)\n";
}

void generate(transformer& model,const dataset& ds,const options& o,std::mt19937& rng) {
    if(!o.generate)return;
    no_grad_guard guard;
    std::vector<int> ids;
    if(o.prompt.empty())ids.push_back(ds.eos);
    else {
        std::stringstream ss(o.prompt);std::string item;
        while(std::getline(ss,item,','))ids.push_back(std::stoi(item));
    }
    if(ids.empty())throw std::invalid_argument("Empty prompt");
    for(int step=0;step<o.generate;++step) {
        autorelease_scope pool;
        auto n=std::min<std::size_t>(ids.size(),o.cfg.context_length);
        auto input=token_tensor(std::vector<int>(ids.end()-n,ids.end()),{1,static_cast<int>(n)},o.dev,ds.vocab);
        auto pred=model.forward(input);
        const float* row=pred.data()+pred.storage_offset()+(n-1)*ds.vocab;
        float maximum=*std::max_element(row,row+ds.vocab);
        std::vector<double> weights(ds.vocab);
        for(int i=0;i<ds.vocab;++i)weights[i]=std::exp((row[i]-maximum)/o.temperature);
        auto id=std::discrete_distribution<int>(weights.begin(),weights.end())(rng);
        ids.push_back(id);if(id==ds.eos)break;
    }
    std::ofstream out("generated_ids.txt");
    for(auto id:ids)out<<id<<" ";
    out<<"\n";
    if(!out)throw std::runtime_error("Could not save generated token IDs");
    std::cout<<"Generated token IDs saved to generated_ids.txt\n";
}
}

int main(int argc,char** argv) {
    autorelease_scope outer_pool;
    try {
        auto o=parse(argc,argv);
        auto train=load_tokens(o.train),val=load_tokens(o.val);
        if(train.vocab!=val.vocab||train.eos!=val.eos)throw std::runtime_error("Token files use different vocabularies");
        o.cfg.vocab_size=train.vocab;o.cfg.validate();
        transformer model(o.cfg,o.dev,o.seed);
        if(!o.load.empty())model.load_weights(o.load);
        adamw opt(model.parameters(),o.lr);
        std::mt19937 rng(o.seed);
        std::cout<<std::fixed<<std::setprecision(4)
            <<"Parameters: "<<model.parameter_count()<<" | vocab: "<<train.vocab
            <<" | train tokens: "<<train.ids.size()<<" | validation tokens: "<<val.ids.size()<<"\n";
        sync(o.dev);
        auto start=std::chrono::steady_clock::now();int timed_steps=0;
        for(int step=1;step<=o.steps;++step) {
            autorelease_scope pool;
            float warm=o.warmup?std::min(1.0f,float(step)/o.warmup):1.0f;
            float progress=std::max(0.0f,float(step-o.warmup)/std::max(1,o.steps-o.warmup));
            float decay=0.1f+0.9f*0.5f*(1+std::cos(3.14159265359f*progress));
            opt.set_learning_rate(o.lr*warm*decay);
            auto [x,y]=make_batch(train,o.batch,o.cfg.context_length,o.dev,&rng);
            opt.zero_grad();
            auto logits=model.forward(x);
            auto loss=logits.cross_entropy(y);
            loss.backward();
            opt.step();
            ++timed_steps;
            if(step%o.log_interval==0||step==1||step==o.steps||step%o.eval_interval==0) {
                sync(o.dev);
                auto now=std::chrono::steady_clock::now();double seconds=std::chrono::duration<double>(now-start).count();
                float value=loss.data_at(0);
                if(!std::isfinite(value))throw std::runtime_error("Nonfinite training loss");
                std::cout<<"Step "<<step<<"/"<<o.steps<<" | loss "<<value<<" | "
                    <<double(timed_steps)*o.batch*o.cfg.context_length/seconds<<" tokens/s\n"<<std::flush;
                start=std::chrono::steady_clock::now();timed_steps=0;
            }
            if(step%o.eval_interval==0||step==o.steps) {evaluate(model,val,o);start=std::chrono::steady_clock::now();}
        }
        sync(o.dev);
        if(o.steps==0)evaluate(model,val,o);
        if(!o.save.empty()) {model.save_weights(o.save);std::cout<<"Saved weights: "<<o.save<<"\n";}
        generate(model,val,o,rng);
        sync(o.dev);
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<"\n";return 1;
    }
}
