#include "mini_torch/nn/transformer.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <cstdint>

namespace {
// Only used on newly allocated tensor storage. The pool guarantees that
// reused storage is retired until the GPU's submission has completed.
float* fresh_data(tensor& t) {
    return t.get_device()==device::metal
        ? static_cast<float*>(t.metal_buffer()->contents()) : t.data();
}
void init_weight(tensor& t,std::mt19937& rng) {
    std::normal_distribution<float> dist(0,0.02f);
    // Model construction precedes training; data() safely synchronizes.
    float* p=t.data()+t.storage_offset();
    for(std::size_t i=0;i<t.size();++i) p[i]=dist(rng);
}
void init_linear(linear& l,std::mt19937& rng) {
    init_weight(l.get_weights(),rng);
    auto& b=l.get_bias(); std::fill_n(b.data(),b.size(),0.0f);
}
void append(std::vector<tensor*>& a,std::vector<tensor*> b) {a.insert(a.end(),b.begin(),b.end());}
transformer_config checked(transformer_config c){c.validate();return c;}
tensor project(linear& l,const tensor& x) {
    int b=x.shape()[0],t=x.shape()[1],d=x.shape()[2];
    return l.forward(x.reshape({-1,d})).reshape({b,t,-1});
}
void write_u32(std::ostream& out,std::uint32_t n) {
    for(int j=0;j<4;++j) out.put(static_cast<char>((n>>(8*j))&255));
}
std::uint32_t read_u32(std::istream& in) {
    std::uint32_t n=0;
    for(int j=0;j<4;++j) {int ch=in.get();if(ch<0)throw std::runtime_error("Truncated checkpoint");n|=std::uint32_t(ch)<<(8*j);}
    return n;
}
std::vector<std::uint32_t> config_fields(const transformer_config& cfg) {
    return {std::uint32_t(cfg.vocab_size),std::uint32_t(cfg.context_length),std::uint32_t(cfg.width),
        std::uint32_t(cfg.heads),std::uint32_t(cfg.layers),std::uint32_t(cfg.hidden_width),
        std::uint32_t(cfg.local_window),std::uint32_t(cfg.scale_attention),std::uint32_t(cfg.qkv_bias)};
}
}
void transformer_config::validate() const {
    if(vocab_size<2||vocab_size>16777216||context_length<1||width<1||heads<1||width%heads||
       layers<1||hidden_width<1||local_window<0||!std::isfinite(epsilon)||epsilon<=0)
        throw std::invalid_argument("Invalid Transformer configuration");
}
tensor token_tensor(const std::vector<int>& ids,const std::vector<int>& shape,device dev,int vocab) {
    if(ids.empty()||vocab<1||vocab>16777216) throw std::invalid_argument("Invalid token tensor");
    tensor result(shape,false,dev,init_mode::uninitialized);
    if(result.size()!=ids.size()) throw std::invalid_argument("Token count does not match shape");
    for(int id:ids) if(id<0||id>=vocab) throw std::out_of_range("Token ID out of vocabulary");
    float* dest=fresh_data(result);
    std::transform(ids.begin(),ids.end(),dest,[](int id){return static_cast<float>(id);});
    return result;
}
embedding::embedding(int vocab,int width,device dev,std::mt19937& rng)
    :weight({vocab,width},true,dev,init_mode::uninitialized) {
    if(vocab<=0||width<=0) throw std::invalid_argument("Invalid embedding dimensions");
    init_weight(weight,rng);
}
tensor embedding::forward(const tensor& x){return weight.embedding(x);}
std::vector<tensor*> embedding::parameters(){return {&weight};}

layer_norm::layer_norm(int width,device dev,float eps)
    :gain({width},true,dev),bias({width},true,dev),epsilon(eps) {
    if(width<=0||!(eps>0)) throw std::invalid_argument("Invalid layer norm");
    std::fill_n(gain.data(),gain.size(),1.0f);
}
tensor layer_norm::forward(const tensor& x){return x.normalized(epsilon)*gain+bias;}
std::vector<tensor*> layer_norm::parameters(){return {&gain,&bias};}

multi_head_attention::multi_head_attention(const transformer_config& cfg,device dev,std::mt19937& rng,int local_window)
    :width(cfg.width),heads(cfg.heads),window(local_window),scale(cfg.scale_attention),use_qkv_bias(cfg.qkv_bias),
    query(width,width,dev),key(width,width,dev),value(width,width,dev),projection(width,width,dev) {
    cfg.validate();
    init_linear(query,rng);init_linear(key,rng);init_linear(value,rng);init_linear(projection,rng);
}
tensor multi_head_attention::forward(const tensor& x) {
    if(x.shape().size()!=3||x.shape()[2]!=width)throw std::invalid_argument("Attention expects [B,T,D]");
    int b=x.shape()[0],t=x.shape()[1],d=width/heads;
    // Split D into heads. Permute is a zero-copy view; matmul understands strides.
    auto split=[&](linear& l) {
        auto projected=use_qkv_bias ? project(l,x) : x.reshape({-1,width}).matmul(l.get_weights()).reshape({b,t,width});
        return projected.reshape({b,t,heads,d}).permute({0,2,1,3});
    };
    tensor q=split(query),k=split(key),v=split(value);
    auto scores=q.matmul(k.transpose());
    if(scale) scores=scores*(1.0f/std::sqrt(static_cast<float>(d)));
    auto probs=scores.causal_softmax(window);
    // Merge the heads in original token order before output projection.
    auto merged=probs.matmul(v).permute({0,2,1,3}).reshape({b,t,width});
    return project(projection,merged);
}
std::vector<tensor*> multi_head_attention::parameters() {
    std::vector<tensor*> p;
    if(use_qkv_bias) {
        append(p,query.parameters());append(p,key.parameters());append(p,value.parameters());
    } else p={&query.get_weights(),&key.get_weights(),&value.get_weights()};
    append(p,projection.parameters());return p;
}
transformer_block::transformer_block(const transformer_config& cfg,device dev,std::mt19937& rng,int window)
    :norm1(cfg.width,dev,cfg.epsilon),norm2(cfg.width,dev,cfg.epsilon),attention(cfg,dev,rng,window),
     expand(cfg.width,cfg.hidden_width,dev),contract(cfg.hidden_width,cfg.width,dev) {
    init_linear(expand,rng);init_linear(contract,rng);
}
tensor transformer_block::forward(const tensor& x) {
    auto h=x+attention.forward(norm1.forward(x));
    return h+project(contract,project(expand,norm2.forward(h)).gelu());
}
std::vector<tensor*> transformer_block::parameters() {
    std::vector<tensor*> p;
    append(p,norm1.parameters());append(p,attention.parameters());append(p,norm2.parameters());
    append(p,expand.parameters());append(p,contract.parameters());return p;
}
transformer::transformer(transformer_config config,device device_type,unsigned seed)
    :cfg(checked(config)),dev(device_type),rng(seed),tokens(cfg.vocab_size,cfg.width,dev,rng),
     positions(cfg.context_length,cfg.width,dev,rng),final_norm(cfg.width,dev,cfg.epsilon) {
    for(int i=0;i<cfg.layers;++i)
        blocks.push_back(std::make_unique<transformer_block>(cfg,dev,rng,i%2?cfg.local_window:0));
}
tensor transformer::forward(const tensor& x) {
    if(x.get_device()!=dev||x.shape().size()!=2||x.shape()[0]<=0||x.shape()[1]<=0||x.shape()[1]>cfg.context_length)
        throw std::invalid_argument("Transformer expects [B,T] token IDs, T <= context");
    int b=x.shape()[0],t=x.shape()[1];
    if(!position_ids.count(t)) {
        std::vector<int> ids(t);std::iota(ids.begin(),ids.end(),0);
        position_ids.emplace(t,token_tensor(ids,{t},dev,cfg.context_length));
    }
    auto h=tokens.forward(x)+positions.forward(position_ids.at(t));
    for(auto& block:blocks) h=block->forward(h);
    h=final_norm.forward(h);
    // Tie input and output embeddings. Both paths accumulate into the same
    // leaf parameter because transpose is now differentiable.
    return h.reshape({-1,cfg.width}).matmul(tokens.weights().transpose()).reshape({b,t,cfg.vocab_size});
}
std::vector<tensor*> transformer::parameters() {
    std::vector<tensor*> p;
    append(p,tokens.parameters());append(p,positions.parameters());
    for(auto& b:blocks) append(p,b->parameters());
    append(p,final_norm.parameters());
    return p;
}
std::size_t transformer::parameter_count() {
    std::size_t n=0;for(auto* p:parameters()) n+=p->size();return n;
}
void transformer::save_weights(const std::string& filename) {
    std::ofstream out(filename,std::ios::binary);
    if(!out) throw std::runtime_error("Cannot open checkpoint for writing");
    out.write("MTW1",4);
    for(auto n:config_fields(cfg))write_u32(out,n);
    out.write(reinterpret_cast<const char*>(&cfg.epsilon),sizeof(float));
    auto params=parameters();write_u32(out,static_cast<std::uint32_t>(params.size()));
    for(auto* p:params) {
        if(p->size()>std::numeric_limits<std::uint32_t>::max())throw std::overflow_error("Parameter too large");
        write_u32(out,static_cast<std::uint32_t>(p->size()));
        out.write(reinterpret_cast<const char*>(p->data()+p->storage_offset()),p->size()*sizeof(float));
    }
    if(!out)throw std::runtime_error("Checkpoint write failed");
}
void transformer::load_weights(const std::string& filename) {
    std::ifstream in(filename,std::ios::binary);
    char magic[4];if(!in.read(magic,4)||std::string(magic,4)!="MTW1")throw std::runtime_error("Invalid checkpoint");
    for(auto n:config_fields(cfg))if(read_u32(in)!=n)throw std::runtime_error("Checkpoint architecture mismatch");
    float eps;if(!in.read(reinterpret_cast<char*>(&eps),sizeof(float))||eps!=cfg.epsilon)throw std::runtime_error("Checkpoint epsilon mismatch");
    auto params=parameters();if(read_u32(in)!=params.size())throw std::runtime_error("Checkpoint parameter count mismatch");
    // Read and validate everything before modifying the model.
    std::vector<std::vector<float>> values;
    for(auto* p:params) {
        if(read_u32(in)!=p->size())throw std::runtime_error("Checkpoint parameter shape mismatch");
        values.emplace_back(p->size());
        if(!in.read(reinterpret_cast<char*>(values.back().data()),p->size()*sizeof(float)))throw std::runtime_error("Truncated checkpoint");
    }
    for(std::size_t i=0;i<params.size();++i)std::copy(values[i].begin(),values[i].end(),params[i]->data()+params[i]->storage_offset());
}
