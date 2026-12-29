#pragma once
#include "mini_torch/nn/module.h"
#include "mini_torch/nn/linear.h"
#include <random>
#include <string>
#include <memory>
#include <unordered_map>

struct transformer_config {
    int vocab_size=4096, context_length=128, width=128, heads=4, layers=4, hidden_width=512;
    int local_window=0;       // alternate global/local attention when > 0
    bool scale_attention=true;
    bool qkv_bias=true;
    float epsilon=1e-5f;
    void validate() const;
};

// Fresh token tensors only: upload IDs without draining unrelated GPU work.
// The input convention is float32 integer IDs, validated before upload.
tensor token_tensor(const std::vector<int>& ids,const std::vector<int>& shape,device dev,int vocab);

class embedding : public module {
    tensor weight;
public:
    embedding(int vocab,int width,device dev,std::mt19937& rng);
    tensor forward(const tensor& x) override;
    std::vector<tensor*> parameters() override;
    tensor& weights() { return weight; }
};

class layer_norm : public module {
    tensor gain,bias;
    float epsilon;
public:
    layer_norm(int width,device dev,float eps=1e-5f);
    tensor forward(const tensor& x) override;
    std::vector<tensor*> parameters() override;
};

class multi_head_attention : public module {
    int width,heads,window;
    bool scale, use_qkv_bias;
    linear query,key,value,projection;
public:
    multi_head_attention(const transformer_config& cfg,device dev,std::mt19937& rng,int window=0);
    tensor forward(const tensor& x) override;
    std::vector<tensor*> parameters() override;
};

class transformer_block : public module {
    layer_norm norm1,norm2;
    multi_head_attention attention;
    linear expand,contract;
public:
    transformer_block(const transformer_config& cfg,device dev,std::mt19937& rng,int window=0);
    tensor forward(const tensor& x) override;
    std::vector<tensor*> parameters() override;
};

class transformer : public module {
    transformer_config cfg;
    device dev;
    std::mt19937 rng;
    embedding tokens,positions;
    std::vector<std::unique_ptr<transformer_block>> blocks;
    layer_norm final_norm;
    std::unordered_map<int,tensor> position_ids;
public:
    transformer(transformer_config config,device dev=device::metal,unsigned seed=42);
    tensor forward(const tensor& x) override; // [B,T] -> [B,T,V]
    std::vector<tensor*> parameters() override;
    std::size_t parameter_count();
    const transformer_config& config() const { return cfg; }
    void save_weights(const std::string& filename);
    void load_weights(const std::string& filename);
};
