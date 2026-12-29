#pragma once
#include "mini_torch/optim/optimizer.h"
#include <cstdint>

class adamw : public optimizer {
    std::vector<tensor> first, second;
    std::vector<std::uint64_t> steps;
    float lr, beta1, beta2, weight_decay;
public:
    adamw(const std::vector<tensor*>& parameters, float learning_rate=3e-4f,
          float beta1=0.9f, float beta2=0.999f, float weight_decay=0.1f);
    void set_learning_rate(float learning_rate);
    void step() override;
};
