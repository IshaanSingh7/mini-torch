#include "mini_torch/nn/linear.h"
#include <random>
#include <algorithm>

// layer output a matrix with shape (#samples n, number of outputs you want)

linear::linear(std::size_t input_features, std::size_t output_features, device dev)
    : weights(tensor({static_cast<int>(input_features), static_cast<int>(output_features)}, true, dev)),
      bias(tensor({static_cast<int>(output_features)}, true, dev))
{
    std::size_t fan_in = input_features;
    float stddev = std::sqrt(2.0/static_cast<float>(fan_in));

    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, stddev);

    float* w = weights.data();
    for(std::size_t i = 0; i < weights.size(); ++i)
        w[i] = dist(gen);
    std::fill_n(bias.data(), bias.size(), 0.0f);

}

tensor &linear::get_weights()
{
    return weights;
}
tensor &linear::get_bias()
{
    return bias;
}

tensor linear::forward(const tensor &x)
{
    return x.matmul(weights) + bias;
}

std::vector<tensor *> linear::parameters()
{
    return {&weights, &bias};
}