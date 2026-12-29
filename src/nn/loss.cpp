#include "mini_torch/nn/loss.h"

// tensor mse_loss(const tensor &predictions, const tensor &targets)
// {

//     tensor difference = predictions - targets;
//     return (difference * difference).mean();
// }

tensor mse_loss(const tensor &predictions, const tensor &targets)
{

    tensor difference = predictions - targets;

    tensor squared = difference * difference;

    tensor result = squared.mean();

    return result;
}
tensor cross_entropy(const tensor& logits, const tensor& targets)
{
    return logits.cross_entropy(targets);
}
