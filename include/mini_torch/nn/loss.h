#include "mini_torch/core/tensor.h"


tensor mse_loss(const tensor &predictions, const tensor &targets);

tensor cross_entropy(const tensor& logits, const tensor& targets);
