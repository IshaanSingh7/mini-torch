#pragma once

#include <vector>
#include <cstddef>
#include <memory>
#include <functional>
#include <unordered_set>
#include "mini_torch/core/device.h"
#include "mini_torch/core/binary_operation.h"
#include "mini_torch/core/unary_operation.h"
#include <Metal/Metal.hpp>
#include "mini_torch/core/init_mode.h"

class tensor_impl;
class node;
class tensor
{
public:
    tensor();
    explicit tensor(
        std::vector<int> dimensions,
        bool requires_grad = false,
        device dev = device::cpu,
        init_mode initialization = init_mode::zeros);

    std::size_t total_elements() const;
    std::size_t size() const;
    bool requires_grad() const;
    const std::vector<int> &shape() const;
    const std::vector<std::size_t> &strides() const;

    std::vector<float> get(const std::vector<int> &index);
    void set(const std::vector<int> &index, float value);
    float &at(const std::vector<int> &index);
    const float &at(const std::vector<int> &index) const;

    tensor operator+(const tensor &other) const;
    tensor operator-(const tensor &other) const;
    tensor operator*(const tensor &other) const;
    tensor operator/(const tensor &other) const;
    tensor operator*(float scalar) const;
    tensor operator/(float scalar) const;

    tensor sum() const;
    tensor mean() const;
    tensor matmul(const tensor &other) const;
    tensor relu() const;
    tensor relu_mask() const;
    tensor transpose() const;
    tensor reshape(const std::vector<int>& dimensions) const;
    tensor permute(const std::vector<int>& axes) const;
    tensor contiguous() const;
    tensor detach() const;
    tensor exp() const;
    tensor log() const;
    tensor gelu() const;
    tensor softmax() const;       // last axis
    tensor log_softmax() const;   // last axis
    tensor causal_softmax(int window = 0) const; // [..., T, T], optional local window
    tensor normalized(float epsilon = 1e-5f) const; // last-axis layer normalization
    tensor embedding(const tensor& ids) const; // weight [vocab, width], float integer IDs
    tensor cross_entropy(const tensor& targets) const; // mean, last axis is classes
    tensor sum(int axis, bool keepdim = false) const;
    tensor mean(int axis, bool keepdim = false) const;

    tensor grad() const;
    bool has_grad() const;
    bool has_grad_fn() const;
    std::shared_ptr<node> grad_fn() const;

    void backward();

    float &data_at(std::size_t index);
    const float &data_at(std::size_t index) const;
    void set_grad(const tensor &grad);
    void accumulate_grad(const tensor &grad);
    void zero_grad();
    std::vector<int> index_from_flat(std::size_t index) const;
    tensor select_rows(const std::vector<size_t> &indices);
    bool is_same(const tensor &other) const;

    device get_device() const;

    MTL::Buffer *metal_buffer() const;

    float *data();
    const float *data() const;

    std::size_t storage_offset() const;

    bool is_contiguous() const;
    void axpy_(const tensor &other, float alpha);

private:
    explicit tensor(std::shared_ptr<tensor_impl> impl);
    std::shared_ptr<tensor_impl> impl;

    void build_topological_order(std::unordered_set<tensor_impl *> &visited, std::vector<tensor> &order) const;

    template <typename NodeType, typename CPUOp>
    tensor binary_op(const tensor &other, CPUOp cpu_op, binary_operation operation) const;
    tensor metal_binary_op(const tensor &other, binary_operation operation) const;

    template <typename CPUOp>
    tensor unary_op(CPUOp cpu_op, unary_operation operation) const;
    void attach_gradient(std::vector<tensor> inputs, std::function<void(const tensor&)> backward);
    static tensor make_scalar(float value, device dev);
};

tensor one_hot(const tensor &labels, int num_classes);