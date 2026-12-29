#include <Foundation/Foundation.hpp>

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <numeric>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <memory>
#include <cmath>
#include <cstdint>

#include "mini_torch/core/tensor.h"
#include "mini_torch/nn/sequential.h"
#include "mini_torch/nn/linear.h"
#include "mini_torch/nn/relu.h"
#include "mini_torch/optim/sgd.h"
#include "mini_torch/nn/loss.h"
#include "mini_torch/autograd/grad_mode.h"
#include "mini_torch/backend/metal/metal_context.h"
#include "mini_torch/backend/metal/metal_buffer_pool.h"

using clock_type = std::chrono::steady_clock;

struct autorelease_pool_guard
{
    NS::AutoreleasePool *pool =
        NS::AutoreleasePool::alloc()->init();

    ~autorelease_pool_guard()
    {
        pool->release();
    }
};

std::uint32_t read_int(std::ifstream &file)
{
    unsigned char bytes[4];

    if (!file.read(reinterpret_cast<char *>(bytes), 4))
        throw std::runtime_error("Failed to read IDX header");

    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) |
           static_cast<std::uint32_t>(bytes[3]);
}

tensor load_images(
    const std::string &filename,
    device dev = device::cpu)
{
    std::ifstream file(filename, std::ios::binary);

    if (!file.is_open())
        throw std::runtime_error(
            "Could not open file: " + filename);

    std::uint32_t magic = read_int(file);
    std::uint32_t num_images = read_int(file);
    std::uint32_t rows = read_int(file);
    std::uint32_t cols = read_int(file);

    if (magic != 2051)
        throw std::runtime_error("Invalid MNIST image file");

    tensor images(
        {
            static_cast<int>(num_images),
            static_cast<int>(rows * cols)
        },
        false,
        dev,
        init_mode::uninitialized);

    // Read the entire dataset into a temporary byte array.
    std::vector<unsigned char> pixels(images.size());

    if (!file.read(
            reinterpret_cast<char *>(pixels.data()),
            static_cast<std::streamsize>(pixels.size())))
    {
        throw std::runtime_error("Incomplete MNIST image data");
    }

    // Access tensor storage only once.
    float *destination = images.data();

    for (std::size_t i = 0; i < images.size(); ++i)
    {
        destination[i] =
            static_cast<float>(pixels[i]) / 255.0f;
    }

    return images;
}

tensor load_labels(
    const std::string &filename,
    device dev = device::cpu)
{
    std::ifstream file(filename, std::ios::binary);

    if (!file.is_open())
        throw std::runtime_error(
            "Could not open file: " + filename);

    std::uint32_t magic = read_int(file);
    std::uint32_t num_labels = read_int(file);

    if (magic != 2049)
        throw std::runtime_error("Invalid MNIST label file");

    tensor labels(
        {static_cast<int>(num_labels)},
        false,
        dev,
        init_mode::uninitialized);

    std::vector<unsigned char> raw_labels(num_labels);

    if (!file.read(
            reinterpret_cast<char *>(raw_labels.data()),
            static_cast<std::streamsize>(raw_labels.size())))
    {
        throw std::runtime_error("Incomplete MNIST label data");
    }

    float *destination = labels.data();

    for (std::size_t i = 0; i < labels.size(); ++i)
    {
        if (raw_labels[i] > 9)
            throw std::runtime_error("Invalid MNIST label");

        destination[i] =
            static_cast<float>(raw_labels[i]);
    }

    return labels;
}

// Initialize identical weights across benchmark runs.
std::unique_ptr<linear> make_linear(
    std::size_t input_features,
    std::size_t output_features,
    device dev,
    std::mt19937 &gen)
{
    auto layer = std::make_unique<linear>(
        input_features,
        output_features,
        dev);

    float stddev = std::sqrt(
        2.0f / static_cast<float>(input_features));

    std::normal_distribution<float> dist(0.0f, stddev);

    tensor &weights = layer->get_weights();
    tensor &bias = layer->get_bias();

    float *weight_data = weights.data();

    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        weight_data[i] = dist(gen);
    }

    std::fill_n(bias.data(), bias.size(), 0.0f);

    return layer;
}

int main(int argc, char **argv)
{
    autorelease_pool_guard autorelease_pool;

    const device dev = device::metal;

    bool pooling_enabled = true;

    std::size_t num_epochs = 2;
    const std::size_t batch_size = 64;
    const float learning_rate = 0.1f;
    const std::uint32_t seed = 42;

    // ----------------------------------------
    // COMMAND-LINE ARGUMENTS
    // ----------------------------------------

    for (int i = 1; i < argc; ++i)
    {
        std::string argument = argv[i];

        if (argument == "--no-pool")
        {
            pooling_enabled = false;
        }
        else if (argument == "--epochs")
        {
            if (i + 1 >= argc)
                throw std::invalid_argument(
                    "Missing epoch count");

            std::size_t parsed = 0;
            std::string value = argv[++i];

            if (value.empty() || value.front() == '-')
                throw std::invalid_argument(
                    "Invalid epoch count");

            num_epochs = std::stoull(value, &parsed);

            if (parsed != value.size())
                throw std::invalid_argument(
                    "Invalid epoch count");
        }
        else
        {
            throw std::invalid_argument(
                "Unknown argument: " + argument);
        }
    }

    if (num_epochs == 0)
        throw std::invalid_argument(
            "Epoch count must be positive");

    auto &context = metal_context::instance();
    auto &pool = context.buffer_pool();

    pool.set_enabled(pooling_enabled);

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n========== BENCHMARK CONFIGURATION ==========\n"
              << "Memory pooling: "
              << (pooling_enabled ? "ENABLED" : "DISABLED")
              << '\n'
              << "Epochs: " << num_epochs << '\n'
              << "Batch size: " << batch_size << '\n'
              << "Learning rate: " << learning_rate << '\n'
              << "Random seed: " << seed << '\n';

    // ----------------------------------------
    // LOAD DATASET
    // ----------------------------------------

    auto load_start = clock_type::now();

    tensor x_train = load_images(
        "data/mnist/train-images.idx3-ubyte", dev);

    tensor y_train = load_labels(
        "data/mnist/train-labels.idx1-ubyte", dev);

    tensor y_train_one_hot = one_hot(y_train, 10);

    tensor x_test = load_images(
        "data/mnist/t10k-images.idx3-ubyte", dev);

    tensor y_test = load_labels(
        "data/mnist/t10k-labels.idx1-ubyte", dev);

    context.synchronize();

    auto load_end = clock_type::now();

    double load_seconds =
        std::chrono::duration<double>(
            load_end - load_start).count();

    if (x_train.shape()[0] != y_train.shape()[0] ||
        x_test.shape()[0] != y_test.shape()[0])
    {
        throw std::runtime_error(
            "Image and label counts do not match");
    }

    std::cout << "\n========== DATASET ==========\n"
              << "Training samples: "
              << x_train.shape()[0] << '\n'
              << "Testing samples: "
              << x_test.shape()[0] << '\n'
              << "Features per image: "
              << x_train.shape()[1] << '\n'
              << "Dataset loading time: "
              << load_seconds << " seconds\n";

    // ----------------------------------------
    // MODEL INITIALIZATION
    // ----------------------------------------

    std::mt19937 weight_gen(seed);
    std::mt19937 shuffle_gen(seed);

    sequential model;

    model.add(make_linear(784, 128, dev, weight_gen));
    model.add(std::make_unique<relu>());

    model.add(make_linear(128, 64, dev, weight_gen));
    model.add(std::make_unique<relu>());

    model.add(make_linear(64, 10, dev, weight_gen));

    sgd optimizer(model.parameters(), learning_rate);

    std::size_t num_samples =
        static_cast<std::size_t>(x_train.shape()[0]);

    std::size_t num_batches =
        (num_samples + batch_size - 1) / batch_size;

    std::vector<std::size_t> indices(num_samples);

    std::iota(indices.begin(), indices.end(), 0);

    std::vector<double> epoch_times;

    std::size_t total_allocations = 0;
    std::size_t total_reuses = 0;

    // ----------------------------------------
    // TRAINING
    // ----------------------------------------

    std::cout << "\n========== TRAINING ==========\n";

    for (std::size_t epoch = 0;
         epoch < num_epochs;
         ++epoch)
    {
        std::shuffle(
            indices.begin(),
            indices.end(),
            shuffle_gen);

        context.synchronize();

        std::size_t allocations_before =
            pool.allocation_count();

        std::size_t reuses_before =
            pool.reuse_count();

        auto epoch_start = clock_type::now();

        {
            autorelease_pool_guard epoch_pool;

            for (std::size_t batch = 0;
                 batch < num_batches;
                 ++batch)
            {
                std::size_t start = batch * batch_size;

                std::size_t end = std::min(
                    start + batch_size,
                    indices.size());

                std::vector<std::size_t> batch_indices(
                    indices.begin() + start,
                    indices.begin() + end);

                tensor x_batch =
                    x_train.select_rows(batch_indices);

                tensor y_batch =
                    y_train_one_hot.select_rows(batch_indices);

                optimizer.zero_grad();

                tensor predictions =
                    model.forward(x_batch);

                tensor loss =
                    mse_loss(predictions, y_batch);

                loss.backward();

                optimizer.step();
            }

            // Include all GPU computation in the timer.
            context.synchronize();
        }

        auto epoch_end = clock_type::now();

        double seconds =
            std::chrono::duration<double>(
                epoch_end - epoch_start).count();

        std::size_t allocations =
            pool.allocation_count() - allocations_before;

        std::size_t reuses =
            pool.reuse_count() - reuses_before;

        std::size_t total_requests =
            allocations + reuses;

        double reuse_rate =
            total_requests > 0
                ? 100.0 * reuses / total_requests
                : 0.0;

        total_allocations += allocations;
        total_reuses += reuses;

        epoch_times.push_back(seconds);

        std::cout
            << "\nEpoch " << epoch + 1
            << "/" << num_epochs << '\n'
            << "Epoch time: "
            << seconds << " seconds\n"
            << "Average batch time: "
            << seconds * 1000.0 / num_batches
            << " ms\n"
            << "Throughput: "
            << num_samples / seconds
            << " samples/second\n"
            << "New Metal allocations: "
            << allocations << '\n'
            << "Reused Metal buffers: "
            << reuses << '\n'
            << "Buffer reuse rate: "
            << reuse_rate << "%\n";
    }

    // ----------------------------------------
    // TRAINING SUMMARY
    // ----------------------------------------

    double total_seconds = std::accumulate(
        epoch_times.begin(),
        epoch_times.end(),
        0.0);

    double average_seconds =
        total_seconds / num_epochs;

    double best_seconds = *std::min_element(
        epoch_times.begin(),
        epoch_times.end());

    std::size_t total_requests =
        total_allocations + total_reuses;

    double overall_reuse_rate =
        total_requests > 0
            ? 100.0 * total_reuses / total_requests
            : 0.0;

    std::cout
        << "\n========== TRAINING SUMMARY ==========\n"
        << "Total timed training: "
        << total_seconds << " seconds\n"
        << "Average epoch time: "
        << average_seconds << " seconds\n"
        << "Best epoch time: "
        << best_seconds << " seconds\n";

    if (num_epochs > 1)
    {
        double subsequent_average =
            (total_seconds - epoch_times[0]) /
            (num_epochs - 1);

        std::cout
            << "Average excluding first epoch: "
            << subsequent_average
            << " seconds\n";
    }

    std::cout
        << "Average throughput: "
        << static_cast<double>(num_samples) *
               num_epochs / total_seconds
        << " samples/second\n"
        << "Total allocation requests: "
        << total_requests << '\n'
        << "Actual Metal allocations: "
        << total_allocations << '\n'
        << "Buffer reuses: "
        << total_reuses << '\n'
        << "Overall reuse rate: "
        << overall_reuse_rate << "%\n";

    // ----------------------------------------
    // INFERENCE
    // ----------------------------------------

    no_grad_guard guard;

    context.synchronize();

    auto inference_start = clock_type::now();

    tensor test_preds = model.forward(x_test);

    context.synchronize();

    auto inference_end = clock_type::now();

    double inference_seconds =
        std::chrono::duration<double>(
            inference_end - inference_start).count();

    // Read GPU predictions only once.
    const float *predictions =
        test_preds.data() + test_preds.storage_offset();

    const float *labels =
        y_test.data() + y_test.storage_offset();

    std::size_t correct = 0;

    for (std::size_t row = 0;
         row < y_test.size();
         ++row)
    {
        const float *row_start =
            predictions + row * 10;

        const float *max_it = std::max_element(
            row_start,
            row_start + 10);

        std::size_t predicted_class =
            static_cast<std::size_t>(
                max_it - row_start);

        if (predicted_class ==
            static_cast<std::size_t>(labels[row]))
        {
            ++correct;
        }
    }

    double accuracy =
        100.0 * correct / y_test.size();

    std::cout
        << "\n========== EVALUATION ==========\n"
        << "Inference time: "
        << inference_seconds << " seconds\n"
        << "Inference throughput: "
        << y_test.size() / inference_seconds
        << " samples/second\n"
        << "Correct predictions: "
        << correct << "/" << y_test.size() << '\n'
        << "Percent correct: "
        << accuracy << "%\n";

    return 0;
}