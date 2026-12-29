cmake_minimum_required(VERSION 3.20)

project(mini_torch)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Tensor library
add_library(mini_torch
    src/core/tensor.cpp
    src/core/broadcasting.cpp
    src/core/tensor_impl.cpp
    src/core/tensor_storage.cpp
    src/core/matmul.cpp
    src/core/transformer_ops.cpp

    src/autograd/node.cpp
    src/autograd/nodes/add_node.cpp
    src/autograd/nodes/mul_node.cpp
    src/autograd/nodes/div_node.cpp
    src/autograd/nodes/sub_node.cpp
    src/autograd/nodes/relu_node.cpp
    src/autograd/nodes/matmul_node.cpp
    src/autograd/nodes/sum_node.cpp
    src/autograd/nodes/mean_node.cpp
    src/autograd/nodes/scalar_mul_node.cpp
    src/autograd/nodes/scalar_div_node.cpp

    src/nn/linear.cpp
    src/nn/sequential.cpp
    src/nn/relu.cpp
    src/nn/module.cpp
    src/nn/loss.cpp
    src/nn/transformer.cpp

    src/optim/optimizer.cpp
    src/optim/sgd.cpp
    src/optim/adamw.cpp
)

target_include_directories(mini_torch
    PUBLIC
    include
    include/metal-cpp
)

# linking required Apple frameworks
if(APPLE)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)

    target_link_libraries(mini_torch
        PRIVATE
        ${METAL_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
        ${QUARTZCORE_FRAMEWORK}
    )

    target_sources(mini_torch PRIVATE
        src/backend/metal/metal_context.cpp
        src/backend/metal/metal_ops.cpp
        src/backend/metal/transformer_ops.cpp
        src/backend/metal/metal_buffer_pool.cpp
    )

    add_executable(basic_metal_test
        tests/backend/metal/basic_metal_test.cpp
    )

    target_link_libraries(basic_metal_test PRIVATE
        mini_torch
    )

    add_executable(test_metal_storage
        tests/backend/metal/test_metal_storage.cpp
    )

    target_link_libraries(test_metal_storage PRIVATE
        mini_torch
    )

    add_executable(test_metal_tensor
        tests/backend/metal/test_metal_tensor.cpp
    )

    target_link_libraries(test_metal_tensor PRIVATE
        mini_torch
    )

    add_executable(test_metal_add
        tests/backend/metal/test_metal_add.cpp
    )

    target_link_libraries(test_metal_add PRIVATE
        mini_torch
    )

    add_executable(test_gpu_broadcasting
        tests/backend/metal/test_gpu_broadcasting.cpp
    )
    target_link_libraries(test_gpu_broadcasting PRIVATE
        mini_torch
    )

    add_executable(test_gpu_reduction
        tests/backend/metal/test_gpu_reduction.cpp
    )
    target_link_libraries(test_gpu_reduction PRIVATE
        mini_torch
    )

    add_executable(test_gpu_autograd
        tests/backend/metal/test_gpu_autograd.cpp
    )
    target_link_libraries(test_gpu_autograd PRIVATE
        mini_torch
    )


    add_executable(test_gpu_matmul
        tests/backend/metal/test_gpu_matmul.cpp
    )
    target_link_libraries(test_gpu_matmul PRIVATE
        mini_torch
    )
endif()

# Example program
add_executable(basic
    examples/basic.cpp
)

target_link_libraries(basic
    PRIVATE
    mini_torch
)

# Tests
enable_testing()

add_executable(test_sgd
    tests/optim/test_sgd.cpp
)

add_executable(test_tensor
    tests/core/test_tensor.cpp
)

add_executable(test_nodes
    tests/autograd/test_nodes.cpp
)
add_executable(test_broadcast
    tests/core/test_broadcast.cpp
)

add_executable(test_sequential
    tests/nn/test_sequential.cpp
)

add_executable(test_training_xor
    tests/integration/test_training_xor.cpp
)

add_executable(test_training_linear
    tests/integration/test_training_linear.cpp
)

add_executable(test_training_mnist
    tests/integration/test_training_mnist.cpp
)

add_executable(test_rev_top_autograd
    tests/autograd/test_rev_top_autograd.cpp
)

add_executable(test_tensor_views
    tests/core/test_tensor_views.cpp
)


target_link_libraries(test_sgd
    PRIVATE
    mini_torch
)

target_link_libraries(test_tensor
    PRIVATE
    mini_torch
)

target_link_libraries(test_nodes
    PRIVATE
    mini_torch
)

target_link_libraries(test_broadcast
    PRIVATE
    mini_torch
)

target_link_libraries(test_sequential
    PRIVATE
    mini_torch
)

target_link_libraries(test_training_xor
    PRIVATE
    mini_torch
)

target_link_libraries(test_training_linear
    PRIVATE
    mini_torch
)

target_link_libraries(test_training_mnist
    PRIVATE
    mini_torch
)

target_link_libraries(test_rev_top_autograd
    PRIVATE
    mini_torch
)

target_link_libraries(test_tensor_views
    PRIVATE
    mini_torch
)

add_test(
    NAME sgd_test
    COMMAND test_sgd
)

add_test(
    NAME tensor_test
    COMMAND test_tensor
)

add_test(
    NAME nodes_test
    COMMAND test_nodes
)

add_test(
    NAME broadcast_test
    COMMAND test_broadcast
)

add_test(
    NAME sequential_test
    COMMAND test_sequential
)

add_test(
    NAME training_xor_test
    COMMAND test_training_xor
)

add_test(
    NAME training_linear_test
    COMMAND test_training_linear
)

add_test(
    NAME training_mnist_test
    COMMAND test_training_mnist
)

add_test(
    NAME rev_top_autograd_test
    COMMAND test_rev_top_autograd
)

add_test(
    NAME tensor_views_test
    COMMAND test_tensor_views
)


add_executable(test_gpu_matmul_backward
    tests/backend/metal/test_gpu_matmul_backward.cpp
)

target_link_libraries(test_gpu_matmul_backward
    PRIVATE mini_torch
)

add_test(NAME gpu_matmul_backward_test
    COMMAND test_gpu_matmul_backward
)

add_executable(test_gpu_relu
    tests/backend/metal/test_gpu_relu.cpp
)

target_link_libraries(test_gpu_relu PRIVATE mini_torch)

add_test(NAME gpu_relu_test COMMAND test_gpu_relu)


add_executable(test_gpu_training_linear
    tests/integration/test_gpu_training_linear.cpp
)

target_link_libraries(test_gpu_training_linear
    PRIVATE mini_torch
)

add_test(NAME gpu_training_linear_test
    COMMAND test_gpu_training_linear
)



add_executable(test_gpu_training_mnist
    tests/integration/test_gpu_training_mnist.cpp
)

target_link_libraries(test_gpu_training_mnist
    PRIVATE mini_torch
)

add_test(NAME gpu_training_mnist_test
    COMMAND test_gpu_training_mnist
)

add_executable(
    test_metal_buffer_pool
    tests/backend/metal/test_metal_buffer_pool.cpp
)

target_link_libraries(
    test_metal_buffer_pool
    PRIVATE mini_torch
)

add_test(
    NAME metal_buffer_pool_test
    COMMAND test_metal_buffer_pool
)

set_tests_properties(
    training_linear_test
    training_mnist_test
    gpu_training_mnist_test
    PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)


get_property(all_tests DIRECTORY PROPERTY TESTS)

set_tests_properties(${all_tests} PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)


add_executable(test_transformer tests/nn/test_transformer.cpp)
target_link_libraries(test_transformer PRIVATE mini_torch)
add_test(NAME transformer_cpu_test COMMAND test_transformer --cpu)
set_tests_properties(transformer_cpu_test PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(APPLE)
    add_test(NAME transformer_metal_test COMMAND test_transformer --metal)
    set_tests_properties(transformer_metal_test PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()
add_executable(train_tinystories examples/train_tinystories.cpp)
target_link_libraries(train_tinystories PRIVATE mini_torch)
