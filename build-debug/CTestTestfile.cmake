# CMake generated Testfile for 
# Source directory: /Users/ishaan/Projects/mini-torch
# Build directory: /Users/ishaan/Projects/mini-torch/build-debug
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[sgd_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_sgd")
set_tests_properties([=[sgd_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;180;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[tensor_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_tensor")
set_tests_properties([=[tensor_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;185;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[nodes_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_nodes")
set_tests_properties([=[nodes_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;190;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[broadcast_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_broadcast")
set_tests_properties([=[broadcast_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;195;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[sequential_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_sequential")
set_tests_properties([=[sequential_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;200;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[training_xor_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_training_xor")
set_tests_properties([=[training_xor_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;205;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[training_linear_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_training_linear")
set_tests_properties([=[training_linear_test]=] PROPERTIES  WORKING_DIRECTORY "/Users/ishaan/Projects/mini-torch" _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;210;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
add_test([=[training_mnist_test]=] "/Users/ishaan/Projects/mini-torch/build-debug/test_training_mnist")
set_tests_properties([=[training_mnist_test]=] PROPERTIES  WORKING_DIRECTORY "/Users/ishaan/Projects/mini-torch" _BACKTRACE_TRIPLES "/Users/ishaan/Projects/mini-torch/CMakeLists.txt;215;add_test;/Users/ishaan/Projects/mini-torch/CMakeLists.txt;0;")
