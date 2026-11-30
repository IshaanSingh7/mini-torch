#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include "mini_torch/backend/metal/metal_context.h"
#include <iostream>
#include <fstream>
#include <sstream>

metal_context::metal_context()
{
    device_ = MTL::CreateSystemDefaultDevice();
    if (!device_)
    {
        throw std::runtime_error("No Metal device found!");
    }

    queue_ = device_->newCommandQueue();
    if(!queue_){
        throw std::runtime_error("Command queue creation failed!");
    }


}

metal_context::~metal_context(){
    queue_->release();
    device_->release();
}

MTL::Device* metal_context::device() const {
    return device_;
}

MTL::CommandQueue* metal_context::queue() const{
    return queue_;
}

