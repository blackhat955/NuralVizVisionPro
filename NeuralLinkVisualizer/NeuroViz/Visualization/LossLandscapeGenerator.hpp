#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../NeuralNet/NeuralNetwork.hpp"

class LossLandscapeGenerator
{
public:
    id<MTLBuffer> generate(id<MTLDevice> device, const neuroviz::NeuralNetwork& network);
};
