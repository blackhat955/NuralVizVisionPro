#pragma once

#include <Metal/Metal.hpp>

class MeshGenerator
{
public:
    static MTL::Buffer* createSphere(MTL::Device* pDevice, int sectors, int stacks);
    static MTL::Buffer* createCylinder(MTL::Device* pDevice, int segments);
};
