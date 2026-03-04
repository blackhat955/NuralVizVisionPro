#pragma once

#include <simd/simd.h>

class Camera
{
public:
    simd_float4x4 getViewMatrix();
    simd_float4x4 getProjectionMatrix();
    void update(simd_float4x4 transform, simd_float4x4 projection);

private:
    simd_float4x4 m_viewMatrix;
    simd_float4x4 m_projectionMatrix;
};
