#include <metal_stdlib>
#include "ShaderTypes.h"

using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float lossValue;
};

[[vertex]]
VertexOut loss_landscape_vertex(const device LossLandscapeVertex* vertex_array [[buffer(0)]],
                                const device PerFrameUniforms& frame_uniforms [[buffer(1)]],
                                uint vertex_id [[vertex_id]],
                                uint amplification_id [[amplification_id]])
{
    VertexOut out;
    const device LossLandscapeVertex& v = vertex_array[vertex_id];
    out.position = frame_uniforms.camera[amplification_id].viewProjectionMatrix * float4(v.position, 1.0);
    out.lossValue = v.lossValue;
    return out;
}

[[fragment]]
float4 loss_landscape_fragment(VertexOut in [[stage_in]])
{
    // Color based on loss value
    return float4(in.lossValue, 1.0 - in.lossValue, 0.0, 1.0);
}
