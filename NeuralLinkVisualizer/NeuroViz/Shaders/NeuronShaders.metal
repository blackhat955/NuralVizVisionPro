#include <metal_stdlib>
#include "ShaderTypes.h"

using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float3 worldNormal;
    float activation;
    float gradient;
    float4 baseColor;
    uint isSelected;
};

[[vertex]]
VertexOut neuron_vertex(const device packed_float3* vertex_array [[buffer(0)]],
                        const device NeuronInstance* instance_array [[buffer(1)]],
                        const device PerFrameUniforms& frame_uniforms [[buffer(2)]],
                        uint vertex_id [[vertex_id]],
                        uint instance_id [[instance_id]],
                        uint amplification_id [[amplification_id]])
{
    VertexOut out;
    const device NeuronInstance& instance = instance_array[instance_id];
    
    float scale = instance.radius * (1.0 + instance.activation * 0.5);
    
    float4 world_pos = float4(vertex_array[vertex_id] * scale + instance.position, 1.0);
    
    out.position = frame_uniforms.camera[amplification_id].viewProjectionMatrix * world_pos;
    out.worldNormal = vertex_array[vertex_id];
    out.activation = instance.activation;
    out.gradient = instance.gradient;
    out.baseColor = instance.baseColor;
    out.isSelected = instance.isSelected;
    
    return out;
}

[[fragment]]
float4 neuron_fragment(VertexOut in [[stage_in]],
                       const device VisualizationUniforms& viz_uniforms [[buffer(1)]])
{
    float3 light_dir = normalize(float3(1.0, 1.0, 1.0));
    float diffuse = max(0.0, dot(in.worldNormal, light_dir));
    
    float4 color = mix(viz_uniforms.activationLowColor, viz_uniforms.activationHighColor, in.activation);
    
    if (in.isSelected == 1) {
        // Add a pulsing ring for selected neurons
    }
    
    return color * diffuse;
}
