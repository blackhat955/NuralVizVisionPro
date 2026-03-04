//
//  ActivationParticles.metal
//  NeuroViz
//
//  Compute, vertex, and fragment shaders for activation particle visualization
//

#include <metal_stdlib>
#include "ShaderTypes.h"

using namespace metal;

// ============================================================================
// Compute: Update particle positions and lifetimes
// ============================================================================

[[kernel]]
void activation_particle_compute_simple(
    device ActivationParticle* particles [[buffer(0)]],
    constant PerFrameUniforms& uniforms [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    device ActivationParticle& p = particles[id];
    if (p.isActive != 0 && p.lifetime > 0.0) {
        float dt = uniforms.deltaTime;
        p.position += p.velocity * dt;
        p.lifetime -= dt * 0.5; // Decay over ~2 seconds
        if (p.lifetime <= 0.0) {
            p.isActive = 0;
        }
    }
}

// ============================================================================
// Vertex: Billboard quads from particle data
// ============================================================================

[[vertex]]
ParticleVertexOut activation_particle_vertex(
    constant ActivationParticle* particles [[buffer(0)]],
    constant PerFrameUniforms& frameUniforms [[buffer(1)]],
    uint vertexId [[vertex_id]],
    uint instanceId [[instance_id]],
    uint amplificationId [[amplification_id]]
) {
    ParticleVertexOut out;

    constant ActivationParticle& particle = particles[instanceId];

    // Skip inactive particles
    if (particle.isActive == 0 || particle.lifetime <= 0.0) {
        out.position = float4(0, 0, 0, 0);
        out.texCoord = float2(0);
        out.color = float4(0);
        out.lifetime = 0;
        out.size = 0;
        return out;
    }

    // Generate billboard quad corners (2 triangles = 6 vertices)
    // Vertex order: 0-1-2, 2-1-3 forming a quad
    float2 offsets[6] = {
        float2(-1, -1), float2(1, -1), float2(-1, 1),
        float2(-1,  1), float2(1, -1), float2( 1, 1)
    };
    float2 texCoords[6] = {
        float2(0, 0), float2(1, 0), float2(0, 1),
        float2(0, 1), float2(1, 0), float2(1, 1)
    };

    float2 offset = offsets[vertexId % 6];
    float2 tc = texCoords[vertexId % 6];

    constant CameraUniforms& camera = frameUniforms.camera[amplificationId];

    // Billboard: extract right and up from view matrix inverse
    // viewMatrix columns: right(0), up(1), forward(2)
    // Since viewMatrix = inverse(camera transform), we use the transpose of the rotation part
    float3 right = float3(camera.viewMatrix[0][0], camera.viewMatrix[1][0], camera.viewMatrix[2][0]);
    float3 up = float3(camera.viewMatrix[0][1], camera.viewMatrix[1][1], camera.viewMatrix[2][1]);

    float size = particle.size * particle.lifetime; // Fade size with lifetime
    float3 worldPos = particle.position + (right * offset.x + up * offset.y) * size;

    out.position = camera.viewProjectionMatrix * float4(worldPos, 1.0);
    out.texCoord = tc;
    out.color = particle.color * particle.lifetime; // Fade alpha with lifetime
    out.lifetime = particle.lifetime;
    out.size = size;

    return out;
}

// ============================================================================
// Fragment: Soft circular sprite
// ============================================================================

[[fragment]]
float4 activation_particle_fragment(
    ParticleVertexOut in [[stage_in]]
) {
    // Soft circle
    float2 centered = in.texCoord * 2.0 - 1.0;
    float dist = length(centered);
    float alpha = smoothstep(1.0, 0.3, dist);

    // Core brightness
    float core = smoothstep(0.5, 0.0, dist) * 0.5;

    float3 color = in.color.rgb + core;

    return float4(color, alpha * in.color.a * in.lifetime);
}
