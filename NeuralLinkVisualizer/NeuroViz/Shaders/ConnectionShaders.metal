//
//  ConnectionShaders.metal
//  NeuroViz
//
//  Renders connections between neurons as oriented cylinders
//

#include <metal_stdlib>
#include "ShaderTypes.h"

using namespace metal;

struct VertexIn {
    float3 position [[attribute(0)]];
    float3 normal   [[attribute(1)]];
    float2 texCoord [[attribute(2)]];
};

// Build a rotation matrix that aligns the Z-axis with a given direction
static float3x3 alignZToDirection(float3 dir) {
    // Handle degenerate case where dir ≈ Z
    float3 up = abs(dir.z) < 0.999f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 right = normalize(cross(up, dir));
    float3 correctedUp = cross(dir, right);
    // Column-major: columns are right, up, dir
    return float3x3(right, correctedUp, dir);
}

[[vertex]]
ConnectionVertexOut connection_vertex(
    VertexIn in [[stage_in]],
    constant ConnectionInstance* instances [[buffer(1)]],
    constant PerFrameUniforms& frameUniforms [[buffer(2)]],
    uint instanceId [[instance_id]],
    uint amplificationId [[amplification_id]]
) {
    ConnectionVertexOut out;

    constant ConnectionInstance& inst = instances[instanceId];

    float3 startPos = inst.startPos;
    float3 endPos = inst.endPos;
    float3 diff = endPos - startPos;
    float len = length(diff);

    if (len < 0.0001f) {
        // Degenerate connection — collapse to zero
        out.position = float4(0, 0, 0, 1);
        out.worldPosition = float3(0);
        out.worldNormal = float3(0, 1, 0);
        out.weight = 0;
        out.gradient = 0;
        out.texCoordV = 0;
        out.color = float4(0);
        out.time = 0;
        return out;
    }

    float3 dir = diff / len;
    float3x3 rotation = alignZToDirection(dir);

    // Unit cylinder: XY is radius, Z goes from -0.5 to +0.5
    // Scale XY by thickness, Z by connection length
    float3 scaled = float3(
        in.position.x * inst.thickness,
        in.position.y * inst.thickness,
        in.position.z * len
    );

    // Rotate and translate — midpoint of cylinder at midpoint of connection
    float3 midpoint = (startPos + endPos) * 0.5f;
    float3 worldPos = rotation * scaled + midpoint;

    // Transform normal
    float3 worldNormal = normalize(rotation * in.normal);

    // Camera transform
    constant CameraUniforms& camera = frameUniforms.camera[amplificationId];
    out.position = camera.viewProjectionMatrix * float4(worldPos, 1.0);

    out.worldPosition = worldPos;
    out.worldNormal = worldNormal;
    out.weight = inst.weight;
    out.gradient = inst.gradient;
    out.texCoordV = in.texCoord.y; // 0 at start, 1 at end
    out.color = inst.color;
    out.time = frameUniforms.totalTime;

    return out;
}

[[fragment]]
float4 connection_fragment(
    ConnectionVertexOut in [[stage_in]],
    constant VisualizationUniforms& vizUniforms [[buffer(0)]]
) {
    float3 baseColor = in.color.rgb;

    // Animated flow effect along the connection
    float flowSpeed = vizUniforms.flowSpeed;
    float flow = fract(in.texCoordV * 3.0 - in.time * flowSpeed);
    float pulse = smoothstep(0.0, 0.15, flow) * smoothstep(0.4, 0.25, flow);

    // Simple diffuse shading
    float3 N = normalize(in.worldNormal);
    float3 L = normalize(float3(1.0, 1.0, 1.0));
    float NdotL = max(dot(N, L), 0.3);

    float3 litColor = baseColor * NdotL;

    // Add flow pulse
    litColor += baseColor * pulse * 0.5;

    // Alpha based on weight magnitude
    float alpha = clamp(abs(in.weight) * 2.0 + 0.1, 0.1, 0.9);

    return float4(litColor, alpha);
}
