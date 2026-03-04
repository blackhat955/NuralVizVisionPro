//
//  ShaderTypes.h
//  NeuroViz
//
//  Shared types between C++ code and Metal shaders
//

#ifndef NeuroViz_ShaderTypes_h
#define NeuroViz_ShaderTypes_h

#include <simd/simd.h>

#ifdef __METAL_VERSION__
#define CONSTANT constant
#define DEVICE device
#else
#define CONSTANT const
#define DEVICE
#include <stdint.h>
#endif

// Camera uniforms for a single view (eye)
struct CameraUniforms {
    simd_float4x4 viewMatrix;
    simd_float4x4 projectionMatrix;
    simd_float4x4 viewProjectionMatrix;
    simd_float3 cameraPosition;
    float time;
};

// Per-frame uniforms passed to all shaders
struct PerFrameUniforms {
    CameraUniforms camera[2];     // [0] = left eye, [1] = right eye (or mono)
    float deltaTime;
    float totalTime;
    uint32_t viewCount;           // 1 on simulator, 2 on device
    uint32_t frameIndex;
};

// Instance data for a single neuron
struct NeuronInstance {
    simd_float3 position;         // 3D world position
    float radius;                 // base radius in meters
    float activation;             // current activation value 0.0–1.0
    float gradient;               // current gradient magnitude
    simd_float4 baseColor;        // base color based on layer
    uint32_t layerIndex;
    uint32_t neuronIndex;
    uint32_t isSelected;          // 1 if user is inspecting this neuron
    float padding;
};

// Instance data for a single connection (weight) between neurons
struct ConnectionInstance {
    simd_float3 startPos;         // from neuron position
    float padding0;
    simd_float3 endPos;           // to neuron position
    float weight;                 // current weight value
    float gradient;               // current gradient through this connection
    float thickness;              // visual thickness (mapped from |weight|)
    float padding1;
    float padding2;
    simd_float4 color;            // color (positive=blue, negative=red, etc.)
};

// Activation particle (forward pass visualization)
struct ActivationParticle {
    simd_float3 position;
    float size;
    simd_float3 velocity;
    float lifetime;               // remaining life 0.0–1.0
    simd_float4 color;
    uint32_t sourceNeuron;
    uint32_t targetNeuron;
    uint32_t isActive;            // 1 if particle is alive
    float padding;
};

// Gradient flow particle (backward pass visualization)
struct GradientParticle {
    simd_float3 position;
    float size;
    simd_float3 velocity;
    float lifetime;               // remaining life 0.0–1.0
    simd_float4 color;
    uint32_t sourceNeuron;        // in gradient flow, this is the "from" in backprop
    uint32_t targetNeuron;        // the "to" in backprop (reversed from forward)
    uint32_t isActive;
    float intensity;              // gradient magnitude
};

// Vertex data for loss landscape mesh
struct LossLandscapeVertex {
    simd_float3 position;
    float lossValue;              // for color mapping
    simd_float3 normal;
    float padding;
    simd_float2 texCoord;
    simd_float2 padding2;
};

// Visualization color scheme uniforms
struct VisualizationUniforms {
    simd_float4 activationLowColor;    // color when activation ≈ 0
    simd_float4 activationHighColor;   // color when activation ≈ 1
    simd_float4 positiveWeightColor;   // positive weights
    simd_float4 negativeWeightColor;   // negative weights
    simd_float4 gradientColor;         // gradient flow color
    simd_float4 glowColor;             // bloom/glow tint
    float bloomIntensity;
    float particleScale;
    uint32_t visualizationMode;        // 0=activations, 1=gradients, 2=weights, 3=all
    float networkScale;                // overall scale factor for the network
    float flowSpeed;                   // animation speed for flowing effects
    float gradientFlowSpeed;           // gradient particle flow speed
    uint32_t showLossLandscape;        // 1 if loss landscape should be rendered
    float padding;
};

// Standard vertex input for mesh rendering
struct MeshVertex {
    simd_float3 position;
    simd_float3 normal;
    simd_float2 texCoord;
    simd_float4 color;
};

// Metal-only vertex shader output structs (use [[position]] attribute)
#ifdef __METAL_VERSION__

// Vertex shader output for neuron rendering
struct NeuronVertexOut {
    simd_float4 position [[position]];
    simd_float3 worldPosition;
    simd_float3 worldNormal;
    float activation;
    float gradient;
    simd_float4 baseColor;
    uint32_t isSelected;
    uint32_t layerIndex;
    float time;
};

// Vertex shader output for connection rendering
struct ConnectionVertexOut {
    simd_float4 position [[position]];
    simd_float3 worldPosition;
    simd_float3 worldNormal;
    float weight;
    float gradient;
    float texCoordV;              // 0.0 at start, 1.0 at end (for flow animation)
    simd_float4 color;
    float time;
};

// Vertex shader output for particle rendering
struct ParticleVertexOut {
    simd_float4 position [[position]];
    simd_float2 texCoord;
    simd_float4 color;
    float lifetime;
    float size;
};

// Vertex shader output for loss landscape
struct LossLandscapeVertexOut {
    simd_float4 position [[position]];
    simd_float3 worldPosition;
    simd_float3 worldNormal;
    float lossValue;
    simd_float2 texCoord;
};

#endif // __METAL_VERSION__

#endif /* NeuroViz_ShaderTypes_h */
