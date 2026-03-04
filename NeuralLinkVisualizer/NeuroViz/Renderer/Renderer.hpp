#pragma once

#include <memory>
#include <simd/simd.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include "../Shaders/ShaderTypes.h"
#include "../Bridge/BridgeTypes.h"

namespace neuroviz {
    class NeuralNetwork;
    class NetworkLayout;
    class ActivationVisualizer;
    class GradientVisualizer;
    class WeightVisualizer;
    class MeshGenerator;
}

class LossLandscapeGenerator;
class SpatialInteraction;

class Renderer
{
public:
    // Constructor: Initializes the renderer with a Metal device.
    Renderer(id<MTLDevice> device);
    // Destructor: Cleans up resources.
    ~Renderer();

    // Renders a single frame into an externally-provided render encoder.
    void renderFrame(id<MTLRenderCommandEncoder> encoder,
                     const PerFrameUniforms& frameUniforms,
                     uint32_t viewCount);

    // --- State Updates from the App ---
    void setArchitecture(int type);
    void setTraining(bool active);
    void setVisualizationMode(int mode);
    void setColorScheme(int scheme);
    void updateHandInteraction(simd_float3 leftPinchPos, bool leftPinching,
                               simd_float3 rightPinchPos, bool rightPinching);

    // Retrieves the latest training metrics from the network.
    NVTrainingMetrics getTrainingMetrics() const;

private:
    // Metal objects
    id<MTLDevice> m_device;

    // Pipeline states for rendering different objects
    id<MTLRenderPipelineState> m_neuronPipeline;
    id<MTLRenderPipelineState> m_connectionPipeline;
    id<MTLRenderPipelineState> m_particlePipeline;
    id<MTLComputePipelineState> m_particleUpdateCompute;
    id<MTLDepthStencilState> m_depthState;

    // Mesh buffers from MeshGenerator
    id<MTLBuffer> m_sphereVertexBuffer;
    id<MTLBuffer> m_sphereIndexBuffer;
    id<MTLBuffer> m_cylinderVertexBuffer;
    id<MTLBuffer> m_cylinderIndexBuffer;

    // Instance buffers, populated per-frame
    id<MTLBuffer> m_neuronInstanceBuffer;
    id<MTLBuffer> m_connectionInstanceBuffer;
    id<MTLBuffer> m_particleBuffer;

    // Uniform buffers
    id<MTLBuffer> m_frameUniformBuffer;
    id<MTLBuffer> m_vizUniformBuffer;

    // C++ subsystems for managing logic
    std::unique_ptr<neuroviz::NeuralNetwork> m_pNetwork;
    std::unique_ptr<neuroviz::NetworkLayout> m_pLayout;
    std::unique_ptr<neuroviz::ActivationVisualizer> m_pActivationViz;
    std::unique_ptr<neuroviz::GradientVisualizer> m_pGradientViz;
    std::unique_ptr<neuroviz::WeightVisualizer> m_pWeightViz;
    std::unique_ptr<neuroviz::MeshGenerator> m_pMeshGen;
    std::unique_ptr<SpatialInteraction> m_pInteraction;

    // --- Runtime State ---
    bool m_isTraining = false;
    int m_vizMode = 3; // all
    int m_colorScheme = 0; // fire
    float m_time = 0.0f;
    uint32_t m_neuronCount = 0;
    uint32_t m_connectionCount = 0;
    uint32_t m_sphereIndexCount = 0;
    uint32_t m_cylinderIndexCount = 0;

    // --- Constants ---
    static constexpr uint32_t MAX_PARTICLES = 50000;
    static constexpr uint32_t MAX_NEURONS = 2048;
    static constexpr uint32_t MAX_CONNECTIONS = 65536;

    // --- Private Methods ---
    void buildPipelines();
    void buildBuffers();
    void buildNetwork(int architectureType);
    void updateInstanceData();
    void renderNeurons(id<MTLRenderCommandEncoder> encoder, uint32_t viewCount);
    void renderConnections(id<MTLRenderCommandEncoder> encoder, uint32_t viewCount);
    void stepTraining();
    void updateVisualizationUniforms();
};
