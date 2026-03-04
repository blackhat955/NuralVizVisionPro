/**
 * @file Renderer.mm
 * @brief Implementation of the main rendering class for NeuroViz.
 *
 * This file contains the core logic for the Metal-based rendering engine. It
 * manages the command queue, pipeline states, buffers, and the main render loop.
 * It also orchestrates the various subsystems like the neural network, visualization,
 * and interaction components.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <cstdlib>

#include "Renderer.hpp"
#include "RenderPipelines.hpp"
#include "../NeuralNet/NeuralNetwork.hpp"
#include "../NeuralNet/NetworkArchitectures.hpp"
#include "../Visualization/NetworkLayout.hpp"
#include "../Shaders/ActivationVisualizer.hpp"
#include "../Shaders/GradientVisualizer.hpp"
#include "../Shaders/WeightVisualizer.hpp"
#include "MeshGenerator.hpp"
#include "SpatialInteraction.hpp"

using namespace neuroviz;

/**
 * @brief Constructs the Renderer object.
 * @param device The Metal device to use for rendering.
 *
 * This constructor initializes the Metal device, creates visualization and interaction
 * subsystems, and then calls helper methods to build the necessary rendering
 * pipelines, buffers, and the initial neural network.
 */
Renderer::Renderer(id<MTLDevice> device)
{
    m_device = device;
    m_neuronPipeline = nil;
    m_connectionPipeline = nil;
    m_particlePipeline = nil;
    m_particleUpdateCompute = nil;
    m_depthState = nil;

    // Create mesh generator and build unit meshes
    m_pMeshGen = std::make_unique<MeshGenerator>(device);

    m_sphereVertexBuffer = m_pMeshGen->getUnitSphereVertexBuffer();
    m_sphereIndexBuffer = m_pMeshGen->getUnitSphereIndexBuffer();
    m_cylinderVertexBuffer = m_pMeshGen->getUnitCylinderVertexBuffer();
    m_cylinderIndexBuffer = m_pMeshGen->getUnitCylinderIndexBuffer();

    m_sphereIndexCount = static_cast<uint32_t>(m_pMeshGen->getUnitSphere().indexCount());
    m_cylinderIndexCount = static_cast<uint32_t>(m_pMeshGen->getUnitCylinder().indexCount());

    // Create visualization subsystems
    m_pActivationViz = std::make_unique<ActivationVisualizer>();
    m_pGradientViz = std::make_unique<GradientVisualizer>();
    m_pWeightViz = std::make_unique<WeightVisualizer>();
    m_pInteraction = std::make_unique<SpatialInteraction>();

    buildPipelines();
    buildBuffers();

    // Build default MLP network
    buildNetwork(0);
}

/**
 * @brief Destroys the Renderer object.
 *
 * C++ members are cleaned up via `std::unique_ptr`. Objective-C Metal objects
 * are managed by ARC (Automatic Reference Counting) and are released automatically.
 */
Renderer::~Renderer()
{
    // ARC handles Metal object cleanup
}

void Renderer::buildPipelines()
{
    id<MTLLibrary> library = [m_device newDefaultLibrary];
    if (!library) {
        NSLog(@"ERROR: Failed to create default Metal library");
        return;
    }
    
    NSLog(@"Metal library created successfully");
    NSLog(@"Available functions: %@", [library functionNames]);

    // Detect sample count (default to 1 for safety, SpatialRenderer handles MSAA externally)
    int sampleCount = 4;
    if (![m_device supports32BitMSAA] || ![m_device supportsTextureSampleCount:4]) {
        sampleCount = 1;
        NSLog(@"Using sample count: 1 (MSAA not supported)");
    } else {
        NSLog(@"Using sample count: 4");
    }
    
    int maxAmplification = 2; // stereo
    if (!m_device.supportsVertexAmplificationCount) {
        maxAmplification = 1;
        NSLog(@"Vertex amplification not supported, using count: 1");
    } else {
        NSLog(@"Using vertex amplification count: 2");
    }

    m_neuronPipeline = RenderPipelines::createNeuronPipeline(m_device, library, sampleCount, maxAmplification);
    if (!m_neuronPipeline) {
        NSLog(@"WARNING: Neuron pipeline is nil - neuron rendering will be disabled");
    }
    
    m_connectionPipeline = RenderPipelines::createConnectionPipeline(m_device, library, sampleCount, maxAmplification);
    if (!m_connectionPipeline) {
        NSLog(@"WARNING: Connection pipeline is nil - connection rendering will be disabled");
    }
    
    m_particlePipeline = RenderPipelines::createParticlePipeline(m_device, library, sampleCount, maxAmplification);
    if (!m_particlePipeline) {
        NSLog(@"WARNING: Particle pipeline is nil - particle rendering will be disabled");
    }
    
    m_particleUpdateCompute = RenderPipelines::createParticleComputePipeline(m_device, library);
    if (!m_particleUpdateCompute) {
        NSLog(@"WARNING: Particle compute pipeline is nil - particle updates will be disabled");
    }

    // Create depth stencil state (reverse-Z for visionOS)
    MTLDepthStencilDescriptor* depthDescriptor = [[MTLDepthStencilDescriptor alloc] init];
    depthDescriptor.depthCompareFunction = MTLCompareFunctionGreater;
    depthDescriptor.depthWriteEnabled = YES;
    m_depthState = [m_device newDepthStencilStateWithDescriptor:depthDescriptor];
}

void Renderer::buildBuffers()
{
    m_frameUniformBuffer = [m_device newBufferWithLength:sizeof(PerFrameUniforms)
                                                options:MTLResourceStorageModeShared];

    m_vizUniformBuffer = [m_device newBufferWithLength:sizeof(VisualizationUniforms)
                                              options:MTLResourceStorageModeShared];

    m_neuronInstanceBuffer = [m_device newBufferWithLength:sizeof(NeuronInstance) * MAX_NEURONS
                                                  options:MTLResourceStorageModeShared];

    m_connectionInstanceBuffer = [m_device newBufferWithLength:sizeof(ConnectionInstance) * MAX_CONNECTIONS
                                                      options:MTLResourceStorageModeShared];

    m_particleBuffer = [m_device newBufferWithLength:sizeof(ActivationParticle) * MAX_PARTICLES
                                            options:MTLResourceStorageModeShared];

    // Initialize visualization uniforms with fire scheme defaults
    updateVisualizationUniforms();
}

void Renderer::buildNetwork(int architectureType)
{
    auto archType = static_cast<ArchitectureType>(architectureType);
    m_pNetwork = NetworkArchitectures::build(archType);

    if (!m_pNetwork) {
        NSLog(@"Failed to build network architecture %d", architectureType);
        return;
    }

    // Compute 3D layout
    m_pLayout = std::make_unique<NetworkLayout>();
    m_pLayout->computeLayout(*m_pNetwork, archType);

    // Count neurons and connections
    auto& neuronPositions = m_pLayout->getAllNeuronPositions();
    auto& connections = m_pLayout->getAllConnections();

    m_neuronCount = static_cast<uint32_t>(std::min(neuronPositions.size(), static_cast<size_t>(MAX_NEURONS)));
    m_connectionCount = static_cast<uint32_t>(std::min(connections.size(), static_cast<size_t>(MAX_CONNECTIONS)));

    NSLog(@"Network built: %u neurons, %u connections", m_neuronCount, m_connectionCount);
}

void Renderer::updateInstanceData()
{
    if (!m_pNetwork || !m_pLayout) return;

    // --- Neuron instances ---
    m_pActivationViz->update(*m_pNetwork, 0.016f);
    auto& vizNeurons = m_pActivationViz->getNeuronInstances();
    auto& layoutPositions = m_pLayout->getAllNeuronPositions();

    NeuronInstance* neuronDst = static_cast<NeuronInstance*>(m_neuronInstanceBuffer.contents);
    uint32_t count = std::min(m_neuronCount, static_cast<uint32_t>(vizNeurons.size()));

    for (uint32_t i = 0; i < count; ++i) {
        neuronDst[i] = vizNeurons[i];
        if (i < layoutPositions.size()) {
            neuronDst[i].position = layoutPositions[i].position;
        }
    }
    m_neuronCount = count;

    // --- Connection instances ---
    m_pWeightViz->update(*m_pNetwork, *m_pLayout, 0.016f);
    auto& vizConnections = m_pWeightViz->getConnectionInstances();

    ConnectionInstance* connDst = static_cast<ConnectionInstance*>(m_connectionInstanceBuffer.contents);
    uint32_t connCount = static_cast<uint32_t>(std::min(vizConnections.size(), static_cast<size_t>(MAX_CONNECTIONS)));

    for (uint32_t i = 0; i < connCount; ++i) {
        connDst[i] = vizConnections[i];
    }
    m_connectionCount = connCount;
}

/**
 * @brief Encodes rendering commands for a single frame.
 * @param encoder The render command encoder to issue draw calls to.
 * @param frameUniforms Uniform data for the current frame (e.g., time, camera matrices).
 * @param viewCount The number of views to render (1 for mono, 2 for stereo).
 *
 * This is the core rendering method, called for every frame by the main application.
 * It performs the following steps:
 * 1. Updates internal time.
 * 2. If training is active, it performs one step of the neural network training.
 * 3. Updates the GPU instance buffers for neurons and connections from the network's state.
 * 4. Updates and binds uniform buffers.
 * 5. Encodes draw calls for neurons and connections.
 */
void Renderer::renderFrame(id<MTLRenderCommandEncoder> encoder,
                           const PerFrameUniforms& frameUniforms,
                           uint32_t viewCount)
{
    m_time += frameUniforms.deltaTime;

    // Training step
    if (m_isTraining) {
        stepTraining();
    }

    // Update GPU instance data from network state
    updateInstanceData();

    // Copy frame uniforms to buffer
    memcpy(m_frameUniformBuffer.contents, &frameUniforms, sizeof(PerFrameUniforms));

    // Update visualization uniforms with current time
    VisualizationUniforms* vizUniforms = static_cast<VisualizationUniforms*>(m_vizUniformBuffer.contents);
    vizUniforms->flowSpeed = 1.0f;
    vizUniforms->gradientFlowSpeed = 1.5f;
    vizUniforms->visualizationMode = static_cast<uint32_t>(m_vizMode);

    // Render neurons then connections
    renderNeurons(encoder, viewCount);
    renderConnections(encoder, viewCount);
}

void Renderer::renderNeurons(id<MTLRenderCommandEncoder> encoder, uint32_t viewCount)
{
    if (!m_neuronPipeline || m_neuronCount == 0 || m_sphereIndexCount == 0) return;

    [encoder pushDebugGroup:@"Render Neurons"];
    [encoder setRenderPipelineState:m_neuronPipeline];
    [encoder setDepthStencilState:m_depthState];
    [encoder setCullMode:MTLCullModeBack];
    [encoder setFrontFacingWinding:MTLWindingCounterClockwise];

    // Vertex buffers: buffer(0) = sphere mesh, buffer(1) = instances, buffer(2) = frame uniforms
    [encoder setVertexBuffer:m_sphereVertexBuffer offset:0 atIndex:0];
    [encoder setVertexBuffer:m_neuronInstanceBuffer offset:0 atIndex:1];
    [encoder setVertexBuffer:m_frameUniformBuffer offset:0 atIndex:2];

    // Fragment buffers: buffer(0) = viz uniforms, buffer(1) = frame uniforms
    [encoder setFragmentBuffer:m_vizUniformBuffer offset:0 atIndex:0];
    [encoder setFragmentBuffer:m_frameUniformBuffer offset:0 atIndex:1];

    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:m_sphereIndexCount
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:m_sphereIndexBuffer
                 indexBufferOffset:0
                     instanceCount:m_neuronCount];

    [encoder popDebugGroup];
}

void Renderer::renderConnections(id<MTLRenderCommandEncoder> encoder, uint32_t viewCount)
{
    if (!m_connectionPipeline || m_connectionCount == 0 || m_cylinderIndexCount == 0) return;

    [encoder pushDebugGroup:@"Render Connections"];
    [encoder setRenderPipelineState:m_connectionPipeline];
    [encoder setDepthStencilState:m_depthState];
    [encoder setCullMode:MTLCullModeNone]; // Connections visible from both sides

    // Vertex buffers: buffer(0) = cylinder mesh, buffer(1) = instances, buffer(2) = frame uniforms
    [encoder setVertexBuffer:m_cylinderVertexBuffer offset:0 atIndex:0];
    [encoder setVertexBuffer:m_connectionInstanceBuffer offset:0 atIndex:1];
    [encoder setVertexBuffer:m_frameUniformBuffer offset:0 atIndex:2];

    // Fragment buffers: buffer(0) = viz uniforms
    [encoder setFragmentBuffer:m_vizUniformBuffer offset:0 atIndex:0];

    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:m_cylinderIndexCount
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:m_cylinderIndexBuffer
                 indexBufferOffset:0
                     instanceCount:m_connectionCount];

    [encoder popDebugGroup];
}

void Renderer::stepTraining()
{
    if (!m_pNetwork) return;

    // Simple XOR-like training data for visualization
    static const float xorInputs[4][2] = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
    };
    static const float xorTargets[4] = { 0.0f, 1.0f, 1.0f, 0.0f };

    int idx = rand() % 4;

    // Create input tensor
    size_t inputSize = m_pNetwork->getNeuronCount(0);
    neuroviz::Tensor input(inputSize);
    input.zeros();
    float* inputData = input.data();
    for (size_t i = 0; i < std::min(size_t(2), inputSize); i++) {
        inputData[i] = xorInputs[idx][i];
    }

    // Create target tensor
    size_t lastLayer = m_pNetwork->getLayerCount() - 1;
    size_t outputSize = m_pNetwork->getNeuronCount(lastLayer);
    neuroviz::Tensor target(outputSize);
    target.zeros();
    target.data()[0] = xorTargets[idx];

    m_pNetwork->trainStep(input, target);
}

void Renderer::setArchitecture(int type)
{
    buildNetwork(type);
}

void Renderer::setTraining(bool active)
{
    m_isTraining = active;
}

void Renderer::setVisualizationMode(int mode)
{
    m_vizMode = mode;
    updateVisualizationUniforms();
}

void Renderer::setColorScheme(int scheme)
{
    m_colorScheme = scheme;
    if (m_pActivationViz) m_pActivationViz->setColorScheme(scheme);
    if (m_pWeightViz) m_pWeightViz->setColorScheme(scheme);
    if (m_pGradientViz) m_pGradientViz->setColorScheme(scheme);
    updateVisualizationUniforms();
}

void Renderer::updateHandInteraction(simd_float3 leftPinchPos, bool leftPinching,
                                     simd_float3 rightPinchPos, bool rightPinching)
{
    if (m_pInteraction) {
        m_pInteraction->updateHandInteraction(leftPinchPos, leftPinching, rightPinchPos, rightPinching);
    }
}

NVTrainingMetrics Renderer::getTrainingMetrics() const
{
    NVTrainingMetrics metrics = {};
    if (m_pNetwork) {
        metrics.loss = m_pNetwork->getCurrentLoss();
        metrics.accuracy = m_pNetwork->getCurrentAccuracy();
        metrics.epoch = static_cast<int>(m_pNetwork->getCurrentEpoch());
    }
    return metrics;
}

void Renderer::updateVisualizationUniforms()
{
    if (!m_vizUniformBuffer) return;

    VisualizationUniforms* viz = static_cast<VisualizationUniforms*>(m_vizUniformBuffer.contents);

    viz->visualizationMode = static_cast<uint32_t>(m_vizMode);
    viz->networkScale = 1.0f;
    viz->flowSpeed = 1.0f;
    viz->gradientFlowSpeed = 1.5f;
    viz->bloomIntensity = 0.8f;
    viz->particleScale = 1.0f;
    viz->showLossLandscape = 0;

    switch (m_colorScheme) {
        case 0: // Fire
            viz->activationLowColor = simd_make_float4(0.15f, 0.05f, 0.02f, 1.0f);
            viz->activationHighColor = simd_make_float4(1.0f, 0.6f, 0.2f, 1.0f);
            viz->positiveWeightColor = simd_make_float4(1.0f, 0.7f, 0.3f, 1.0f);
            viz->negativeWeightColor = simd_make_float4(0.8f, 0.2f, 0.1f, 1.0f);
            viz->gradientColor = simd_make_float4(1.0f, 0.3f, 0.8f, 1.0f);
            viz->glowColor = simd_make_float4(1.0f, 0.5f, 0.1f, 1.0f);
            break;
        case 1: // Ocean
            viz->activationLowColor = simd_make_float4(0.02f, 0.05f, 0.15f, 1.0f);
            viz->activationHighColor = simd_make_float4(0.2f, 0.8f, 1.0f, 1.0f);
            viz->positiveWeightColor = simd_make_float4(0.3f, 0.7f, 1.0f, 1.0f);
            viz->negativeWeightColor = simd_make_float4(0.7f, 0.2f, 0.4f, 1.0f);
            viz->gradientColor = simd_make_float4(0.5f, 0.3f, 1.0f, 1.0f);
            viz->glowColor = simd_make_float4(0.2f, 0.6f, 1.0f, 1.0f);
            break;
        case 2: // Matrix
            viz->activationLowColor = simd_make_float4(0.0f, 0.05f, 0.0f, 1.0f);
            viz->activationHighColor = simd_make_float4(0.3f, 1.0f, 0.4f, 1.0f);
            viz->positiveWeightColor = simd_make_float4(0.2f, 1.0f, 0.3f, 1.0f);
            viz->negativeWeightColor = simd_make_float4(1.0f, 0.3f, 0.2f, 1.0f);
            viz->gradientColor = simd_make_float4(0.1f, 0.8f, 0.2f, 1.0f);
            viz->glowColor = simd_make_float4(0.2f, 1.0f, 0.3f, 1.0f);
            break;
        case 3: // Synthwave
            viz->activationLowColor = simd_make_float4(0.08f, 0.02f, 0.15f, 1.0f);
            viz->activationHighColor = simd_make_float4(1.0f, 0.3f, 0.9f, 1.0f);
            viz->positiveWeightColor = simd_make_float4(0.4f, 0.3f, 1.0f, 1.0f);
            viz->negativeWeightColor = simd_make_float4(1.0f, 0.2f, 0.5f, 1.0f);
            viz->gradientColor = simd_make_float4(0.8f, 0.2f, 1.0f, 1.0f);
            viz->glowColor = simd_make_float4(0.6f, 0.2f, 1.0f, 1.0f);
            break;
        default:
            break;
    }
}
