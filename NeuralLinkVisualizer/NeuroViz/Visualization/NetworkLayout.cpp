//
//  NetworkLayout.cpp
//  NeuroViz
//
//  Implementation of 3D network layout
//

#include "NetworkLayout.hpp"
#include <cmath>
#include <algorithm>

namespace neuroviz {

NetworkLayout::NetworkLayout()
    : m_networkCenter(simd_make_float3(0.0f, 1.5f, -3.0f))
    , m_networkBounds(simd_make_float3(2.0f, 2.0f, 6.0f))
    , m_architectureType(ArchitectureType::MLP)
{
}

NetworkLayout::~NetworkLayout() = default;

// ============================================================================
// Main Layout Function
// ============================================================================

void NetworkLayout::computeLayout(const NeuralNetwork& network, ArchitectureType architectureType) {
    m_architectureType = architectureType;
    m_neuronPositions.clear();
    m_connections.clear();
    m_layerCenters.clear();
    m_layerRadii.clear();
    
    switch (architectureType) {
        case ArchitectureType::MLP:
            layoutMLP(network);
            break;
        case ArchitectureType::CNN:
            layoutCNN(network);
            break;
        case ArchitectureType::Autoencoder:
            layoutAutoencoder(network);
            break;
        case ArchitectureType::Transformer:
            layoutTransformer(network);
            break;
    }
    
    computeBounds();
}

// ============================================================================
// MLP Layout: Layers arranged along Z-axis, neurons in circles
// ============================================================================

void NetworkLayout::layoutMLP(const NeuralNetwork& network) {
    size_t layerCount = network.getLayerCount();
    
    // Position layers along Z-axis
    float totalDepth = (layerCount - 1) * LAYER_SPACING;
    float startZ = m_networkCenter.z + totalDepth * 0.5f;
    
    for (size_t i = 0; i < layerCount; ++i) {
        size_t neuronCount = network.getNeuronCount(i);
        if (neuronCount == 0) continue;
        
        // Layer center position
        float z = startZ - i * LAYER_SPACING;
        simd_float3 layerCenter = simd_make_float3(
            m_networkCenter.x,
            m_networkCenter.y,
            z
        );
        
        m_layerCenters.push_back(layerCenter);
        
        // Compute radius based on neuron count
        float radius = std::sqrt(neuronCount * 0.01f);
        radius = std::clamp(radius, MIN_LAYER_RADIUS, MAX_LAYER_RADIUS);
        m_layerRadii.push_back(radius);
        
        // Arrange neurons in a circle
        arrangeLayerCircular(i, neuronCount, layerCenter, radius);
    }
    
    // Connect consecutive layers
    for (size_t i = 0; i < layerCount - 1; ++i) {
        connectLayers(network, i, i + 1);
    }
}

// ============================================================================
// CNN Layout: Feature maps as 2D grids
// ============================================================================

void NetworkLayout::layoutCNN(const NeuralNetwork& network) {
    size_t layerCount = network.getLayerCount();
    
    float totalDepth = (layerCount - 1) * LAYER_SPACING;
    float startZ = m_networkCenter.z + totalDepth * 0.5f;
    
    for (size_t i = 0; i < layerCount; ++i) {
        size_t neuronCount = network.getNeuronCount(i);
        if (neuronCount == 0) continue;
        
        float z = startZ - i * LAYER_SPACING;
        simd_float3 layerCenter = simd_make_float3(
            m_networkCenter.x,
            m_networkCenter.y,
            z
        );
        
        m_layerCenters.push_back(layerCenter);
        
        const Layer* layer = network.getLayer(i);
        
        if (layer->type() == LayerType::Conv2D) {
            // Arrange as 3D grid (channels × height × width)
            const Conv2DLayer* convLayer = static_cast<const Conv2DLayer*>(layer);
            size_t channels = convLayer->getOutputChannels();
            size_t height = convLayer->getOutputHeight();
            size_t width = convLayer->getOutputWidth();
            
            float radius = std::max(height, width) * 0.05f;
            m_layerRadii.push_back(radius);
            
            arrangeLayer3DGrid(i, channels, height, width, layerCenter, 0.05f);
            
        } else if (layer->type() == LayerType::MaxPool2D) {
            // Similar to conv layer
            size_t gridSize = std::sqrt(neuronCount);
            float radius = gridSize * 0.05f;
            m_layerRadii.push_back(radius);
            
            arrangeLayerGrid(i, neuronCount, layerCenter, radius, radius);
            
        } else {
            // Dense layers: circular arrangement
            float radius = std::sqrt(neuronCount * 0.01f);
            radius = std::clamp(radius, MIN_LAYER_RADIUS, MAX_LAYER_RADIUS);
            m_layerRadii.push_back(radius);
            
            arrangeLayerCircular(i, neuronCount, layerCenter, radius);
        }
    }
    
    // Connect layers (skip some connections for conv layers to reduce clutter)
    for (size_t i = 0; i < layerCount - 1; ++i) {
        connectLayers(network, i, i + 1);
    }
}

// ============================================================================
// Autoencoder Layout: Hourglass shape
// ============================================================================

void NetworkLayout::layoutAutoencoder(const NeuralNetwork& network) {
    size_t layerCount = network.getLayerCount();
    
    // Hourglass: layers get smaller toward bottleneck, then expand
    float totalDepth = (layerCount - 1) * LAYER_SPACING;
    float startZ = m_networkCenter.z + totalDepth * 0.5f;
    
    // Find bottleneck (smallest layer)
    size_t bottleneckIndex = 0;
    size_t minNeurons = network.getNeuronCount(0);
    for (size_t i = 1; i < layerCount; ++i) {
        size_t count = network.getNeuronCount(i);
        if (count < minNeurons) {
            minNeurons = count;
            bottleneckIndex = i;
        }
    }
    
    for (size_t i = 0; i < layerCount; ++i) {
        size_t neuronCount = network.getNeuronCount(i);
        if (neuronCount == 0) continue;
        
        float z = startZ - i * LAYER_SPACING;
        
        // Emphasize bottleneck by moving it slightly forward
        if (i == bottleneckIndex) {
            z += 0.2f;
        }
        
        simd_float3 layerCenter = simd_make_float3(
            m_networkCenter.x,
            m_networkCenter.y,
            z
        );
        
        m_layerCenters.push_back(layerCenter);
        
        // Radius proportional to neuron count (hourglass effect)
        float radius = std::sqrt(neuronCount * 0.01f);
        radius = std::clamp(radius, MIN_LAYER_RADIUS, MAX_LAYER_RADIUS);
        
        // Bottleneck gets smaller radius
        if (i == bottleneckIndex) {
            radius *= 0.7f;
        }
        
        m_layerRadii.push_back(radius);
        arrangeLayerCircular(i, neuronCount, layerCenter, radius);
    }
    
    // Connect layers
    for (size_t i = 0; i < layerCount - 1; ++i) {
        connectLayers(network, i, i + 1);
    }
}

// ============================================================================
// Transformer Layout: Q, K, V projections as columns
// ============================================================================

void NetworkLayout::layoutTransformer(const NeuralNetwork& network) {
    size_t layerCount = network.getLayerCount();
    
    // Arrange layers in a more horizontal layout
    float spacing = LAYER_SPACING * 0.8f;
    float totalWidth = (layerCount - 1) * spacing;
    float startX = m_networkCenter.x - totalWidth * 0.5f;
    
    for (size_t i = 0; i < layerCount; ++i) {
        size_t neuronCount = network.getNeuronCount(i);
        if (neuronCount == 0) continue;
        
        float x = startX + i * spacing;
        simd_float3 layerCenter = simd_make_float3(
            x,
            m_networkCenter.y,
            m_networkCenter.z
        );
        
        m_layerCenters.push_back(layerCenter);
        
        float radius = std::sqrt(neuronCount * 0.01f);
        radius = std::clamp(radius, MIN_LAYER_RADIUS, MAX_LAYER_RADIUS * 0.7f);
        m_layerRadii.push_back(radius);
        
        // Arrange as vertical columns
        arrangeLayerGrid(i, neuronCount, layerCenter, radius * 0.5f, radius * 2.0f);
    }
    
    // Connect layers
    for (size_t i = 0; i < layerCount - 1; ++i) {
        connectLayers(network, i, i + 1);
    }
}

// ============================================================================
// Arrangement Helpers
// ============================================================================

void NetworkLayout::arrangeLayerCircular(
    size_t layerIndex,
    size_t neuronCount,
    simd_float3 center,
    float radius
) {
    if (neuronCount == 1) {
        // Single neuron at center
        m_neuronPositions.push_back({
            center,
            layerIndex,
            0,
            BASE_NEURON_RADIUS
        });
        return;
    }
    
    // Arrange in circle
    float angleStep = 2.0f * M_PI / neuronCount;
    
    for (size_t i = 0; i < neuronCount; ++i) {
        float angle = i * angleStep;
        simd_float3 position = simd_make_float3(
            center.x + radius * std::cos(angle),
            center.y + radius * std::sin(angle),
            center.z
        );
        
        m_neuronPositions.push_back({
            position,
            layerIndex,
            i,
            BASE_NEURON_RADIUS
        });
    }
}

void NetworkLayout::arrangeLayerGrid(
    size_t layerIndex,
    size_t neuronCount,
    simd_float3 center,
    float width,
    float height
) {
    if (neuronCount == 0) return;
    
    // Arrange in 2D grid
    size_t gridWidth = std::ceil(std::sqrt(neuronCount));
    size_t gridHeight = (neuronCount + gridWidth - 1) / gridWidth;
    
    float cellWidth = width / gridWidth;
    float cellHeight = height / gridHeight;
    
    for (size_t i = 0; i < neuronCount; ++i) {
        size_t row = i / gridWidth;
        size_t col = i % gridWidth;
        
        simd_float3 position = simd_make_float3(
            center.x + (col - gridWidth * 0.5f) * cellWidth,
            center.y + (row - gridHeight * 0.5f) * cellHeight,
            center.z
        );
        
        m_neuronPositions.push_back({
            position,
            layerIndex,
            i,
            BASE_NEURON_RADIUS * 0.8f
        });
    }
}

void NetworkLayout::arrangeLayer3DGrid(
    size_t layerIndex,
    size_t channels,
    size_t height,
    size_t width,
    simd_float3 center,
    float scale
) {
    size_t neuronIndex = 0;
    
    for (size_t c = 0; c < channels; ++c) {
        // Offset each channel slightly in depth
        float channelZ = center.z + (c - channels * 0.5f) * scale * 2.0f;
        
        for (size_t h = 0; h < height; ++h) {
            for (size_t w = 0; w < width; ++w) {
                simd_float3 position = simd_make_float3(
                    center.x + (w - width * 0.5f) * scale,
                    center.y + (h - height * 0.5f) * scale,
                    channelZ
                );
                
                m_neuronPositions.push_back({
                    position,
                    layerIndex,
                    neuronIndex++,
                    BASE_NEURON_RADIUS * 0.6f
                });
            }
        }
    }
}

// ============================================================================
// Connection Generation
// ============================================================================

void NetworkLayout::connectLayers(
    const NeuralNetwork& network,
    size_t fromLayer,
    size_t toLayer
) {
    size_t fromCount = network.getNeuronCount(fromLayer);
    size_t toCount = network.getNeuronCount(toLayer);
    
    // For large layers, only connect a subset to avoid visual clutter
    size_t maxConnectionsPerNeuron = 50;
    size_t step = 1;
    
    if (fromCount * toCount > 10000) {
        // Too many connections, sample
        step = std::max(size_t(1), fromCount / maxConnectionsPerNeuron);
    }
    
    for (size_t i = 0; i < fromCount; i += step) {
        for (size_t j = 0; j < toCount; j += step) {
            ConnectionEndpoints conn;
            conn.start = getNeuronPosition(fromLayer, i);
            conn.end = getNeuronPosition(toLayer, j);
            conn.fromLayer = fromLayer;
            conn.fromNeuron = i;
            conn.toLayer = toLayer;
            conn.toNeuron = j;
            
            m_connections.push_back(conn);
        }
    }
}

// ============================================================================
// Position Queries
// ============================================================================

simd_float3 NetworkLayout::getNeuronPosition(size_t layerIndex, size_t neuronIndex) const {
    for (const auto& neuron : m_neuronPositions) {
        if (neuron.layerIndex == layerIndex && neuron.neuronIndex == neuronIndex) {
            return neuron.position;
        }
    }
    return simd_make_float3(0.0f, 0.0f, 0.0f);
}

ConnectionEndpoints NetworkLayout::getConnectionEndpoints(
    size_t fromLayer,
    size_t fromNeuron,
    size_t toLayer,
    size_t toNeuron
) const {
    ConnectionEndpoints conn;
    conn.start = getNeuronPosition(fromLayer, fromNeuron);
    conn.end = getNeuronPosition(toLayer, toNeuron);
    conn.fromLayer = fromLayer;
    conn.fromNeuron = fromNeuron;
    conn.toLayer = toLayer;
    conn.toNeuron = toNeuron;
    return conn;
}

simd_float3 NetworkLayout::getLayerCenter(size_t layerIndex) const {
    if (layerIndex < m_layerCenters.size()) {
        return m_layerCenters[layerIndex];
    }
    return m_networkCenter;
}

float NetworkLayout::getLayerRadius(size_t layerIndex) const {
    if (layerIndex < m_layerRadii.size()) {
        return m_layerRadii[layerIndex];
    }
    return MIN_LAYER_RADIUS;
}

// ============================================================================
// Bounds Computation
// ============================================================================

void NetworkLayout::computeBounds() {
    if (m_neuronPositions.empty()) {
        m_networkBounds = simd_make_float3(2.0f, 2.0f, 2.0f);
        return;
    }
    
    simd_float3 minPos = m_neuronPositions[0].position;
    simd_float3 maxPos = m_neuronPositions[0].position;
    
    for (const auto& neuron : m_neuronPositions) {
        minPos = simd_min(minPos, neuron.position);
        maxPos = simd_max(maxPos, neuron.position);
    }
    
    m_networkCenter = (minPos + maxPos) * 0.5f;
    m_networkBounds = maxPos - minPos;
}

} // namespace neuroviz
