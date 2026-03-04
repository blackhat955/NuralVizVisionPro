//
//  WeightVisualizer.cpp
//  NeuroViz
//
//  Implementation of weight-to-connection mapping
//

#include "WeightVisualizer.hpp"
#include "../NeuralNet/NeuralNetwork.hpp"
#include "../Visualization/NetworkLayout.hpp"
#include <cmath>
#include <algorithm>

namespace neuroviz {

WeightVisualizer::WeightVisualizer()
    : m_baseThickness(0.005f) // 0.5cm base thickness
    , m_thicknessScale(1.0f)
    , m_colorScheme(0)
{
}

WeightVisualizer::~WeightVisualizer() {
}

// ============================================================================
// Update Connection Visualization
// ============================================================================

void WeightVisualizer::update(
    const NeuralNetwork& network,
    const NetworkLayout& layout,
    float deltaTime
) {
    m_connectionInstances.clear();
    
    size_t layerCount = network.getLayerCount();
    
    // Build connections between consecutive layers
    for (size_t layerIdx = 0; layerIdx < layerCount - 1; ++layerIdx) {
        size_t fromCount = network.getNeuronCount(layerIdx);
        size_t toCount = network.getNeuronCount(layerIdx + 1);
        
        for (size_t fromNeuron = 0; fromNeuron < fromCount; ++fromNeuron) {
            for (size_t toNeuron = 0; toNeuron < toCount; ++toNeuron) {
                // Get weight value
                float weight = network.getWeight(layerIdx, fromNeuron, toNeuron);
                float gradient = network.getWeightGradient(layerIdx, fromNeuron, toNeuron);
                
                // Get positions from layout
                simd_float3 startPos = layout.getNeuronPosition(layerIdx, fromNeuron);
                simd_float3 endPos = layout.getNeuronPosition(layerIdx + 1, toNeuron);
                
                // Create connection instance
                ConnectionInstance connection;
                connection.startPos = startPos;
                connection.padding0 = 0.0f;
                connection.endPos = endPos;
                connection.weight = weight;
                connection.gradient = gradient;
                connection.thickness = weightToThickness(weight);
                connection.color = weightToColor(weight);
                connection.padding1 = 0.0f;
                connection.padding2 = 0.0f;
                
                m_connectionInstances.push_back(connection);
            }
        }
    }
}

// ============================================================================
// Weight Mapping Functions
// ============================================================================

float WeightVisualizer::weightToThickness(float weight) const {
    // Map weight magnitude to thickness
    float magnitude = std::abs(weight);
    
    // Use logarithmic scaling for better visualization
    float scaled = std::log(1.0f + magnitude * 10.0f) / std::log(11.0f);
    
    // Clamp and scale
    float thickness = m_baseThickness * (0.2f + scaled * m_thicknessScale);
    
    // Minimum thickness for visibility
    return std::max(thickness, m_baseThickness * 0.1f);
}

simd_float4 WeightVisualizer::weightToColor(float weight) const {
    // Positive weights = blue/cyan
    // Negative weights = red/orange
    // Magnitude determines brightness
    
    float magnitude = std::abs(weight);
    float brightness = std::min(magnitude * 2.0f, 1.0f);
    
    simd_float4 positiveColor;
    simd_float4 negativeColor;
    
    switch (m_colorScheme) {
        case 0: // Fire
            positiveColor = simd_make_float4(1.0f, 0.7f, 0.3f, 1.0f);  // Gold
            negativeColor = simd_make_float4(0.8f, 0.2f, 0.1f, 1.0f); // Deep red
            break;
            
        case 1: // Ocean
            positiveColor = simd_make_float4(0.3f, 0.7f, 1.0f, 1.0f);  // Cyan
            negativeColor = simd_make_float4(0.7f, 0.2f, 0.4f, 1.0f); // Coral
            break;
            
        case 2: // Matrix
            positiveColor = simd_make_float4(0.2f, 1.0f, 0.3f, 1.0f);  // Green
            negativeColor = simd_make_float4(1.0f, 0.3f, 0.2f, 1.0f); // Red
            break;
            
        case 3: // Synthwave
            positiveColor = simd_make_float4(0.4f, 0.3f, 1.0f, 1.0f);  // Electric blue
            negativeColor = simd_make_float4(1.0f, 0.2f, 0.5f, 1.0f); // Hot pink
            break;
            
        default:
            positiveColor = simd_make_float4(0.3f, 0.5f, 0.8f, 1.0f);
            negativeColor = simd_make_float4(0.8f, 0.3f, 0.3f, 1.0f);
    }
    
    simd_float4 baseColor = (weight >= 0.0f) ? positiveColor : negativeColor;
    
    // Scale by brightness
    return simd_make_float4(
        baseColor.x * brightness,
        baseColor.y * brightness,
        baseColor.z * brightness,
        baseColor.w
    );
}

void WeightVisualizer::setColorScheme(int scheme) {
    m_colorScheme = scheme;
}

} // namespace neuroviz
