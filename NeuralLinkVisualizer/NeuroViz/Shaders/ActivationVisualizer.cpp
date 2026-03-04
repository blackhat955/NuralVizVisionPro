//
//  ActivationVisualizer.cpp
//  NeuroViz
//
//  Implementation of activation-to-visual mapping
//

#include "ActivationVisualizer.hpp"
#include "../NeuralNet/NeuralNetwork.hpp"
#include "../Visualization/NetworkLayout.hpp"
#include <cmath>

namespace neuroviz {

ActivationVisualizer::ActivationVisualizer()
    : m_baseNeuronRadius(0.03f) // 3cm radius
    , m_colorScheme(0) // Fire scheme by default
{
}

ActivationVisualizer::~ActivationVisualizer() {
}

// ============================================================================
// Update Visualization Data
// ============================================================================

void ActivationVisualizer::update(const NeuralNetwork& network, float deltaTime) {
    // Get network structure
    size_t layerCount = network.getLayerCount();
    size_t totalNeurons = network.getTotalNeurons();
    
    // Resize instance buffer if needed
    if (m_neuronInstances.size() != totalNeurons) {
        m_neuronInstances.resize(totalNeurons);
    }
    
    // Fill neuron instance data
    size_t neuronIndex = 0;
    for (size_t layerIdx = 0; layerIdx < layerCount; ++layerIdx) {
        size_t neuronCount = network.getNeuronCount(layerIdx);
        simd_float4 layerColor = getLayerColor(layerIdx, layerCount);
        
        for (size_t n = 0; n < neuronCount; ++n) {
            float activation = network.getActivation(layerIdx, n);
            float gradient = network.getGradient(layerIdx, n);
            
            NeuronInstance& instance = m_neuronInstances[neuronIndex];
            
            // Position is set by NetworkLayout - we just update visuals here
            // instance.position is set elsewhere
            
            instance.radius = m_baseNeuronRadius;
            instance.activation = std::max(0.0f, std::min(1.0f, activation));
            instance.gradient = gradient;
            instance.baseColor = layerColor;
            instance.layerIndex = static_cast<uint32_t>(layerIdx);
            instance.neuronIndex = static_cast<uint32_t>(n);
            instance.isSelected = 0; // Updated by interaction system
            instance.padding = 0.0f;
            
            neuronIndex++;
        }
    }
}

// ============================================================================
// Color Scheme Mapping
// ============================================================================

void ActivationVisualizer::setColorScheme(int scheme) {
    m_colorScheme = scheme;
}

simd_float4 ActivationVisualizer::getLayerColor(size_t layerIndex, size_t totalLayers) const {
    // Assign different hues to different layers for visual distinction
    float hue = static_cast<float>(layerIndex) / std::max(1.0f, static_cast<float>(totalLayers - 1));
    
    switch (m_colorScheme) {
        case 0: // Fire (warm tones)
            return interpolateColor(
                simd_make_float4(1.0f, 0.4f, 0.1f, 1.0f),  // Orange
                simd_make_float4(1.0f, 0.8f, 0.2f, 1.0f),  // Yellow
                hue
            );
            
        case 1: // Ocean (cool tones)
            return interpolateColor(
                simd_make_float4(0.1f, 0.4f, 0.8f, 1.0f),  // Deep blue
                simd_make_float4(0.2f, 0.8f, 1.0f, 1.0f),  // Cyan
                hue
            );
            
        case 2: // Matrix (green tones)
            return interpolateColor(
                simd_make_float4(0.1f, 0.6f, 0.2f, 1.0f),  // Dark green
                simd_make_float4(0.3f, 1.0f, 0.4f, 1.0f),  // Bright green
                hue
            );
            
        case 3: // Synthwave (neon)
            return interpolateColor(
                simd_make_float4(1.0f, 0.2f, 0.8f, 1.0f),  // Magenta
                simd_make_float4(0.3f, 0.3f, 1.0f, 1.0f),  // Blue
                hue
            );
            
        default:
            return simd_make_float4(0.7f, 0.7f, 0.7f, 1.0f);
    }
}

simd_float4 ActivationVisualizer::mapActivationToColor(float activation) const {
    // This is used for activation-specific coloring
    // Base layer colors are set by getLayerColor
    float clamped = std::max(0.0f, std::min(1.0f, activation));
    
    switch (m_colorScheme) {
        case 0: // Fire
            return interpolateColor(
                simd_make_float4(0.15f, 0.05f, 0.02f, 1.0f),  // Dark ember
                simd_make_float4(1.0f, 0.6f, 0.2f, 1.0f),     // Bright fire
                clamped
            );
            
        case 1: // Ocean
            return interpolateColor(
                simd_make_float4(0.02f, 0.05f, 0.15f, 1.0f),  // Dark water
                simd_make_float4(0.2f, 0.8f, 1.0f, 1.0f),     // Bright cyan
                clamped
            );
            
        case 2: // Matrix
            return interpolateColor(
                simd_make_float4(0.0f, 0.05f, 0.0f, 1.0f),    // Black
                simd_make_float4(0.3f, 1.0f, 0.4f, 1.0f),     // Neon green
                clamped
            );
            
        case 3: // Synthwave
            return interpolateColor(
                simd_make_float4(0.08f, 0.02f, 0.15f, 1.0f),  // Dark purple
                simd_make_float4(1.0f, 0.3f, 0.9f, 1.0f),     // Hot pink
                clamped
            );
            
        default:
            return simd_make_float4(clamped, clamped, clamped, 1.0f);
    }
}

float ActivationVisualizer::mapActivationToSize(float activation) const {
    // Size multiplier based on activation
    // Base size is m_baseNeuronRadius, this returns a scale factor
    return 1.0f + activation * 0.5f; // 1.0x to 1.5x size
}

simd_float4 ActivationVisualizer::interpolateColor(simd_float4 a, simd_float4 b, float t) const {
    return simd_make_float4(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t
    );
}

} // namespace neuroviz
