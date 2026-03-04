//
//  ActivationVisualizer.hpp
//  NeuroViz
//
//  Maps neuron activations to visual properties
//

#ifndef ActivationVisualizer_hpp
#define ActivationVisualizer_hpp

#include <simd/simd.h>
#include <vector>
#include "../Shaders/ShaderTypes.h"

namespace neuroviz {

class NeuralNetwork;

class ActivationVisualizer {
public:
    ActivationVisualizer();
    ~ActivationVisualizer();
    
    // Update visualization data from neural network state
    void update(const NeuralNetwork& network, float deltaTime);
    
    // Get neuron instance data for GPU upload
    const std::vector<NeuronInstance>& getNeuronInstances() const { 
        return m_neuronInstances; 
    }
    
    // Color mapping settings
    void setColorScheme(int scheme);
    void setBaseNeuronRadius(float radius) { m_baseNeuronRadius = radius; }
    
    // Layer coloring
    simd_float4 getLayerColor(size_t layerIndex, size_t totalLayers) const;
    
private:
    std::vector<NeuronInstance> m_neuronInstances;
    
    float m_baseNeuronRadius;
    int m_colorScheme; // 0=fire, 1=ocean, 2=matrix, 3=synthwave
    
    // Color mapping
    simd_float4 mapActivationToColor(float activation) const;
    float mapActivationToSize(float activation) const;
    simd_float4 interpolateColor(simd_float4 a, simd_float4 b, float t) const;
};

} // namespace neuroviz

#endif /* ActivationVisualizer_hpp */
