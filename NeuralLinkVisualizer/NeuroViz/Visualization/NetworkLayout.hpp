//
//  NetworkLayout.hpp
//  NeuroViz
//
//  3D spatial layout of neural network visualization
//

#ifndef NetworkLayout_hpp
#define NetworkLayout_hpp

#include "../NeuralNet/NeuralNetwork.hpp"
#include "NetworkArchitectures.hpp"
#include <simd/simd.h>
#include <vector>

namespace neuroviz {

struct NeuronPosition {
    simd_float3 position;
    size_t layerIndex;
    size_t neuronIndex;
    float radius;
};

struct ConnectionEndpoints {
    simd_float3 start;
    simd_float3 end;
    size_t fromLayer;
    size_t fromNeuron;
    size_t toLayer;
    size_t toNeuron;
};

class NetworkLayout {
public:
    NetworkLayout();
    ~NetworkLayout();
    
    // Compute layout for a network
    void computeLayout(const NeuralNetwork& network, ArchitectureType architectureType);
    
    // Position queries
    simd_float3 getNeuronPosition(size_t layerIndex, size_t neuronIndex) const;
    ConnectionEndpoints getConnectionEndpoints(
        size_t fromLayer, size_t fromNeuron,
        size_t toLayer, size_t toNeuron
    ) const;
    
    simd_float3 getLayerCenter(size_t layerIndex) const;
    float getLayerRadius(size_t layerIndex) const;
    
    // All positions for GPU upload
    const std::vector<NeuronPosition>& getAllNeuronPositions() const { return m_neuronPositions; }
    const std::vector<ConnectionEndpoints>& getAllConnections() const { return m_connections; }
    
    // Bounds
    simd_float3 getNetworkCenter() const { return m_networkCenter; }
    simd_float3 getNetworkBounds() const { return m_networkBounds; }
    
private:
    std::vector<NeuronPosition> m_neuronPositions;
    std::vector<ConnectionEndpoints> m_connections;
    std::vector<simd_float3> m_layerCenters;
    std::vector<float> m_layerRadii;
    
    simd_float3 m_networkCenter;
    simd_float3 m_networkBounds;
    
    ArchitectureType m_architectureType;
    
    // Layout strategies
    void layoutMLP(const NeuralNetwork& network);
    void layoutCNN(const NeuralNetwork& network);
    void layoutAutoencoder(const NeuralNetwork& network);
    void layoutTransformer(const NeuralNetwork& network);
    
    // Helper functions
    void arrangeLayerCircular(
        size_t layerIndex,
        size_t neuronCount,
        simd_float3 center,
        float radius
    );
    
    void arrangeLayerGrid(
        size_t layerIndex,
        size_t neuronCount,
        simd_float3 center,
        float width,
        float height
    );
    
    void arrangeLayer3DGrid(
        size_t layerIndex,
        size_t channels,
        size_t height,
        size_t width,
        simd_float3 center,
        float scale
    );
    
    void connectLayers(
        const NeuralNetwork& network,
        size_t fromLayer,
        size_t toLayer
    );
    
    void computeBounds();
    
    // Constants
    static constexpr float LAYER_SPACING = 1.5f;      // meters between layers
    static constexpr float BASE_NEURON_RADIUS = 0.03f; // meters
    static constexpr float MIN_LAYER_RADIUS = 0.3f;   // meters
    static constexpr float MAX_LAYER_RADIUS = 1.2f;   // meters
};

} // namespace neuroviz

#endif /* NetworkLayout_hpp */
