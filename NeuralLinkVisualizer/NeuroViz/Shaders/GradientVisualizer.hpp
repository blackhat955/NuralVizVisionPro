//
//  GradientVisualizer.hpp
//  NeuroViz
//
//  Manages gradient flow particle spawning and visualization
//

#ifndef GradientVisualizer_hpp
#define GradientVisualizer_hpp

#include <simd/simd.h>
#include <vector>
#include "../Shaders/ShaderTypes.h"

namespace neuroviz {

class NeuralNetwork;
class NetworkLayout;

class GradientVisualizer {
public:
    GradientVisualizer();
    ~GradientVisualizer();
    
    // Spawn gradient particles from network gradients
    void spawnParticles(
        const NeuralNetwork& network,
        const NetworkLayout& layout,
        float deltaTime,
        float spawnRate = 1.0f
    );
    
    // Get particle data for GPU upload
    std::vector<ActivationParticle>& getParticles() { return m_particles; }
    const std::vector<ActivationParticle>& getParticles() const { return m_particles; }
    
    size_t getActiveParticleCount() const;
    
    // Settings
    void setMaxParticles(size_t max) { m_maxParticles = max; }
    void setParticleLifetime(float lifetime) { m_particleLifetime = lifetime; }
    void setColorScheme(int scheme);
    
    // Reset particles
    void clear();
    
private:
    std::vector<ActivationParticle> m_particles;
    size_t m_maxParticles;
    size_t m_nextParticleIndex;
    
    float m_particleLifetime;
    float m_particleSize;
    int m_colorScheme;
    
    // Particle spawning
    void spawnParticle(
        simd_float3 position,
        simd_float3 velocity,
        float gradientMagnitude
    );
    
    simd_float4 getGradientColor() const;
};

} // namespace neuroviz

#endif /* GradientVisualizer_hpp */
