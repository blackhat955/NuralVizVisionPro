//
//  GradientVisualizer.cpp
//  NeuroViz
//
//  Implementation of gradient particle spawning
//

#include "../Shaders/GradientVisualizer.hpp"
#include "../NeuralNet/NeuralNetwork.hpp"
#include "../Visualization/NetworkLayout.hpp"
#include <cmath>
#include <random>

namespace neuroviz {

static std::mt19937 rng(std::random_device{}());
static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

GradientVisualizer::GradientVisualizer()
    : m_maxParticles(25000)
    , m_nextParticleIndex(0)
    , m_particleLifetime(0.8f) // Shorter than activation particles
    , m_particleSize(0.015f)    // Smaller particles
    , m_colorScheme(0)
{
    m_particles.resize(m_maxParticles);
    
    // Initialize all particles as dead
    for (auto& particle : m_particles) {
        particle.lifetime = 0.0f;
        particle.isActive = 0;
        particle.position = simd_make_float3(10000.0f, 10000.0f, 10000.0f);
    }
}

GradientVisualizer::~GradientVisualizer() {
}

// ============================================================================
// Particle Spawning
// ============================================================================

void GradientVisualizer::spawnParticles(
    const NeuralNetwork& network,
    const NetworkLayout& layout,
    float deltaTime,
    float spawnRate
) {
    size_t layerCount = network.getLayerCount();
    
    // Spawn particles flowing backward (from output to input layers)
    for (size_t layerIdx = layerCount - 1; layerIdx > 0; --layerIdx) {
        size_t neuronCount = network.getNeuronCount(layerIdx);
        
        for (size_t neuronIdx = 0; neuronIdx < neuronCount; ++neuronIdx) {
            float gradient = std::abs(network.getGradient(layerIdx, neuronIdx));
            
            // Only spawn if gradient is significant
            if (gradient < 0.1f) continue;
            
            // Spawn probability based on gradient magnitude and spawn rate
            float spawnProb = gradient * spawnRate * deltaTime * 10.0f;
            if (dist(rng) > spawnProb) continue;
            
            // Get neuron position
            simd_float3 targetPos = layout.getNeuronPosition(layerIdx, neuronIdx);
            
            // Spawn particles going to previous layer neurons
            size_t prevLayerCount = network.getNeuronCount(layerIdx - 1);
            
            // Pick a random source neuron from previous layer
            size_t sourceIdx = static_cast<size_t>(dist(rng) * prevLayerCount);
            simd_float3 sourcePos = layout.getNeuronPosition(layerIdx - 1, sourceIdx);
            
            // Velocity points backward (from current to previous layer)
            simd_float3 direction = simd_normalize(sourcePos - targetPos);
            float speed = 1.0f + gradient * 2.0f; // Faster for larger gradients
            simd_float3 velocity = direction * speed;
            
            // Add some randomness to velocity
            velocity.x += (dist(rng) - 0.5f) * 0.3f;
            velocity.y += (dist(rng) - 0.5f) * 0.3f;
            velocity.z += (dist(rng) - 0.5f) * 0.3f;
            
            spawnParticle(targetPos, velocity, gradient);
        }
    }
}

void GradientVisualizer::spawnParticle(
    simd_float3 position,
    simd_float3 velocity,
    float gradientMagnitude
) {
    // Find next available particle slot
    size_t attempts = 0;
    while (attempts < m_maxParticles) {
        ActivationParticle& particle = m_particles[m_nextParticleIndex];
        
        // Reuse dead particles
        if (particle.lifetime <= 0.0f) {
            particle.position = position;
            particle.velocity = velocity;
            particle.lifetime = m_particleLifetime;
            particle.size = m_particleSize * (0.7f + gradientMagnitude * 0.3f);
            particle.color = getGradientColor();
            particle.color.w = 1.0f;
            particle.isActive = 1;
            particle.sourceNeuron = 0;
            particle.targetNeuron = 0;
            particle.padding = 0.0f;
            
            m_nextParticleIndex = (m_nextParticleIndex + 1) % m_maxParticles;
            return;
        }
        
        m_nextParticleIndex = (m_nextParticleIndex + 1) % m_maxParticles;
        attempts++;
    }
    
    // If we get here, all particles are in use - just overwrite oldest
    ActivationParticle& particle = m_particles[m_nextParticleIndex];
    particle.position = position;
    particle.velocity = velocity;
    particle.lifetime = m_particleLifetime;
    particle.size = m_particleSize;
    particle.color = getGradientColor();
    particle.isActive = 1;
    
    m_nextParticleIndex = (m_nextParticleIndex + 1) % m_maxParticles;
}

// ============================================================================
// Utility Functions
// ============================================================================

size_t GradientVisualizer::getActiveParticleCount() const {
    size_t count = 0;
    for (const auto& particle : m_particles) {
        if (particle.lifetime > 0.0f && particle.isActive == 1) {
            count++;
        }
    }
    return count;
}

void GradientVisualizer::clear() {
    for (auto& particle : m_particles) {
        particle.lifetime = 0.0f;
        particle.isActive = 0;
    }
    m_nextParticleIndex = 0;
}

void GradientVisualizer::setColorScheme(int scheme) {
    m_colorScheme = scheme;
}

simd_float4 GradientVisualizer::getGradientColor() const {
    switch (m_colorScheme) {
        case 0: // Fire - Hot pink/magenta
            return simd_make_float4(1.0f, 0.3f, 0.7f, 1.0f);
            
        case 1: // Ocean - Bright aqua
            return simd_make_float4(0.4f, 1.0f, 0.9f, 1.0f);
            
        case 2: // Matrix - Bright green
            return simd_make_float4(0.3f, 1.0f, 0.4f, 1.0f);
            
        case 3: // Synthwave - Purple
            return simd_make_float4(0.8f, 0.4f, 1.0f, 1.0f);
            
        default:
            return simd_make_float4(1.0f, 0.5f, 1.0f, 1.0f);
    }
}

} // namespace neuroviz
