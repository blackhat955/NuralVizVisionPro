//
//  NetworkArchitectures.hpp
//  NeuroViz
//
//  Preset network architecture builders
//

#ifndef NetworkArchitectures_hpp
#define NetworkArchitectures_hpp

#include "NeuralNetwork.hpp"
#include "Layer.hpp"
#include "ActivationFunctions.hpp"
#include <memory>

namespace neuroviz {

enum class ArchitectureType {
    MLP,           // Multi-Layer Perceptron for MNIST
    CNN,           // Convolutional Neural Network
    Autoencoder,   // Autoencoder with bottleneck
    Transformer    // Single attention head visualization
};

class NetworkArchitectures {
public:
    // Build preset architectures
    static std::unique_ptr<NeuralNetwork> buildMLP();
    static std::unique_ptr<NeuralNetwork> buildCNN();
    static std::unique_ptr<NeuralNetwork> buildAutoencoder();
    static std::unique_ptr<NeuralNetwork> buildTransformer();
    
    // Build from type enum
    static std::unique_ptr<NeuralNetwork> build(ArchitectureType type);
    
    // Get architecture info
    static std::string getArchitectureName(ArchitectureType type);
    static std::string getArchitectureDescription(ArchitectureType type);
};

// MLP Architecture:
// Input: 784 (28×28 MNIST images flattened)
// Hidden 1: 128 neurons, ReLU
// Hidden 2: 64 neurons, ReLU
// Output: 10 neurons, Softmax
// Total: ~986 neurons
// Purpose: MNIST digit classification

// CNN Architecture:
// Input: 28×28×1
// Conv1: 8 filters, 3×3, ReLU → 26×26×8
// MaxPool: 2×2 → 13×13×8
// Conv2: 16 filters, 3×3, ReLU → 11×11×16
// MaxPool: 2×2 → 5×5×16 = 400
// Flatten: 400
// Dense: 64, ReLU
// Output: 10, Softmax
// Purpose: Image feature learning visualization

// Autoencoder Architecture:
// Encoder:
//   784 → 256 (ReLU)
//   256 → 64 (ReLU)
//   64 → 16 (bottleneck, ReLU)
// Decoder:
//   16 → 64 (ReLU)
//   64 → 256 (ReLU)
//   256 → 784 (Sigmoid)
// Purpose: Dimensionality reduction visualization

// Transformer Attention Architecture (simplified):
// Input: 8 tokens × 64 dimensions
// Q projection: 64 → 64
// K projection: 64 → 64
// V projection: 64 → 64
// Attention scores: 8 × 8 matrix
// Output projection: 64 → 64
// Purpose: Attention mechanism visualization

} // namespace neuroviz

#endif /* NetworkArchitectures_hpp */
