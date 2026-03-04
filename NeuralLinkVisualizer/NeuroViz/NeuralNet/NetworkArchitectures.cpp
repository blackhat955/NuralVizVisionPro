//
//  NetworkArchitectures.cpp
//  NeuroViz
//
//  Implementation of preset network architectures
//

#include "NetworkArchitectures.hpp"

namespace neuroviz {

// ============================================================================
// MLP Architecture for MNIST
// ============================================================================

std::unique_ptr<NeuralNetwork> NetworkArchitectures::buildMLP() {
    auto network = std::make_unique<NeuralNetwork>();
    
    // Input: 784 (28×28 flattened)
    // Hidden 1: 128 neurons with ReLU
    network->addLayer(std::make_unique<DenseLayer>(784, 128, ActivationType::ReLU));
    
    // Hidden 2: 64 neurons with ReLU
    network->addLayer(std::make_unique<DenseLayer>(128, 64, ActivationType::ReLU));
    
    // Output: 10 classes with Softmax
    network->addLayer(std::make_unique<DenseLayer>(64, 10, ActivationType::Softmax));
    
    // Compile with cross-entropy loss
    network->compile(LossType::CrossEntropy, 0.01f, 0.9f);
    
    return network;
}

// ============================================================================
// CNN Architecture for Image Processing
// ============================================================================

std::unique_ptr<NeuralNetwork> NetworkArchitectures::buildCNN() {
    auto network = std::make_unique<NeuralNetwork>();
    
    // Input: 28×28×1
    // Conv1: 8 filters, 3×3, ReLU → 26×26×8
    network->addLayer(std::make_unique<Conv2DLayer>(
        1,      // input channels
        8,      // output channels
        3,      // kernel size
        28,     // input height
        28,     // input width
        1,      // stride
        ActivationType::ReLU
    ));
    
    // MaxPool: 2×2 → 13×13×8
    network->addLayer(std::make_unique<MaxPool2DLayer>(
        2,      // pool size
        8,      // channels
        26,     // input height
        26,     // input width
        2       // stride
    ));
    
    // Conv2: 16 filters, 3×3, ReLU → 11×11×16
    network->addLayer(std::make_unique<Conv2DLayer>(
        8,      // input channels
        16,     // output channels
        3,      // kernel size
        13,     // input height
        13,     // input width
        1,      // stride
        ActivationType::ReLU
    ));
    
    // MaxPool: 2×2 → 5×5×16 = 400
    network->addLayer(std::make_unique<MaxPool2DLayer>(
        2,      // pool size
        16,     // channels
        11,     // input height
        11,     // input width
        2       // stride
    ));
    
    // Flatten: 5×5×16 = 400
    network->addLayer(std::make_unique<FlattenLayer>());
    
    // Dense: 64 neurons with ReLU
    network->addLayer(std::make_unique<DenseLayer>(400, 64, ActivationType::ReLU));
    
    // Output: 10 classes with Softmax
    network->addLayer(std::make_unique<DenseLayer>(64, 10, ActivationType::Softmax));
    
    // Compile with cross-entropy loss
    network->compile(LossType::CrossEntropy, 0.001f, 0.9f);
    
    return network;
}

// ============================================================================
// Autoencoder Architecture
// ============================================================================

std::unique_ptr<NeuralNetwork> NetworkArchitectures::buildAutoencoder() {
    auto network = std::make_unique<NeuralNetwork>();
    
    // Encoder
    // 784 → 256
    network->addLayer(std::make_unique<DenseLayer>(784, 256, ActivationType::ReLU));
    
    // 256 → 64
    network->addLayer(std::make_unique<DenseLayer>(256, 64, ActivationType::ReLU));
    
    // 64 → 16 (bottleneck)
    network->addLayer(std::make_unique<DenseLayer>(64, 16, ActivationType::ReLU));
    
    // Decoder
    // 16 → 64
    network->addLayer(std::make_unique<DenseLayer>(16, 64, ActivationType::ReLU));
    
    // 64 → 256
    network->addLayer(std::make_unique<DenseLayer>(64, 256, ActivationType::ReLU));
    
    // 256 → 784 (reconstruction)
    network->addLayer(std::make_unique<DenseLayer>(256, 784, ActivationType::Sigmoid));
    
    // Compile with MSE loss (reconstruction error)
    network->compile(LossType::MeanSquaredError, 0.001f, 0.9f);
    
    return network;
}

// ============================================================================
// Transformer Attention Head (Simplified)
// ============================================================================

std::unique_ptr<NeuralNetwork> NetworkArchitectures::buildTransformer() {
    auto network = std::make_unique<NeuralNetwork>();
    
    // Simplified transformer attention visualization
    // We'll simulate a single attention head
    
    // Input: sequence of 8 tokens, each 64-dimensional
    // Total input: 8 × 64 = 512
    
    // Query projection: 512 → 64
    network->addLayer(std::make_unique<DenseLayer>(512, 64, ActivationType::None));
    
    // Key projection: 64 → 64
    network->addLayer(std::make_unique<DenseLayer>(64, 64, ActivationType::None));
    
    // Value projection: 64 → 64
    network->addLayer(std::make_unique<DenseLayer>(64, 64, ActivationType::None));
    
    // Attention scores (this is simplified - real attention is more complex)
    // We'll use a softmax to show attention weights
    network->addLayer(std::make_unique<DenseLayer>(64, 64, ActivationType::Softmax));
    
    // Output projection: 64 → 64
    network->addLayer(std::make_unique<DenseLayer>(64, 64, ActivationType::None));
    
    // For visualization purposes, final output layer
    network->addLayer(std::make_unique<DenseLayer>(64, 8, ActivationType::Softmax));
    
    // Compile with cross-entropy loss
    network->compile(LossType::CrossEntropy, 0.001f, 0.9f);
    
    return network;
}

// ============================================================================
// Factory Method
// ============================================================================

std::unique_ptr<NeuralNetwork> NetworkArchitectures::build(ArchitectureType type) {
    switch (type) {
        case ArchitectureType::MLP:
            return buildMLP();
        case ArchitectureType::CNN:
            return buildCNN();
        case ArchitectureType::Autoencoder:
            return buildAutoencoder();
        case ArchitectureType::Transformer:
            return buildTransformer();
        default:
            return buildMLP();
    }
}

// ============================================================================
// Architecture Information
// ============================================================================

std::string NetworkArchitectures::getArchitectureName(ArchitectureType type) {
    switch (type) {
        case ArchitectureType::MLP:
            return "Multi-Layer Perceptron";
        case ArchitectureType::CNN:
            return "Convolutional Neural Network";
        case ArchitectureType::Autoencoder:
            return "Autoencoder";
        case ArchitectureType::Transformer:
            return "Transformer Attention";
        default:
            return "Unknown";
    }
}

std::string NetworkArchitectures::getArchitectureDescription(ArchitectureType type) {
    switch (type) {
        case ArchitectureType::MLP:
            return "3-layer MLP (784→128→64→10) for MNIST digit classification";
        case ArchitectureType::CNN:
            return "CNN with 2 conv layers and pooling for image feature learning";
        case ArchitectureType::Autoencoder:
            return "Encoder-decoder (784→256→64→16→64→256→784) for dimensionality reduction";
        case ArchitectureType::Transformer:
            return "Single attention head for sequence processing visualization";
        default:
            return "";
    }
}

} // namespace neuroviz
