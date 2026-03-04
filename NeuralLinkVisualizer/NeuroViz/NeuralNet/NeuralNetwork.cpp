//
//  NeuralNetwork.cpp
//  NeuroViz
//
//  Implementation of neural network training
//

#include "NeuralNetwork.hpp"
#include <algorithm>
#include <random>
#include <cmath>
#include <stdexcept>

namespace neuroviz {

static std::random_device rd;
static std::mt19937 rng(rd());

NeuralNetwork::NeuralNetwork()
    : m_batchIndex(0)
    , m_lossType(LossType::CrossEntropy)
    , m_learningRate(0.01f)
    , m_momentum(0.9f)
    , m_currentLoss(0.0f)
    , m_currentAccuracy(0.0f)
    , m_currentEpoch(0)
    , m_currentBatch(0)
{
}

NeuralNetwork::~NeuralNetwork() = default;

// ============================================================================
// Network Construction
// ============================================================================

void NeuralNetwork::addLayer(std::unique_ptr<Layer> layer) {
    m_layers.push_back(std::move(layer));
}

void NeuralNetwork::clearLayers() {
    m_layers.clear();
    m_layerOutputs.clear();
    m_layerGradients.clear();
}

void NeuralNetwork::compile(LossType lossType, float learningRate, float momentum) {
    m_lossType = lossType;
    m_learningRate = learningRate;
    m_momentum = momentum;
    
    // Allocate space for intermediate activations and gradients
    m_layerOutputs.resize(m_layers.size());
    m_layerGradients.resize(m_layers.size());
}

// ============================================================================
// Dataset Management
// ============================================================================

void NeuralNetwork::setTrainingData(const Tensor& inputs, const Tensor& targets) {
    m_trainInputs = inputs.clone();
    m_trainTargets = targets.clone();
    
    // Initialize data indices for shuffling
    size_t numSamples = inputs.dim(0);
    m_dataIndices.resize(numSamples);
    for (size_t i = 0; i < numSamples; ++i) {
        m_dataIndices[i] = i;
    }
    
    m_batchIndex = 0;
}

void NeuralNetwork::shuffleData() {
    std::shuffle(m_dataIndices.begin(), m_dataIndices.end(), rng);
    m_batchIndex = 0;
}

Tensor NeuralNetwork::getNextBatch(size_t batchSize, Tensor& labels) {
    if (m_trainInputs.size() == 0) {
        throw std::runtime_error("No training data set");
    }
    
    size_t numSamples = m_trainInputs.dim(0);
    size_t inputSize = m_trainInputs.size() / numSamples;
    size_t labelSize = m_trainTargets.size() / numSamples;
    
    // Wrap around if necessary
    if (m_batchIndex >= numSamples) {
        shuffleData();
        m_currentEpoch++;
    }
    
    size_t actualBatchSize = std::min(batchSize, numSamples - m_batchIndex);
    
    // Extract batch
    Tensor batch(actualBatchSize, inputSize);
    labels = Tensor(actualBatchSize, labelSize);
    
    for (size_t b = 0; b < actualBatchSize; ++b) {
        size_t idx = m_dataIndices[m_batchIndex + b];
        
        for (size_t i = 0; i < inputSize; ++i) {
            batch.at(b, i) = m_trainInputs.at(idx, i);
        }
        
        for (size_t i = 0; i < labelSize; ++i) {
            labels.at(b, i) = m_trainTargets.at(idx, i);
        }
    }
    
    m_batchIndex += actualBatchSize;
    m_currentBatch++;
    
    return batch;
}

// ============================================================================
// Forward Pass
// ============================================================================

void NeuralNetwork::forwardPass(const Tensor& input) {
    if (m_layers.empty()) {
        throw std::runtime_error("Network has no layers");
    }
    
    Tensor currentInput = input.clone();
    
    for (size_t i = 0; i < m_layers.size(); ++i) {
        m_layers[i]->forward(currentInput, m_layerOutputs[i]);
        currentInput = m_layerOutputs[i].clone();
    }
}

// ============================================================================
// Backward Pass
// ============================================================================

void NeuralNetwork::backwardPass(const Tensor& lossGrad) {
    if (m_layers.empty()) return;
    
    Tensor currentGrad = lossGrad.clone();
    
    // Backward through layers in reverse
    for (int i = static_cast<int>(m_layers.size()) - 1; i >= 0; --i) {
        Tensor input;
        if (i == 0) {
            // First layer - need original input (would need to store it)
            // For now, use a dummy tensor
            input = Tensor(m_layers[0]->getOutputSize());
        } else {
            input = m_layerOutputs[i - 1].clone();
        }
        
        m_layers[i]->backward(input, currentGrad, m_layerGradients[i]);
        currentGrad = m_layerGradients[i].clone();
    }
}

void NeuralNetwork::updateWeights() {
    for (auto& layer : m_layers) {
        layer->updateWeights(m_learningRate, m_momentum);
    }
}

// ============================================================================
// Loss Functions
// ============================================================================

float NeuralNetwork::computeLoss(const Tensor& predicted, const Tensor& target, Tensor& lossGrad) {
    switch (m_lossType) {
        case LossType::MeanSquaredError:
            return computeMSELoss(predicted, target, lossGrad);
        case LossType::CrossEntropy:
            return computeCrossEntropyLoss(predicted, target, lossGrad);
        default:
            throw std::runtime_error("Unknown loss type");
    }
}

float NeuralNetwork::computeMSELoss(const Tensor& predicted, const Tensor& target, Tensor& lossGrad) {
    // MSE = (1/n) * sum((predicted - target)^2)
    // Gradient = (2/n) * (predicted - target)
    
    lossGrad = Tensor(predicted.shape());
    float loss = 0.0f;
    size_t n = predicted.size();
    
    for (size_t i = 0; i < n; ++i) {
        float diff = predicted[i] - target[i];
        loss += diff * diff;
        lossGrad[i] = (2.0f / n) * diff;
    }
    
    return loss / n;
}

float NeuralNetwork::computeCrossEntropyLoss(const Tensor& predicted, const Tensor& target, Tensor& lossGrad) {
    // Cross-entropy: -sum(target * log(predicted))
    // Gradient for softmax + cross-entropy: predicted - target
    
    lossGrad = Tensor(predicted.shape());
    float loss = 0.0f;
    
    const float epsilon = 1e-7f; // For numerical stability
    
    if (predicted.ndim() == 1) {
        // Single sample
        for (size_t i = 0; i < predicted.size(); ++i) {
            float p = std::max(epsilon, std::min(1.0f - epsilon, predicted[i]));
            loss -= target[i] * std::log(p);
            lossGrad[i] = predicted[i] - target[i];
        }
    } else if (predicted.ndim() == 2) {
        // Batch
        size_t batchSize = predicted.dim(0);
        size_t numClasses = predicted.dim(1);
        
        for (size_t b = 0; b < batchSize; ++b) {
            for (size_t c = 0; c < numClasses; ++c) {
                float p = std::max(epsilon, std::min(1.0f - epsilon, predicted.at(b, c)));
                loss -= target.at(b, c) * std::log(p);
                lossGrad.at(b, c) = predicted.at(b, c) - target.at(b, c);
            }
        }
        
        loss /= batchSize;
    }
    
    return loss;
}

// ============================================================================
// Accuracy Computation
// ============================================================================

float NeuralNetwork::computeAccuracy(const Tensor& predicted, const Tensor& target) {
    if (predicted.ndim() == 1) {
        // Single sample - find argmax
        size_t predClass = 0;
        size_t trueClass = 0;
        float maxPred = predicted[0];
        float maxTrue = target[0];
        
        for (size_t i = 1; i < predicted.size(); ++i) {
            if (predicted[i] > maxPred) {
                maxPred = predicted[i];
                predClass = i;
            }
            if (target[i] > maxTrue) {
                maxTrue = target[i];
                trueClass = i;
            }
        }
        
        return (predClass == trueClass) ? 1.0f : 0.0f;
        
    } else if (predicted.ndim() == 2) {
        // Batch
        size_t batchSize = predicted.dim(0);
        size_t numClasses = predicted.dim(1);
        size_t correct = 0;
        
        for (size_t b = 0; b < batchSize; ++b) {
            size_t predClass = 0;
            size_t trueClass = 0;
            float maxPred = predicted.at(b, 0);
            float maxTrue = target.at(b, 0);
            
            for (size_t c = 1; c < numClasses; ++c) {
                if (predicted.at(b, c) > maxPred) {
                    maxPred = predicted.at(b, c);
                    predClass = c;
                }
                if (target.at(b, c) > maxTrue) {
                    maxTrue = target.at(b, c);
                    trueClass = c;
                }
            }
            
            if (predClass == trueClass) {
                correct++;
            }
        }
        
        return static_cast<float>(correct) / batchSize;
    }
    
    return 0.0f;
}

// ============================================================================
// Training
// ============================================================================

float NeuralNetwork::trainStep(const Tensor& input, const Tensor& target) {
    // Forward pass
    forwardPass(input);
    
    // Compute loss and gradient
    Tensor lossGrad;
    const Tensor& output = m_layerOutputs.back();
    m_currentLoss = computeLoss(output, target, lossGrad);
    m_currentAccuracy = computeAccuracy(output, target);
    
    // Backward pass
    backwardPass(lossGrad);
    
    // Update weights
    updateWeights();
    
    return m_currentLoss;
}

float NeuralNetwork::trainBatch(const Tensor& inputs, const Tensor& targets) {
    if (inputs.ndim() != 2) {
        throw std::runtime_error("trainBatch expects 2D input tensor (batch)");
    }
    
    size_t batchSize = inputs.dim(0);
    float totalLoss = 0.0f;
    float totalAccuracy = 0.0f;
    
    for (size_t i = 0; i < batchSize; ++i) {
        // Extract single sample
        Tensor input(inputs.dim(1));
        Tensor target(targets.dim(1));
        
        for (size_t j = 0; j < inputs.dim(1); ++j) {
            input[j] = inputs.at(i, j);
        }
        for (size_t j = 0; j < targets.dim(1); ++j) {
            target[j] = targets.at(i, j);
        }
        
        float loss = trainStep(input, target);
        totalLoss += loss;
        totalAccuracy += m_currentAccuracy;
    }
    
    m_currentLoss = totalLoss / batchSize;
    m_currentAccuracy = totalAccuracy / batchSize;
    
    return m_currentLoss;
}

// ============================================================================
// Inference
// ============================================================================

void NeuralNetwork::predict(const Tensor& input, Tensor& output) {
    forwardPass(input);
    output = m_layerOutputs.back().clone();
}

// ============================================================================
// Network Data Access (for Visualization)
// ============================================================================

const Layer* NeuralNetwork::getLayer(size_t index) const {
    if (index >= m_layers.size()) return nullptr;
    return m_layers[index].get();
}

size_t NeuralNetwork::getNeuronCount(size_t layerIndex) const {
    if (layerIndex >= m_layers.size()) return 0;
    return m_layers[layerIndex]->getOutputSize();
}

float NeuralNetwork::getActivation(size_t layerIndex, size_t neuronIndex) const {
    if (layerIndex >= m_layerOutputs.size()) return 0.0f;
    const Tensor& output = m_layerOutputs[layerIndex];
    if (neuronIndex >= output.size()) return 0.0f;
    return output[neuronIndex];
}

float NeuralNetwork::getGradient(size_t layerIndex, size_t neuronIndex) const {
    if (layerIndex >= m_layerGradients.size()) return 0.0f;
    const Tensor& grad = m_layerGradients[layerIndex];
    if (neuronIndex >= grad.size()) return 0.0f;
    return grad[neuronIndex];
}

float NeuralNetwork::getWeight(size_t fromLayer, size_t fromNeuron, size_t toNeuron) const {
    if (fromLayer + 1 >= m_layers.size()) return 0.0f;
    
    const Layer* layer = m_layers[fromLayer + 1].get();
    const Tensor* weights = layer->getWeights();
    
    if (!weights || weights->ndim() != 2) return 0.0f;
    if (fromNeuron >= weights->dim(0) || toNeuron >= weights->dim(1)) return 0.0f;
    
    return weights->at(fromNeuron, toNeuron);
}

float NeuralNetwork::getWeightGradient(size_t fromLayer, size_t fromNeuron, size_t toNeuron) const {
    if (fromLayer + 1 >= m_layers.size()) return 0.0f;
    
    const Layer* layer = m_layers[fromLayer + 1].get();
    const Tensor* weightGrad = layer->getWeightGradients();
    
    if (!weightGrad || weightGrad->ndim() != 2) return 0.0f;
    if (fromNeuron >= weightGrad->dim(0) || toNeuron >= weightGrad->dim(1)) return 0.0f;
    
    return weightGrad->at(fromNeuron, toNeuron);
}

float NeuralNetwork::getBias(size_t layerIndex, size_t neuronIndex) const {
    if (layerIndex >= m_layers.size()) return 0.0f;
    
    const Layer* layer = m_layers[layerIndex].get();
    const Tensor* biases = layer->getBiases();
    
    if (!biases || neuronIndex >= biases->size()) return 0.0f;
    return (*biases)[neuronIndex];
}

NeuralNetwork::NetworkData NeuralNetwork::getNetworkData() const {
    NetworkData data;
    
    // Collect all activations and gradients
    for (size_t i = 0; i < m_layers.size(); ++i) {
        size_t layerSize = m_layers[i]->getOutputSize();
        data.layerSizes.push_back(layerSize);
        data.layerOffsets.push_back(data.activations.size());
        
        if (i < m_layerOutputs.size()) {
            const Tensor& output = m_layerOutputs[i];
            for (size_t j = 0; j < std::min(layerSize, output.size()); ++j) {
                data.activations.push_back(output[j]);
            }
        } else {
            for (size_t j = 0; j < layerSize; ++j) {
                data.activations.push_back(0.0f);
            }
        }
        
        if (i < m_layerGradients.size()) {
            const Tensor& grad = m_layerGradients[i];
            for (size_t j = 0; j < std::min(layerSize, grad.size()); ++j) {
                data.gradients.push_back(grad[j]);
            }
        } else {
            for (size_t j = 0; j < layerSize; ++j) {
                data.gradients.push_back(0.0f);
            }
        }
    }
    
    // Collect all weights
    for (const auto& layer : m_layers) {
        const Tensor* weights = layer->getWeights();
        if (weights) {
            for (size_t i = 0; i < weights->size(); ++i) {
                data.weights.push_back((*weights)[i]);
            }
        }
    }
    
    return data;
}

// ============================================================================
// Statistics
// ============================================================================

size_t NeuralNetwork::getTotalNeurons() const {
    size_t total = 0;
    for (const auto& layer : m_layers) {
        total += layer->getOutputSize();
    }
    return total;
}

size_t NeuralNetwork::getTotalConnections() const {
    size_t total = 0;
    for (const auto& layer : m_layers) {
        const Tensor* weights = layer->getWeights();
        if (weights) {
            total += weights->size();
        }
    }
    return total;
}

size_t NeuralNetwork::getTotalParameters() const {
    size_t total = 0;
    for (const auto& layer : m_layers) {
        total += layer->getParameterCount();
    }
    return total;
}

// ============================================================================
// Loss Landscape Sampling
// ============================================================================

float NeuralNetwork::evaluateLossAt(
    const Tensor& input,
    const Tensor& target,
    size_t weightIndex1,
    float offset1,
    size_t weightIndex2,
    float offset2
) {
    // This is a simplified version - in reality, you'd need to:
    // 1. Store original weights
    // 2. Modify specific weights by offsets
    // 3. Evaluate loss
    // 4. Restore original weights
    
    // For now, just evaluate current loss
    Tensor output;
    predict(input, output);
    Tensor lossGrad;
    return computeLoss(output, target, lossGrad);
}

} // namespace neuroviz
