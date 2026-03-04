//
//  NeuralNetwork.hpp
//  NeuroViz
//
//  Neural network training and inference
//

#ifndef NeuralNetwork_hpp
#define NeuralNetwork_hpp

#include "Tensor.hpp"
#include "Layer.hpp"
#include <vector>
#include <memory>
#include <string>

namespace neuroviz {

enum class LossType {
    MeanSquaredError,
    CrossEntropy
};

class NeuralNetwork {
public:
    NeuralNetwork();
    ~NeuralNetwork();
    
    // Network construction
    void addLayer(std::unique_ptr<Layer> layer);
    void clearLayers();
    
    // Training
    void compile(LossType lossType, float learningRate = 0.01f, float momentum = 0.9f);
    float trainStep(const Tensor& input, const Tensor& target);
    float trainBatch(const Tensor& inputs, const Tensor& targets);
    
    // Inference
    void predict(const Tensor& input, Tensor& output);
    
    // Dataset management
    void setTrainingData(const Tensor& inputs, const Tensor& targets);
    void shuffleData();
    Tensor getNextBatch(size_t batchSize, Tensor& labels);
    
    // Training state
    float getCurrentLoss() const { return m_currentLoss; }
    float getCurrentAccuracy() const { return m_currentAccuracy; }
    size_t getCurrentEpoch() const { return m_currentEpoch; }
    size_t getCurrentBatch() const { return m_currentBatch; }
    
    void resetEpoch() { m_currentEpoch = 0; m_currentBatch = 0; m_batchIndex = 0; }
    
    // Network structure access (for visualization)
    size_t getLayerCount() const { return m_layers.size(); }
    const Layer* getLayer(size_t index) const;
    
    size_t getNeuronCount(size_t layerIndex) const;
    float getActivation(size_t layerIndex, size_t neuronIndex) const;
    float getGradient(size_t layerIndex, size_t neuronIndex) const;
    float getWeight(size_t fromLayer, size_t fromNeuron, size_t toNeuron) const;
    float getWeightGradient(size_t fromLayer, size_t fromNeuron, size_t toNeuron) const;
    float getBias(size_t layerIndex, size_t neuronIndex) const;
    
    // Bulk data access for GPU upload
    struct NetworkData {
        std::vector<float> activations;
        std::vector<float> gradients;
        std::vector<float> weights;
        std::vector<size_t> layerSizes;
        std::vector<size_t> layerOffsets;
    };
    
    NetworkData getNetworkData() const;
    
    // Loss landscape sampling
    float evaluateLossAt(const Tensor& input, const Tensor& target, 
                         size_t weightIndex1, float offset1,
                         size_t weightIndex2, float offset2);
    
    // Statistics
    size_t getTotalNeurons() const;
    size_t getTotalConnections() const;
    size_t getTotalParameters() const;
    
private:
    std::vector<std::unique_ptr<Layer>> m_layers;
    std::vector<Tensor> m_layerOutputs;
    std::vector<Tensor> m_layerGradients;
    
    // Training data
    Tensor m_trainInputs;
    Tensor m_trainTargets;
    std::vector<size_t> m_dataIndices;
    size_t m_batchIndex;
    
    // Training parameters
    LossType m_lossType;
    float m_learningRate;
    float m_momentum;
    
    // Training state
    float m_currentLoss;
    float m_currentAccuracy;
    size_t m_currentEpoch;
    size_t m_currentBatch;
    
    // Loss computation
    float computeLoss(const Tensor& predicted, const Tensor& target, Tensor& lossGrad);
    float computeMSELoss(const Tensor& predicted, const Tensor& target, Tensor& lossGrad);
    float computeCrossEntropyLoss(const Tensor& predicted, const Tensor& target, Tensor& lossGrad);
    
    // Accuracy computation
    float computeAccuracy(const Tensor& predicted, const Tensor& target);
    
    // Forward and backward passes
    void forwardPass(const Tensor& input);
    void backwardPass(const Tensor& lossGrad);
    void updateWeights();
};

} // namespace neuroviz

#endif /* NeuralNetwork_hpp */
