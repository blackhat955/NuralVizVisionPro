//
//  Layer.hpp
//  NeuroViz
//
//  Neural network layer abstraction
//

#ifndef Layer_hpp
#define Layer_hpp

#include "Tensor.hpp"
#include "ActivationFunctions.hpp"
#include <memory>
#include <string>

namespace neuroviz {

enum class LayerType {
    Dense,
    Conv2D,
    MaxPool2D,
    Flatten,
    Dropout,
    Input
};

class Layer {
public:
    virtual ~Layer() = default;
    
    // Forward pass
    virtual void forward(const Tensor& input, Tensor& output) = 0;
    
    // Backward pass
    virtual void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) = 0;
    
    // Update weights (for layers with parameters)
    virtual void updateWeights(float learningRate, float momentum) {}
    
    // Parameter access for visualization
    virtual size_t getOutputSize() const = 0;
    virtual size_t getParameterCount() const { return 0; }
    virtual const Tensor* getWeights() const { return nullptr; }
    virtual const Tensor* getBiases() const { return nullptr; }
    virtual const Tensor* getWeightGradients() const { return nullptr; }
    virtual const Tensor* getBiasGradients() const { return nullptr; }
    
    // Layer info
    virtual LayerType type() const = 0;
    virtual std::string name() const = 0;
    
    // Activation values (stored during forward pass for visualization)
    const Tensor& getLastOutput() const { return m_lastOutput; }
    const Tensor& getLastGradient() const { return m_lastGradient; }
    
protected:
    Tensor m_lastOutput;
    Tensor m_lastGradient;
};

// Dense/Fully Connected Layer
class DenseLayer : public Layer {
public:
    DenseLayer(size_t inputSize, size_t outputSize, ActivationType activation = ActivationType::None);
    
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    void updateWeights(float learningRate, float momentum) override;
    
    size_t getOutputSize() const override { return m_outputSize; }
    size_t getParameterCount() const override { return m_weights.size() + m_biases.size(); }
    
    const Tensor* getWeights() const override { return &m_weights; }
    const Tensor* getBiases() const override { return &m_biases; }
    const Tensor* getWeightGradients() const override { return &m_weightGrad; }
    const Tensor* getBiasGradients() const override { return &m_biasGrad; }
    
    LayerType type() const override { return LayerType::Dense; }
    std::string name() const override { return "Dense"; }
    
    size_t getInputSize() const { return m_inputSize; }
    
private:
    size_t m_inputSize;
    size_t m_outputSize;
    
    Tensor m_weights;        // [inputSize, outputSize]
    Tensor m_biases;         // [outputSize]
    Tensor m_weightGrad;     // [inputSize, outputSize]
    Tensor m_biasGrad;       // [outputSize]
    
    Tensor m_weightVelocity; // For momentum
    Tensor m_biasVelocity;
    
    Tensor m_preActivation;  // Linear output before activation
    std::unique_ptr<ActivationFunction> m_activation;
};

// Convolutional Layer (simplified 2D)
class Conv2DLayer : public Layer {
public:
    Conv2DLayer(
        size_t inputChannels,
        size_t outputChannels,
        size_t kernelSize,
        size_t inputHeight,
        size_t inputWidth,
        size_t stride = 1,
        ActivationType activation = ActivationType::None
    );
    
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    void updateWeights(float learningRate, float momentum) override;
    
    size_t getOutputSize() const override { 
        return m_outputChannels * m_outputHeight * m_outputWidth; 
    }
    size_t getParameterCount() const override { 
        return m_kernels.size() + m_biases.size(); 
    }
    
    const Tensor* getWeights() const override { return &m_kernels; }
    const Tensor* getBiases() const override { return &m_biases; }
    
    LayerType type() const override { return LayerType::Conv2D; }
    std::string name() const override { return "Conv2D"; }
    
    size_t getOutputHeight() const { return m_outputHeight; }
    size_t getOutputWidth() const { return m_outputWidth; }
    size_t getOutputChannels() const { return m_outputChannels; }
    
private:
    size_t m_inputChannels;
    size_t m_outputChannels;
    size_t m_kernelSize;
    size_t m_inputHeight;
    size_t m_inputWidth;
    size_t m_outputHeight;
    size_t m_outputWidth;
    size_t m_stride;
    
    Tensor m_kernels;        // [outputChannels, inputChannels, kernelSize, kernelSize]
    Tensor m_biases;         // [outputChannels]
    Tensor m_kernelGrad;
    Tensor m_biasGrad;
    
    Tensor m_kernelVelocity;
    Tensor m_biasVelocity;
    
    Tensor m_preActivation;
    std::unique_ptr<ActivationFunction> m_activation;
    
    void convolve(const Tensor& input, const Tensor& kernel, Tensor& output, size_t outChannel);
};

// Max Pooling Layer
class MaxPool2DLayer : public Layer {
public:
    MaxPool2DLayer(
        size_t poolSize,
        size_t inputChannels,
        size_t inputHeight,
        size_t inputWidth,
        size_t stride = 0 // 0 means stride = poolSize
    );
    
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    
    size_t getOutputSize() const override {
        return m_channels * m_outputHeight * m_outputWidth;
    }
    
    LayerType type() const override { return LayerType::MaxPool2D; }
    std::string name() const override { return "MaxPool2D"; }
    
    size_t getOutputHeight() const { return m_outputHeight; }
    size_t getOutputWidth() const { return m_outputWidth; }
    
private:
    size_t m_poolSize;
    size_t m_channels;
    size_t m_inputHeight;
    size_t m_inputWidth;
    size_t m_outputHeight;
    size_t m_outputWidth;
    size_t m_stride;
    
    Tensor m_maxIndices; // Store indices of max values for backward pass
};

// Flatten Layer
class FlattenLayer : public Layer {
public:
    FlattenLayer() = default;
    
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    
    size_t getOutputSize() const override { return m_outputSize; }
    
    LayerType type() const override { return LayerType::Flatten; }
    std::string name() const override { return "Flatten"; }
    
private:
    size_t m_outputSize = 0;
    std::vector<size_t> m_inputShape;
};

// Dropout Layer (for regularization)
class DropoutLayer : public Layer {
public:
    DropoutLayer(float dropoutRate = 0.5f) : m_dropoutRate(dropoutRate), m_training(true) {}
    
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    
    size_t getOutputSize() const override { return m_outputSize; }
    
    void setTraining(bool training) { m_training = training; }
    
    LayerType type() const override { return LayerType::Dropout; }
    std::string name() const override { return "Dropout"; }
    
private:
    float m_dropoutRate;
    bool m_training;
    size_t m_outputSize = 0;
    Tensor m_mask;
};

} // namespace neuroviz

#endif /* Layer_hpp */
