//
//  Layer.cpp
//  NeuroViz
//
//  Implementation of neural network layers
//

#include "Layer.hpp"
#include <random>
#include <cmath>
#include <algorithm>

namespace neuroviz {

// Random number generator for dropout
static std::random_device rd;
static std::mt19937 gen(rd());

// ============================================================================
// Dense Layer Implementation
// ============================================================================

DenseLayer::DenseLayer(size_t inputSize, size_t outputSize, ActivationType activation)
    : m_inputSize(inputSize)
    , m_outputSize(outputSize)
    , m_weights(inputSize, outputSize)
    , m_biases(outputSize)
    , m_weightGrad(inputSize, outputSize)
    , m_biasGrad(outputSize)
    , m_weightVelocity(inputSize, outputSize)
    , m_biasVelocity(outputSize)
    , m_preActivation(outputSize)
{
    // Xavier initialization
    m_weights.xavierInit(inputSize, outputSize);
    m_biases.zeros();
    
    m_weightVelocity.zeros();
    m_biasVelocity.zeros();
    
    if (activation != ActivationType::None) {
        m_activation = createActivation(activation);
    }
}

void DenseLayer::forward(const Tensor& input, Tensor& output) {
    // Handle both single sample and batch
    size_t batchSize = (input.ndim() == 2) ? input.dim(0) : 1;
    bool isBatch = (input.ndim() == 2);
    
    if (isBatch) {
        // Batch processing: output = input × weights + bias
        Tensor temp(batchSize, m_outputSize);
        temp.matmul(input, m_weights);
        
        // Add bias to each sample in batch
        for (size_t b = 0; b < batchSize; ++b) {
            for (size_t o = 0; o < m_outputSize; ++o) {
                temp.at(b, o) += m_biases[o];
            }
        }
        
        m_preActivation = temp;
    } else {
        // Single sample: output = input × weights + bias
        m_preActivation = Tensor(m_outputSize);
        
        // Matrix-vector multiply
        for (size_t o = 0; o < m_outputSize; ++o) {
            float sum = m_biases[o];
            for (size_t i = 0; i < m_inputSize; ++i) {
                sum += input[i] * m_weights.at(i, o);
            }
            m_preActivation[o] = sum;
        }
    }
    
    // Apply activation
    if (m_activation) {
        m_activation->forward(m_preActivation, output);
    } else {
        output = m_preActivation.clone();
    }
    
    m_lastOutput = output.clone();
}

void DenseLayer::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    // Backprop through activation
    Tensor preActivationGrad;
    if (m_activation) {
        m_activation->backward(m_preActivation, outputGrad, preActivationGrad);
    } else {
        preActivationGrad = outputGrad.clone();
    }
    
    bool isBatch = (input.ndim() == 2);
    size_t batchSize = isBatch ? input.dim(0) : 1;
    
    if (isBatch) {
        // Compute weight gradients: dW = input^T × preActivationGrad
        Tensor inputTranspose(m_inputSize, batchSize);
        inputTranspose.transpose(input);
        m_weightGrad.matmul(inputTranspose, preActivationGrad);
        
        // Average over batch
        m_weightGrad.multiplyScalar(1.0f / batchSize);
        
        // Compute bias gradients: sum over batch
        m_biasGrad.zeros();
        for (size_t b = 0; b < batchSize; ++b) {
            for (size_t o = 0; o < m_outputSize; ++o) {
                m_biasGrad[o] += preActivationGrad.at(b, o);
            }
        }
        m_biasGrad.multiplyScalar(1.0f / batchSize);
        
        // Compute input gradient: inputGrad = preActivationGrad × weights^T
        if (inputGrad.size() != input.size()) {
            inputGrad = Tensor(input.shape());
        }
        Tensor weightsTranspose(m_outputSize, m_inputSize);
        weightsTranspose.transpose(m_weights);
        inputGrad.matmul(preActivationGrad, weightsTranspose);
        
    } else {
        // Single sample
        // Weight gradients: dW[i,o] = input[i] * preActivationGrad[o]
        for (size_t i = 0; i < m_inputSize; ++i) {
            for (size_t o = 0; o < m_outputSize; ++o) {
                m_weightGrad.at(i, o) = input[i] * preActivationGrad[o];
            }
        }
        
        // Bias gradients
        m_biasGrad = preActivationGrad.clone();
        
        // Input gradient: inputGrad[i] = sum_o(preActivationGrad[o] * weights[i,o])
        if (inputGrad.size() != input.size()) {
            inputGrad = Tensor(input.shape());
        }
        inputGrad.zeros();
        for (size_t i = 0; i < m_inputSize; ++i) {
            for (size_t o = 0; o < m_outputSize; ++o) {
                inputGrad[i] += preActivationGrad[o] * m_weights.at(i, o);
            }
        }
    }
    
    m_lastGradient = inputGrad.clone();
}

void DenseLayer::updateWeights(float learningRate, float momentum) {
    // SGD with momentum
    // velocity = momentum * velocity - learningRate * gradient
    // weights += velocity
    
    m_weightVelocity.multiplyScalar(momentum);
    Tensor scaledGrad = m_weightGrad.clone();
    scaledGrad.multiplyScalar(-learningRate);
    m_weightVelocity.add(scaledGrad);
    m_weights.add(m_weightVelocity);
    
    m_biasVelocity.multiplyScalar(momentum);
    Tensor scaledBiasGrad = m_biasGrad.clone();
    scaledBiasGrad.multiplyScalar(-learningRate);
    m_biasVelocity.add(scaledBiasGrad);
    m_biases.add(m_biasVelocity);
}

// ============================================================================
// Conv2D Layer Implementation
// ============================================================================

Conv2DLayer::Conv2DLayer(
    size_t inputChannels,
    size_t outputChannels,
    size_t kernelSize,
    size_t inputHeight,
    size_t inputWidth,
    size_t stride,
    ActivationType activation
)
    : m_inputChannels(inputChannels)
    , m_outputChannels(outputChannels)
    , m_kernelSize(kernelSize)
    , m_inputHeight(inputHeight)
    , m_inputWidth(inputWidth)
    , m_stride(stride)
    , m_kernels(outputChannels, inputChannels, kernelSize, kernelSize)
    , m_biases(outputChannels)
    , m_kernelGrad(outputChannels, inputChannels, kernelSize, kernelSize)
    , m_biasGrad(outputChannels)
    , m_kernelVelocity(outputChannels, inputChannels, kernelSize, kernelSize)
    , m_biasVelocity(outputChannels)
{
    // Calculate output dimensions
    m_outputHeight = (inputHeight - kernelSize) / stride + 1;
    m_outputWidth = (inputWidth - kernelSize) / stride + 1;
    
    // Initialize kernels
    size_t fanIn = inputChannels * kernelSize * kernelSize;
    size_t fanOut = outputChannels * kernelSize * kernelSize;
    m_kernels.xavierInit(fanIn, fanOut);
    m_biases.zeros();
    
    m_kernelVelocity.zeros();
    m_biasVelocity.zeros();
    
    if (activation != ActivationType::None) {
        m_activation = createActivation(activation);
    }
}

void Conv2DLayer::convolve(const Tensor& input, const Tensor& kernel, Tensor& output, size_t outChannel) {
    // Simple convolution (not optimized, for visualization purposes)
    for (size_t oh = 0; oh < m_outputHeight; ++oh) {
        for (size_t ow = 0; ow < m_outputWidth; ++ow) {
            float sum = 0.0f;
            
            // Convolve over all input channels
            for (size_t ic = 0; ic < m_inputChannels; ++ic) {
                for (size_t kh = 0; kh < m_kernelSize; ++kh) {
                    for (size_t kw = 0; kw < m_kernelSize; ++kw) {
                        size_t ih = oh * m_stride + kh;
                        size_t iw = ow * m_stride + kw;
                        
                        float inputVal = input.at(ic, ih, iw);
                        float kernelVal = m_kernels.at(outChannel, ic, kh, kw);
                        sum += inputVal * kernelVal;
                    }
                }
            }
            
            output.at(outChannel, oh, ow) = sum + m_biases[outChannel];
        }
    }
}

void Conv2DLayer::forward(const Tensor& input, Tensor& output) {
    m_preActivation = Tensor(m_outputChannels, m_outputHeight, m_outputWidth);
    
    // Convolve each output channel
    for (size_t oc = 0; oc < m_outputChannels; ++oc) {
        convolve(input, m_kernels, m_preActivation, oc);
    }
    
    // Apply activation
    if (m_activation) {
        m_activation->forward(m_preActivation, output);
    } else {
        output = m_preActivation.clone();
    }
    
    m_lastOutput = output.clone();
}

void Conv2DLayer::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    // Backprop through activation
    Tensor preActivationGrad;
    if (m_activation) {
        m_activation->backward(m_preActivation, outputGrad, preActivationGrad);
    } else {
        preActivationGrad = outputGrad.clone();
    }
    
    // Initialize gradients
    m_kernelGrad.zeros();
    m_biasGrad.zeros();
    inputGrad = Tensor(input.shape());
    inputGrad.zeros();
    
    // Compute gradients (simplified, not optimized)
    for (size_t oc = 0; oc < m_outputChannels; ++oc) {
        for (size_t oh = 0; oh < m_outputHeight; ++oh) {
            for (size_t ow = 0; ow < m_outputWidth; ++ow) {
                float gradOut = preActivationGrad.at(oc, oh, ow);
                m_biasGrad[oc] += gradOut;
                
                for (size_t ic = 0; ic < m_inputChannels; ++ic) {
                    for (size_t kh = 0; kh < m_kernelSize; ++kh) {
                        for (size_t kw = 0; kw < m_kernelSize; ++kw) {
                            size_t ih = oh * m_stride + kh;
                            size_t iw = ow * m_stride + kw;
                            
                            // Kernel gradient
                            m_kernelGrad.at(oc, ic, kh, kw) += gradOut * input.at(ic, ih, iw);
                            
                            // Input gradient
                            inputGrad.at(ic, ih, iw) += gradOut * m_kernels.at(oc, ic, kh, kw);
                        }
                    }
                }
            }
        }
    }
    
    m_lastGradient = inputGrad.clone();
}

void Conv2DLayer::updateWeights(float learningRate, float momentum) {
    m_kernelVelocity.multiplyScalar(momentum);
    Tensor scaledGrad = m_kernelGrad.clone();
    scaledGrad.multiplyScalar(-learningRate);
    m_kernelVelocity.add(scaledGrad);
    m_kernels.add(m_kernelVelocity);
    
    m_biasVelocity.multiplyScalar(momentum);
    Tensor scaledBiasGrad = m_biasGrad.clone();
    scaledBiasGrad.multiplyScalar(-learningRate);
    m_biasVelocity.add(scaledBiasGrad);
    m_biases.add(m_biasVelocity);
}

// ============================================================================
// MaxPool2D Layer Implementation
// ============================================================================

MaxPool2DLayer::MaxPool2DLayer(
    size_t poolSize,
    size_t inputChannels,
    size_t inputHeight,
    size_t inputWidth,
    size_t stride
)
    : m_poolSize(poolSize)
    , m_channels(inputChannels)
    , m_inputHeight(inputHeight)
    , m_inputWidth(inputWidth)
    , m_stride(stride == 0 ? poolSize : stride)
{
    m_outputHeight = (inputHeight - poolSize) / m_stride + 1;
    m_outputWidth = (inputWidth - poolSize) / m_stride + 1;
    
    m_maxIndices = Tensor(m_channels, m_outputHeight, m_outputWidth);
}

void MaxPool2DLayer::forward(const Tensor& input, Tensor& output) {
    output = Tensor(m_channels, m_outputHeight, m_outputWidth);
    
    for (size_t c = 0; c < m_channels; ++c) {
        for (size_t oh = 0; oh < m_outputHeight; ++oh) {
            for (size_t ow = 0; ow < m_outputWidth; ++ow) {
                float maxVal = -std::numeric_limits<float>::infinity();
                size_t maxIdx = 0;
                
                for (size_t ph = 0; ph < m_poolSize; ++ph) {
                    for (size_t pw = 0; pw < m_poolSize; ++pw) {
                        size_t ih = oh * m_stride + ph;
                        size_t iw = ow * m_stride + pw;
                        
                        float val = input.at(c, ih, iw);
                        if (val > maxVal) {
                            maxVal = val;
                            maxIdx = ph * m_poolSize + pw;
                        }
                    }
                }
                
                output.at(c, oh, ow) = maxVal;
                m_maxIndices.at(c, oh, ow) = static_cast<float>(maxIdx);
            }
        }
    }
    
    m_lastOutput = output.clone();
}

void MaxPool2DLayer::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    inputGrad = Tensor(input.shape());
    inputGrad.zeros();
    
    for (size_t c = 0; c < m_channels; ++c) {
        for (size_t oh = 0; oh < m_outputHeight; ++oh) {
            for (size_t ow = 0; ow < m_outputWidth; ++ow) {
                size_t maxIdx = static_cast<size_t>(m_maxIndices.at(c, oh, ow));
                size_t ph = maxIdx / m_poolSize;
                size_t pw = maxIdx % m_poolSize;
                
                size_t ih = oh * m_stride + ph;
                size_t iw = ow * m_stride + pw;
                
                inputGrad.at(c, ih, iw) += outputGrad.at(c, oh, ow);
            }
        }
    }
    
    m_lastGradient = inputGrad.clone();
}

// ============================================================================
// Flatten Layer Implementation
// ============================================================================

void FlattenLayer::forward(const Tensor& input, Tensor& output) {
    m_inputShape = input.shape();
    m_outputSize = input.size();
    
    output = Tensor(m_outputSize);
    std::copy(input.data(), input.data() + input.size(), output.data());
    
    m_lastOutput = output.clone();
}

void FlattenLayer::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    inputGrad = Tensor(m_inputShape);
    std::copy(outputGrad.data(), outputGrad.data() + outputGrad.size(), inputGrad.data());
    
    m_lastGradient = inputGrad.clone();
}

// ============================================================================
// Dropout Layer Implementation
// ============================================================================

void DropoutLayer::forward(const Tensor& input, Tensor& output) {
    m_outputSize = input.size();
    output = Tensor(input.shape());
    
    if (m_training && m_dropoutRate > 0.0f) {
        m_mask = Tensor(input.shape());
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        
        float scale = 1.0f / (1.0f - m_dropoutRate);
        for (size_t i = 0; i < input.size(); ++i) {
            if (dist(gen) > m_dropoutRate) {
                m_mask[i] = scale;
                output[i] = input[i] * scale;
            } else {
                m_mask[i] = 0.0f;
                output[i] = 0.0f;
            }
        }
    } else {
        output = input.clone();
        m_mask = Tensor(input.shape());
        m_mask.ones();
    }
    
    m_lastOutput = output.clone();
}

void DropoutLayer::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    inputGrad = Tensor(input.shape());
    
    for (size_t i = 0; i < input.size(); ++i) {
        inputGrad[i] = outputGrad[i] * m_mask[i];
    }
    
    m_lastGradient = inputGrad.clone();
}

} // namespace neuroviz
