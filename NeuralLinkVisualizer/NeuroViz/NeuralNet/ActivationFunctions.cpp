//
//  ActivationFunctions.cpp
//  NeuroViz
//
//  Implementation of activation functions
//

#include "ActivationFunctions.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>

namespace neuroviz {

// ReLU Implementation
void ReLU::forward(const Tensor& input, Tensor& output) {
    if (output.size() != input.size()) {
        output = Tensor(input.shape());
    }
    
    // ReLU: max(0, x)
    float zero = 0.0f;
    vDSP_vthres(input.data(), 1, &zero, output.data(), 1, input.size());
}

void ReLU::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    if (inputGrad.size() != input.size()) {
        inputGrad = Tensor(input.shape());
    }
    
    // Gradient: 1 if x > 0, else 0
    for (size_t i = 0; i < input.size(); ++i) {
        inputGrad[i] = (input[i] > 0.0f) ? outputGrad[i] : 0.0f;
    }
}

// Leaky ReLU Implementation
void LeakyReLU::forward(const Tensor& input, Tensor& output) {
    if (output.size() != input.size()) {
        output = Tensor(input.shape());
    }
    
    // Leaky ReLU: max(alpha * x, x)
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = (input[i] > 0.0f) ? input[i] : (m_alpha * input[i]);
    }
}

void LeakyReLU::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    if (inputGrad.size() != input.size()) {
        inputGrad = Tensor(input.shape());
    }
    
    // Gradient: 1 if x > 0, else alpha
    for (size_t i = 0; i < input.size(); ++i) {
        inputGrad[i] = (input[i] > 0.0f) ? outputGrad[i] : (m_alpha * outputGrad[i]);
    }
}

// Sigmoid Implementation
void Sigmoid::forward(const Tensor& input, Tensor& output) {
    if (output.size() != input.size()) {
        output = Tensor(input.shape());
    }
    
    // Sigmoid: 1 / (1 + exp(-x))
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = 1.0f / (1.0f + std::exp(-input[i]));
    }
}

void Sigmoid::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    if (inputGrad.size() != input.size()) {
        inputGrad = Tensor(input.shape());
    }
    
    // Gradient: sigmoid(x) * (1 - sigmoid(x))
    for (size_t i = 0; i < input.size(); ++i) {
        float sig = 1.0f / (1.0f + std::exp(-input[i]));
        inputGrad[i] = outputGrad[i] * sig * (1.0f - sig);
    }
}

// Tanh Implementation
void Tanh::forward(const Tensor& input, Tensor& output) {
    if (output.size() != input.size()) {
        output = Tensor(input.shape());
    }
    
    // Use Accelerate for tanh
    int n = static_cast<int>(input.size());
    vvtanhf(output.data(), input.data(), &n);
}

void Tanh::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    if (inputGrad.size() != input.size()) {
        inputGrad = Tensor(input.shape());
    }
    
    // Gradient: 1 - tanh^2(x)
    for (size_t i = 0; i < input.size(); ++i) {
        float t = std::tanh(input[i]);
        inputGrad[i] = outputGrad[i] * (1.0f - t * t);
    }
}

// Softmax Implementation
void Softmax::forward(const Tensor& input, Tensor& output) {
    if (output.size() != input.size()) {
        output = Tensor(input.shape());
    }
    
    // Assuming input is 2D (batch_size, num_classes)
    if (input.ndim() == 1) {
        // Single vector softmax
        float maxVal = input.max();
        float sum = 0.0f;
        
        for (size_t i = 0; i < input.size(); ++i) {
            output[i] = std::exp(input[i] - maxVal); // Subtract max for numerical stability
            sum += output[i];
        }
        
        for (size_t i = 0; i < input.size(); ++i) {
            output[i] /= sum;
        }
    } else if (input.ndim() == 2) {
        // Batch softmax
        size_t batchSize = input.dim(0);
        size_t numClasses = input.dim(1);
        
        for (size_t b = 0; b < batchSize; ++b) {
            // Find max in this batch
            float maxVal = input.at(b, 0);
            for (size_t c = 1; c < numClasses; ++c) {
                maxVal = std::max(maxVal, input.at(b, c));
            }
            
            // Compute exp and sum
            float sum = 0.0f;
            for (size_t c = 0; c < numClasses; ++c) {
                output.at(b, c) = std::exp(input.at(b, c) - maxVal);
                sum += output.at(b, c);
            }
            
            // Normalize
            for (size_t c = 0; c < numClasses; ++c) {
                output.at(b, c) /= sum;
            }
        }
    }
}

void Softmax::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    if (inputGrad.size() != input.size()) {
        inputGrad = Tensor(input.shape());
    }
    
    // Softmax gradient is more complex
    // For cross-entropy loss followed by softmax, gradient simplifies to (softmax - target)
    // This is typically handled in the loss function
    // For general case: grad_input[i] = softmax[i] * (grad_output[i] - sum(softmax[j] * grad_output[j]))
    
    if (input.ndim() == 1) {
        Tensor softmax(input.shape());
        forward(input, softmax);
        
        float dot = 0.0f;
        for (size_t i = 0; i < input.size(); ++i) {
            dot += softmax[i] * outputGrad[i];
        }
        
        for (size_t i = 0; i < input.size(); ++i) {
            inputGrad[i] = softmax[i] * (outputGrad[i] - dot);
        }
    } else if (input.ndim() == 2) {
        Tensor softmax(input.shape());
        forward(input, softmax);
        
        size_t batchSize = input.dim(0);
        size_t numClasses = input.dim(1);
        
        for (size_t b = 0; b < batchSize; ++b) {
            float dot = 0.0f;
            for (size_t c = 0; c < numClasses; ++c) {
                dot += softmax.at(b, c) * outputGrad.at(b, c);
            }
            
            for (size_t c = 0; c < numClasses; ++c) {
                inputGrad.at(b, c) = softmax.at(b, c) * (outputGrad.at(b, c) - dot);
            }
        }
    }
}

// GELU Implementation
void GELU::forward(const Tensor& input, Tensor& output) {
    if (output.size() != input.size()) {
        output = Tensor(input.shape());
    }
    
    // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    const float sqrt_2_over_pi = std::sqrt(2.0f / M_PI);
    const float coeff = 0.044715f;
    
    for (size_t i = 0; i < input.size(); ++i) {
        float x = input[i];
        float x_cubed = x * x * x;
        float inner = sqrt_2_over_pi * (x + coeff * x_cubed);
        output[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }
}

void GELU::backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) {
    if (inputGrad.size() != input.size()) {
        inputGrad = Tensor(input.shape());
    }
    
    // GELU gradient (approximation derivative)
    const float sqrt_2_over_pi = std::sqrt(2.0f / M_PI);
    const float coeff = 0.044715f;
    
    for (size_t i = 0; i < input.size(); ++i) {
        float x = input[i];
        float x_squared = x * x;
        float x_cubed = x_squared * x;
        
        float inner = sqrt_2_over_pi * (x + coeff * x_cubed);
        float tanh_inner = std::tanh(inner);
        float sech_squared = 1.0f - tanh_inner * tanh_inner;
        
        float grad = 0.5f * (1.0f + tanh_inner) + 
                     0.5f * x * sech_squared * sqrt_2_over_pi * (1.0f + 3.0f * coeff * x_squared);
        
        inputGrad[i] = outputGrad[i] * grad;
    }
}

// Factory function
std::unique_ptr<ActivationFunction> createActivation(ActivationType type) {
    switch (type) {
        case ActivationType::ReLU:
            return std::make_unique<ReLU>();
        case ActivationType::LeakyReLU:
            return std::make_unique<LeakyReLU>();
        case ActivationType::Sigmoid:
            return std::make_unique<Sigmoid>();
        case ActivationType::Tanh:
            return std::make_unique<Tanh>();
        case ActivationType::Softmax:
            return std::make_unique<Softmax>();
        case ActivationType::GELU:
            return std::make_unique<GELU>();
        case ActivationType::None:
        default:
            return nullptr;
    }
}

} // namespace neuroviz
