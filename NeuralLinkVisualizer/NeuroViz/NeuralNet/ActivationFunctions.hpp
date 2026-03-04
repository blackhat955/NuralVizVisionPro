//
//  ActivationFunctions.hpp
//  NeuroViz
//
//  Activation functions for neural network layers
//

#ifndef ActivationFunctions_hpp
#define ActivationFunctions_hpp

#include "Tensor.hpp"
#include <cmath>

namespace neuroviz {

enum class ActivationType {
    None,
    ReLU,
    Sigmoid,
    Tanh,
    Softmax,
    GELU,
    LeakyReLU
};

class ActivationFunction {
public:
    virtual ~ActivationFunction() = default;
    
    // Forward pass: output = activation(input)
    virtual void forward(const Tensor& input, Tensor& output) = 0;
    
    // Backward pass: inputGrad = activation'(input) * outputGrad
    virtual void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) = 0;
    
    virtual ActivationType type() const = 0;
};

// ReLU: f(x) = max(0, x)
class ReLU : public ActivationFunction {
public:
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    ActivationType type() const override { return ActivationType::ReLU; }
};

// Leaky ReLU: f(x) = max(alpha * x, x)
class LeakyReLU : public ActivationFunction {
public:
    LeakyReLU(float alpha = 0.01f) : m_alpha(alpha) {}
    
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    ActivationType type() const override { return ActivationType::LeakyReLU; }
    
private:
    float m_alpha;
};

// Sigmoid: f(x) = 1 / (1 + exp(-x))
class Sigmoid : public ActivationFunction {
public:
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    ActivationType type() const override { return ActivationType::Sigmoid; }
};

// Tanh: f(x) = tanh(x)
class Tanh : public ActivationFunction {
public:
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    ActivationType type() const override { return ActivationType::Tanh; }
};

// Softmax: f(x_i) = exp(x_i) / sum(exp(x_j))
class Softmax : public ActivationFunction {
public:
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    ActivationType type() const override { return ActivationType::Softmax; }
};

// GELU: f(x) = x * Φ(x) where Φ is the cumulative distribution function of the standard normal distribution
// Approximation: f(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
class GELU : public ActivationFunction {
public:
    void forward(const Tensor& input, Tensor& output) override;
    void backward(const Tensor& input, const Tensor& outputGrad, Tensor& inputGrad) override;
    ActivationType type() const override { return ActivationType::GELU; }
};

// Factory function
std::unique_ptr<ActivationFunction> createActivation(ActivationType type);

} // namespace neuroviz

#endif /* ActivationFunctions_hpp */
