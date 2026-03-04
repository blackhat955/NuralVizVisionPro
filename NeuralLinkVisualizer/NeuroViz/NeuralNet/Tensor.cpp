//
//  Tensor.cpp
//  NeuroViz
//
//  Implementation of Tensor class
//

#include "Tensor.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>
#include <stdexcept>

namespace neuroviz {

// Random number generator
static std::random_device rd;
static std::mt19937 gen(rd());

// Constructors
Tensor::Tensor() : m_size(0) {}

Tensor::Tensor(size_t dim0) : m_shape{dim0} {
    allocate();
}

Tensor::Tensor(size_t dim0, size_t dim1) : m_shape{dim0, dim1} {
    allocate();
}

Tensor::Tensor(size_t dim0, size_t dim1, size_t dim2) : m_shape{dim0, dim1, dim2} {
    allocate();
}

Tensor::Tensor(size_t dim0, size_t dim1, size_t dim2, size_t dim3) : m_shape{dim0, dim1, dim2, dim3} {
    allocate();
}

Tensor::Tensor(const std::vector<size_t>& shape) : m_shape(shape) {
    allocate();
}

Tensor::Tensor(const Tensor& other) : m_shape(other.m_shape), m_size(other.m_size) {
    if (m_size > 0) {
        m_data = std::make_unique<float[]>(m_size);
        std::copy(other.m_data.get(), other.m_data.get() + m_size, m_data.get());
    }
}

Tensor::Tensor(Tensor&& other) noexcept 
    : m_shape(std::move(other.m_shape))
    , m_size(other.m_size)
    , m_data(std::move(other.m_data)) {
    other.m_size = 0;
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        m_shape = other.m_shape;
        m_size = other.m_size;
        if (m_size > 0) {
            m_data = std::make_unique<float[]>(m_size);
            std::copy(other.m_data.get(), other.m_data.get() + m_size, m_data.get());
        } else {
            m_data.reset();
        }
    }
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        m_shape = std::move(other.m_shape);
        m_size = other.m_size;
        m_data = std::move(other.m_data);
        other.m_size = 0;
    }
    return *this;
}

Tensor::~Tensor() = default;

// Private methods
void Tensor::allocate() {
    m_size = computeSize(m_shape);
    if (m_size > 0) {
        m_data = std::make_unique<float[]>(m_size);
        zeros();
    }
}

size_t Tensor::computeSize(const std::vector<size_t>& shape) const {
    if (shape.empty()) return 0;
    return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
}

size_t Tensor::computeIndex(size_t i0) const {
    return i0;
}

size_t Tensor::computeIndex(size_t i0, size_t i1) const {
    return i0 * m_shape[1] + i1;
}

size_t Tensor::computeIndex(size_t i0, size_t i1, size_t i2) const {
    return (i0 * m_shape[1] + i1) * m_shape[2] + i2;
}

size_t Tensor::computeIndex(size_t i0, size_t i1, size_t i2, size_t i3) const {
    return ((i0 * m_shape[1] + i1) * m_shape[2] + i2) * m_shape[3] + i3;
}

// Data access
float& Tensor::at(size_t i0) {
    return m_data[computeIndex(i0)];
}

const float& Tensor::at(size_t i0) const {
    return m_data[computeIndex(i0)];
}

float& Tensor::at(size_t i0, size_t i1) {
    return m_data[computeIndex(i0, i1)];
}

const float& Tensor::at(size_t i0, size_t i1) const {
    return m_data[computeIndex(i0, i1)];
}

float& Tensor::at(size_t i0, size_t i1, size_t i2) {
    return m_data[computeIndex(i0, i1, i2)];
}

const float& Tensor::at(size_t i0, size_t i1, size_t i2) const {
    return m_data[computeIndex(i0, i1, i2)];
}

float& Tensor::at(size_t i0, size_t i1, size_t i2, size_t i3) {
    return m_data[computeIndex(i0, i1, i2, i3)];
}

const float& Tensor::at(size_t i0, size_t i1, size_t i2, size_t i3) const {
    return m_data[computeIndex(i0, i1, i2, i3)];
}

// Reshape
void Tensor::reshape(const std::vector<size_t>& newShape) {
    size_t newSize = computeSize(newShape);
    if (newSize != m_size) {
        throw std::invalid_argument("Reshape: new shape must have same total size");
    }
    m_shape = newShape;
}

Tensor Tensor::reshaped(const std::vector<size_t>& newShape) const {
    Tensor result = clone();
    result.reshape(newShape);
    return result;
}

// Initialization
void Tensor::fill(float value) {
    std::fill(m_data.get(), m_data.get() + m_size, value);
}

void Tensor::zeros() {
    fill(0.0f);
}

void Tensor::ones() {
    fill(1.0f);
}

void Tensor::randomUniform(float min, float max) {
    std::uniform_real_distribution<float> dist(min, max);
    for (size_t i = 0; i < m_size; ++i) {
        m_data[i] = dist(gen);
    }
}

void Tensor::randomNormal(float mean, float stddev) {
    std::normal_distribution<float> dist(mean, stddev);
    for (size_t i = 0; i < m_size; ++i) {
        m_data[i] = dist(gen);
    }
}

void Tensor::xavierInit(size_t fanIn, size_t fanOut) {
    float limit = std::sqrt(6.0f / (fanIn + fanOut));
    randomUniform(-limit, limit);
}

// Element-wise operations
void Tensor::add(const Tensor& other) {
    if (m_size != other.m_size) {
        throw std::invalid_argument("Tensors must have same size for element-wise addition");
    }
    vDSP_vadd(m_data.get(), 1, other.m_data.get(), 1, m_data.get(), 1, m_size);
}

void Tensor::subtract(const Tensor& other) {
    if (m_size != other.m_size) {
        throw std::invalid_argument("Tensors must have same size for element-wise subtraction");
    }
    vDSP_vsub(other.m_data.get(), 1, m_data.get(), 1, m_data.get(), 1, m_size);
}

void Tensor::multiply(const Tensor& other) {
    if (m_size != other.m_size) {
        throw std::invalid_argument("Tensors must have same size for element-wise multiplication");
    }
    vDSP_vmul(m_data.get(), 1, other.m_data.get(), 1, m_data.get(), 1, m_size);
}

void Tensor::divide(const Tensor& other) {
    if (m_size != other.m_size) {
        throw std::invalid_argument("Tensors must have same size for element-wise division");
    }
    vDSP_vdiv(other.m_data.get(), 1, m_data.get(), 1, m_data.get(), 1, m_size);
}

void Tensor::addScalar(float scalar) {
    vDSP_vsadd(m_data.get(), 1, &scalar, m_data.get(), 1, m_size);
}

void Tensor::multiplyScalar(float scalar) {
    vDSP_vsmul(m_data.get(), 1, &scalar, m_data.get(), 1, m_size);
}

// Matrix multiplication using Accelerate
void Tensor::matmul(const Tensor& a, const Tensor& b) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("matmul requires 2D tensors");
    }
    
    size_t M = a.dim(0);  // rows of A
    size_t K = a.dim(1);  // cols of A / rows of B
    size_t N = b.dim(1);  // cols of B
    
    if (K != b.dim(0)) {
        throw std::invalid_argument("matmul: incompatible dimensions");
    }
    
    // Ensure this tensor has correct shape
    if (m_shape.size() != 2 || m_shape[0] != M || m_shape[1] != N) {
        m_shape = {M, N};
        allocate();
    }
    
    // Use Accelerate's BLAS
    // C = A × B
    // cblas_sgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        (int)M, (int)N, (int)K,
        1.0f,
        a.data(), (int)K,
        b.data(), (int)N,
        0.0f,
        m_data.get(), (int)N
    );
}

void Tensor::transpose(const Tensor& input) {
    if (input.ndim() != 2) {
        throw std::invalid_argument("transpose requires 2D tensor");
    }
    
    size_t rows = input.dim(0);
    size_t cols = input.dim(1);
    
    if (m_shape.size() != 2 || m_shape[0] != cols || m_shape[1] != rows) {
        m_shape = {cols, rows};
        allocate();
    }
    
    // Manual transpose (could use vDSP_mtrans but keeping it simple)
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            m_data[j * rows + i] = input.data()[i * cols + j];
        }
    }
}

// Reduction operations
float Tensor::sum() const {
    float result = 0.0f;
    vDSP_sve(m_data.get(), 1, &result, m_size);
    return result;
}

float Tensor::mean() const {
    float result = 0.0f;
    vDSP_meanv(m_data.get(), 1, &result, m_size);
    return result;
}

float Tensor::max() const {
    float result = 0.0f;
    vDSP_maxv(m_data.get(), 1, &result, m_size);
    return result;
}

float Tensor::min() const {
    float result = 0.0f;
    vDSP_minv(m_data.get(), 1, &result, m_size);
    return result;
}

// Utility
void Tensor::copyFrom(const Tensor& other) {
    if (m_size != other.m_size) {
        m_shape = other.m_shape;
        allocate();
    }
    std::copy(other.m_data.get(), other.m_data.get() + m_size, m_data.get());
}

void Tensor::copyFrom(const float* data, size_t size) {
    if (m_size != size) {
        throw std::invalid_argument("copyFrom: size mismatch");
    }
    std::copy(data, data + size, m_data.get());
}

Tensor Tensor::clone() const {
    return Tensor(*this);
}

} // namespace neuroviz
