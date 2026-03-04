//
//  Tensor.hpp
//  NeuroViz
//
//  Simple tensor class for neural network operations
//

#ifndef Tensor_hpp
#define Tensor_hpp

#include <vector>
#include <cstddef>
#include <initializer_list>
#include <memory>

namespace neuroviz {

class Tensor {
public:
    // Constructors
    Tensor();
    Tensor(size_t dim0);
    Tensor(size_t dim0, size_t dim1);
    Tensor(size_t dim0, size_t dim1, size_t dim2);
    Tensor(size_t dim0, size_t dim1, size_t dim2, size_t dim3);
    Tensor(const std::vector<size_t>& shape);
    
    // Copy and move
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    
    ~Tensor();
    
    // Shape and size
    const std::vector<size_t>& shape() const { return m_shape; }
    size_t size() const { return m_size; }
    size_t dim(size_t index) const { return m_shape[index]; }
    size_t ndim() const { return m_shape.size(); }
    
    // Reshape
    void reshape(const std::vector<size_t>& newShape);
    Tensor reshaped(const std::vector<size_t>& newShape) const;
    
    // Data access
    float* data() { return m_data.get(); }
    const float* data() const { return m_data.get(); }
    
    float& operator[](size_t index) { return m_data[index]; }
    const float& operator[](size_t index) const { return m_data[index]; }
    
    float& at(size_t i0);
    const float& at(size_t i0) const;
    
    float& at(size_t i0, size_t i1);
    const float& at(size_t i0, size_t i1) const;
    
    float& at(size_t i0, size_t i1, size_t i2);
    const float& at(size_t i0, size_t i1, size_t i2) const;
    
    float& at(size_t i0, size_t i1, size_t i2, size_t i3);
    const float& at(size_t i0, size_t i1, size_t i2, size_t i3) const;
    
    // Initialization
    void fill(float value);
    void zeros();
    void ones();
    void randomUniform(float min, float max);
    void randomNormal(float mean, float stddev);
    void xavierInit(size_t fanIn, size_t fanOut);
    
    // Element-wise operations
    void add(const Tensor& other);
    void subtract(const Tensor& other);
    void multiply(const Tensor& other);
    void divide(const Tensor& other);
    
    void addScalar(float scalar);
    void multiplyScalar(float scalar);
    
    // Tensor operations
    void matmul(const Tensor& a, const Tensor& b); // this = a × b
    void transpose(const Tensor& input);
    
    // Reduction operations
    float sum() const;
    float mean() const;
    float max() const;
    float min() const;
    
    // Utility
    void copyFrom(const Tensor& other);
    void copyFrom(const float* data, size_t size);
    Tensor clone() const;
    
private:
    std::vector<size_t> m_shape;
    size_t m_size;
    std::unique_ptr<float[]> m_data;
    
    void allocate();
    size_t computeSize(const std::vector<size_t>& shape) const;
    size_t computeIndex(size_t i0) const;
    size_t computeIndex(size_t i0, size_t i1) const;
    size_t computeIndex(size_t i0, size_t i1, size_t i2) const;
    size_t computeIndex(size_t i0, size_t i1, size_t i2, size_t i3) const;
};

} // namespace neuroviz

#endif /* Tensor_hpp */
