//
//  WeightVisualizer.hpp
//  NeuroViz
//
//  Maps weight values to connection visual properties
//

#ifndef WeightVisualizer_hpp
#define WeightVisualizer_hpp

#include <simd/simd.h>
#include <vector>
#include "../Shaders/ShaderTypes.h"

namespace neuroviz {

class NeuralNetwork;
class NetworkLayout;

class WeightVisualizer {
public:
    WeightVisualizer();
    ~WeightVisualizer();
    
    // Update connection visualization from network weights
    void update(const NeuralNetwork& network, const NetworkLayout& layout, float deltaTime);
    
    // Get connection instance data for GPU upload
    const std::vector<ConnectionInstance>& getConnectionInstances() const {
        return m_connectionInstances;
    }
    
    // Settings
    void setColorScheme(int scheme);
    void setBaseThickness(float thickness) { m_baseThickness = thickness; }
    void setThicknessScale(float scale) { m_thicknessScale = scale; }
    
private:
    std::vector<ConnectionInstance> m_connectionInstances;
    
    float m_baseThickness;
    float m_thicknessScale;
    int m_colorScheme;
    
    // Mapping functions
    float weightToThickness(float weight) const;
    simd_float4 weightToColor(float weight) const;
};

} // namespace neuroviz

#endif /* WeightVisualizer_hpp */
