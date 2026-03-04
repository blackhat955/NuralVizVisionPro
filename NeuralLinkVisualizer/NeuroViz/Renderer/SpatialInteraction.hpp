//
//  SpatialInteraction.hpp
//  NeuroViz
//
//  Handles hand tracking and spatial interactions in visionOS
//

#ifndef SpatialInteraction_hpp
#define SpatialInteraction_hpp

#include <simd/simd.h>

class SpatialInteraction
{
public:
    SpatialInteraction();
    ~SpatialInteraction();
    
    // Update hand interaction state
    void updateHandInteraction(
        simd_float3 leftPinchPos, 
        bool leftPinching,
        simd_float3 rightPinchPos, 
        bool rightPinching
    );
    
    // Query interaction state
    bool isNeuronSelected() const { return m_selectedNeuronLayer >= 0; }
    int getSelectedNeuronLayer() const { return m_selectedNeuronLayer; }
    int getSelectedNeuronIndex() const { return m_selectedNeuronIndex; }
    
    // Reset selection
    void clearSelection();
    
private:
    // Hand tracking state
    simd_float3 m_leftPinchPos;
    simd_float3 m_rightPinchPos;
    bool m_leftPinching;
    bool m_rightPinching;
    
    // Selection state
    int m_selectedNeuronLayer;
    int m_selectedNeuronIndex;
    
    // Interaction parameters
    float m_selectionRadius;
};

#endif /* SpatialInteraction_hpp */
