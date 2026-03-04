//
//  SpatialInteraction.cpp
//  NeuroViz
//
//  Implementation of spatial interaction system
//

#include "SpatialInteraction.hpp"
#include <cmath>

SpatialInteraction::SpatialInteraction()
    : m_leftPinchPos(simd_make_float3(0.0f, 0.0f, 0.0f))
    , m_rightPinchPos(simd_make_float3(0.0f, 0.0f, 0.0f))
    , m_leftPinching(false)
    , m_rightPinching(false)
    , m_selectedNeuronLayer(-1)
    , m_selectedNeuronIndex(-1)
    , m_selectionRadius(0.05f)  // 5cm selection radius
{
}

SpatialInteraction::~SpatialInteraction()
{
}

void SpatialInteraction::updateHandInteraction(
    simd_float3 leftPinchPos,
    bool leftPinching,
    simd_float3 rightPinchPos,
    bool rightPinching
)
{
    m_leftPinchPos = leftPinchPos;
    m_rightPinchPos = rightPinchPos;
    m_leftPinching = leftPinching;
    m_rightPinching = rightPinching;
    
    // TODO: Implement neuron selection logic
    // For now, just clear selection when not pinching
    if (!m_leftPinching && !m_rightPinching) {
        clearSelection();
    }
}

void SpatialInteraction::clearSelection()
{
    m_selectedNeuronLayer = -1;
    m_selectedNeuronIndex = -1;
}
